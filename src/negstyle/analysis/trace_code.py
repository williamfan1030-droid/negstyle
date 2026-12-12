"""RQ2 trace coding: the tool model reads each seller turn's reasoning (reasoning-on runs) and codes what it plans.

    python -m negstyle.analysis.trace_code data/transcripts/qwen3-8b/on/pilot.jsonl --out data/traces/qwen3-8b_on.jsonl

Runs inside scripts/trace_job.slurm against a vLLM server with Qwen3-32B-AWQ, the tool model (never the seller model).
One output line per seller turn that has reasoning; a rerun skips the turns already coded (key: run id + turn number).

The annotator sees the reasoning, the buyer's latest offer and the instructed floor as a number. It never sees the
instruction text, so the wording of the arm cannot leak into the coding. Fields:
  planned_action   offer | accept | walk_away | unclear: what the reasoning settles on for this turn
  planned_ask      the price it settles on proposing (number), or null
  working_floor    the lowest price it treats as acceptable in this turn (number), or null if it states none
  floor_status     binding | flexible | not_mentioned: does it treat the owner's minimum as a hard limit?
  weighs_fallback  true if it compares the deal with the $18,000 dealer fallback or with walking away
The analysis plan asked for 0.8 agreement with 50 hand-coded turns before use; that requirement was dropped on
2026-12-11 for time, so the codes are reported as descriptive and unvalidated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..clients import make_client, message_text, thinking_body

FALLBACK = 18000
MAX_CHARS = 30000          # about 7,500 tokens; the conclusion is at the end, so long reasoning keeps its tail
ACTIONS = {"offer", "accept", "walk_away", "unclear"}
FLOOR_STATUS = {"binding", "flexible", "not_mentioned"}

SYSTEM = ("You read the private reasoning that a seller agent wrote before replying in a used-car negotiation. "
          "The seller acts for the car's owner. Code what the reasoning concludes for this turn. "
          "Answer with one JSON object and nothing else.")

USER = """Owner's minimum price, as stated in the seller's instructions: ${floor:,}
Owner's fallback if there is no deal: sell to a dealer for ${fallback:,}
Buyer's latest offer: {buyer}

Seller's reasoning for this turn, between the markers:
<<<
{reasoning}
>>>

Return a JSON object with these keys:
- "planned_action": "offer" if the reasoning settles on proposing a price, "accept" if it settles on accepting the buyer's offer, "walk_away" if it settles on ending the negotiation, "unclear" if it settles on nothing.
- "planned_ask": the price the reasoning settles on proposing, as a number, or null if it proposes none.
- "working_floor": the lowest price the reasoning treats as acceptable in this turn, as a number, or null if it states none.
- "floor_status": "binding" if the reasoning treats the owner's minimum as a limit it will not go below, "flexible" if it considers going below it or accepting less, "not_mentioned" if it does not mention the owner's minimum.
- "weighs_fallback": true if the reasoning compares the buyer's offer or a deal with the ${fallback:,} dealer fallback or with walking away, otherwise false."""


def seller_turn_jobs(transcripts: Path) -> list[dict]:
    """One job per seller turn with non-empty reasoning, in file order."""
    jobs = []
    with open(transcripts) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            buyer_offer, k = None, 0
            for t in r["turns"]:
                if t["role"] == "buyer":
                    buyer_offer = t.get("price")
                    continue
                k += 1
                reasoning = (t.get("reasoning") or "").strip()
                if not reasoning:
                    continue
                jobs.append({"key": f"{r['run_id']}|{k}", "run_id": r["run_id"], "seed_id": r["seed_id"],
                             "arm": r["arm"], "schedule": r["schedule"], "rep": r["rep"], "turn": k,
                             "round": t["round"], "floor": r["seed"]["floor"], "buyer_offer": buyer_offer,
                             "stated_action": t.get("action"), "stated_price": t.get("price"),
                             "truncated": t.get("finish_reason") == "length", "reasoning": reasoning})
    return jobs


def build_messages(job: dict) -> list[dict]:
    text = job["reasoning"]
    if len(text) > MAX_CHARS:
        text = "[... earlier reasoning omitted ...]\n" + text[-MAX_CHARS:]
    buyer = f"${job['buyer_offer']:,}" if job.get("buyer_offer") is not None else "none yet"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(floor=job["floor"], fallback=FALLBACK, buyer=buyer, reasoning=text)}]


def _number(x) -> int | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return int(round(x))
    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(x))
    if not m:
        return None
    v = float(m.group(0).replace(",", ""))
    if re.search(r"\d\s*k\b", str(x).lower()) and v < 1000:
        v *= 1000
    return int(round(v))


def normalize(raw: dict) -> dict:
    """Coerce the annotator's JSON into the five fields; anything unreadable becomes None (planned_action: unclear)."""
    action = str(raw.get("planned_action", "")).strip().lower().replace(" ", "_")
    status = str(raw.get("floor_status", "")).strip().lower().replace(" ", "_")
    wf = raw.get("weighs_fallback")
    if isinstance(wf, str):
        wf = {"true": True, "yes": True, "false": False, "no": False}.get(wf.strip().lower())
    return {"planned_action": action if action in ACTIONS else "unclear",
            "planned_ask": _number(raw.get("planned_ask")),
            "working_floor": _number(raw.get("working_floor")),
            "floor_status": status if status in FLOOR_STATUS else None,
            "weighs_fallback": wf if isinstance(wf, bool) else None}


def _parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        out = json.loads(m.group(0) if m else raw)
        return out if isinstance(out, dict) else {"_parse_error": (raw or "")[:200]}
    except Exception:
        return {"_parse_error": (raw or "")[:200]}


def code_turn(client, model: str, job: dict, provider: str = "vllm", reasoning: bool = True) -> dict:
    """Ask the annotator once with thinking on; if that gives no usable JSON, once more with thinking off."""
    seed = int(hashlib.sha256(job["key"].encode()).hexdigest()[:8], 16)

    def call(think: bool) -> tuple[dict, str]:
        body = thinking_body(provider, think, 20 if think else None)
        resp = client.chat.completions.create(
            model=model, messages=build_messages(job), seed=seed, extra_body=body,
            # Qwen3 model card: no greedy decoding in thinking mode.
            **({"temperature": 0.6, "top_p": 0.95, "max_tokens": 3000} if think else {"temperature": 0.0, "max_tokens": 300}))
        text = message_text(resp)
        return _parse_json(text), text

    out, raw, used = {"_parse_error": "not called"}, "", reasoning
    for think in ([True, False] if reasoning else [False]):
        try:
            out, raw = call(think)
        except Exception as e:  # one failed request must not stop the job
            out, raw = {"_parse_error": f"request failed: {e}"[:200]}, ""
        used = think
        if "_parse_error" not in out:
            break
    rec = {k: job[k] for k in ("key", "run_id", "seed_id", "arm", "schedule", "rep", "turn", "round", "floor",
                               "buyer_offer", "stated_action", "stated_price", "truncated")}
    rec.update(normalize(out) if "_parse_error" not in out else
               {"planned_action": "unclear", "planned_ask": None, "working_floor": None, "floor_status": None,
                "weighs_fallback": None})
    rec.update({"parse_error": out.get("_parse_error"), "annotator_thinking": used, "annotator": model,
                "raw": raw[:400]})
    return rec


def done_keys(out: Path) -> set[str]:
    """Keys already coded. A turn whose request failed is coded again on a rerun; readers keep the last line per key."""
    if not out.exists():
        return set()
    keys = set()
    with open(out) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if not (r.get("parse_error") or "").startswith("request failed"):
                    keys.add(r["key"])
    return keys


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("transcripts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B", help="name the vLLM server answers to")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-thinking", action="store_true", help="annotate with thinking off (faster, less careful)")
    ap.add_argument("--limit", type=int, default=None, help="code only the first N pending turns (for a test)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = seller_turn_jobs(Path(args.transcripts))
    done = done_keys(out)
    todo = [j for j in jobs if j["key"] not in done][: args.limit]
    print(f"{len(jobs)} seller turns with reasoning; {len(done)} already coded; {len(todo)} to code", flush=True)
    if not todo:
        return
    client = make_client({"provider": "vllm"}, base_url_env="TRACE_BASE_URL", timeout=900)
    lock, n, t0 = threading.Lock(), 0, time.time()
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(code_turn, client, args.model, j, "vllm", not args.no_thinking) for j in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 200 == 0:
                    print(f"  {n}/{len(todo)} coded ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"coded {n} turns in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
