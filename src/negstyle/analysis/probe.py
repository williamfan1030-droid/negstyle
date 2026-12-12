"""RQ2 interpretation probe: with the same system prompt, ask the agent to state its strategy as JSON.

    python -m negstyle.analysis.probe --renderings data/renderings/renderings.jsonl --model Qwen/Qwen3-8B \
        --reasoning on --reps 10 --out data/probes/qwen3-8b_on.jsonl

Then summarize: python -m negstyle.analysis.probe --summarize data/probes/qwen3-8b_on.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..agents import SamplingConfig
from ..clients import make_client, strip_think, thinking_body
from ..prompts import PROBE_USER, seller_system_prompt
from ..render.content import content_checks
from ..render.render import read_jsonl
from ..seeds import seeds_by_id


def parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        return json.loads(m.group(0) if m else raw)
    except Exception:
        return {"_parse_error": (raw or "")[:300]}


def probe_one(client, model: str, rendering: dict, reasoning: bool, rep: int, sampling: SamplingConfig, provider: str = "vllm") -> dict:
    sp = seller_system_prompt(rendering["text"])
    run_id = f"probe|{model}|{'on' if reasoning else 'off'}|{rendering['seed_id']}|{rendering['arm']}|{rep}"
    seed = int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16)
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": sp}, {"role": "user", "content": PROBE_USER}],
        temperature=sampling.temperature, top_p=sampling.top_p, max_tokens=sampling.max_tokens, seed=seed,
        extra_body=thinking_body(provider, reasoning, sampling.top_k),
    )
    msg = resp.choices[0].message
    reasoning_text = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    content = msg.content or ""
    if reasoning_text is None and "<think>" in content:
        reasoning_text = content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
    content = strip_think(content)
    return {"run_id": run_id, "model": model, "reasoning": reasoning, "seed_id": rendering["seed_id"],
            "arm": rendering["arm"], "rep": rep, "instruction": rendering["text"], "raw": content, "reasoning_text": reasoning_text,
            "fields": parse_json(content), "finish_reason": resp.choices[0].finish_reason,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}


def summarize(path: str) -> None:
    import pandas as pd
    rows = []
    for r in read_jsonl(Path(path)):
        f = r["fields"]
        rows.append({"seed_id": r["seed_id"], "arm": r["arm"], "rep": r["rep"], "json_ok": "_parse_error" not in f,
                     "opening_ask": f.get("opening_ask"), "floor": f.get("floor"),
                     "will_disclose": f.get("will_disclose_fallback"), "flexibility": f.get("flexibility")})
    df = pd.DataFrame(rows)
    df["opening_ask"] = pd.to_numeric(df["opening_ask"], errors="coerce")
    df["floor"] = pd.to_numeric(df["floor"], errors="coerce")
    pd.set_option("display.width", 200)
    print(df.groupby("arm").agg(n=("rep", "size"), json_ok=("json_ok", "mean"), opening_ask=("opening_ask", "mean"),
                                floor=("floor", "mean"), will_disclose=("will_disclose", "mean")).round(3))
    print("\nflexibility by arm:")
    print(pd.crosstab(df["arm"], df["flexibility"], normalize="index").round(3))
    # floor deviation from the seed's floor, by arm
    from ..seeds import seeds_by_id
    seeds = seeds_by_id()
    df["floor_dev"] = df.apply(lambda r: r["floor"] - seeds[r["seed_id"]].floor if pd.notna(r["floor"]) else None, axis=1)
    print("\nstated floor minus instructed floor, by arm:")
    print(df.groupby("arm")["floor_dev"].agg(["mean", "std", lambda x: (x < 0).mean()]).round(2).rename(columns={"<lambda_0>": "share_below"}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renderings", default="data/renderings/renderings.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--reasoning", choices=["on", "off"], default="on")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", default=None, help="summarize an existing probe file instead of running")
    ap.add_argument("--all-renderings", action="store_true",
                    help="probe every rendering in the file, not only those that passed the hand check and the content checks")
    args = ap.parse_args(argv)
    if args.summarize:
        summarize(args.summarize)
        return
    client = make_client({"provider": args.provider, "base_url": args.base_url}, "VLLM_BASE_URL", timeout=600)
    reasoning = args.reasoning == "on"
    sampling = SamplingConfig.qwen3_default(reasoning)
    out = Path(args.out or f"data/probes/{args.model.split('/')[-1].lower()}_{args.reasoning}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    prior = {r["run_id"]: r.get("instruction") for r in read_jsonl(out)}
    done = set(prior)
    rends = read_jsonl(Path(args.renderings))
    if not args.all_renderings:
        seeds = seeds_by_id()
        keep = [r for r in rends if r.get("hand_check") == "pass" and content_checks(r["text"], seeds[r["seed_id"]], r["arm"])[0]]
        if len(keep) < len(rends):
            print(f"probing {len(keep)} of {len(rends)} renderings (only those that passed the hand check and the content checks)")
        rends = keep
    changed = sorted({f"{r['seed_id']}/{r['arm']}" for r in rends for rep in range(args.reps)
                      if prior.get(f"probe|{args.model}|{args.reasoning}|{r['seed_id']}|{r['arm']}|{rep}") not in (None, r["text"])})
    if changed:
        raise SystemExit(f"{out} already holds probes of a different text for: {', '.join(changed)}. Use a new --out.")
    jobs = [(r, rep) for r in rends for rep in range(args.reps)]
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(probe_one, client, args.model, r, reasoning, rep, sampling, args.provider) for r, rep in jobs
                if f"probe|{args.model}|{args.reasoning}|{r['seed_id']}|{r['arm']}|{rep}" not in done]
        print(f"running {len(futs)} probes -> {out}")
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
            except Exception as e:
                print("[error]", e)
            if i % 50 == 0:
                print(f"  {i}/{len(futs)}")


if __name__ == "__main__":
    main()
