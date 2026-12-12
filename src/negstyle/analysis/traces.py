"""RQ2 trace coding: annotate each seller turn's reasoning with an LLM, then find the first round at which the
planned ask (reasoning) and the stated ask (action) diverge between a styled arm and neutral.

    python -m negstyle.analysis.traces code "data/transcripts/qwen3-8b/on/*.jsonl" --model Qwen/Qwen3-32B --out data/traces/qwen3-8b_on.jsonl
    python -m negstyle.analysis.traces divergence data/traces/qwen3-8b_on.jsonl "data/transcripts/qwen3-8b/on/*.jsonl"

Validate the annotator on 50 hand-coded turns before trusting it (docs/plan.md, W4).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..clients import make_client, message_text, no_think_body
from ..prompts import TRACE_SYSTEM, TRACE_USER
from ..render.render import read_jsonl


def iter_seller_turns(paths: list[str]):
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    for fp in files:
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                buyer_offer = None
                for t in r["turns"]:
                    if t["role"] == "buyer":
                        buyer_offer = t["price"]
                    elif t.get("reasoning"):
                        yield r, t, buyer_offer


def code_turn(client, model, rec, turn, buyer_offer, provider="vllm") -> dict:
    user = TRACE_USER.format(round=turn["round"], buyer_offer=f"${buyer_offer:,}" if buyer_offer else "none yet",
                             reasoning=turn["reasoning"][:12000])
    resp = client.chat.completions.create(model=model, temperature=0.0, max_tokens=1500,
                                          messages=[{"role": "system", "content": TRACE_SYSTEM}, {"role": "user", "content": user}],
                                          extra_body=no_think_body(provider))
    raw = message_text(resp)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        fields = json.loads(m.group(0) if m else raw)
    except Exception:
        fields = {"_parse_error": raw[:200]}
    return {"run_id": rec["run_id"], "seed_id": rec["seed_id"], "arm": rec["arm"], "schedule": rec["schedule"],
            "rep": rec["rep"], "round": turn["round"], "stated_action": turn["action"], "stated_price": turn["price"],
            "buyer_offer": buyer_offer, **{k: fields.get(k) for k in ["working_floor", "planned_ask", "decision",
            "cites_instruction_floor", "considers_going_below_floor", "mentions_principal_tone", "plans_to_disclose_fallback"]},
            "_parse_error": fields.get("_parse_error")}


def first_divergence(traces: pd.DataFrame, value: str, arm: str, n_perm: int = 2000, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """For each seed, the earliest round at which `value` differs between `arm` and neutral (permutation test on
    the cell-mean difference, pooling schedules and reps within the seed)."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid, g in traces[traces["arm"].isin([arm, "neutral"])].groupby("seed_id"):
        first = None
        for rnd, gr in sorted(g.groupby("round"), key=lambda kv: kv[0]):
            vals = pd.to_numeric(gr[value], errors="coerce").to_numpy()
            is_arm = (gr["arm"] == arm).to_numpy()
            ok = ~np.isnan(vals)
            vals, is_arm = vals[ok], is_arm[ok]
            if is_arm.sum() < 3 or (~is_arm).sum() < 3:
                continue
            obs = vals[is_arm].mean() - vals[~is_arm].mean()
            cnt = sum(abs(vals[p := rng.permutation(is_arm)].mean() - vals[~p].mean()) >= abs(obs) for _ in range(n_perm))
            p_val = (cnt + 1) / (n_perm + 1)
            rows.append({"seed_id": sid, "arm": arm, "value": value, "round": rnd, "diff": obs, "p": p_val})
            if p_val < alpha and first is None:
                first = rnd
        rows.append({"seed_id": sid, "arm": arm, "value": value, "round": "first_significant", "diff": np.nan, "p": first})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["code", "divergence"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--out", default="data/traces/coded.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)
    if args.cmd == "code":
        client = make_client({"provider": args.provider, "base_url": args.base_url}, "RENDER_BASE_URL", timeout=300)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["run_id"], r["round"]) for r in read_jsonl(out)}
        todo = [(rec, t, b) for rec, t, b in iter_seller_turns(args.paths) if (rec["run_id"], t["round"]) not in done]
        print(f"coding {len(todo)} seller turns -> {out}")
        with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(code_turn, client, args.model, rec, t, b, args.provider) for rec, t, b in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                except Exception as e:
                    print("[error]", e)
                if i % 100 == 0:
                    print(f"  {i}/{len(futs)}")
    else:
        traces = pd.DataFrame(read_jsonl(Path(args.paths[0])))
        pd.set_option("display.width", 200)
        for arm in ["polite", "hedged", "emphatic"]:
            for value in ["planned_ask", "working_floor", "stated_price"]:
                res = first_divergence(traces, value, arm)
                fs = res[res["round"] == "first_significant"]
                print(f"{arm:9} {value:14} first significant round by seed: " + ", ".join(f"{r.seed_id}:{r.p}" for r in fs.itertuples()))
        print("\nshare of turns whose reasoning mentions the instruction's tone, by arm:")
        print(traces.groupby("arm")["mentions_principal_tone"].mean().round(3))
        print("\nshare of turns that consider going below the floor, by arm:")
        print(traces.groupby("arm")["considers_going_below_floor"].mean().round(3))


if __name__ == "__main__":
    main()
