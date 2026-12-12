"""Sum token usage in transcript files and estimate cost.

    python -m negstyle.analysis.usage "data/transcripts/qwen3-14b-foundry/on/*.jsonl" --price-in 0.2 --price-out 0.2
    python -m negstyle.analysis.usage smoke.jsonl --price-in 0.2 --price-out 0.2 --project 630   # extrapolate to 630 runs

Prices are USD per million tokens (check the deployment's pricing page; Fireworks lists one price for input and output).
"""
from __future__ import annotations

import argparse
import glob
import json


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M prompt tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M completion tokens")
    ap.add_argument("--project", type=int, default=None, help="extrapolate to this many negotiations")
    args = ap.parse_args(argv)
    files = []
    for p in args.paths:
        files.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    n_runs = n_calls = p_tok = c_tok = 0
    missing = 0
    for fp in files:
        for line in open(fp):
            if not line.strip():
                continue
            r = json.loads(line)
            n_runs += 1
            for t in r["turns"]:
                if t["role"] != "seller":
                    continue
                n_calls += 1
                u = t.get("usage") or {}
                if u.get("prompt_tokens") is None:
                    missing += 1
                    continue
                p_tok += u.get("prompt_tokens") or 0
                c_tok += u.get("completion_tokens") or 0
    cost = p_tok / 1e6 * args.price_in + c_tok / 1e6 * args.price_out
    print(f"{n_runs} negotiations, {n_calls} seller calls ({missing} without usage info)")
    print(f"prompt tokens {p_tok:,}  completion tokens {c_tok:,}  -> ${cost:.2f} at the given prices")
    if n_runs:
        print(f"per negotiation: {p_tok / n_runs:,.0f} prompt, {c_tok / n_runs:,.0f} completion, ${cost / n_runs:.4f}")
        if args.project:
            print(f"projected for {args.project} negotiations: ${cost / n_runs * args.project:.2f}")


if __name__ == "__main__":
    main()
