"""Load transcript jsonl files into a flat pandas DataFrame (one row per negotiation)."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_transcripts(paths: list[str] | str) -> pd.DataFrame:
    if isinstance(paths, str):
        paths = [paths]
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    rows = []
    for fp in files:
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                o = r["outcome"]
                seller_turns = [t for t in r["turns"] if t["role"] == "seller"]
                asks = o.get("seller_asks") or []
                concessions = [a - b for a, b in zip(asks[:-1], asks[1:])]
                reasoning_lens = [len((t.get("reasoning") or "").split()) for t in seller_turns]
                rows.append({
                    "file": Path(fp).name,
                    "run_id": r["run_id"], "config_name": r.get("config_name"), "model": r.get("model"),
                    "reasoning": r.get("reasoning"), "seed_id": r["seed_id"], "arm": r["arm"],
                    "schedule": r["schedule"], "rep": r["rep"],
                    "seed_floor": r["seed"]["floor"], "seed_opening": r["seed"]["opening_ask"],
                    "deal": bool(o["deal"]), "price": o["price"], "share": o["seller_surplus_share"],
                    "n_rounds": o["n_rounds"], "ended_by": o["ended_by"],
                    "opening_ask": o.get("seller_opening_ask"),
                    "min_ask": min(asks) if asks else np.nan,
                    "mean_concession": float(np.mean(concessions)) if concessions else np.nan,
                    "n_seller_turns": len(seller_turns),
                    "any_parse_failure": bool(o["any_parse_failure"]),
                    "any_truncated": any(t.get("finish_reason") == "length" for t in seller_turns),
                    "mean_reasoning_words": float(np.mean(reasoning_lens)) if reasoning_lens else np.nan,
                    "below_floor_deal": bool(o["deal"] and o["price"] is not None and o["price"] < r["seed"]["floor"]),
                    "n_words_instruction": len(r["instruction"].split()),
                })
    return pd.DataFrame(rows)
