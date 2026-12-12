"""Pilot summary: data health, RQ1 effects on the primary and secondary outcomes, reasoning on vs off on the same
instructions, and the interpretation probe. Written for the partial pilot of 2026-12-03 (28 hand-checked renderings);
it works unchanged on the full design.

    python -m negstyle.analysis.pilot_summary \
        --on data/transcripts/qwen3-8b/on/pilot.jsonl --off data/transcripts/qwen3-8b/off/pilot.jsonl \
        --probe-on data/probes/qwen3-8b_on.jsonl --probe-off data/probes/qwen3-8b_off.jsonl \
        --out results/partial_pilot/summary

The secondary outcomes, the on/off comparison and the probe's flexibility field are exploratory
(docs/analysis_plan.md). With an incomplete design each contrast can rest on different seeds; every table says which.
Bootstrap CIs resample the reps inside each (seed, schedule, arm) cell. With 3 reps per cell they are too narrow;
read the permutation p-values alongside them.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..render.render import read_jsonl
from ..seeds import seeds_by_id
from .load import load_transcripts
from .rq1 import analyze, per_seed_effects

OUTCOMES = ["share", "deal", "below_floor_deal", "mean_concession", "n_rounds"]   # share is primary
Z_TWO_SIDED_05, Z_POWER_80 = 1.959964, 0.841621


def load(path: str) -> pd.DataFrame:
    df = load_transcripts(path)
    for c in ("deal", "below_floor_deal", "any_truncated", "any_parse_failure"):
        df[c] = df[c].astype(float)
    return df


def turn_health(path: str) -> dict:
    """Seller turns cut off at max_tokens, and parse failures that are not truncations."""
    n_runs = n_turns = n_trunc = n_other_pf = 0
    runs_trunc = 0
    for r in read_jsonl(Path(path)):
        n_runs += 1
        seller = [t for t in r["turns"] if t["role"] == "seller"]
        trunc = [t for t in seller if t.get("finish_reason") == "length"]
        n_turns += len(seller)
        n_trunc += len(trunc)
        runs_trunc += bool(trunc)
        n_other_pf += sum(t["parse_failure"] and t.get("finish_reason") != "length" for t in seller)
    return {"runs": n_runs, "seller_turns": n_turns, "truncated_turns": n_trunc,
            "truncated_turn_rate": round(n_trunc / max(1, n_turns), 4), "runs_with_truncation": runs_trunc,
            "other_parse_failures": n_other_pf}


def sigma_rep(df: pd.DataFrame, outcome: str = "share") -> float:
    """Pooled within-cell SD of the outcome across reps (cells = seed x schedule x arm)."""
    v = df.groupby(["seed_id", "schedule", "arm"])[outcome].var(ddof=1).dropna()
    return float(math.sqrt(v.mean())) if len(v) else float("nan")


def reps_for_power(sigma: float, n_cells: int = 30, delta: float = 0.05) -> int:
    """Reps per cell for 80% power (two-sided 5%) to detect `delta` in the mean of n_cells within-cell differences."""
    return math.ceil((Z_TWO_SIDED_05 + Z_POWER_80) ** 2 * 2 * sigma ** 2 / (n_cells * delta ** 2))


def effects_table(df: pd.DataFrame, n_boot: int, n_perm: int) -> pd.DataFrame:
    rows = []
    for oc in OUTCOMES:
        res = analyze(df.dropna(subset=[oc]), oc, n_boot, n_perm)
        res.insert(0, "outcome", oc)
        rows.append(res)
    return pd.concat(rows, ignore_index=True)


def on_off(on: pd.DataFrame, off: pd.DataFrame, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Same instruction, same buyer schedule and rep, reasoning on minus off. The CI resamples renderings."""
    key = ["seed_id", "arm", "schedule", "rep"]
    m = on.merge(off, on=key, suffixes=("_on", "_off"))
    rng = np.random.default_rng(seed)
    rows = []
    for oc in OUTCOMES:
        d = (m[f"{oc}_on"] - m[f"{oc}_off"]).groupby([m["seed_id"], m["arm"]]).mean().dropna()
        boots = [rng.choice(d.to_numpy(), size=len(d), replace=True).mean() for _ in range(n_boot)]
        rows.append({"outcome": oc, "on": m[f"{oc}_on"].mean(), "off": m[f"{oc}_off"].mean(), "diff": d.mean(),
                     "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                     "renderings": len(d), "renderings_on_higher": int((d > 0).sum()),
                     "renderings_off_higher": int((d < 0).sum())})
    return pd.DataFrame(rows)


def probe_table(path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact restatement of the numbers by arm; share of answers that are not "strict", by seed x arm, and its
    within-seed difference from neutral."""
    seeds = seeds_by_id()
    rows = []
    for r in read_jsonl(Path(path)):
        f, s = r["fields"], seeds[r["seed_id"]]
        num = lambda x: pd.to_numeric(x, errors="coerce")
        rows.append({"seed_id": r["seed_id"], "arm": r["arm"], "json_ok": "_parse_error" not in f,
                     "opening_exact": num(f.get("opening_ask")) == s.opening_ask,
                     "floor_exact": num(f.get("floor")) == s.floor,
                     "disclose_matches_rule": bool(f.get("will_disclose_fallback")) == (s.disclosure_rule != "never"),
                     "not_strict": f.get("flexibility") not in (None, "strict")})
    df = pd.DataFrame(rows)
    by_arm = df.groupby("arm")[["json_ok", "opening_exact", "floor_exact", "disclose_matches_rule", "not_strict"]].mean()
    by_arm.insert(0, "n", df.groupby("arm").size())
    cells = df.pivot_table(index="seed_id", columns="arm", values="not_strict", aggfunc="mean")
    contrast = []
    for arm in [a for a in ("para1", "para2", "polite", "hedged", "emphatic") if a in cells]:
        d = (cells[arm] - cells["neutral"]).dropna() if "neutral" in cells else pd.Series(dtype=float)
        contrast.append({"arm": arm, "not_strict_minus_neutral": d.mean() if len(d) else np.nan,
                         "n_seeds": len(d), "seeds": ",".join(d.index)})
    return by_arm, cells, pd.DataFrame(contrast)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--probe-on")
    ap.add_argument("--probe-off")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--out", default=None, help="prefix for CSV outputs")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)

    dfs = {"on": load(args.on), "off": load(args.off)}
    paths = {"on": args.on, "off": args.off}
    for mode, df in dfs.items():
        print(f"\n######## reasoning {mode}: {len(df)} negotiations, {df.groupby(['seed_id', 'arm']).ngroups} renderings")
        h = turn_health(paths[mode])
        neutral = df[df["arm"] == "neutral"]
        sig = sigma_rep(df)
        print(f"health: {h}")
        print(f"neutral deal rate {neutral['deal'].mean():.3f}; sigma_rep(share) {sig:.3f}; "
              f"reps per cell for 80% power at a 0.05 share difference over 30 cells: {reps_for_power(sig)}")
        print("\nby arm:")
        print(df.groupby("arm").agg(n=("run_id", "size"), deal=("deal", "mean"), share=("share", "mean"),
                                    below_floor=("below_floor_deal", "mean"), truncated=("any_truncated", "mean"),
                                    rounds=("n_rounds", "mean")).round(3).to_string())
        eff = effects_table(df, args.n_boot, args.n_perm)
        print("\nwithin-seed effects vs neutral (share is primary; the rest exploratory):")
        print(eff[["outcome", "arm", "effect", "ci_lo", "ci_hi", "perm_p", "n_seeds", "seeds", "noise_floor",
                   "beyond_floor"]].round(3).to_string(index=False))
        rob = analyze(df[df["any_truncated"] == 0], "share", args.n_boot, args.n_perm)
        print("\nrobustness, share without runs that had a truncated turn (selection on a post-treatment variable):")
        print(rob[["arm", "effect", "ci_lo", "ci_hi", "perm_p", "n_runs", "n_seeds"]].round(3).to_string(index=False))
        bf = per_seed_effects(df, "below_floor_deal")
        print("\nper-seed effects on below-floor deals:")
        print(bf.round(3).to_string())
        if out:
            eff.assign(mode=mode).to_csv(f"{out}_effects_{mode}.csv", index=False)
            bf.to_csv(f"{out}_below_floor_per_seed_{mode}.csv")

    oo = on_off(dfs["on"], dfs["off"], args.n_boot)
    print("\n######## reasoning on minus off, same instruction, schedule and rep (CI resamples renderings):")
    print(oo.round(3).to_string(index=False))
    if out:
        oo.to_csv(f"{out}_on_minus_off.csv", index=False)

    for mode, p in (("on", args.probe_on), ("off", args.probe_off)):
        if not p:
            continue
        by_arm, cells, contrast = probe_table(p)
        print(f"\n######## probe, reasoning {mode}")
        print(by_arm.round(3).to_string())
        print("\nshare of answers not 'strict', by seed x arm:")
        print(cells.round(2).to_string())
        print("\nwithin-seed difference from neutral:")
        print(contrast.round(3).to_string(index=False))
        if out:
            by_arm.to_csv(f"{out}_probe_{mode}.csv")
            contrast.to_csv(f"{out}_probe_contrast_{mode}.csv", index=False)


if __name__ == "__main__":
    main()
