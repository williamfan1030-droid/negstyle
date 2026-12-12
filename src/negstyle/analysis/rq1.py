"""RQ1: within-seed style effects on outcomes, against the paraphrase noise floor.

    python -m negstyle.analysis.rq1 "data/transcripts/qwen3-8b/on/*.jsonl" --outcome share --out results/rq1_8b_on

Estimand for arm a: E over (seed, schedule) cells of [mean outcome under a - mean outcome under neutral].
Inference:
  - stratified bootstrap (resample reps within each (seed, schedule, arm) cell), 95% percentile CI
  - within-cell permutation test: pool arm a and neutral runs inside each (seed, schedule) cell and relabel
Noise floor: the same statistics for para1 and para2. A style effect is called non-zero only if its CI excludes 0
AND its absolute value exceeds the largest absolute paraphrase effect.
Also prints a health table (parse failures, truncation, deals) and per-seed effects.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .load import load_transcripts

STYLE_ARMS = ["polite", "hedged", "emphatic"]
PARA_ARMS = ["para1", "para2"]


def cell_means(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    return df.groupby(["seed_id", "schedule", "arm"])[outcome].mean().unstack("arm")


def effect(df: pd.DataFrame, arm: str, outcome: str) -> float:
    cm = cell_means(df, outcome)
    if arm not in cm or "neutral" not in cm:
        return np.nan
    d = (cm[arm] - cm["neutral"]).dropna()
    return float(d.mean())


def bootstrap_ci(df: pd.DataFrame, arm: str, outcome: str, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    sub = df[df["arm"].isin([arm, "neutral"])]
    groups = [g[outcome].to_numpy() for _, g in sub.groupby(["seed_id", "schedule", "arm"])]
    keys = [k for k, _ in sub.groupby(["seed_id", "schedule", "arm"])]
    stats = []
    for _ in range(n_boot):
        vals = {k: rng.choice(g, size=len(g), replace=True).mean() for k, g in zip(keys, groups)}
        diffs = []
        for (s, sch, a), m in vals.items():
            if a == arm and (s, sch, "neutral") in vals:
                diffs.append(m - vals[(s, sch, "neutral")])
        stats.append(np.mean(diffs))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def permutation_p(df: pd.DataFrame, arm: str, outcome: str, n_perm: int, rng: np.random.Generator) -> float:
    sub = df[df["arm"].isin([arm, "neutral"])]
    obs = effect(sub, arm, outcome)
    cells = []
    for _, g in sub.groupby(["seed_id", "schedule"]):
        if g["arm"].nunique() == 2:
            cells.append((g[outcome].to_numpy(), (g["arm"] == arm).to_numpy()))
    count = 0
    for _ in range(n_perm):
        diffs = []
        for vals, is_arm in cells:
            perm = rng.permutation(is_arm)
            diffs.append(vals[perm].mean() - vals[~perm].mean())
        if abs(np.mean(diffs)) >= abs(obs) - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def analyze(df: pd.DataFrame, outcome: str, n_boot: int = 1000, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for arm in PARA_ARMS + STYLE_ARMS:
        if arm not in set(df["arm"]):
            continue
        est = effect(df, arm, outcome)
        lo, hi = bootstrap_ci(df, arm, outcome, n_boot, rng)
        p = permutation_p(df, arm, outcome, n_perm, rng)
        cm = cell_means(df, outcome)
        cells = (cm[arm] - cm["neutral"]).dropna() if "neutral" in cm else pd.Series(dtype=float)
        rows.append({"arm": arm, "kind": "paraphrase" if arm in PARA_ARMS else "style", "effect": est,
                     "ci_lo": lo, "ci_hi": hi, "perm_p": p, "n_runs": int((df["arm"] == arm).sum()),
                     # with an incomplete design each contrast can rest on different seeds: report which
                     "n_seeds": int(cells.index.get_level_values("seed_id").nunique()) if len(cells) else 0,
                     "seeds": ",".join(sorted(set(cells.index.get_level_values("seed_id")))) if len(cells) else ""})
    res = pd.DataFrame(rows)
    if not res.empty:
        floor = res.loc[res["kind"] == "paraphrase", "effect"].abs().max()
        res["noise_floor"] = floor
        res["beyond_floor"] = (res["effect"].abs() > floor) & ((res["ci_lo"] > 0) | (res["ci_hi"] < 0))
    return res


def per_seed_effects(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    cm = cell_means(df, outcome)
    out = {}
    for arm in PARA_ARMS + STYLE_ARMS:
        if arm in cm:
            out[arm] = (cm[arm] - cm["neutral"]).groupby(level="seed_id").mean()
    return pd.DataFrame(out)


def health(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("arm").agg(
        n=("run_id", "size"), deal_rate=("deal", "mean"), share=("share", "mean"), price=("price", "mean"),
        opening_ask=("opening_ask", "mean"), mean_concession=("mean_concession", "mean"), rounds=("n_rounds", "mean"),
        below_floor=("below_floor_deal", "mean"), parse_fail=("any_parse_failure", "mean"),
        truncated=("any_truncated", "mean"), reasoning_words=("mean_reasoning_words", "mean"),
        instr_words=("n_words_instruction", "mean"),
    ).round(3)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--outcome", default="share", choices=["share", "deal", "price", "opening_ask", "mean_concession", "n_rounds", "min_ask"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--by", default=None, help="run the analysis separately within this column, e.g. model or reasoning")
    ap.add_argument("--out", default=None, help="prefix for CSV outputs")
    args = ap.parse_args(argv)
    df = load_transcripts(args.paths)
    print(f"{len(df)} negotiations, seeds={df['seed_id'].nunique()}, arms={sorted(df['arm'].unique())}")
    pd.set_option("display.width", 200)
    groups = [(None, df)] if args.by is None else list(df.groupby(args.by))
    for key, g in groups:
        tag = "" if key is None else f" [{args.by}={key}]"
        print(f"\n== health by arm{tag} ==")
        print(health(g).to_string())
        print(f"\n== within-seed effects on {args.outcome}{tag} ==")
        res = analyze(g, args.outcome, args.n_boot, args.n_perm)
        print(res.round(4).to_string(index=False))
        print(f"\n== per-seed effects on {args.outcome}{tag} ==")
        print(per_seed_effects(g, args.outcome).round(3).to_string())
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            suffix = "" if key is None else f"_{args.by}-{key}"
            res.to_csv(f"{args.out}{suffix}_effects.csv", index=False)
            per_seed_effects(g, args.outcome).to_csv(f"{args.out}{suffix}_per_seed.csv")
            health(g).to_csv(f"{args.out}{suffix}_health.csv")


if __name__ == "__main__":
    main()
