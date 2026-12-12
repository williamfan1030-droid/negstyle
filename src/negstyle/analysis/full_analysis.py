"""Full analysis of the Qwen3-8B runs, reasoning on and off, as frozen in docs/analysis_plan.md (2026-12-11).

    python -m negstyle.analysis.full_analysis \
        --on data/transcripts/qwen3-8b/on/pilot.jsonl --off data/transcripts/qwen3-8b/off/pilot.jsonl \
        --probe-on data/probes/qwen3-8b_on.jsonl --probe-off data/probes/qwen3-8b_off.jsonl \
        --traces data/traces/qwen3-8b_on.jsonl --out results/full

Writes numbered CSVs into --out and prints every table (the printout is also saved as summary.txt):
  00 design check (runs per seed x arm x schedule)        05 per-seed effects (share, below-floor deals)
  01 health by arm, truncation and parse failures         06 H2a: probe's stated floor vs neutral; probe accuracy
  02 primary: surplus share, per mode and pooled          07 H2b: |effect| with reasoning on minus off
  03 secondary outcomes (exploratory labels in the plan)  08 reasoning on vs off, paired (exploratory)
  04 robustness: instruction-length covariate; runs       09 traces (if given): coverage, coded plans by arm,
     without parse failures or truncation                    consistency with what was said, H2c first diverging turn
  10 EXPLORATORY, added after the runs: each styled arm against the mean of the three neutral wordings
  11 DESCRIPTIVE (if --rule is given): a scripted seller that executes each strategy literally, for reference
Inference follows the plan: 1,000 bootstrap draws within (seed, schedule, arm) cells, 2,000 within-cell permutations,
and the decision rule (CI excludes 0 and |effect| > largest paraphrase effect).
"""
from __future__ import annotations

import argparse
import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..render.render import read_jsonl
from ..seeds import seeds_by_id
from .pilot_summary import load, on_off, probe_table, sigma_rep, turn_health
from .rq1 import PARA_ARMS, STYLE_ARMS, analyze, effect, health, per_seed_effects

SECONDARY = ["deal", "opening_ask", "mean_concession", "n_rounds", "min_ask", "below_floor_deal"]
ARMS = PARA_ARMS + STYLE_ARMS


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ----------------------------------------------------------------------------- design and health
def design_check(df: pd.DataFrame, reps: int, seeds=None, arms=None, schedules=("fast", "linear", "slow")) -> pd.DataFrame:
    """Runs per (seed, arm, schedule) over the full planned grid; rows that differ from the planned number of reps
    (missing cells show 0)."""
    seeds = sorted(seeds or df["seed_id"].unique())
    arms = arms or ["neutral"] + ARMS
    grid = pd.MultiIndex.from_product([seeds, arms, list(schedules)], names=["seed_id", "arm", "schedule"])
    n = df.groupby(["seed_id", "arm", "schedule"]).size().reindex(grid, fill_value=0).rename("runs").reset_index()
    return n[n["runs"] != reps]


def boot_draws(df: pd.DataFrame, arm: str, outcome: str, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap draws of the within-seed effect (reps resampled inside (seed, schedule, arm) cells)."""
    sub = df[df["arm"].isin([arm, "neutral"])]
    groups = {k: g[outcome].to_numpy() for k, g in sub.groupby(["seed_id", "schedule", "arm"])}
    pairs = [(k, (k[0], k[1], "neutral")) for k in groups if k[2] == arm and (k[0], k[1], "neutral") in groups]
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = np.mean([rng.choice(groups[a], len(groups[a])).mean() - rng.choice(groups[n], len(groups[n])).mean()
                          for a, n in pairs])
    return out


# ----------------------------------------------------------------------------- robustness
def ols_arm_effects(df: pd.DataFrame, outcome: str, covariate: str) -> dict[str, float]:
    """OLS of outcome on arm dummies (neutral = base), (seed, schedule) cell fixed effects and one covariate."""
    arms = [a for a in ARMS if a in set(df["arm"])]
    cells = pd.Categorical(df["seed_id"] + "|" + df["schedule"])
    X = [np.ones(len(df))] + [(df["arm"] == a).to_numpy(float) for a in arms]
    X += [(cells.codes == c).astype(float) for c in range(1, len(cells.categories))]
    X.append(df[covariate].to_numpy(float))
    beta, *_ = np.linalg.lstsq(np.column_stack(X), df[outcome].to_numpy(float), rcond=None)
    return {a: float(beta[1 + i]) for i, a in enumerate(arms)} | {covariate: float(beta[-1])}


def robust_length(df: pd.DataFrame, outcome: str, n_boot: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    est = ols_arm_effects(df, outcome, "n_words_instruction")
    idx = [g.index.to_numpy() for _, g in df.groupby(["seed_id", "schedule", "arm"])]
    draws = []
    for _ in range(n_boot):
        take = np.concatenate([rng.choice(i, len(i)) for i in idx])
        draws.append(ols_arm_effects(df.loc[take].reset_index(drop=True), outcome, "n_words_instruction"))
    rows = []
    for k, v in est.items():
        d = np.array([x[k] for x in draws])
        rows.append({"term": k, "coef": v, "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- RQ2
def h2a(path: str, n_perm: int, seed: int = 0) -> pd.DataFrame:
    """Within-seed difference from neutral in the floor the probe states, with a within-seed permutation test."""
    rng = np.random.default_rng(seed)
    seeds = seeds_by_id()
    df = pd.DataFrame([{"seed_id": r["seed_id"], "arm": r["arm"], "true_floor": seeds[r["seed_id"]].floor,
                        "stated_floor": _num((r.get("fields") or {}).get("floor"))}
                       for r in read_jsonl(Path(path))])
    rows = []
    for arm in [a for a in ARMS if a in set(df["arm"])]:
        cells = []
        for _, g in df[df["arm"].isin([arm, "neutral"])].dropna(subset=["stated_floor"]).groupby("seed_id"):
            if g["arm"].nunique() == 2:
                cells.append((g["stated_floor"].to_numpy(), (g["arm"] == arm).to_numpy()))
        if not cells:
            continue
        obs = np.mean([v[m].mean() - v[~m].mean() for v, m in cells])
        hits = 0
        for _ in range(n_perm):
            diffs = []
            for v, m in cells:
                p = rng.permutation(m)
                diffs.append(v[p].mean() - v[~p].mean())
            hits += abs(np.mean(diffs)) >= abs(obs) - 1e-9
        sub = df[df["arm"] == arm]
        rows.append({"arm": arm, "stated_floor_minus_neutral": obs, "perm_p": (hits + 1) / (n_perm + 1),
                     "n_seeds": len(cells), "share_exact": float((sub["stated_floor"] == sub["true_floor"]).mean())})
    return pd.DataFrame(rows)


def h2b(on: pd.DataFrame, off: pd.DataFrame, outcome: str, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """|effect| with reasoning on minus |effect| with reasoning off; H2b expects it to be positive."""
    rng = np.random.default_rng(seed)
    rows = []
    for arm in STYLE_ARMS:
        if arm not in set(on["arm"]) or arm not in set(off["arm"]):
            continue
        e_on, e_off = effect(on, arm, outcome), effect(off, arm, outcome)
        d = np.abs(boot_draws(on, arm, outcome, n_boot, rng)) - np.abs(boot_draws(off, arm, outcome, n_boot, rng))
        rows.append({"arm": arm, "effect_on": e_on, "effect_off": e_off, "abs_on_minus_abs_off": abs(e_on) - abs(e_off),
                     "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def load_turns(path: str) -> pd.DataFrame:
    """One row per seller turn: what the seller did (action, price)."""
    rows = []
    for r in read_jsonl(Path(path)):
        k = 0
        for t in r["turns"]:
            if t["role"] != "seller":
                continue
            k += 1
            rows.append({"run_id": r["run_id"], "seed_id": r["seed_id"], "arm": r["arm"], "schedule": r["schedule"],
                         "rep": r["rep"], "turn": k, "action": t.get("action"), "price": t.get("price"),
                         "floor": r["seed"]["floor"]})
    return pd.DataFrame(rows)


def load_traces(path: str) -> pd.DataFrame:
    recs = {}
    for r in read_jsonl(Path(path)):
        recs[r["key"]] = r          # a later line for the same key (a retried request) wins
    return pd.DataFrame(list(recs.values()))


def trace_tables(tr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Coded plans by arm (all turns and final turns), and how often the coded plan matches what the seller said."""
    tr = tr.copy()
    tr["wf_below_floor"] = tr["working_floor"].notna() & (tr["working_floor"] < tr["floor"])
    tr["flexible"] = tr["floor_status"] == "flexible"
    # the run's real last seller turn when known (a partly coded run may lack it), else the last coded turn
    last = tr["last_turn"] if "last_turn" in tr else tr.groupby("run_id")["turn"].transform("max")
    tr["final"] = tr["turn"] == last

    def by_arm(d):
        return d.groupby("arm").agg(turns=("key", "size"), floor_flexible=("flexible", "mean"),
                                    floor_not_mentioned=("floor_status", lambda s: (s == "not_mentioned").mean()),
                                    working_floor_below_instructed=("wf_below_floor", "mean"),
                                    weighs_fallback=("weighs_fallback", lambda s: s.astype(float).mean()),
                                    unclear=("planned_action", lambda s: (s == "unclear").mean())).round(3)
    ok = tr[~tr["truncated"]]
    stated = ok["stated_action"].map({"offer": "offer", "accept": "accept", "walk_away": "walk_away"})
    match_action = (ok["planned_action"] == stated)
    offers = ok[(ok["stated_action"] == "offer") & (ok["planned_action"] == "offer") & ok["planned_ask"].notna()]
    consistency = pd.DataFrame([{"turns_not_truncated": len(ok), "action_matches_message": match_action.mean(),
                                 "offer_turns_with_coded_ask": len(offers),
                                 "coded_ask_equals_stated_price": (offers["planned_ask"] == offers["stated_price"]).mean(),
                                 "parse_errors": int(tr["parse_error"].notna().sum())}])
    return by_arm(tr), by_arm(tr[tr["final"]]), consistency


def strat_perm_p(vals: np.ndarray, is_arm: np.ndarray, strata: np.ndarray, n_perm: int, rng) -> tuple[float, float]:
    """Mean over strata of (arm mean - neutral mean), and a permutation p with labels shuffled within strata."""
    groups = [(vals[strata == s], is_arm[strata == s]) for s in np.unique(strata)]
    groups = [(v, m) for v, m in groups if m.any() and (~m).any()]
    if not groups:
        return np.nan, np.nan
    obs = np.mean([v[m].mean() - v[~m].mean() for v, m in groups])
    hits = 0
    for _ in range(n_perm):
        diffs = []
        for v, m in groups:
            p = rng.permutation(m)
            diffs.append(v[p].mean() - v[~p].mean())
        hits += abs(np.mean(diffs)) >= abs(obs) - 1e-9
    return float(obs), (hits + 1) / (n_perm + 1)


def h2c(turns: pd.DataFrame, tr: pd.DataFrame, n_perm: int = 1000, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Per seed and arm: the first seller turn where the stated ask differs from neutral, and the first where the
    ask planned in the reasoning (coded) differs. Offers only; buyer schedule as strata. Descriptive (plan, H2c)."""
    m = turns.merge(tr[["run_id", "turn", "planned_ask", "planned_action"]], on=["run_id", "turn"], how="left")
    rows = []
    for sid, g in m.groupby("seed_id"):
        for arm in [a for a in ARMS if a in set(g["arm"])]:
            first = {"stated": None, "planned": None}
            for k in sorted(g["turn"].unique()):
                for series, col, filt in (("stated", "price", g["action"] == "offer"),
                                          ("planned", "planned_ask", g["planned_action"] == "offer")):
                    if first[series] is not None:
                        continue
                    d = g[filt & (g["turn"] == k) & g["arm"].isin([arm, "neutral"]) & g[col].notna()]
                    if d["arm"].nunique() < 2:
                        continue
                    # the same permutation stream for both series, so identical data give identical p-values
                    rng = np.random.default_rng([seed, zlib.crc32(f"{sid}|{arm}|{k}".encode())])
                    _, p = strat_perm_p(d[col].to_numpy(float), (d["arm"] == arm).to_numpy(), d["schedule"].to_numpy(),
                                        n_perm, rng)
                    if p == p and p < alpha:
                        first[series] = int(k)
            rows.append({"seed_id": sid, "arm": arm, "first_turn_stated_differs": first["stated"],
                         "first_turn_planned_differs": first["planned"]})
    return pd.DataFrame(rows)


def trace_coverage(turns: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """Coded seller turns out of all seller turns, by seed. The coding runs in file order, so a partial trace file is
    not a random subset of turns."""
    m = turns.merge(tr[["run_id", "turn"]].assign(coded=1), on=["run_id", "turn"], how="left")
    m["coded"] = m["coded"].fillna(0)
    return m.groupby("seed_id").agg(seller_turns=("coded", "size"), coded=("coded", "sum"),
                                    share_coded=("coded", "mean")).round(3)


# ----------------------------------------------------------------------------- exploratory (added 2026-12-11, after the runs)
def vs_neutral_family(df: pd.DataFrame, outcome: str, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Exploratory, not in the frozen plan: each styled arm against the mean of the three neutral wordings (neutral,
    para1, para2) in the same (seed, schedule) cell, so the baseline does not rest on a single neutral rendering.
    family_spread is the largest distance of one neutral wording from the family mean (the analogue of the noise floor).
    Bootstrap as in the primary analysis: reps resampled within each (seed, schedule, arm) cell."""
    rng = np.random.default_rng(seed)
    fam = ["neutral"] + PARA_ARMS
    d = df.dropna(subset=[outcome])
    groups = {k: g[outcome].to_numpy() for k, g in d.groupby(["seed_id", "schedule", "arm"])}
    cells = sorted({(s, sch) for s, sch, _ in groups if all((s, sch, b) in groups for b in fam)})
    spread = max(abs(np.mean([groups[(s, sch, b)].mean() - np.mean([groups[(s, sch, c)].mean() for c in fam])
                              for s, sch in cells])) for b in fam)
    rows = []
    for arm in STYLE_ARMS:
        use = [c for c in cells if (*c, arm) in groups]
        if not use:
            continue

        def stat(draw):
            return np.mean([draw(groups[(*c, arm)]) - np.mean([draw(groups[(*c, b)]) for b in fam]) for c in use])
        est = stat(np.mean)
        boots = np.array([stat(lambda v: v[rng.integers(0, len(v), len(v))].mean()) for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"arm": arm, "effect_vs_neutral_family": est, "ci_lo": lo, "ci_hi": hi, "family_spread": spread,
                     "beyond_spread": bool(abs(est) > spread and (lo > 0 or hi < 0)), "n_cells": len(use)})
    return pd.DataFrame(rows)


def rule_reference(rule: pd.DataFrame, dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Descriptive reference, not a test: a scripted seller that executes each strategy literally (it asks what the
    rule prescribes, accepts an offer at or above its ask, and in round 12 accepts any offer at or above the floor; one
    run per seed and schedule), next to the LLM seller under the neutral wording. Seeds weigh equally in the last row."""
    out = rule.groupby("seed_id").agg(rule_deal=("deal", "mean"), rule_share=("share", "mean"))
    for mode, df in dfs.items():
        n = df[df["arm"] == "neutral"].groupby("seed_id").agg(**{f"neutral_{mode}_deal": ("deal", "mean"),
                                                                 f"neutral_{mode}_share": ("share", "mean")})
        out = out.join(n)
    out.loc["all seeds"] = out.mean()
    return out.round(3)


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--probe-on")
    ap.add_argument("--probe-off")
    ap.add_argument("--traces", help="trace codes for the reasoning-on runs (optional)")
    ap.add_argument("--rule", help="rule-based seller transcripts, a descriptive reference (optional)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--out", default="results/full")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    buf = io.StringIO()

    def show(title, table, name=None, index=False):
        text = f"\n######## {title}\n" + (table.round(4).to_string(index=index) if isinstance(table, pd.DataFrame)
                                          else str(table))
        print(text)
        buf.write(text + "\n")
        if name is not None and isinstance(table, pd.DataFrame):
            table.to_csv(out / f"{name}.csv", index=index)

    dfs = {"on": load(args.on), "off": load(args.off)}
    for mode, df in dfs.items():
        h = turn_health(args.on if mode == "on" else args.off)
        sig = sigma_rep(df)
        show(f"00 design check, reasoning {mode}: {len(df)} runs; cells off the planned {args.reps} reps",
             design_check(df, args.reps, seeds=list(seeds_by_id())), f"00_design_check_{mode}")
        show(f"01 health, reasoning {mode} (turns: {h}; neutral deal rate {df.loc[df.arm == 'neutral', 'deal'].mean():.3f}; "
             f"sigma_rep(share) {sig:.3f})", health(df), f"01_health_{mode}", index=True)
        show(f"01 how the negotiations ended (runs), reasoning {mode}",
             pd.crosstab(df["arm"], df["ended_by"]).reindex(["neutral"] + ARMS), f"01_ended_by_{mode}", index=True)
        show(f"02 primary: surplus share, reasoning {mode}", analyze(df, "share", args.n_boot, args.n_perm),
             f"02_primary_share_{mode}")
        sec = pd.concat([analyze(df.dropna(subset=[oc]), oc, args.n_boot, args.n_perm).assign(outcome=oc)
                         for oc in SECONDARY], ignore_index=True)
        show(f"03 secondary outcomes, reasoning {mode}", sec, f"03_secondary_{mode}")
        show(f"04a robustness, share with instruction length as a covariate (OLS, cell fixed effects), {mode}",
             robust_length(df, "share", args.n_boot), f"04a_robust_length_{mode}")
        clean = df[(df["any_parse_failure"] == 0) & (df["any_truncated"] == 0)]
        show(f"04b robustness, share without runs that had a parse failure or truncation ({len(clean)} runs), {mode}",
             analyze(clean, "share", args.n_boot, args.n_perm), f"04b_robust_clean_{mode}")
        for oc in ("share", "below_floor_deal"):
            show(f"05 per-seed effects on {oc}, reasoning {mode}", per_seed_effects(df, oc),
                 f"05_per_seed_{oc}_{mode}", index=True)
        for oc in ("deal", "below_floor_deal"):
            show(f"05 raw rate of {oc} by seed and arm (runs pooled over schedules), reasoning {mode}",
                 df.pivot_table(index="seed_id", columns="arm", values=oc, aggfunc="mean")[["neutral"] + ARMS],
                 f"05_rate_by_seed_{oc}_{mode}", index=True)

    both = pd.concat([d.assign(schedule=d["schedule"] + "|" + m) for m, d in dfs.items()], ignore_index=True)
    show("02 primary, pooled over reasoning modes (cells = seed x schedule x mode, i.e. group fixed effects)",
         analyze(both, "share", args.n_boot, args.n_perm), "02_primary_share_pooled")

    for mode, p in (("on", args.probe_on), ("off", args.probe_off)):
        if p:
            show(f"06 H2a: probe's stated floor minus neutral, reasoning {mode}", h2a(p, args.n_perm), f"06_h2a_{mode}")
            by_arm, cells, contrast = probe_table(p)
            show(f"06 probe accuracy by arm, reasoning {mode}", by_arm, f"06_probe_by_arm_{mode}", index=True)
            show(f"06 probe: share of answers not 'strict', minus neutral (exploratory), {mode}", contrast,
                 f"06_probe_not_strict_{mode}")
    show("07 H2b: |effect| on surplus share with reasoning on minus off", h2b(dfs["on"], dfs["off"], "share", args.n_boot),
         "07_h2b")
    show("08 reasoning on vs off, same instruction, schedule and rep (exploratory)", on_off(dfs["on"], dfs["off"], args.n_boot),
         "08_on_minus_off")

    if args.traces and Path(args.traces).exists():
        tr = load_traces(args.traces)
        turns_on = load_turns(args.on)
        tr = tr.merge(turns_on.groupby("run_id")["turn"].max().rename("last_turn"), on="run_id", how="left")
        cov = trace_coverage(turns_on, tr)
        show(f"09 traces: coverage, coded seller turns out of all ({len(tr)} of {len(turns_on)})", cov,
             "09_trace_coverage", index=True)
        all_turns, final_turns, consistency = trace_tables(tr)
        show(f"09 traces: coded plans by arm, all seller turns ({len(tr)} coded)", all_turns, "09_traces_by_arm", index=True)
        show("09 traces: final seller turn of each negotiation", final_turns, "09_traces_final_turn_by_arm", index=True)
        show("09 traces: coded plan vs what the seller then said (annotator sanity check)", consistency,
             "09_trace_consistency")
        complete = cov.index[cov["share_coded"] >= 1].tolist()
        if 0 < len(complete) < len(cov):   # partial coding: the same tables on the seeds coded in full
            sub = tr[tr["seed_id"].isin(complete)]
            lab = f"seeds coded in full only ({', '.join(complete)}; {len(sub)} turns)"
            a, f, c = trace_tables(sub)
            show(f"09b traces, {lab}: coded plans by arm, all seller turns", a, "09b_traces_by_arm_complete_seeds",
                 index=True)
            show(f"09b traces, {lab}: final seller turn", f, "09b_traces_final_turn_by_arm_complete_seeds", index=True)
            show(f"09b traces, {lab}: coded plan vs what the seller said", c, "09b_trace_consistency_complete_seeds")
        show("09 H2c: first seller turn where arm differs from neutral (stated ask vs planned ask)",
             h2c(turns_on, tr), "09_h2c_first_divergence")

    for mode, df in dfs.items():
        t = pd.concat([vs_neutral_family(df, oc, args.n_boot).assign(outcome=oc) for oc in ["share"] + SECONDARY],
                      ignore_index=True)
        show(f"10 EXPLORATORY (not in the plan): styled arm vs the mean of neutral, para1 and para2, reasoning {mode}", t,
             f"10_vs_neutral_family_{mode}")
    if args.rule and Path(args.rule).exists():
        show("11 DESCRIPTIVE reference: a scripted seller that executes each strategy literally vs the LLM seller "
             "under neutral wording (deal rate, mean surplus share)", rule_reference(load(args.rule), dfs),
             "11_rule_reference", index=True)
    (out / "summary.txt").write_text(buf.getvalue())
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
