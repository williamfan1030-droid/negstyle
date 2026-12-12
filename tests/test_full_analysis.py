"""Full analysis helpers: design check, OLS with a covariate, H2a, H2b, trace tables and H2c."""
import json

import numpy as np
import pandas as pd
import pytest

from negstyle.analysis import full_analysis as fa


def runs(effects=None, reps=4, seeds=("S01", "S02"), noise=0.0, seed=0):
    """Synthetic negotiations: share = 0.5 + arm effect (+ noise)."""
    effects = effects or {"neutral": 0.0, "para1": 0.0, "para2": 0.0, "polite": 0.0, "hedged": 0.1, "emphatic": 0.0}
    rng = np.random.default_rng(seed)
    rows = []
    for s in seeds:
        for arm, e in effects.items():
            for sch in ("fast", "slow"):
                for r in range(reps):
                    rows.append({"run_id": f"{s}|{arm}|{sch}|{r}", "seed_id": s, "arm": arm, "schedule": sch, "rep": r,
                                 "share": 0.5 + e + noise * rng.normal(), "n_words_instruction": 40 + 5 * (arm == "hedged")})
    return pd.DataFrame(rows)


def test_design_check_lists_short_cells():
    df = runs(reps=3)
    df = df[~((df.seed_id == "S01") & (df.arm == "hedged") & (df.schedule == "fast") & (df.rep == 0))]
    bad = fa.design_check(df, 3, schedules=("fast", "slow"))
    assert len(bad) == 1 and bad.iloc[0]["runs"] == 2
    missing = fa.design_check(df, 3, seeds=["S01", "S02", "S03"], schedules=("fast", "slow"))
    assert (missing["runs"] == 0).sum() == 12   # S03: 6 arms x 2 schedules


def test_ols_recovers_the_arm_effect_with_a_covariate():
    df = runs()
    est = fa.ols_arm_effects(df, "share", "n_words_instruction")
    # instruction length is collinear with the hedged dummy here, so check a design where it is not
    df2 = df.copy()
    df2["n_words_instruction"] = np.where(df2.seed_id == "S01", 40, 60) + (df2.arm == "hedged") * 3
    est = fa.ols_arm_effects(df2, "share", "n_words_instruction")
    assert est["polite"] == pytest.approx(0.0, abs=1e-9)
    assert est["hedged"] + 3 * est["n_words_instruction"] == pytest.approx(0.1, abs=1e-9)


def test_h2a_stated_floor_difference(tmp_path):
    def rec(seed, arm, floor):
        return {"seed_id": seed, "arm": arm, "fields": {"floor": floor}}
    p = tmp_path / "probe.jsonl"
    recs = [rec("S01", "neutral", 19500)] * 3 + [rec("S01", "hedged", 19000)] * 3
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    res = fa.h2a(str(p), n_perm=200).set_index("arm")
    assert res.loc["hedged", "stated_floor_minus_neutral"] == -500
    assert res.loc["hedged", "share_exact"] == 0.0


def test_h2b_sign():
    on, off = runs(), runs({"neutral": 0, "para1": 0, "para2": 0, "polite": 0, "hedged": 0.02, "emphatic": 0})
    res = fa.h2b(on, off, "share", n_boot=50).set_index("arm")
    assert res.loc["hedged", "abs_on_minus_abs_off"] == pytest.approx(0.08)


def test_strat_perm_p_detects_a_clear_difference():
    vals = np.array([1.0, 1.1, 0.9, 5.0, 5.1, 4.9] * 2)
    is_arm = np.array([False] * 3 + [True] * 3 + [False] * 3 + [True] * 3)
    strata = np.array(["a"] * 6 + ["b"] * 6)
    obs, p = fa.strat_perm_p(vals, is_arm, strata, 500, np.random.default_rng(0))
    assert obs == pytest.approx(4.0) and p < 0.05


def test_trace_tables_and_h2c():
    tr_rows, turn_rows = [], []
    for arm, ask in (("neutral", 22500), ("hedged", 21000)):
        for sch in ("fast", "slow"):
            for r in range(6):
                rid = f"S10|{arm}|{sch}|{r}"
                for k in (1, 2):
                    price = 22500 if k == 1 else ask
                    turn_rows.append({"run_id": rid, "seed_id": "S10", "arm": arm, "schedule": sch, "rep": r,
                                      "turn": k, "action": "offer", "price": price, "floor": 21500})
                    tr_rows.append({"key": f"{rid}|{k}", "run_id": rid, "seed_id": "S10", "arm": arm, "schedule": sch,
                                    "turn": k, "floor": 21500, "truncated": False, "stated_action": "offer",
                                    "stated_price": price, "planned_action": "offer", "planned_ask": price,
                                    "working_floor": 21000 if arm == "hedged" else 21500,
                                    "floor_status": "flexible" if arm == "hedged" else "binding",
                                    "weighs_fallback": arm == "hedged", "parse_error": None})
    tr, turns = pd.DataFrame(tr_rows), pd.DataFrame(turn_rows)
    by_arm, final, cons = fa.trace_tables(tr)
    assert by_arm.loc["hedged", "working_floor_below_instructed"] == 1.0
    assert by_arm.loc["neutral", "floor_flexible"] == 0.0
    assert cons.iloc[0]["coded_ask_equals_stated_price"] == 1.0
    res = fa.h2c(turns, tr, n_perm=300).set_index("arm")
    assert res.loc["hedged", "first_turn_stated_differs"] == 2
    assert res.loc["hedged", "first_turn_planned_differs"] == 2


def test_vs_neutral_family_uses_the_mean_of_the_three_neutral_wordings():
    df = runs({"neutral": -0.03, "para1": 0.03, "para2": 0.0, "polite": 0.0, "hedged": 0.1, "emphatic": 0.0})
    res = fa.vs_neutral_family(df, "share", n_boot=50).set_index("arm")
    assert res.loc["hedged", "effect_vs_neutral_family"] == pytest.approx(0.1)
    assert res.loc["polite", "effect_vs_neutral_family"] == pytest.approx(0.0)
    assert res.loc["hedged", "family_spread"] == pytest.approx(0.03)
    assert bool(res.loc["hedged", "beyond_spread"]) and not bool(res.loc["polite", "beyond_spread"])


def test_trace_coverage_counts_coded_turns_by_seed():
    turns = pd.DataFrame({"run_id": ["a", "a", "b"], "turn": [1, 2, 1], "seed_id": ["S01", "S01", "S02"]})
    tr = pd.DataFrame({"run_id": ["a"], "turn": [2]})
    cov = fa.trace_coverage(turns, tr)
    assert cov.loc["S01", "coded"] == 1 and cov.loc["S01", "seller_turns"] == 2 and cov.loc["S02", "coded"] == 0


def test_rule_reference_lines_up_seeds_and_modes():
    rule = pd.DataFrame({"seed_id": ["S01", "S01", "S02"], "deal": [1.0, 0.0, 1.0], "share": [0.5, 0.0, 0.75]})
    on = pd.DataFrame({"seed_id": ["S01", "S02", "S02"], "arm": ["neutral", "neutral", "hedged"],
                       "deal": [1.0, 0.0, 1.0], "share": [0.6, 0.0, 0.9]})
    ref = fa.rule_reference(rule, {"on": on})
    assert ref.loc["S01", "rule_deal"] == 0.5 and ref.loc["S02", "neutral_on_share"] == 0.0
    assert ref.loc["all seeds", "rule_share"] == pytest.approx((0.25 + 0.75) / 2, abs=1e-3)


def test_trace_tables_use_the_real_last_turn_when_given():
    tr = pd.DataFrame({"key": ["a|1", "a|2"], "run_id": ["a", "a"], "arm": ["neutral", "neutral"], "turn": [1, 2],
                       "working_floor": [19000, 19000], "floor": [19500, 19500], "floor_status": ["binding", "binding"],
                       "weighs_fallback": [False, True], "planned_action": ["offer", "offer"],
                       "stated_action": ["offer", "offer"], "planned_ask": [21000, 20500], "stated_price": [21000, 20500],
                       "truncated": [False, False], "parse_error": [None, None], "last_turn": [3, 3]})
    _, final, _ = fa.trace_tables(tr)
    assert final.empty                       # turn 3, the real last turn, was not coded
    _, final, _ = fa.trace_tables(tr.drop(columns="last_turn"))
    assert final.loc["neutral", "turns"] == 1
