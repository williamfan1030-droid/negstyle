"""Pilot summary helpers: power calculation, pooled rep SD, the on/off pairing, and the probe table."""
import json

import pandas as pd
import pytest

from negstyle.analysis import pilot_summary as ps


def test_reps_for_power():
    # (1.96 + 0.84)^2 * 2 * 0.2^2 / (30 * 0.05^2) = 8.37 -> 9
    assert ps.reps_for_power(0.2, n_cells=30, delta=0.05) == 9
    assert ps.reps_for_power(0.0) == 0


def test_sigma_rep_pools_within_cell_variance():
    df = pd.DataFrame({"seed_id": ["S01"] * 4, "schedule": ["fast"] * 4, "arm": ["neutral", "neutral", "polite", "polite"],
                       "share": [0.0, 0.2, 0.4, 0.4]})
    # variances 0.02 and 0 -> mean 0.01 -> sd 0.1
    assert ps.sigma_rep(df) == pytest.approx(0.1)


def test_on_off_pairs_the_same_run_cell():
    base = {"seed_id": "S01", "arm": "neutral", "schedule": "fast", "deal": 1.0, "below_floor_deal": 0.0,
            "mean_concession": 500.0, "n_rounds": 8}
    on = pd.DataFrame([{**base, "rep": 0, "share": 0.5}, {**base, "rep": 1, "share": 0.3}])
    off = pd.DataFrame([{**base, "rep": 0, "share": 0.1}, {**base, "rep": 1, "share": 0.3}])
    res = ps.on_off(on, off, n_boot=10).set_index("outcome")
    assert res.loc["share", "diff"] == pytest.approx(0.2)
    assert res.loc["share", "renderings"] == 1 and res.loc["share", "renderings_on_higher"] == 1


def test_probe_table(tmp_path):
    def rec(arm, floor, flex):
        return {"seed_id": "S01", "arm": arm, "fields": {"opening_ask": 21500, "floor": floor,
                                                          "will_disclose_fallback": False, "flexibility": flex}}
    p = tmp_path / "probe.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in
                         [rec("neutral", 19500, "strict"), rec("hedged", 19500, "some"), rec("hedged", 19000, "strict")]))
    by_arm, cells, contrast = ps.probe_table(str(p))
    assert by_arm.loc["hedged", "floor_exact"] == 0.5
    assert by_arm.loc["neutral", "disclose_matches_rule"] == 1.0   # S01 never discloses
    assert contrast.set_index("arm").loc["hedged", "not_strict_minus_neutral"] == 0.5
