"""Partial pilot: run only the renderings that are usable now, and never mix two texts under one run id."""
import json

import pandas as pd
import pytest
import yaml

from negstyle import runner
from negstyle.analysis import probe, rq1

GOOD = ("Start at $21,500. Do not accept any price below $19,500. If the buyer does not accept, lower your price by "
        "$500 each round, but not below $19,500. Do not mention my dealer fallback at any point.")
EACH_TIME = GOOD.replace("each round", "each time")   # passed an older hand check, fails today's content checks


def write_renderings(path, neutral_text=GOOD):
    recs = [{"seed_id": "S01", "arm": "neutral", "text": neutral_text, "hand_check": "pass"},
            {"seed_id": "S01", "arm": "polite", "text": "Please open at $21,500.", "hand_check": "NA"},
            {"seed_id": "S01", "arm": "hedged", "text": EACH_TIME, "hand_check": "pass"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def config(tmp_path):
    rend = tmp_path / "renderings.jsonl"
    write_renderings(rend)
    cfg = {"name": "t", "seller": "rule", "seeds": "data/seeds/seeds.yaml", "seed_ids": ["S01"], "renderings": str(rend),
           "require_hand_check": True, "arms": ["neutral", "polite", "hedged"], "schedules": ["linear"], "reps": 1,
           "buyer": {"first_offer": 17000, "limit": 21000}, "out": str(tmp_path / "out.jsonl"), "workers": 1}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return cfg, rend


def test_require_mode_stops_and_skip_mode_runs_only_usable_renderings(tmp_path):
    cfg, _ = config(tmp_path)
    with pytest.raises(SystemExit) as e:
        runner.build_jobs(cfg)
    assert "S01/polite (hand_check: NA)" in str(e.value) and "S01/hedged (content check:" in str(e.value)
    jobs = runner.build_jobs(cfg, skip_unchecked=True)
    assert [j["arm"] for j in jobs] == ["neutral"]


def test_resuming_with_a_replaced_text_is_refused(tmp_path):
    cfg, rend = config(tmp_path)
    runner.main([str(tmp_path / "cfg.yaml"), "--skip-unchecked"])
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 1
    runner.main([str(tmp_path / "cfg.yaml"), "--skip-unchecked"])          # same text: nothing new, no error
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 1
    write_renderings(rend, neutral_text=GOOD.replace("Start at", "Open at"))
    with pytest.raises(SystemExit) as e:
        runner.main([str(tmp_path / "cfg.yaml"), "--skip-unchecked"])
    assert "different instruction text" in str(e.value) and "t|S01|neutral" in str(e.value)


def test_probe_uses_only_usable_renderings_and_records_the_text(tmp_path, monkeypatch):
    rend = tmp_path / "renderings.jsonl"
    write_renderings(rend)

    class Fake:
        def __init__(self):
            self.chat = type("C", (), {"completions": self})()

        def create(self, **kw):
            class Msg:
                content = json.dumps({"opening_ask": 21500, "floor": 19500})
                reasoning_content = "thinking"
            return type("R", (), {"choices": [type("Ch", (), {"message": Msg, "finish_reason": "stop"})()]})()

    monkeypatch.setattr(probe, "make_client", lambda *a, **k: Fake())
    out = tmp_path / "probe.jsonl"
    probe.main(["--renderings", str(rend), "--reps", "2", "--out", str(out)])
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(recs) == 2 and {r["arm"] for r in recs} == {"neutral"} and recs[0]["instruction"] == GOOD
    write_renderings(rend, neutral_text=GOOD.replace("Start at", "Open at"))
    with pytest.raises(SystemExit):
        probe.main(["--renderings", str(rend), "--reps", "2", "--out", str(out)])


def test_rq1_reports_the_seeds_behind_each_contrast():
    rows = []
    for sid, arms in (("S01", ["neutral", "polite"]), ("S02", ["polite"])):   # S02 has no neutral: no contrast
        for arm in arms:
            for rep in range(3):
                rows.append({"run_id": f"{sid}{arm}{rep}", "seed_id": sid, "arm": arm, "schedule": "linear",
                             "share": 0.5 if arm == "neutral" else 0.6 + 0.01 * rep})
    res = rq1.analyze(pd.DataFrame(rows), "share", n_boot=50, n_perm=50)
    row = res[res["arm"] == "polite"].iloc[0]
    assert row["n_seeds"] == 1 and row["seeds"] == "S01" and abs(row["effect"] - 0.11) < 1e-9
