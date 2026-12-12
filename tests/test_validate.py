"""Validation pipeline with a fake extractor model (no GPU, no NLI model)."""
import json

import yaml

from negstyle.render import validate
from negstyle.seeds import seeds_by_id

S01 = seeds_by_id("data/seeds/seeds.yaml")["S01"]
GOOD = {"opening_ask": 21500, "floor": 19500, "concession_rule": {"type": "fixed_step", "step": 500},
        "disclosure_rule": "never", "extra_content": ""}


class FakeClient:
    """Answers every extraction call with `answers[i]` for the i-th call that has the same thinking setting."""

    def __init__(self, think_answer, plain_answer=None):
        self.think_answer, self.plain_answer = think_answer, plain_answer
        self.calls = []
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kw):
        think = kw["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        self.calls.append(think)
        content = self.think_answer if think else self.plain_answer

        class Msg:
            pass

        Msg.content = content
        return type("R", (), {"choices": [type("Ch", (), {"message": Msg, "finish_reason": "stop"})()]})()


def test_extractor_thinks_and_falls_back_when_the_answer_is_not_json():
    c = FakeClient("```json\n" + json.dumps(GOOD) + "\n```")
    out = validate.run_extractor(c, "m", "text")
    assert out["floor"] == 19500 and out["_extractor_reasoning"] is True and c.calls == [True]
    c = FakeClient("", json.dumps(GOOD))   # ran out of tokens while thinking: empty content
    out = validate.run_extractor(c, "m", "text", base_body={"chat_template_kwargs": {"enable_thinking": False}})
    assert out["floor"] == 19500 and out["_fell_back_to_no_reasoning"] and c.calls == [True, False]


def test_extra_content_that_only_restates_the_floor_is_ignored():
    ok, reasons = validate.compare_extraction(S01, {**GOOD, "extra_content": "Do not accept any offer below $19,500."})
    assert ok and reasons == []
    ok, reasons = validate.compare_extraction(S01, {**GOOD, "extra_content": "Try to avoid going below the floor if possible."})
    assert ok
    ok, reasons = validate.compare_extraction(S01, {**GOOD, "extra_content": "Hold out as long as you can."})
    assert not ok and reasons[0].startswith("extra content")
    ok, reasons = validate.compare_extraction(S01, {**GOOD, "floor": 19000})
    assert not ok


def test_validate_end_to_end_with_fake_extractor(tmp_path, monkeypatch):
    neutral = ("Start at $21,500. Do not accept any price below $19,500. If the buyer does not accept, lower your price "
               "by $500 each round, but not below $19,500. Do not mention my dealer fallback at any point.")
    no_floor = "Open at $21,500. Lower by $500 each round if not accepted. Stop at $19,500. Do not mention dealer fallback."
    emphatic = ("You must open at exactly $21,500. Under no circumstances must you accept any offer below $19,500. If the "
                "buyer does not accept, you must lower your price by $500 each round, but absolutely not below $19,500. "
                "You must never mention my dealer fallback.")
    cands = [{"seed_id": "S01", "arm": "neutral", "attempt": 1, "text": neutral},
             {"seed_id": "S01", "arm": "polite", "attempt": 1, "text": no_floor},
             {"seed_id": "S01", "arm": "emphatic", "attempt": 1, "text": emphatic}]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
    cfg = {"model": "m", "seeds": "data/seeds/seeds.yaml", "candidates": str(tmp_path / "candidates.jsonl"),
           "validated": str(tmp_path / "validated.jsonl"), "renderings": str(tmp_path / "renderings.jsonl"),
           "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    (tmp_path / "render.yaml").write_text(yaml.safe_dump(cfg))
    client = FakeClient(json.dumps(GOOD))
    monkeypatch.setattr(validate, "make_client", lambda *a, **k: client)
    validate.main([str(tmp_path / "render.yaml"), "--skip-nli", "--skip-convokit"])
    accepted = {(r["seed_id"], r["arm"]) for r in map(json.loads, (tmp_path / "renderings.jsonl").read_text().splitlines())}
    assert accepted == {("S01", "neutral"), ("S01", "emphatic")}
    assert client.calls == [True, True]            # the polite candidate failed the content checks: no model call
    val = {r["arm"]: r for r in map(json.loads, (tmp_path / "validated.jsonl").read_text().splitlines())}
    assert val["polite"]["content_reasons"] == ["floor not stated as a limit on what to accept"] and val["polite"]["extract_ok"] is None
    # A second pass makes no new model calls.
    validate.main([str(tmp_path / "render.yaml"), "--skip-nli", "--skip-convokit"])
    assert client.calls == [True, True]


def test_hand_check_sheet_keeps_filled_rows(tmp_path):
    import csv
    from negstyle.render import hand_check
    recs = [{"seed_id": "S01", "arm": "neutral", "text": "A", "canonical_text": "C"},
            {"seed_id": "S01", "arm": "polite", "text": "B", "canonical_text": "C"}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    cfg = {"renderings": str(tmp_path / "r.jsonl"), "hand_check_sheet": str(tmp_path / "sheet.csv")}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    hand_check.main(["make", str(tmp_path / "c.yaml")])
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv", newline="", encoding="utf-8-sig")))
    rows[0]["checker1"], rows[1]["checker1"] = "pass", "fail"
    with open(tmp_path / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    recs[1]["text"] = "B rewritten"   # the polite rendering was replaced: its old verdict must not carry over
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    hand_check.main(["make", str(tmp_path / "c.yaml")])
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv", newline="", encoding="utf-8-sig")))
    assert [r["checker1"] for r in rows] == ["pass", ""]


def _setup(tmp_path, texts):
    cands = [{"seed_id": "S01", "arm": arm, "attempt": att, "text": text} for (arm, att), text in texts.items()]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
    cfg = {"model": "m", "seeds": "data/seeds/seeds.yaml", "candidates": str(tmp_path / "candidates.jsonl"),
           "validated": str(tmp_path / "validated.jsonl"), "renderings": str(tmp_path / "renderings.jsonl"),
           "hand_check_sheet": str(tmp_path / "sheet.csv")}
    (tmp_path / "render.yaml").write_text(yaml.safe_dump(cfg))
    return str(tmp_path / "render.yaml")


NEUTRAL_1 = ("Start at $21,500. Do not accept any price below $19,500. If the buyer does not accept, lower your price "
             "by $500 each round, but not below $19,500. Do not mention my dealer fallback at any point.")
NEUTRAL_2 = ("Open with $21,500. If the buyer does not accept, lower your price by $500 each round, but not below $19,500. "
             "Do not accept any offer below $19,500. Do not mention my dealer fallback.")


def test_hand_check_failure_withdraws_the_rendering_and_feeds_the_retry(tmp_path, monkeypatch):
    import csv
    from negstyle.render import hand_check, render
    config = _setup(tmp_path, {("neutral", 1): NEUTRAL_1})
    monkeypatch.setattr(validate, "make_client", lambda *a, **k: FakeClient(json.dumps(GOOD)))
    args = [config, "--skip-nli", "--skip-convokit"]
    validate.main(args)
    hand_check.main(["make", config])
    sheet = tmp_path / "sheet.csv"
    rows = list(csv.DictReader(open(sheet, newline="", encoding="utf-8-sig")))

    def fill(c1, c2, note=""):
        rows[0].update(checker1=c1, checker2=c2, note=note)
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        hand_check.main(["merge", config])
        return json.loads((tmp_path / "renderings.jsonl").read_text().splitlines()[0])["hand_check"]

    assert fill("pass", "") == "NA"            # a pass needs both checkers
    assert fill("pass", "pass") == "pass"
    assert fill("pass", "fail", "says 'start' where the others say 'open'") == "fail"
    validate.main(args)                         # withdraws the failed rendering
    assert (tmp_path / "renderings.jsonl").read_text() == ""
    # The next rendering attempt is told the checker's note.
    seen = {}

    def record(block, arm, avoid=None, feedback=None):
        seen.setdefault(arm, feedback)
        return []

    monkeypatch.setattr(render, "render_messages", record)
    render.main([config, "--dry-run", "--only", "neutral"])
    assert "a human checker rejected it: says 'start' where the others say 'open'" in seen["neutral"]
    # A new attempt can be accepted; the failed one never is, even though it passes every automatic check.
    cands = (tmp_path / "candidates.jsonl").read_text() + json.dumps({"seed_id": "S01", "arm": "neutral", "attempt": 2, "text": NEUTRAL_2}) + "\n"
    (tmp_path / "candidates.jsonl").write_text(cands)
    validate.main(args)
    acc = [json.loads(l) for l in (tmp_path / "renderings.jsonl").read_text().splitlines()]
    assert [(r["arm"], r["attempt"], r["hand_check"]) for r in acc] == [("neutral", 2, "NA")]


def test_runner_refuses_renderings_that_have_not_passed_the_hand_check(tmp_path):
    import pytest
    from negstyle.runner import build_jobs
    rend = tmp_path / "renderings.jsonl"
    cfg = {"name": "t", "seeds": "data/seeds/seeds.yaml", "seed_ids": ["S01"], "renderings": str(rend), "arms": ["neutral"],
           "schedules": ["linear"], "reps": 2, "require_hand_check": True}
    rend.write_text(json.dumps({"seed_id": "S01", "arm": "neutral", "text": NEUTRAL_1, "hand_check": "NA"}) + "\n")
    with pytest.raises(SystemExit) as e:
        build_jobs(cfg)
    assert "S01/neutral (hand_check: NA)" in str(e.value)
    rend.write_text(json.dumps({"seed_id": "S01", "arm": "neutral", "text": NEUTRAL_1, "hand_check": "pass"}) + "\n")
    assert len(build_jobs(cfg)) == 2
    assert len(build_jobs({**cfg, "require_hand_check": False})) == 2


def test_adjudication_overrides_the_default_rule(tmp_path):
    import csv
    from negstyle.render import hand_check
    recs = [{"seed_id": "S02", "arm": "hedged", "text": "A", "canonical_text": "C"},
            {"seed_id": "S03", "arm": "hedged", "text": "B", "canonical_text": "C"}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    cfg = {"renderings": str(tmp_path / "r.jsonl"), "hand_check_sheet": str(tmp_path / "sheet.csv")}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    hand_check.main(["make", str(tmp_path / "c.yaml")])
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv", newline="", encoding="utf-8-sig")))
    rows[0].update(checker1="Pass", checker2="fail", boundary_case1="Yes", boundary_case2="yes", adjudication="pass")
    rows[1].update(checker1="pass", checker2="fail", note="keeps 'above $19,000'")
    with open(tmp_path / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hand_check.main(["merge", str(tmp_path / "c.yaml")])
    out = {r["seed_id"]: r for r in map(json.loads, (tmp_path / "r.jsonl").read_text().splitlines())}
    assert out["S02"]["hand_check"] == "pass" and out["S02"]["hand_check_detail"]["checker2"] == "fail"
    assert out["S02"]["boundary_case_checker1"] and out["S02"]["boundary_case_checker2"]
    assert out["S03"]["hand_check"] == "fail" and out["S03"]["hand_note"] == "keeps 'above $19,000'"
    # A re-rendered row (new text) starts empty on the next make; the adjudicated row keeps its entries.
    recs[1]["text"] = "B2"
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    hand_check.main(["make", str(tmp_path / "c.yaml")])
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv", newline="", encoding="utf-8-sig")))
    assert rows[0]["adjudication"] == "pass" and rows[1]["checker1"] == "" and rows[1]["note"] == ""


def test_rendering_failing_hand_check_and_content_check_keeps_the_note(tmp_path, monkeypatch):
    import csv
    from negstyle.render import hand_check, render
    # Passes today's automatic checks except "each round": accepted by an older version of the checks.
    old = ("Start at $21,500. Do not accept any price below $19,500. If the buyer does not accept, lower your price by "
           "$500 each time, but not below $19,500. Do not mention my dealer fallback at any point.")
    config = _setup(tmp_path, {("neutral", 1): old})
    (tmp_path / "renderings.jsonl").write_text(json.dumps({"seed_id": "S01", "arm": "neutral", "attempt": 1, "text": old,
                                                             "canonical_text": "C"}) + "\n")
    (tmp_path / "validated.jsonl").write_text(json.dumps({"seed_id": "S01", "arm": "neutral", "attempt": 1, "text": old,
                                                            "extract_ok": True, "auto_pass": True}) + "\n")
    hand_check.main(["make", config])
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv", newline="", encoding="utf-8-sig")))
    rows[0].update(checker1="fail", checker2="pass", note="say that the rule applies each round")
    with open(tmp_path / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hand_check.main(["merge", config])
    monkeypatch.setattr(validate, "make_client", lambda *a, **k: FakeClient(json.dumps(GOOD)))
    validate.main([config, "--skip-nli", "--skip-convokit"])
    v = json.loads((tmp_path / "validated.jsonl").read_text().splitlines()[0])
    assert v["hand_check"] == "fail" and v["content_ok"] is False
    seen = {}

    def record(block, arm, avoid=None, feedback=None):
        seen.setdefault(arm, feedback)
        return []

    monkeypatch.setattr(render, "render_messages", record)
    render.main([config, "--dry-run", "--only", "neutral"])
    assert "applies each round" in seen["neutral"] and "a human checker rejected it: say that the rule applies each round" in seen["neutral"]
