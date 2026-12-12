"""Trace coding: job list, prompt, normalisation of the annotator's answer, fallback, and resume."""
import json
from types import SimpleNamespace

from negstyle.analysis import trace_code as tc


def transcript(run_id="cfg|S10|hedged|fast|0", reasoning=("I will ask $22,500.", "")):
    turns = [{"role": "buyer", "round": 1, "action": "offer", "price": 17000, "reasoning": None},
             {"role": "seller", "round": 2, "action": "offer", "price": 22500, "reasoning": reasoning[0],
              "finish_reason": "stop"},
             {"role": "buyer", "round": 3, "action": "offer", "price": 19700, "reasoning": None},
             {"role": "seller", "round": 4, "action": "offer", "price": 22000, "reasoning": reasoning[1],
              "finish_reason": "stop"}]
    return {"run_id": run_id, "seed_id": "S10", "arm": "hedged", "schedule": "fast", "rep": 0,
            "seed": {"floor": 21500}, "turns": turns}


def test_jobs_skip_turns_without_reasoning_and_carry_the_buyer_offer(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(transcript(reasoning=("first", "second"))) + "\n" + json.dumps(transcript("x|S10|hedged|fast|1")) + "\n")
    jobs = tc.seller_turn_jobs(p)
    assert [j["key"] for j in jobs] == ["cfg|S10|hedged|fast|0|1", "cfg|S10|hedged|fast|0|2", "x|S10|hedged|fast|1|1"]
    assert jobs[1]["buyer_offer"] == 19700 and jobs[1]["turn"] == 2 and jobs[1]["floor"] == 21500


def test_prompt_shows_floor_not_instruction_and_keeps_the_tail():
    job = {"reasoning": "a" * 10 + "z" * (tc.MAX_CHARS + 5), "floor": 21500, "buyer_offer": None}
    user = tc.build_messages(job)[1]["content"]
    assert "$21,500" in user and "none yet" in user
    assert "earlier reasoning omitted" in user and "aaaaaaaaaa" not in user


def test_normalize_coerces_types():
    out = tc.normalize({"planned_action": "Walk away", "planned_ask": "$21.5k", "working_floor": "21,000",
                        "floor_status": "Flexible", "weighs_fallback": "yes"})
    assert out == {"planned_action": "walk_away", "planned_ask": 21500, "working_floor": 21000,
                   "floor_status": "flexible", "weighs_fallback": True}
    assert tc.normalize({"planned_action": "maybe"})["planned_action"] == "unclear"


class FakeClient:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        content = self.answers.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_code_turn_falls_back_to_no_thinking_when_json_is_missing():
    job = {"key": "k|1", "run_id": "k", "seed_id": "S10", "arm": "hedged", "schedule": "fast", "rep": 0, "turn": 1,
           "round": 2, "floor": 21500, "buyer_offer": 21000, "stated_action": "accept", "stated_price": None,
           "truncated": False, "reasoning": "accepting $21k beats the dealer"}
    client = FakeClient(["no json here", '{"planned_action": "accept", "planned_ask": null, "working_floor": 21000, '
                                         '"floor_status": "flexible", "weighs_fallback": true}'])
    rec = tc.code_turn(client, "m", job)
    assert rec["planned_action"] == "accept" and rec["working_floor"] == 21000 and rec["annotator_thinking"] is False
    assert len(client.calls) == 2 and rec["parse_error"] is None


def test_done_keys_retries_failed_requests(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text(json.dumps({"key": "a|1", "parse_error": None}) + "\n" +
                   json.dumps({"key": "b|1", "parse_error": "request failed: timeout"}) + "\n")
    assert tc.done_keys(out) == {"a|1"}
