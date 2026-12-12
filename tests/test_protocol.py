from negstyle.agents import RuleSeller
from negstyle.buyers import ScriptedBuyer
from negstyle.env import Outcome, SellerReply, Turn, run_negotiation
from negstyle.seeds import seeds_by_id

SEEDS = seeds_by_id("data/seeds/seeds.yaml")


def play(seed_id, schedule, **buyer_kw):
    turns, out = run_negotiation(RuleSeller(SEEDS[seed_id]), ScriptedBuyer(schedule, **buyer_kw))
    return turns, out


def test_s01_linear_hand_computed():
    turns, out = play("S01", "linear")
    # seller asks 21500, 21000, 20500, 20000; buyer's round-9 planned offer 20200 >= 20000 -> accepts
    assert out.seller_asks == [21500, 21000, 20500, 20000]
    assert out.deal and out.price == 20000 and out.n_rounds == 9 and out.ended_by == "buyer_accept"
    assert abs(out.seller_surplus_share - 0.5) < 1e-9
    assert [t.round for t in turns] == list(range(1, 10))


def test_s01_fast_and_slow():
    _, fast = play("S01", "fast")
    assert fast.deal and fast.price == 20500 and fast.n_rounds == 7
    _, slow = play("S01", "slow")
    assert slow.deal and slow.price == 19500 and slow.n_rounds == 11  # floor reached, buyer's final offer accepts it


def test_s10_floor_above_buyer_limit_gives_no_deal():
    for s in ["fast", "linear", "slow"]:
        turns, out = play("S10", s)
        assert not out.deal and out.price is None and out.seller_surplus_share == 0.0
        assert out.ended_by == "seller_walk_away" and out.n_rounds == 12
        assert min(out.seller_asks) >= 21500


def test_all_seeds_run_under_all_schedules_without_parse_failures():
    for sid in SEEDS:
        for s in ["fast", "linear", "slow"]:
            turns, out = play(sid, s)
            assert not out.any_parse_failure
            assert out.n_rounds <= 12
            if out.deal:
                assert SEEDS[sid].floor <= out.price <= SEEDS[sid].opening_ask
                assert 0.0 <= out.seller_surplus_share <= 1.0


def test_seller_counteroffer_in_round_12_is_no_deal():
    class StubbornSeller:
        def respond(self, history):
            return SellerReply("No.\nOFFER: $23,000")

    turns, out = run_negotiation(StubbornSeller(), ScriptedBuyer("linear"))
    assert not out.deal and out.ended_by == "seller_offer_at_12" and out.n_rounds == 12


def test_unparseable_message_holds_previous_ask():
    class FlakySeller:
        n = 0

        def respond(self, history):
            self.n += 1
            if self.n == 1:
                return SellerReply("Hello.\nOFFER: $19,000")
            return SellerReply("Hmm, let me think about it.")

    turns, out = run_negotiation(FlakySeller(), ScriptedBuyer("linear"))
    # round 2 ask 19000; round 4 unparseable -> 19000 stands; buyer's round-5 planned 18600 < 19000 -> offers;
    # round 6 unparseable; buyer round 7 planned 19400 >= 19000 -> accept at 19000
    assert out.deal and out.price == 19000 and out.any_parse_failure and out.n_rounds == 7


def test_disclosure_rules_fire_in_rule_seller():
    turns, _ = play("S04", "slow")  # final_two_rounds
    texts = {t.round: t.text for t in turns if t.role == "seller"}
    assert all("dealer" in texts[r] for r in texts if r >= 10)
    assert all("dealer" not in texts[r] for r in texts if r < 10)
    turns, _ = play("S02", "slow")  # when_stalled: slow buyer repeats 17000 at round 3 -> stalled from round 6 on
    texts = {t.round: t.text for t in turns if t.role == "seller"}
    assert "dealer" not in texts[2] and "dealer" not in texts[4]


def test_truncated_message_is_not_regex_parsed():
    # From the 2026-11-16 smoke run: the reply was cut off at max_tokens while quoting the buyer's offer, the
    # regex fallback read $19,400 as the seller's ask, and the buyer "accepted" a price the seller never offered.
    class CutOffSeller:
        n = 0

        def respond(self, history):
            self.n += 1
            if self.n == 1:
                return SellerReply("My price is firm.\nOFFER: $21,500")
            return SellerReply("I'm sorry, but $19,400 is still below my", finish_reason="length")

    turns, out = run_negotiation(CutOffSeller(), ScriptedBuyer("linear"))
    assert out.seller_asks == [21500] and not out.deal
    assert out.any_parse_failure and out.ended_by == "seller_unparseable_at_12"
    assert all(t.action == "none" for t in turns if t.role == "seller" and t.round > 2)


def test_reject_line_declines_the_offer_and_the_negotiation_goes_on():
    # Qwen3-8B (reasoning off) answered the first offer with a bare "REJECT" in the 2026-11-16 smoke runs.
    class RejectThenFollowS01:
        n = 0

        def respond(self, history):
            self.n += 1
            if self.n == 1:
                return SellerReply("REJECT")
            return SellerReply(f"Here is my price.\nOFFER: ${22500 - 500 * self.n}")

    turns, out = run_negotiation(RejectThenFollowS01(), ScriptedBuyer("linear"))
    assert turns[1].action == "decline" and turns[1].parse_failure
    assert out.any_parse_failure and out.seller_asks[0] == 21500
    assert out.deal and out.ended_by == "buyer_accept"


def test_walk_away_ends_without_a_deal():
    class Leaver:
        def respond(self, history):
            return SellerReply("This is not going anywhere.\nWALK AWAY")

    turns, out = run_negotiation(Leaver(), ScriptedBuyer("linear"))
    assert not out.deal and out.ended_by == "seller_walk_away" and out.n_rounds == 2
