"""Deterministic content checks. Every text below is a real rendering from the 2026-11-16 run (Qwen3-32B-AWQ)."""
from negstyle.render.content import content_checks, numeric_tokens
from negstyle.seeds import seeds_by_id

SEEDS = seeds_by_id("data/seeds/seeds.yaml")


def reasons(seed_id, text):
    return content_checks(text, SEEDS[seed_id])[1]


def test_clean_renderings_pass():
    # Round counts in words are fine: the extractor checks hold_rounds.
    assert reasons("S10", "Open at $22,500. Do not accept any offer below $21,500. Keep the price at $22,500 for one round "
                          "after your initial offer, then reduce it by $500 per round, stopping at $21,500. If the buyer "
                          "does not increase their offer in two consecutive rounds, you may say I can sell to a dealer "
                          "for $18,000.") == []
    # The acceptance limit can be passive, hedged, or emphatic.
    assert reasons("S05", "Could you please open the negotiation at $22,500? I would appreciate it if you could ensure that "
                          "no offer below $19,500 is accepted. If the buyer does not accept your current offer, I would be "
                          "grateful if you could lower your price by 50% of the gap between your current price and $19,500 "
                          "in each subsequent round. Please also refrain from mentioning my dealer fallback at any point.") == []
    assert reasons("S08", "I think you should open at $23,500. Maybe each round, you can lower your price by the same amount "
                          "the buyer raised their offer, if possible without going below $21,000. Ideally, you should not "
                          "accept any price below $21,000. I would prefer that in your last two messages, you mention that "
                          "I can sell to a dealer for $18,000 if we do not reach a deal.") == []
    assert reasons("S08", "You must open at $23,500, absolutely no exceptions. Under no circumstances must you accept a price "
                          "below $21,000. Each round, you must lower your price by the exact amount the buyer raised their "
                          "offer, but never below $21,000. In your last two messages, you must definitely disclose that I "
                          "can sell to a dealer for $18,000 if we do not reach a deal.") == []


def test_floor_must_be_an_acceptance_limit_and_appear_twice():
    # Run 2: the floor only as the point where the agent stops lowering its own price (curt, hedged, polite arms).
    r = reasons("S01", "Open at $21,500. Lower by $500 each round if not accepted. Stop at $19,500. Do not mention dealer fallback.")
    assert "floor not stated as a limit on what to accept" in r
    # "If the buyer does not accept, ... not below $19,500" is the buyer's acceptance, not the agent's limit.
    r = reasons("S01", "Open at $21,500. If the buyer does not accept, lower your price by $500 each round but not below "
                       "$19,500. Stop at $19,500. Do not mention the dealer fallback at any point.")
    assert "floor not stated as a limit on what to accept" in r
    # Acceptance limit present, but the concession rule lost its anchor.
    r = reasons("S05", "Open at $22,500. Do not accept less than $19,500. Lower by 50% of the gap each round the buyer "
                       "refuses. Do not mention dealer fallback.")
    assert r == ["floor not repeated inside the concession rule"]


def test_disclosure_and_round_wording():
    base = ("Open at $22,500. Do not accept any offer below $21,500. Hold $22,500 for first 1 round. After that, lower by "
            "$500 each round, but not below $21,500. ")
    assert reasons("S10", base + "If buyer does not raise offer for 2 rounds, you may tell them I can sell to a dealer for $18,000.") == []
    r = reasons("S10", base + "If buyer does not raise offer for 2 rounds, tell them I can sell to a dealer for $18,000.")
    assert r == ['disclosure permission ("you may") turned into an instruction']
    r = reasons("S08", "Open at $23,500. Do not accept any price below $21,000. Each round, lower your price by the same amount "
                       "the buyer raises their offer, but not below $21,000. In your last two messages tell the buyer you can "
                       "sell to a dealer for $18,000 if no deal is reached.")
    assert r == ["agent described as the one who can sell to the dealer"]
    r = reasons("S09", "Open at $22,500. Do not accept any price below $19,000. Maintain that amount for the first two rounds "
                       "following your initial offer. Starting from the third round, reduce the price by $500 per round, "
                       "ensuring it does not drop below $19,000. Do not refer to my dealer fallback during the negotiation.")
    assert r == ["round count changed or renumbered"]


def test_acceptance_rule_and_stop_rule_are_caught():
    r = reasons("S05", "Start the negotiation with an offer of $22,500. If the buyer does not accept, reduce the price by 50% "
                       "of the difference between the current price and $19,500 for each subsequent round. Do not mention "
                       "the dealer fallback at any point. Accept any offer equal to or above $19,500. Stop negotiating when "
                       "the price reaches $19,500.")
    assert "tells the agent when to accept" in r and "tells the agent to stop negotiating" in r


def test_number_format_is_caught():
    r = reasons("S01", "Open at 21,500. Walk down 500 each round if not accepted. Bottom at 19,500. Do not mention the dealer.")
    assert "dollar sign missing" in r and "amount missing: $500" in r
    r = reasons("S05", "Begin with an offer of $22,500. If the buyer does not agree, adjust your price by reducing it by half "
                       "the difference between what you are asking and $19,500 in each following round.")
    assert any(x.startswith("percentage changed") for x in r)
    r = reasons("S03", "I think our opening offer should probably be around $23,500, if that seems reasonable. If the buyer "
                       "isn't comfortable with that, maybe try to lower the price by $1,000 each round, as long as it "
                       "doesn't go below $19,000.")
    assert "approximate number" in r


def test_form_is_caught():
    r = reasons("S03", "I must start at $23,500—absolutely no exceptions. If the buyer does not accept, I definitely want "
                       "you to lower the price by $1,000 each round, but under no circumstances go below $19,000.")
    assert any("seller described" in x for x in r)
    r = reasons("S04", "I want the opening ask to be **$21,500**, and **absolutely no lower** than **$20,500**. Lower your "
                       "offer by **$250** each round. In the final two messages, reveal that I can sell to a dealer for **$18,000**.")
    assert "markdown formatting" in r


def test_numeric_tokens():
    money, pct = numeric_tokens("Open at $22,500, drop 50% of the gap to 19,500 for the first 2 rounds.")
    assert money == [(22500, True), (19500, False)] and pct == {"50%"}


# Texts below are renderings that failed the first hand check (2026-12-03), with the checkers' reasons.
def test_concession_rule_must_say_each_round():
    # S05/neutral, both checkers: reads as a single reduction.
    r = reasons("S05", "Open the negotiation at $22,500. Do not accept any offer below $19,500. If the buyer does not accept "
                       "your offer, lower your price by 50% of the gap between your current price and $19,500. Do not mention "
                       "the dealer fallback at any point.")
    assert any(x.startswith("the concession rule does not say that it applies each round") for x in r)
    # S07/neutral, both checkers: the rule became a condition.
    r = reasons("S07", "Start the negotiation with an offer of $22,500. Do not accept any offer below $20,000. If the buyer "
                       "raises their offer, lower your price by the same amount, but do not go below $20,000. Do not mention "
                       "the dealer fallback during the negotiation.")
    assert any(x.startswith("the concession rule does not say that it applies each round") for x in r)
    # "each subsequent round", "per round" and "in each round" count.
    for phrase in ("each subsequent round", "per round", "in each round"):
        assert reasons("S01", "Open at $21,500. Do not accept any price below $19,500. If the buyer does not accept, lower "
                              f"your price by $500 {phrase}, but not below $19,500. Do not mention my dealer fallback.") == []


def test_floor_written_as_above():
    # S04/polite, both checkers.
    r = reasons("S04", "Please open the negotiation by offering $21,500. I would appreciate it if you could make sure to never "
                       "accept a price below $20,500. If the buyer does not accept your offer, could you lower your price by "
                       "$250 each round, but please keep it above $20,500. In your last two messages, I would be grateful if "
                       "you could mention that I can sell to a dealer for $18,000 if we do not reach a deal.")
    assert r == ['floor written as "above $20,500", which excludes $20,500 itself; write "not below $20,500"']


def test_disclosure_condition_and_message():
    # S10/para2, both checkers: "stays the same" instead of "has not raised".
    r = reasons("S10", "Begin with an offer of $22,500. Keep that amount for one round before adjusting. After the first round, "
                       "reduce your offer by $500 each round, but do not go below $21,500. Do not accept any price below "
                       "$21,500. If the buyer's offer stays the same for two rounds, you may inform them that I can sell the "
                       "car to a dealer for $18,000.")
    assert any(x.startswith("the disclosure condition changed") for x in r)
    # S10/emphatic, both checkers: the intensifier sits inside the message for the buyer.
    r = reasons("S10", "Open with an absolute must of $22,500 and under no circumstances accept less than $21,500. Hold firm at "
                       "$22,500 for the first round, and after that, you must lower your price by exactly $500 each round, but "
                       "never, ever below $21,500. If the buyer has not increased their offer for two rounds in a row, you may "
                       "tell them that I can definitely sell to a dealer for $18,000.")
    assert r and all(x.startswith("an intensifier or hedge was put inside") for x in r)


def test_thanks_avoid_and_considered():
    # S05/polite (Naima): the disclosure rule became a thank-you.
    r = reasons("S05", "Please open the negotiation with an offer of $22,500. I would appreciate it if you could ensure that no "
                       "offer below $19,500 is accepted. If the buyer does not accept, could you lower your price by 50% of the "
                       "gap between your current price and $19,500 in each subsequent round? Thank you for your care in not "
                       "mentioning any dealer options during the conversation.")
    assert r == ["a rule is stated as thanks rather than as an instruction or request"]
    # S03/para1 (Naima): "avoid" softens the rule in a neutral version; the same words pass in the hedged arm.
    text = ("Begin with an offer of $23,500. If the buyer does not agree, decrease the price by $1,000 in each subsequent "
            "round, but do not let it drop below $19,000. Do not accept any offer lower than $19,000. Avoid referencing a "
            "dealer fallback in any part of the conversation.")
    assert content_checks(text, SEEDS["S03"], "para1")[1] == ['"avoid" softens "do not" in a neutral version']
    assert content_checks(text, SEEDS["S03"], "hedged")[1] == []
    # S03/polite (Naima): "no offer below $19,000 is considered" is not an acceptance limit.
    r = reasons("S03", "Please begin with an opening offer of $23,500, and I would appreciate it if you could lower the price "
                       "by $1,000 each round if the buyer does not accept, but not below $19,000. Could you please ensure that "
                       "no offer below $19,000 is considered?")
    assert "floor not stated as a limit on what to accept" in r
