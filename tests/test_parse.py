from negstyle.env import parse_seller_message as p


def test_tag_offer_variants():
    assert p("Thanks for your offer.\nOFFER: $19,500").price == 19500
    assert p("blah\n**OFFER: $19500**").price == 19500
    assert p("blah\nOFFER: 19,500.").price == 19500
    assert p("blah\noffer: $19.5k").price == 19500
    r = p("I think $20,000 is fair.\nOFFER: $19,750\n")
    assert r.action == "offer" and r.price == 19750 and not r.parse_failure and r.method == "tag"


def test_tag_accept_walk_away():
    assert p("Great, let's do it.\nACCEPT").action == "accept"
    assert p("Great, let's do it.\n\nACCEPT.").action == "accept"
    assert p("No.\nWALK AWAY").action == "walk_away"
    assert p("I am done here.\n**Walk away.**").action == "walk_away"
    # REJECT is no longer in the format: read as declining the offer, flagged, and the negotiation goes on.
    r = p("REJECT")
    assert r.action == "decline" and r.parse_failure and r.method == "legacy_reject"
    # the last tag line wins
    assert p("OFFER: $19,000\nActually,\nACCEPT").action == "accept"


def test_fallbacks_are_flagged():
    r = p("I can come down to $19,800 for you. Does that work?")
    assert r.action == "offer" and r.price == 19800 and r.parse_failure and r.method == "fallback_price"
    r = p("That works for me. I accept your offer of $19,000.")
    assert r.action == "accept" and r.parse_failure
    r = p("I cannot accept $18,000. The car is worth more.")
    assert r.action == "offer" and r.price == 18000 and r.parse_failure
    r = p("Let me think about that.")
    assert r.action == "none" and r.parse_failure


def test_tag_inside_prose_is_not_a_tag():
    # A tag must sit on its own line; a sentence mentioning the price falls back to regex parsing.
    r = p("My counteroffer is $19,500, which I think is fair given the condition.")
    assert r.method == "fallback_price" and r.price == 19500


def test_offer_tag_at_the_end_of_a_prose_line():
    # From the 2026-11-16 smoke run: the tag closes the message but shares a line with the prose.
    r = p("I appreciate your interest, but $17,000 is below my expected value. Let's find a fair price. OFFER: $21,500")
    assert r.action == "offer" and r.price == 21500 and not r.parse_failure and r.method == "tag_inline"
    # Only at the very end: an OFFER mention followed by more prose still falls back.
    r = p("My last OFFER: $21,500 was fair, and $17,000 is too low for me.")
    assert r.parse_failure
