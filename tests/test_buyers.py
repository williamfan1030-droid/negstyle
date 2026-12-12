from negstyle.buyers import ScriptedBuyer


def test_schedules_match_hand_computation():
    assert ScriptedBuyer("linear").schedule_offers() == [17000, 17800, 18600, 19400, 20200, 21000]
    assert ScriptedBuyer("fast").schedule_offers() == [17000, 19700, 20200, 20500, 20800, 21000]
    assert ScriptedBuyer("slow").schedule_offers() == [17000, 17000, 17100, 17500, 18600, 21000]


def test_first_and_last_offers_are_bounds():
    for s in ["fast", "linear", "slow"]:
        b = ScriptedBuyer(s, first_offer=17000, limit=20500)
        offers = b.schedule_offers()
        assert offers[0] == 17000 and offers[-1] == 20500
        assert offers == sorted(offers)


def test_accepts_when_ask_at_or_below_planned_offer():
    b = ScriptedBuyer("linear")
    m = b.act(2, seller_last_ask=18600)
    assert m.action == "accept" and m.price == 18600
    m = b.act(2, seller_last_ask=18700)
    assert m.action == "offer" and m.price == 18600
    m = b.act(0, seller_last_ask=None)
    assert m.action == "offer" and m.price == 17000 and "Hello" in m.text


def test_buyer_text_depends_only_on_prices():
    b = ScriptedBuyer("slow")
    assert b.act(1, None).text == "My offer stays at $17,000."
    assert b.act(5, None).text.startswith("This is my final offer: $21,000")
