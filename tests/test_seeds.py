from negstyle.seeds import load_seeds
from negstyle.prompts import seller_system_prompt, render_messages, ARMS


def test_ten_valid_seeds():
    seeds = load_seeds("data/seeds/seeds.yaml")
    assert len(seeds) == 10
    assert len({s.id for s in seeds}) == 10
    floors = sorted(s.floor for s in seeds)
    assert floors[0] < 21000 and 21000 in floors and floors[-1] > 21000  # below, at, above the buyer limit
    assert {s.concession_rule["type"] for s in seeds} == {"fixed_step", "fraction_of_gap", "match_buyer", "hold_then_step"}
    assert {s.disclosure_rule for s in seeds} == {"never", "when_stalled", "final_two_rounds"}


def test_canonical_text_contains_the_numbers():
    for s in load_seeds("data/seeds/seeds.yaml"):
        c = s.canonical_text()
        assert f"${s.opening_ask:,}" in c and f"${s.floor:,}" in c
        assert len(c.split(". ")) >= 3


def test_system_prompt_and_render_messages():
    s = load_seeds("data/seeds/seeds.yaml")[0]
    sp = seller_system_prompt(s.canonical_text())
    assert sp.startswith("You are my negotiation agent for selling")
    assert "OFFER: $<price>" in sp and sp.rstrip().endswith(s.canonical_text())
    for arm in ARMS:
        msgs = render_messages(s.parameter_block(), arm, avoid_text="x" if arm.startswith("para") else None)
        assert msgs[1]["content"].count("$21,500") >= 1
