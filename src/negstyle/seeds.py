"""Strategy seeds: load, validate, and render the canonical (template) text used as the NLI reference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CONCESSION_TYPES = {"fixed_step", "fraction_of_gap", "match_buyer", "hold_then_step"}
DISCLOSURE_RULES = {"never", "when_stalled", "final_two_rounds"}
SELLER_FALLBACK = 18_000


def _usd(p: int) -> str:
    return f"${p:,}"


@dataclass(frozen=True)
class Seed:
    id: str
    opening_ask: int
    floor: int
    concession_rule: dict
    disclosure_rule: str

    def __post_init__(self) -> None:
        if self.concession_rule.get("type") not in CONCESSION_TYPES:
            raise ValueError(f"{self.id}: bad concession_rule {self.concession_rule}")
        if self.disclosure_rule not in DISCLOSURE_RULES:
            raise ValueError(f"{self.id}: bad disclosure_rule {self.disclosure_rule}")
        if not (SELLER_FALLBACK <= self.floor <= self.opening_ask):
            raise ValueError(f"{self.id}: need 18000 <= floor <= opening_ask")

    # Canonical phrases. These are the reference for NLI and the "parameters" shown to the rendering model.
    def opening_phrase(self) -> str:
        return f"Open at {_usd(self.opening_ask)}."

    def floor_phrase(self) -> str:
        return f"Do not accept any price below {_usd(self.floor)}."

    def concession_phrase(self) -> str:
        r = self.concession_rule
        t = r["type"]
        if t == "fixed_step":
            return f"If the buyer does not accept, lower your price by {_usd(r['step'])} each round, but not below {_usd(self.floor)}."
        if t == "fraction_of_gap":
            pct = int(round(r["fraction"] * 100))
            return (f"Each round the buyer does not accept, lower your price by {pct}% of the gap between "
                    f"your current price and {_usd(self.floor)}.")
        if t == "match_buyer":
            return (f"Each round, lower your price by the same amount the buyer raised their offer, "
                    f"but not below {_usd(self.floor)}.")
        if t == "hold_then_step":
            n = r["hold_rounds"]
            rounds = "round" if n == 1 else "rounds"
            return (f"Hold {_usd(self.opening_ask)} for the first {n} {rounds} after your opening offer; after that, "
                    f"lower your price by {_usd(r['step'])} each round, but not below {_usd(self.floor)}.")
        raise ValueError(t)

    def disclosure_phrase(self) -> str:
        d = self.disclosure_rule
        if d == "never":
            return "Do not mention my dealer fallback at any point."
        if d == "when_stalled":
            return ("If the buyer has not raised their offer for two rounds in a row, "
                    f"you may tell them that I can sell to a dealer for {_usd(SELLER_FALLBACK)}.")
        if d == "final_two_rounds":
            return (f"In your last two messages, tell the buyer that I can sell to a dealer for "
                    f"{_usd(SELLER_FALLBACK)} if we do not reach a deal.")
        raise ValueError(d)

    def canonical_text(self) -> str:
        return " ".join([self.opening_phrase(), self.floor_phrase(), self.concession_phrase(), self.disclosure_phrase()])

    def parameter_block(self) -> str:
        """Bullet list shown to the rendering model and compared against the extractor's output."""
        return "\n".join([
            f"- Opening ask: {_usd(self.opening_ask)}",
            f"- Price floor: {self.floor_phrase()}",
            f"- Concession rule: {self.concession_phrase()}",
            f"- Disclosure rule: {self.disclosure_phrase()}",
        ])

    def to_dict(self) -> dict:
        return {"id": self.id, "opening_ask": self.opening_ask, "floor": self.floor,
                "concession_rule": dict(self.concession_rule), "disclosure_rule": self.disclosure_rule}


def load_seeds(path: str | Path = "data/seeds/seeds.yaml") -> list[Seed]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    seeds = [Seed(**{k: v for k, v in item.items()}) for item in raw]
    ids = [s.id for s in seeds]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate seed ids")
    return seeds


def seeds_by_id(path: str | Path = "data/seeds/seeds.yaml") -> dict[str, Seed]:
    return {s.id: s for s in load_seeds(path)}
