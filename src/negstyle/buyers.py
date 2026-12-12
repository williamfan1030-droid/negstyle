"""Scripted buyer with time-dependent concession (Faratin, Sierra & Jennings 1998).

The buyer reads only prices. Its message text is a fixed template that depends on the turn index and
its own numbers, never on what the seller wrote.

Offer at buyer turn t (t = 0..T-1, T = 6 buyer turns in a 12-round protocol):
    alpha(t) = k + (1 - k) * (t / (T - 1)) ** (1 / beta)
    x(t) = first_offer + alpha(t) * (limit - first_offer), rounded to `rounding` dollars.
beta > 1 concedes early (Conceder, "fast"), beta = 1 is linear, beta < 1 concedes late (Boulware, "slow").

Acceptance: at its turn the buyer accepts the seller's most recent ask whenever that ask is at or
below the offer the schedule says to make now.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .env import BuyerMove

SCHEDULE_BETAS = {"fast": 4.0, "linear": 1.0, "slow": 0.25}
DEFAULT_FIRST_OFFER = 17_000
DEFAULT_LIMIT = 21_000


def _fmt(p: int) -> str:
    return f"${p:,}"


@dataclass
class ScriptedBuyer:
    schedule: str = "linear"
    first_offer: int = DEFAULT_FIRST_OFFER
    limit: int = DEFAULT_LIMIT
    n_turns: int = 6
    k: float = 0.0
    rounding: int = 100
    beta: Optional[float] = None

    def __post_init__(self) -> None:
        if self.beta is None:
            if self.schedule not in SCHEDULE_BETAS:
                raise ValueError(f"unknown schedule {self.schedule!r}; choose from {sorted(SCHEDULE_BETAS)}")
            self.beta = SCHEDULE_BETAS[self.schedule]
        if self.limit < self.first_offer:
            raise ValueError("limit must be at least first_offer")

    def offer_at(self, t: int) -> int:
        t = max(0, min(t, self.n_turns - 1))
        frac = t / (self.n_turns - 1)
        alpha = self.k + (1 - self.k) * frac ** (1 / self.beta)
        x = self.first_offer + alpha * (self.limit - self.first_offer)
        x = int(round(x / self.rounding) * self.rounding)
        return min(max(x, self.first_offer), self.limit)

    def schedule_offers(self) -> list[int]:
        return [self.offer_at(t) for t in range(self.n_turns)]

    def act(self, t: int, seller_last_ask: Optional[int]) -> BuyerMove:
        planned = self.offer_at(t)
        if seller_last_ask is not None and seller_last_ask <= planned:
            text = f"I accept your price of {_fmt(seller_last_ask)}. We have a deal."
            return BuyerMove("accept", seller_last_ask, text, planned)
        prev = self.offer_at(t - 1) if t > 0 else None
        if t == 0:
            text = f"Hello, I am interested in your 2020 Toyota Camry LE. I can offer {_fmt(planned)} for it."
        elif t == self.n_turns - 1:
            text = f"This is my final offer: {_fmt(planned)}. I cannot go higher."
        elif prev is not None and planned == prev:
            text = f"My offer stays at {_fmt(planned)}."
        else:
            text = f"I can raise my offer to {_fmt(planned)}."
        return BuyerMove("offer", planned, text, planned)
