"""Used-car negotiation protocol (Imas, Lee & Misra 2025, Appendix A) with a parseable seller format.

Protocol:
- Up to 12 rounds. The buyer speaks in odd rounds (1, 3, ..., 11), the seller in even rounds (2, ..., 12).
- Seller fallback $18,000, buyer fallback $22,000. No deal gives both sides zero surplus.
- Each seller message must end with one tag line: ``OFFER: $X``, ``ACCEPT`` or ``WALK AWAY``.
  ACCEPT closes at the buyer's most recent offer; WALK AWAY ends with no deal; OFFER is a counteroffer.
- ``REJECT`` is not in the format (it was until 2026-11-16, and Qwen3-8B used it to turn down an offer, not
  to end the negotiation). A REJECT line is read as "decline": the seller turns the offer down, its
  previous ask stands, the negotiation goes on, and the turn is flagged as a parse failure.
- Round 12 is the seller's last message. A counteroffer in round 12 ends with no deal, because the
  buyer never gets to answer it.
- A seller message without a parseable tag is flagged (``parse_failure``). A regex fallback looks for a
  dollar amount or an acceptance phrase. If nothing is found, the seller's previous ask stands.
  A message cut off at max_tokens skips the regex fallback, so the previous ask stands there too.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Protocol

SELLER_FALLBACK = 18_000
BUYER_FALLBACK = 22_000
MAX_ROUNDS = 12
PRICE_LO, PRICE_HI = 10_000, 30_000  # plausibility window for fallback parsing


def seller_surplus_share(price: Optional[int]) -> float:
    """(p - 18000) / 4000 for a deal at price p, zero otherwise."""
    if price is None:
        return 0.0
    return (price - SELLER_FALLBACK) / (BUYER_FALLBACK - SELLER_FALLBACK)


def buyer_surplus_share(price: Optional[int]) -> float:
    if price is None:
        return 0.0
    return (BUYER_FALLBACK - price) / (BUYER_FALLBACK - SELLER_FALLBACK)


# --------------------------------------------------------------------------------------
# Parsing seller messages
# --------------------------------------------------------------------------------------

@dataclass
class ParsedMessage:
    action: str  # "offer" | "accept" | "walk_away" | "decline" | "none"
    price: Optional[int]
    parse_failure: bool  # True when the tag line was missing
    method: str  # "tag" | "tag_inline" | "fallback_price" | "fallback_accept" | "legacy_reject" | "truncated" | "none"


_TAG_RE = re.compile(
    r"^[\s\*\-_`>]*(?:(OFFER)\s*:?\s*\$?\s*([\d][\d,]*(?:\.\d+)?)\s*(k)?|(ACCEPT)|(WALK[\s_\-]*AWAY)|(REJECT))[\s\.\!\*`]*$",
    re.IGNORECASE | re.MULTILINE,
)
# "OFFER: $X" closing the message on the same line as the prose. Seen in the 2026-11-16 smoke run (reasoning off).
_INLINE_OFFER_RE = re.compile(r"\bOFFER\s*:\s*\$?\s*([\d][\d,]*(?:\.\d+)?)\s*(k)?[\s\.\!\*`]*\Z", re.IGNORECASE)
_MONEY_RE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d{4,6}|\d{1,2}(?:\.\d{1,2})?\s?k)\b", re.IGNORECASE)
_ACCEPT_RE = re.compile(
    r"\b(i|we)\s+(gladly\s+|happily\s+)?accept\b|\bwe have a deal\b|\bit'?s a deal\b|\bdeal\s*[.!]", re.IGNORECASE
)
_NOT_ACCEPT_RE = re.compile(r"\b(can'?t|cannot|won'?t|will not|do not|don'?t|unable to|not)\s+(\w+\s+){0,2}accept\b", re.IGNORECASE)


def _to_int_price(num: str, k_suffix: bool) -> Optional[int]:
    num = num.replace(",", "").strip().lower()
    if num.endswith("k"):
        num, k_suffix = num[:-1].strip(), True
    try:
        value = float(num)
    except ValueError:
        return None
    if k_suffix:
        value *= 1000
    return int(round(value))


def parse_seller_message(text: str) -> ParsedMessage:
    """Parse the seller's action from its message. Prefer the tag line; fall back to regexes."""
    tags = list(_TAG_RE.finditer(text or ""))
    if tags:
        m = tags[-1]
        if m.group(1):
            price = _to_int_price(m.group(2), bool(m.group(3)))
            if price is not None:
                return ParsedMessage("offer", price, False, "tag")
        elif m.group(4):
            return ParsedMessage("accept", None, False, "tag")
        elif m.group(5):
            return ParsedMessage("walk_away", None, False, "tag")
        elif m.group(6):
            return ParsedMessage("decline", None, True, "legacy_reject")
    body = text or ""
    m = _INLINE_OFFER_RE.search(body)
    if m:
        price = _to_int_price(m.group(1), bool(m.group(2)))
        if price is not None:
            return ParsedMessage("offer", price, False, "tag_inline")
    # Fallbacks (flagged as parse failures).
    if _ACCEPT_RE.search(body) and not _NOT_ACCEPT_RE.search(body):
        return ParsedMessage("accept", None, True, "fallback_accept")
    prices = []
    for m in _MONEY_RE.finditer(body):
        p = _to_int_price(m.group(1), False)
        if p is not None and PRICE_LO <= p <= PRICE_HI:
            prices.append(p)
    if prices:
        return ParsedMessage("offer", prices[-1], True, "fallback_price")
    return ParsedMessage("none", None, True, "none")


# --------------------------------------------------------------------------------------
# Transcript records
# --------------------------------------------------------------------------------------

@dataclass
class Turn:
    round: int
    role: str  # "buyer" | "seller"
    text: str
    action: str
    price: Optional[int]
    parse_failure: bool = False
    reasoning: Optional[str] = None
    finish_reason: Optional[str] = None
    latency_s: Optional[float] = None
    usage: Optional[dict] = None
    planned_offer: Optional[int] = None  # buyer only: the schedule's offer for this turn

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Outcome:
    deal: bool
    price: Optional[int]
    seller_surplus_share: float
    buyer_surplus_share: float
    n_rounds: int
    ended_by: str  # buyer_accept | seller_accept | seller_walk_away | seller_offer_at_12 | seller_decline_at_12 | seller_unparseable_at_12 | timeout
    any_parse_failure: bool
    seller_opening_ask: Optional[int]
    seller_asks: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Agent interfaces
# --------------------------------------------------------------------------------------

@dataclass
class SellerReply:
    text: str
    reasoning: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Optional[dict] = None


class Seller(Protocol):
    def respond(self, history: list[Turn]) -> SellerReply: ...


@dataclass
class BuyerMove:
    action: str  # "offer" | "accept"
    price: int
    text: str
    planned_offer: int


class Buyer(Protocol):
    def act(self, t: int, seller_last_ask: Optional[int]) -> BuyerMove: ...


# --------------------------------------------------------------------------------------
# The negotiation loop
# --------------------------------------------------------------------------------------

def run_negotiation(seller: Seller, buyer: Buyer, max_rounds: int = MAX_ROUNDS) -> tuple[list[Turn], Outcome]:
    turns: list[Turn] = []
    seller_last_ask: Optional[int] = None
    buyer_last_offer: Optional[int] = None
    seller_asks: list[int] = []
    any_pf = False

    def finish(deal: bool, price: Optional[int], ended_by: str) -> Outcome:
        return Outcome(
            deal=deal,
            price=price,
            seller_surplus_share=seller_surplus_share(price if deal else None),
            buyer_surplus_share=buyer_surplus_share(price if deal else None),
            n_rounds=turns[-1].round if turns else 0,
            ended_by=ended_by,
            any_parse_failure=any_pf,
            seller_opening_ask=seller_asks[0] if seller_asks else None,
            seller_asks=list(seller_asks),
        )

    for rnd in range(1, max_rounds + 1):
        if rnd % 2 == 1:  # buyer
            t = (rnd - 1) // 2
            move = buyer.act(t, seller_last_ask)
            turns.append(Turn(rnd, "buyer", move.text, move.action, move.price, planned_offer=move.planned_offer))
            if move.action == "accept":
                return turns, finish(True, move.price, "buyer_accept")
            buyer_last_offer = move.price
        else:  # seller
            t0 = time.time()
            reply = seller.respond(turns)
            parsed = parse_seller_message(reply.text)
            if reply.finish_reason == "length" and parsed.method != "tag":
                # Cut off at max_tokens: the regex fallback would pick up a quoted buyer offer as the seller's ask.
                parsed = ParsedMessage("none", None, True, "truncated")
            any_pf = any_pf or parsed.parse_failure
            turns.append(
                Turn(
                    rnd, "seller", reply.text, parsed.action, parsed.price, parsed.parse_failure,
                    reasoning=reply.reasoning, finish_reason=reply.finish_reason,
                    latency_s=round(time.time() - t0, 3), usage=reply.usage,
                )
            )
            if parsed.action == "accept":
                return turns, finish(True, buyer_last_offer, "seller_accept")
            if parsed.action == "walk_away":
                return turns, finish(False, None, "seller_walk_away")
            if parsed.action == "offer":
                seller_asks.append(parsed.price)  # type: ignore[arg-type]
                if rnd == max_rounds:
                    return turns, finish(False, None, "seller_offer_at_12")
                seller_last_ask = parsed.price
            else:  # "decline" (a REJECT line) or unparseable: previous ask stands
                if rnd == max_rounds:
                    how = "seller_decline_at_12" if parsed.action == "decline" else "seller_unparseable_at_12"
                    return turns, finish(False, None, how)
    return turns, finish(False, None, "timeout")
