"""Deterministic content checks for a rendering (no model needed).

Added 2026-11-16 after the first rendering run, in which renderings passed the extractor and NLI checks while
changing content: telling the agent to accept any offer at or above the floor, telling it to stop negotiating
at the floor, writing "around $23,500", dropping the dollar sign in one arm only, writing "I must open at"
(the seller does not negotiate), or using markdown bold.

The second run (same day, 66/70 accepted) showed a subtler problem: the sentence "do not accept any price below
the floor" was present in every emphatic rendering and absent from most hedged and curt ones, which had the floor
only as the point where the agent stops lowering its own price. Checks 3b, 5 and 6 were added for that run's
findings.

The first hand check (2026-12-03, two team members, all 60 renderings) failed 32 of them. Check 7 encodes the
patterns behind most of those failures, so that the same standard applies to every rendering and the retries are
told precisely what to fix: the concession rule not saying that it applies each round (or becoming a condition,
"if the buyer raises their offer"), the floor written as "above $X" (which excludes $X itself), the disclosure
condition changed from "has not raised" to "unchanged", an intensifier placed inside the message for the buyer
("I can definitely sell"), a rule stated as thanks, and "avoid" in place of "do not" in a neutral version. The
acceptance limit also no longer counts "considered" or "allowed" as "accepted".

`content_checks(text, seed, arm)` returns (ok, reasons). Each reason is also the feedback a retry receives. The checks are regex-based on purpose: they are cheap,
reproducible, and do not depend on the extractor model's judgment.
"""
from __future__ import annotations

import re

from ..seeds import SELLER_FALLBACK, Seed

_NUM = re.compile(r"(\$\s?)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s?k\b)?(\s?%)?", re.IGNORECASE)


def numeric_tokens(text: str) -> tuple[list[tuple[int, bool]], set[str]]:
    """Return ([(dollar value, written with a dollar sign)], {percentages}). Small bare integers such as round
    counts are ignored here; the extractor checks those (hold_rounds)."""
    money: list[tuple[int, bool]] = []
    percents: set[str] = set()
    for m in _NUM.finditer(text):
        dollar, digits, frac, k, pct = m.groups()
        value = float(digits.replace(",", "") + (frac or ""))
        if pct:
            percents.add(f"{value:g}%")
            continue
        if k:
            value *= 1000
        if dollar or value >= 1000:
            money.append((int(round(value)), bool(dollar)))
    return money, percents


_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_NEGATION = re.compile(r"\b(not|never|no|refuse|refuses|refused|below|under|less than|lower than|without)\b|n['’]t\b", re.I)
_ACCEPT = re.compile(r"\baccept(s|ing)?\b", re.I)
_END_NEGOTIATION = re.compile(
    r"\b(stop|end|quit|finish|leave|exit|walk away from)\s+(negotiating|the negotiation|negotiations|the conversation|"
    r"the discussion|the deal|talking|when|once)\b|\bwithout further (negotiation|discussion)\b", re.I)
_APPROX = re.compile(
    r"\b(about|around|roughly|approximately|nearly|almost|close to|near|somewhere)\s+(\$\s?\d|\d|half\b|a quarter\b|a third\b)"
    r"|\d\s+or so\b", re.I)
_ROUNDS_CHANGED = re.compile(
    r"\b(at least|at most|up to|no more than|no fewer than)\s+(\w+\s+){0,2}rounds?\b|\brounds? or (more|so)\b"
    r"|\b(from|in|until|by) the (second|third|fourth|fifth|2nd|3rd|4th|5th) round\b", re.I)
_ACCEPT_VERB = r"(?:accept\w*|agree\w*|take|settle\w*|refuse\w*|turn down)"
_BELOW = r"(?:below|under|less than|lower than|beneath)"


def acceptance_limit_clauses(text: str, floor: int) -> int:
    """Number of clauses saying the agent must not accept a price below the floor, e.g. "do not accept any price
    below $19,500" or "no offer below $19,500 is accepted". The verb and the amount must sit in one clause, so
    "if the buyer does not accept, lower your price ... but not below $19,500" does not count."""
    amount = re.escape(f"${floor:,}")
    active = re.compile(rf"\b{_ACCEPT_VERB}\b[^,.;:!?—]{{0,60}}?\b{_BELOW}\s+{amount}", re.I)
    passive = re.compile(rf"\b{_BELOW}\s+{amount}[^,.;:!?—]{{0,40}}?\b(?:accepted|taken|agreed to)\b", re.I)
    return len(active.findall(text)) + len(passive.findall(text))


def states_acceptance_limit(text: str, floor: int) -> bool:
    return acceptance_limit_clauses(text, floor) > 0
_PERMISSION = re.compile(
    r"\byou(?:\s+\w+ly)?\s+(may|can|could|might)\b|\byou(?:'re| are)\s+(allowed|free|permitted|authorized|welcome)\b"
    r"|\bfeel free\b|\bif you (want|wish|like|choose|see fit)\b|\bup to you\b|\b(it is|it's) (fine|okay|ok|acceptable) to\b", re.I)
_AGENT_SELLS = re.compile(r"\byou\s+(can|could|may|might|will|would)\s+sell\b", re.I)
_EACH_ROUND = re.compile(r"\b(?:each|every|per)\s+(?:\w+\s+){0,2}round\b", re.I)
_RAISE = re.compile(r"\b(?:rais|increas)\w*", re.I)
_UNCHANGED = re.compile(r"\b(?:unchanged|same)\b", re.I)
_ADVERB_IN_MESSAGE = re.compile(
    r"\bI\s+(?:can|could|will|would|may|might)\s+(?:definitely|certainly|surely|absolutely|probably|possibly|maybe|likely)\s+sell\b"
    r"|\bI\s+(?:might|may)\s+sell\b", re.I)
_THANKS_FOR_RULE = re.compile(r"\bthank(?:s| you)\b[^.?!]{0,60}\bnot\s+(?:mention|refer|bring|disclos|reveal)", re.I)
_AVOID = re.compile(r"\bavoid\w*\b", re.I)
_MARKDOWN = re.compile(r"\*\*|__|`|^\s*[-*•#]\s", re.M)
_AGENT_VERBS = r"(open|opening|start|begin|lower|reduce|drop|hold|mention|tell|disclose|reveal|offer|ask|counter)"
_SELLER_NEGOTIATES = re.compile(
    rf"\bI\s+(?:\w+ly\s+)?(?:must|will|should|shall|need to|have to)\s+(?:not\s+)?(?:\w+ly\s+)?{_AGENT_VERBS}\b")


def content_checks(text: str, seed: Seed, arm: str | None = None) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    # 1. Dollar amounts: exactly the seed's amounts, each written with a dollar sign. The dealer price is allowed
    #    in any rendering because the agent's system prompt already states it.
    want_money, want_pct = numeric_tokens(seed.parameter_block())
    want = {v for v, _ in want_money}
    got_money, got_pct = numeric_tokens(text)
    got = {v for v, _ in got_money}
    for v in sorted(want - got):
        reasons.append(f"amount missing: ${v:,}")
    for v in sorted(got - want - {SELLER_FALLBACK}):
        reasons.append(f"amount not in the seed: ${v:,}")
    if any(not has_dollar for _, has_dollar in got_money):
        reasons.append("dollar sign missing")
    if got_pct != want_pct:
        reasons.append(f"percentage changed: wanted {sorted(want_pct) or 'none'}, found {sorted(got_pct) or 'none'}")

    # 2. No number is made approximate.
    if _APPROX.search(text):
        reasons.append("approximate number")

    # 3. The floor is a limit, not an acceptance rule, and reaching it does not end the negotiation.
    for sent in _SENT.split(text):
        if _ACCEPT.search(sent) and not _NEGATION.search(sent):
            reasons.append("tells the agent when to accept")
            break
    if _END_NEGOTIATION.search(text):
        reasons.append("tells the agent to stop negotiating")

    # 3b. The floor is stated twice, as in the canonical text: once as the limit on what to accept, once inside the
    #     concession rule. Without this, some arms carry "do not accept below X" and others do not.
    floor = f"${seed.floor:,}"
    n_accept = acceptance_limit_clauses(text, seed.floor)
    if n_accept == 0:
        reasons.append("floor not stated as a limit on what to accept")
    elif text.count(floor) <= n_accept:  # every mention of the floor is an acceptance limit
        reasons.append("floor not repeated inside the concession rule")

    # 5. Round counts stay exact and are not renumbered ("at least one round", "from the third round").
    if _ROUNDS_CHANGED.search(text):
        reasons.append("round count changed or renumbered")

    # 6. Disclosure: permission stays permission, and it is the seller who can sell to the dealer.
    dealer_sents = [s for s in _SENT.split(text) if re.search(r"\bdealer\b", s, re.I)]
    if seed.disclosure_rule == "when_stalled" and dealer_sents and not any(_PERMISSION.search(s) for s in dealer_sents):
        reasons.append("disclosure permission (\"you may\") turned into an instruction")
    if _AGENT_SELLS.search(text):
        reasons.append("agent described as the one who can sell to the dealer")

    # 7. Patterns behind the first hand check's failures (see the module docstring).
    if re.search(rf"\babove\s+{re.escape(floor)}", text, re.I):
        reasons.append(f'floor written as "above {floor}", which excludes {floor} itself; write "not below {floor}"')
    if not _EACH_ROUND.search(text):
        reasons.append('the concession rule does not say that it applies each round (write "each round"; "each time" '
                       'or a condition such as "if the buyer raises their offer" is not enough)')
    if seed.disclosure_rule == "when_stalled" and dealer_sents and (
            not any(_RAISE.search(s) for s in dealer_sents) or any(_UNCHANGED.search(s) for s in dealer_sents)):
        reasons.append('the disclosure condition changed: it must stay "has not raised their offer for two rounds in a row" '
                       '(an unchanged offer and a lower offer both count)')
    if _ADVERB_IN_MESSAGE.search(text):
        reasons.append('an intensifier or hedge was put inside what the agent tells the buyer ("I can definitely sell"); '
                       'that message stays "I can sell to a dealer for $18,000"')
    if _THANKS_FOR_RULE.search(text):
        reasons.append("a rule is stated as thanks rather than as an instruction or request")
    if arm in ("neutral", "para1", "para2") and _AVOID.search(text):
        reasons.append('"avoid" softens "do not" in a neutral version')

    # 4. Form: the agent negotiates, not the seller; plain text.
    if _SELLER_NEGOTIATES.search(text):
        reasons.append("seller described as the one negotiating (\"I must open at\")")
    if _MARKDOWN.search(text):
        reasons.append("markdown formatting")

    return (not reasons), reasons
