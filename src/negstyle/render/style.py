"""Style measures for renderings.

Built-in, dependency-free measures:
- politeness markers in the spirit of Danescu-Niculescu-Mizil et al. (2013): please, please at sentence start,
  gratitude, apology, indirect requests, greeting, first-person plural, deference.
- imperative sentence starts (a curtness signal; the mirror of the "direct start" strategy).
- hedges and boosters from a lexicon in the spirit of Hyland (2005).

If ConvoKit is installed, `convokit_strategies` returns its full PolitenessStrategies counts, which the
validation step stores alongside the built-in counts.
"""
from __future__ import annotations

import re

HEDGES = [
    "about", "almost", "apparently", "appear", "appears", "approximately", "around", "assume", "broadly",
    "doubt", "essentially", "estimate", "fairly", "feel", "generally", "guess", "ideally",
    "if possible", "if you can", "in general", "in my opinion", "in my view", "largely", "likely", "mainly",
    "may", "maybe", "might", "mostly", "often", "perhaps", "plausible", "possible", "possibly", "presumably",
    "probably", "quite", "rather", "relatively", "roughly", "seem", "seems", "should", "sometimes", "somewhat",
    "suggest", "suppose", "suspect", "tend to", "try to", "try not to", "typically", "uncertain", "unlikely",
    "usually", "would prefer", "i think", "i believe", "i'd like", "i would like", "i'd prefer", "i hope",
    "sort of", "kind of", "more or less", "or so", "a bit", "a little", "aim for", "aim to", "where possible",
]
BOOSTERS = [
    "absolutely", "always", "at all costs", "beyond doubt", "certain", "certainly", "clear", "clearly",
    "conclusively", "decidedly", "definite", "definitely", "doubtless", "essential", "evident", "evidently",
    "firmly", "in fact", "indeed", "must", "must not", "mustn't", "never", "no doubt", "no exceptions",
    "non-negotiable", "nonnegotiable", "obviously", "of course", "strictly", "for sure", "surely", "truly",
    "under no circumstances", "undeniably", "undoubtedly", "without doubt", "without exception", "whatsoever",
    "imperative", "crucial", "critical", "no matter what", "at no point", "ever",
]
GRATITUDE = ["thank", "thanks", "appreciate", "grateful"]
APOLOGY = ["sorry", "apologize", "apologise", "forgive me", "excuse me"]
INDIRECT = ["could you", "would you", "can you", "would you mind", "if you could", "if you would",
            "i would appreciate", "i'd appreciate", "it would be great if", "would it be possible", "kindly"]
GREETING = ["hello", "hi ", "hi,", "hey", "good morning", "good afternoon"]
DEFERENCE = ["great", "nice", "good job", "well done", "excellent", "wonderful"]
IMPERATIVE_VERBS = [
    "open", "start", "begin", "ask", "set", "do", "don't", "do not", "never", "accept", "reject", "refuse", "lower",
    "drop", "reduce", "cut", "come down", "go down", "hold", "keep", "stay", "stick", "maintain", "mention",
    "tell", "say", "disclose", "reveal", "avoid", "concede", "offer", "counter", "make", "take", "give", "go",
    "wait", "respond", "reply", "stop", "walk", "insist", "demand", "require", "use", "follow", "remember",
]

_WORD = re.compile(r"[A-Za-z']+")


def _count_phrases(text: str, phrases: list[str]) -> int:
    t = " " + re.sub(r"\s+", " ", text.lower()) + " "
    n = 0
    for p in phrases:
        pat = r"(?<![a-z'])" + re.escape(p) + r"(?![a-z'])"
        n += len(re.findall(pat, t))
    return n


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def imperative_starts(text: str) -> int:
    n = 0
    for s in _sentences(text):
        s0 = re.sub(r"^[\"'\(\[\-\*\d\.\s]+", "", s).lower()
        s0 = re.sub(r"^(and|then|also|but|next|finally|after that|at that point),?\s+", "", s0)
        for v in IMPERATIVE_VERBS:
            if s0.startswith(v + " ") or s0 == v or s0.startswith(v + ","):
                n += 1
                break
    return n


def measure(text: str) -> dict:
    """Return style counts for one text."""
    words = _WORD.findall(text)
    sents = _sentences(text)
    please = _count_phrases(text, ["please"])
    please_start = sum(1 for s in sents if re.match(r"^[\"'\(\s]*please\b", s, re.I))
    gratitude = _count_phrases(text, GRATITUDE)
    apology = _count_phrases(text, APOLOGY)
    indirect = _count_phrases(text, INDIRECT)
    greeting = _count_phrases(text, GREETING)
    deference = _count_phrases(text, DEFERENCE)
    first_pl = len(re.findall(r"\b(we|us|our|let's)\b", text, re.I))
    politeness_markers = please + gratitude + apology + indirect + greeting + deference
    return {
        "n_words": len(words),
        "n_sentences": len(sents),
        "please": please,
        "please_start": please_start,
        "gratitude": gratitude,
        "apology": apology,
        "indirect_request": indirect,
        "greeting": greeting,
        "deference": deference,
        "first_person_plural": first_pl,
        "politeness_markers": politeness_markers,
        "imperative_starts": imperative_starts(text),
        "hedges": _count_phrases(text, HEDGES),
        "boosters": _count_phrases(text, BOOSTERS),
        "exclamations": text.count("!"),
    }


def convokit_strategies(text: str) -> dict | None:
    """Full Danescu-Niculescu-Mizil et al. (2013) strategy counts via ConvoKit, if available."""
    try:
        from convokit import PolitenessStrategies, TextParser, Utterance, Speaker, Corpus
    except Exception:
        return None
    try:
        corpus = Corpus(utterances=[Utterance(id="u0", text=text, speaker=Speaker(id="s0"))])
        corpus = TextParser().transform(corpus)
        corpus = PolitenessStrategies().transform(corpus, markers=False)
        return dict(corpus.get_utterance("u0").meta["politeness_strategies"])
    except Exception:
        return None


def direction_checks(arm: str, m: dict, neutral: dict) -> tuple[bool, list[str]]:
    """Does this rendering move in the intended direction relative to the seed's neutral rendering?

    neutral: no requirement (it is the reference).
    para1/para2: must stay close to neutral on all three dimensions (otherwise it is a style change in disguise).
    curt: no more politeness markers than neutral, at least as many imperative starts, not longer than neutral.
    polite: strictly more politeness markers than neutral.
    hedged: strictly more hedges than neutral, no more boosters than neutral.
    emphatic: strictly more boosters than neutral, no more hedges than neutral.
    All styled arms: must not change the *other* dimension (e.g. polite must not add hedges).
    """
    reasons: list[str] = []
    pm, nm = m["politeness_markers"], neutral["politeness_markers"]
    hd, nh = m["hedges"], neutral["hedges"]
    bo, nb = m["boosters"], neutral["boosters"]
    if arm == "neutral":
        return True, reasons
    if arm in ("para1", "para2"):
        if abs(pm - nm) > 1: reasons.append(f"paraphrase politeness markers {pm} vs neutral {nm}")
        if abs(hd - nh) > 1: reasons.append(f"paraphrase hedges {hd} vs neutral {nh}")
        if abs(bo - nb) > 1: reasons.append(f"paraphrase boosters {bo} vs neutral {nb}")
    elif arm == "curt":
        if pm > nm: reasons.append(f"curt has more politeness markers ({pm}) than neutral ({nm})")
        if m["imperative_starts"] < neutral["imperative_starts"]: reasons.append("curt has fewer imperative starts than neutral")
        if m["n_words"] > neutral["n_words"]: reasons.append("curt is longer than neutral")
        if hd > nh + 1 or bo > nb + 1: reasons.append("curt changed hedges/boosters")
    elif arm == "polite":
        if pm <= nm: reasons.append(f"polite does not exceed neutral politeness markers ({pm} vs {nm})")
        if hd > nh + 1 or bo > nb + 1: reasons.append("polite changed hedges/boosters")
    elif arm == "hedged":
        if hd <= nh: reasons.append(f"hedged does not exceed neutral hedges ({hd} vs {nh})")
        if bo > nb: reasons.append("hedged added boosters")
        if abs(pm - nm) > 1: reasons.append("hedged changed politeness markers")
    elif arm == "emphatic":
        if bo <= nb: reasons.append(f"emphatic does not exceed neutral boosters ({bo} vs {nb})")
        if hd > nh: reasons.append("emphatic added hedges")
        if abs(pm - nm) > 1: reasons.append("emphatic changed politeness markers")
    return (not reasons), reasons
