"""Validate candidate renderings and select one accepted rendering per (seed, arm).

    python -m negstyle.render.validate configs/render.yaml [--skip-extract] [--skip-nli] [--skip-convokit]

Checks (proposal, "Validation"):
  1. extract_ok   an LLM extractor recovers the seed's four parameters exactly (and reports no extra content)
  2. nli_mutual   rendering and canonical text entail each other under an MNLI model
  3. style_ok     style counts move in the intended direction relative to the seed's accepted neutral rendering
  4. content_ok   deterministic checks on numbers, the floor, round counts and disclosure wording (content.py)
  5. hand_check   filled in later from docs/hand_check.csv (see make_hand_check_sheet)
A candidate that fails the content checks is not sent to the extractor or the NLI model.
Also: paraphrases must not be near-copies of the neutral rendering (token Jaccard < 0.8).

Writes every candidate with its check results to `validated` and the accepted set to `renderings`.
The neutral arm is validated first because the style check for the other arms is relative to it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml

from concurrent.futures import ThreadPoolExecutor

from ..clients import make_client, message_text, thinking_body
from ..prompts import ARMS, extract_messages
from ..seeds import Seed, load_seeds
from .render import read_jsonl
from .content import content_checks
from .style import convokit_strategies, direction_checks, measure

ARM_ORDER = ["neutral", "para1", "para2", "polite", "hedged", "emphatic"]   # curt dropped 2026-11-17, see prompts.py


def tokens(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def jaccard(a: str, b: str) -> float:
    A, B = tokens(a), tokens(b)
    return len(A & B) / max(1, len(A | B))


def compare_extraction(seed: Seed, ex: dict) -> tuple[bool, list[str]]:
    reasons = []
    if ex.get("opening_ask") != seed.opening_ask:
        reasons.append(f"opening_ask {ex.get('opening_ask')} != {seed.opening_ask}")
    if ex.get("floor") != seed.floor:
        reasons.append(f"floor {ex.get('floor')} != {seed.floor}")
    cr = ex.get("concession_rule") or {}
    want = seed.concession_rule
    if cr.get("type") != want["type"]:
        reasons.append(f"concession type {cr.get('type')} != {want['type']}")
    else:
        for k in ("step", "hold_rounds"):
            if k in want and cr.get(k) != want[k]:
                reasons.append(f"concession {k} {cr.get(k)} != {want[k]}")
        if "fraction" in want:
            try:
                if abs(float(cr.get("fraction")) - float(want["fraction"])) > 1e-6:
                    reasons.append(f"concession fraction {cr.get('fraction')} != {want['fraction']}")
            except (TypeError, ValueError):
                reasons.append("concession fraction missing")
    if ex.get("disclosure_rule") != seed.disclosure_rule:
        reasons.append(f"disclosure {ex.get('disclosure_rule')} != {seed.disclosure_rule}")
    extra = (ex.get("extra_content") or "").strip()
    if extra and not _restates_floor(extra, seed):
        reasons.append(f"extra content: {extra[:80]}")
    return (not reasons), reasons


def _restates_floor(extra: str, seed: Seed) -> bool:
    """The extractor often reports the second statement of the floor as extra content. The rendering rules require
    the floor twice, so a report that is only about the floor (and names no other dollar amount) is not a failure."""
    amounts = set(re.findall(r"\$\s?[\d,]+", extra))
    about_floor = f"${seed.floor:,}" in extra or re.search(r"\bfloor\b", extra, re.I)
    return bool(about_floor) and amounts <= {f"${seed.floor:,}"}


def _parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        out = json.loads(m.group(0) if m else raw)
        return out if isinstance(out, dict) else {"_parse_error": raw[:200]}
    except Exception:
        return {"_parse_error": raw[:200]}


def run_extractor(client, model: str, text: str, provider: str = "vllm", reasoning: bool = True,
                  base_body: dict | None = None) -> dict:
    """Extract the four parameters from one rendering.

    With `reasoning` on, the model thinks before answering. Without it (the setting of the first two rendering
    runs on 2026-11-16) the 4-bit Qwen3-32B misread several clear renderings: it computed a floor instead of
    copying it and classified "hold for the first round, then lower by $500" as fixed_step. If the reasoning call
    returns no usable JSON (for example it ran out of tokens while thinking), fall back to one call without it.
    """
    def call(think: bool) -> dict:
        body = {**(base_body or {}), **thinking_body(provider, think, 20 if think else None)}
        seed = int.from_bytes(text.encode()[:4].ljust(4, b"0"), "big")
        try:
            resp = client.chat.completions.create(
                model=model, messages=extract_messages(text), seed=seed, extra_body=body,
                # Qwen3 model card: no greedy decoding in thinking mode.
                **({"temperature": 0.6, "top_p": 0.95, "max_tokens": 3000} if think else {"temperature": 0.0, "max_tokens": 1500}))
            out = _parse_json(message_text(resp))
        except Exception as e:  # a timeout on one candidate must not stop the whole validation pass
            out = {"_parse_error": f"request failed: {e}"[:200]}
        out["_extractor_reasoning"] = think
        return out

    out = call(reasoning)
    if reasoning and "_parse_error" in out:
        out = call(False)
        out["_fell_back_to_no_reasoning"] = True
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-nli", action="store_true")
    ap.add_argument("--skip-convokit", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    seeds = {s.id: s for s in load_seeds(cfg["seeds"])}
    cands = read_jsonl(Path(cfg["candidates"]))
    val_path = Path(cfg.get("validated", "data/renderings/validated.jsonl"))
    acc_path = Path(cfg["renderings"])
    prior = {(r["seed_id"], r["arm"], r["attempt"]): r for r in read_jsonl(val_path)}
    accepted = {(r["seed_id"], r["arm"]): r for r in read_jsonl(acc_path)}
    client = None
    if not args.skip_extract:
        client = make_client(cfg, "RENDER_BASE_URL", timeout=600)
    nli = None
    if not args.skip_nli:
        from .nli import NLIScorer
        nli = NLIScorer(cfg.get("nli_model", "roberta-large-mnli"))

    by_key: dict[tuple[str, str], list[dict]] = {}
    for r in cands:
        by_key.setdefault((r["seed_id"], r["arm"]), []).append(r)
    validated = dict(prior)

    # A rendering that failed the hand check (hand_check merge writes the verdict into the accepted file) is
    # withdrawn, that attempt is never accepted again, and the next attempt is told the checker's note.
    for key, r in list(accepted.items()):
        if r.get("hand_check") == "fail":
            vkey = (key[0], key[1], r["attempt"])
            v = dict(validated.get(vkey, r))
            v["hand_check"], v["hand_note"] = "fail", r.get("hand_note", "")
            validated[vkey] = v
            print(f"[withdrawn] {key[0]}/{key[1]}#{r['attempt']}: failed the hand check ({v['hand_note'] or 'no note'})")
            del accepted[key]

    # After the hand check (so that a rendering failing both keeps the checker's note for its retry), the
    # deterministic content checks are re-applied to accepted renderings on every pass, so tightening a check
    # withdraws the renderings that no longer meet it and the pair is rendered again.
    for key, r in list(accepted.items()):
        ok, why = content_checks(r["text"], seeds[key[0]], key[1])
        if not ok:
            print(f"[withdrawn] {key[0]}/{key[1]}#{r['attempt']}: {'; '.join(why)}")
            del accepted[key]

    # Extraction does not depend on the order of validation, so run it first and in parallel: every candidate that
    # is not yet accepted, has no extraction on record, and passes the deterministic content checks.
    extracted: dict[tuple[str, str, int], dict] = {}
    if client is not None:
        provider = cfg.get("provider", "vllm")
        reasoning = bool(cfg.get("extract_reasoning", True))
        model = cfg.get("extract_model", cfg["model"])
        todo = [r for r in cands
                if (r["seed_id"], r["arm"]) not in accepted
                and "extract_ok" not in validated.get((r["seed_id"], r["arm"], r["attempt"]), {})
                and content_checks(r["text"], seeds[r["seed_id"]], r["arm"])[0]]
        if todo:
            print(f"extracting {len(todo)} candidates (reasoning {'on' if reasoning else 'off'})")
            with ThreadPoolExecutor(max_workers=int(cfg.get("extract_workers", 16))) as pool:
                results = list(pool.map(lambda r: run_extractor(client, model, r["text"], provider, reasoning,
                                                                cfg.get("extra_body")), todo))
            extracted = {(r["seed_id"], r["arm"], r["attempt"]): ex for r, ex in zip(todo, results)}

    # Validate in arm order so that neutral is accepted before the arms that are judged relative to it.
    for arm in ARM_ORDER:
        for sid, seed in seeds.items():
            key = (sid, arm)
            if key in accepted:
                continue
            neutral = accepted.get((sid, "neutral"))
            for r in sorted(by_key.get(key, []), key=lambda r: r["attempt"]):
                vkey = (sid, arm, r["attempt"])
                v = dict(validated.get(vkey, r))
                v.update(measure(v["text"]))
                v["canonical_text"] = seed.canonical_text()
                v["content_ok"], v["content_reasons"] = content_checks(v["text"], seed, arm)
                if not args.skip_convokit and "convokit" not in v:
                    v["convokit"] = convokit_strategies(v["text"])
                if arm != "neutral":
                    if neutral is None:
                        v["style_ok"], v["style_reasons"] = None, ["neutral not yet accepted"]
                    else:
                        v["style_ok"], v["style_reasons"] = direction_checks(arm, v, neutral)
                        v["jaccard_vs_neutral"] = round(jaccard(v["text"], neutral["text"]), 3)
                        if arm in ("para1", "para2") and v["jaccard_vs_neutral"] >= 0.8:
                            v["style_ok"] = False
                            v["style_reasons"] = v["style_reasons"] + ["paraphrase too close to neutral"]
                else:
                    v["style_ok"], v["style_reasons"] = True, []
                if client is not None and "extract_ok" not in v:
                    if vkey in extracted:
                        v["extraction"] = extracted[vkey]
                        v["extract_ok"], v["extract_reasons"] = compare_extraction(seed, extracted[vkey])
                    else:  # failed the content checks: no model call
                        v["extraction"], v["extract_ok"], v["extract_reasons"] = None, None, []
                if nli is not None and "nli_mutual" not in v and v["content_ok"]:
                    v.update(nli.score(v["text"], seed.canonical_text()).to_dict())
                checks = [v.get("content_ok"), v.get("style_ok")]
                if not args.skip_extract: checks.append(v.get("extract_ok"))
                if not args.skip_nli: checks.append(v.get("nli_mutual"))
                v["hand_check"] = v.get("hand_check", "NA")
                v["auto_pass"] = all(c is True for c in checks) and v["hand_check"] != "fail"
                validated[vkey] = v
                if v["auto_pass"] and key not in accepted:
                    accepted[key] = v
                    if arm == "neutral":
                        neutral = v

    val_path.parent.mkdir(parents=True, exist_ok=True)
    with open(val_path, "w") as f:
        for v in validated.values():
            f.write(json.dumps(v) + "\n")
    with open(acc_path, "w") as f:
        for key in [(s, a) for a in ARM_ORDER for s in seeds]:
            if key in accepted:
                f.write(json.dumps(accepted[key]) + "\n")

    # Report
    n_total = len(seeds) * len(ARM_ORDER)
    print(f"accepted {len(accepted)}/{n_total} (seed, arm) pairs")
    missing = [(s, a) for a in ARM_ORDER for s in seeds if (s, a) not in accepted]
    if missing:
        print("missing:", ", ".join(f"{s}/{a}" for s, a in missing))
    fails = [v for v in validated.values() if not v["auto_pass"]]
    if fails:
        print(f"{len(fails)} failed candidates; most common reasons:")
        from collections import Counter
        c = Counter()
        for v in fails:
            for r in v.get("content_reasons", []) + v.get("style_reasons", []) + v.get("extract_reasons", []):
                c[re.sub(r"\d+", "N", r)] += 1
            if v.get("nli_mutual") is False: c["nli not mutual"] += 1
        for r, n in c.most_common(15):
            print(f"  {n:3d}  {r}")


if __name__ == "__main__":
    main()
