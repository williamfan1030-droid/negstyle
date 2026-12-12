"""Generate candidate renderings for every (seed, arm) pair that does not yet have an accepted rendering.

    python -m negstyle.render.render configs/render.yaml            # calls the rendering model
    python -m negstyle.render.render configs/render.yaml --dry-run  # prints the prompts only

Appends to data/renderings/candidates.jsonl. Run validate.py afterwards; re-run this script to fill the gaps
it reports (up to `max_attempts` per pair).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml

from ..clients import make_client, message_text, no_think_body
from ..prompts import ARMS, render_messages
from ..seeds import load_seeds


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", help="restrict to these arms")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    seeds = load_seeds(cfg["seeds"])
    cand_path = Path(cfg["candidates"])
    acc_path = Path(cfg["renderings"])
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    max_attempts = int(cfg.get("max_attempts", 3))

    candidates = read_jsonl(cand_path)
    accepted = {(r["seed_id"], r["arm"]) for r in read_jsonl(acc_path)}
    attempts = {}
    for r in candidates:
        attempts[(r["seed_id"], r["arm"])] = max(attempts.get((r["seed_id"], r["arm"]), 0), r["attempt"])
    accepted_text = {(r["seed_id"], r["arm"]): r["text"] for r in read_jsonl(acc_path)}

    # Why the latest attempt of each pair was rejected (empty if it has not been validated yet).
    spelled_out = {
        "floor not repeated inside the concession rule":
            "the concession rule did not say that the price must not go below the floor, with the dollar amount",
        "floor not stated as a limit on what to accept":
            "it did not say that the agent must not accept any price below the floor, with the dollar amount",
    }
    last_rejection: dict[tuple[str, str], tuple[int, str]] = {}
    # A human checker's note is kept for every later attempt of the pair, not only the next one: the automatic
    # checks do not catch everything a checker objected to (an added condition such as "until they agree").
    human_note: dict[tuple[str, str], tuple[int, str]] = {}
    for v in read_jsonl(Path(cfg.get("validated", "data/renderings/validated.jsonl"))):
        key = (v["seed_id"], v["arm"])
        if v.get("hand_check") == "fail" and v["attempt"] >= human_note.get(key, (0, ""))[0]:
            human_note[key] = (v["attempt"], "a human checker rejected it" + (f": {v['hand_note']}" if v.get("hand_note") else ""))
        if (v.get("auto_pass") and v.get("hand_check") != "fail") or v["attempt"] < last_rejection.get(key, (0, ""))[0]:
            continue
        why = list(v.get("content_reasons") or []) + [r for r in (v.get("style_reasons") or []) if "not yet accepted" not in r]
        why += list(v.get("extract_reasons") or [])
        if v.get("nli_mutual") is False:
            why.append("its meaning differs from the item list")
        last_rejection[key] = (v["attempt"], "; ".join(spelled_out.get(w, w) for w in why))

    arms = args.only or cfg.get("arms", ARMS)
    todo = []
    for s in seeds:
        for arm in arms:
            key = (s.id, arm)
            if key in accepted:
                continue
            if attempts.get(key, 0) >= max_attempts:
                print(f"[give up] {s.id}/{arm}: {max_attempts} attempts used", file=sys.stderr)
                continue
            # paraphrases should differ from the accepted neutral rendering (and para2 from para1)
            avoid = None
            if arm == "para1":
                avoid = accepted_text.get((s.id, "neutral"))
            elif arm == "para2":
                avoid = " / ".join(t for t in [accepted_text.get((s.id, "neutral")), accepted_text.get((s.id, "para1"))] if t)
            if arm in ("para1", "para2") and not avoid:
                print(f"[defer] {s.id}/{arm}: accept the neutral rendering first", file=sys.stderr)
                continue
            parts = [last_rejection.get(key, (0, ""))[1], human_note.get(key, (0, ""))[1]]
            feedback = "; ".join(p for p in parts if p) if cfg.get("retry_feedback", True) else ""
            todo.append((s, arm, attempts.get(key, 0) + 1, avoid, feedback or None))
    print(f"{len(todo)} candidates to generate")

    if args.dry_run:
        for s, arm, att, avoid, feedback in todo[:3]:
            print(f"\n=== {s.id} / {arm} / attempt {att} ===")
            for m in render_messages(s.parameter_block(), arm, avoid, feedback):
                print(f"[{m['role']}]\n{m['content']}\n")
        return

    client = make_client(cfg, "RENDER_BASE_URL", timeout=300)
    samp = cfg.get("sampling", {"temperature": 0.8, "top_p": 0.95, "max_tokens": 400})
    extra = no_think_body(cfg.get("provider", "vllm"))
    extra.update(cfg.get("extra_body", {}))
    with open(cand_path, "a") as fout:
        for s, arm, att, avoid, feedback in todo:
            msgs = render_messages(s.parameter_block(), arm, avoid, feedback)
            sampling_seed = int(hashlib.sha256(f"{s.id}|{arm}|{att}".encode()).hexdigest()[:8], 16)
            resp = client.chat.completions.create(model=cfg["model"], messages=msgs, seed=sampling_seed,
                                                  extra_body=extra, **samp)
            text = message_text(resp).strip('"').strip()
            rec = {"seed_id": s.id, "arm": arm, "attempt": att, "text": text,
                   "render_model": os.environ.get("RENDER_WEIGHTS") or cfg["model"],
                   "sampling_seed": sampling_seed, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "feedback": feedback}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            print(f"{s.id}/{arm}#{att}: {text[:90]}...")


if __name__ == "__main__":
    main()
