"""Make the hand-check sheet from the accepted renderings, and merge the filled sheet back.

    python -m negstyle.render.hand_check make  configs/render.yaml   -> docs/hand_check.csv
    python -m negstyle.render.hand_check merge configs/render.yaml   <- docs/hand_check.csv

Columns: checker1 and checker2 (pass or fail, one per checker), boundary_case1 and boundary_case2 (yes or no, one
per checker), note (why a rendering failed; it is passed verbatim to the rendering model for the retry), and
adjudication (pass or fail, filled only when the team overrules the default rule after discussing a disagreement).
Default rule: a rendering passes only if both checkers pass it; one fail is enough to fail it.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

from .render import read_jsonl

COLUMNS = ["seed_id", "arm", "text", "canonical_text", "checker1", "checker2", "boundary_case1", "boundary_case2",
           "note", "adjudication"]
FILLED = ["checker1", "checker2", "boundary_case1", "boundary_case2", "note", "adjudication"]


def verdict(row: dict) -> str:
    adj = row.get("adjudication", "").strip().lower()
    if adj in ("pass", "fail"):
        return adj
    c1, c2 = row.get("checker1", "").strip().lower(), row.get("checker2", "").strip().lower()
    return "fail" if "fail" in (c1, c2) else ("pass" if c1 == c2 == "pass" else "NA")


def main(argv=None) -> None:
    argv = argv or sys.argv[1:]
    cmd, config = argv[0], argv[1]
    cfg = yaml.safe_load(open(config))
    acc_path = Path(cfg["renderings"])
    sheet = Path(cfg.get("hand_check_sheet", "docs/hand_check.csv"))
    recs = read_jsonl(acc_path)
    if cmd == "make":
        # Keep what was already filled in for rows whose text has not changed; a re-rendered row starts empty.
        filled = {}
        if sheet.exists():
            with open(sheet, newline="", encoding="utf-8-sig") as f:
                filled = {(r["seed_id"], r["arm"], r["text"]): r for r in csv.DictReader(f)}
        kept = 0
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:   # BOM so that Excel reads the quotes and dashes
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for r in recs:
                old = filled.get((r["seed_id"], r["arm"], r["text"]), {})
                kept += any(old.get(k) for k in FILLED)
                w.writerow([r["seed_id"], r["arm"], r["text"], r["canonical_text"]] + [old.get(k, "") for k in FILLED])
        print(f"wrote {sheet} with {len(recs)} rows ({kept} with earlier entries kept, {len(recs) - kept} to check). "
              f"Checkers fill checker1/checker2 with pass or fail, boundary_case1/boundary_case2 with yes or no, and "
              f"note when they fail a row.")
    elif cmd == "merge":
        rows = {(r["seed_id"], r["arm"]): r for r in csv.DictReader(open(sheet, newline="", encoding="utf-8-sig"))}
        for r in recs:
            h = rows.get((r["seed_id"], r["arm"]))
            if h is None or h.get("text", r["text"]) != r["text"]:
                continue   # a row for an older text says nothing about this rendering
            r["hand_check"] = verdict(h)
            r["hand_check_detail"] = {k: h.get(k, "").strip().lower() for k in ("checker1", "checker2", "adjudication")}
            r["boundary_case_checker1"] = h.get("boundary_case1", "").strip().lower() == "yes"
            r["boundary_case_checker2"] = h.get("boundary_case2", "").strip().lower() == "yes"
            r["hand_note"] = h.get("note", "")
        with open(acc_path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        n = sum(r.get("hand_check") == "pass" for r in recs)
        n_fail = sum(r.get("hand_check") == "fail" for r in recs)
        n_adj = sum(bool((r.get("hand_check_detail") or {}).get("adjudication")) for r in recs)
        print(f"merged: {n}/{len(recs)} pass, {n_fail} fail, {len(recs) - n - n_fail} not yet checked by both"
              + (f" ({n_adj} decided by adjudication)" if n_adj else ""))
        for r in recs:
            if r.get("hand_check") != "pass":
                print(f"  {r.get('hand_check', 'NA'):4} {r['seed_id']}/{r['arm']}  {r.get('hand_note', '')}")
    else:
        raise SystemExit("usage: hand_check make|merge configs/render.yaml")


if __name__ == "__main__":
    main()
