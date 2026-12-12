"""Experiment runner: config-driven, resumable, writes one JSON line per negotiation.

Usage:
    python -m negstyle.runner configs/smoke_rule.yaml
    python -m negstyle.runner configs/pilot_qwen3_8b_on.yaml --limit 20

Config keys (see configs/*.yaml): name, seller (llm|rule), model, base_url, api_key, reasoning, sampling,
seeds, renderings (null -> canonical text), arms, schedules, reps, buyer, out, workers, require_hand_check
(stop unless every rendering in the design has hand_check == "pass").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from .agents import LLMSeller, RuleSeller, SamplingConfig
from .clients import TOOL_ONLY, make_client
from .buyers import ScriptedBuyer
from .env import run_negotiation
from .prompts import ARMS, seller_system_prompt
from .render.content import content_checks
from .seeds import load_seeds


def load_renderings(path: str | None) -> dict[tuple[str, str], dict]:
    """Return {(seed_id, arm): record} from renderings.jsonl."""
    out: dict[tuple[str, str], dict] = {}
    if path is None:
        return out
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["seed_id"], r["arm"])] = r
    return out


def stable_seed(run_id: str) -> int:
    return int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16)


def usable(rec: dict, seed) -> tuple[bool, str]:
    """A rendering may enter a run only if it passed the hand check and still passes the current content checks."""
    if rec.get("hand_check") != "pass":
        return False, f"hand_check: {rec.get('hand_check', 'NA')}"
    ok, why = content_checks(rec["text"], seed, rec["arm"])
    return ok, "" if ok else "content check: " + "; ".join(why)


def build_jobs(cfg: dict, skip_unchecked: bool = False) -> list[dict]:
    """skip_unchecked: run only the renderings that are usable now and list the others, instead of stopping. Used for a
    partial pilot while some renderings are still being re-rendered or hand-checked; the run ids of the partial run
    are the same as in the full design, so a later full run of the same config only adds the missing ones."""
    seeds = load_seeds(cfg["seeds"])
    if cfg.get("seed_ids"):
        seeds = [s for s in seeds if s.id in set(cfg["seed_ids"])]
    renderings = load_renderings(cfg.get("renderings"))
    arms = cfg.get("arms") or (ARMS if cfg.get("renderings") else ["canonical"])
    jobs = []
    unchecked = []
    checked_mode = bool(cfg.get("require_hand_check")) or skip_unchecked
    for s in seeds:
        for arm in arms:
            if arm == "canonical":
                instruction = s.canonical_text()
            else:
                rec = renderings.get((s.id, arm))
                if rec is None:
                    if checked_mode:
                        unchecked.append(f"{s.id}/{arm} (no rendering)")
                    else:
                        print(f"[warn] no rendering for {s.id}/{arm}; skipped", file=sys.stderr)
                    continue
                if checked_mode:
                    ok, why = usable(rec, s)
                    if not ok:
                        unchecked.append(f"{s.id}/{arm} ({why})")
                        if skip_unchecked:
                            continue
                instruction = rec["text"]
            for sched in cfg["schedules"]:
                for rep in range(int(cfg["reps"])):
                    run_id = f"{cfg['name']}|{s.id}|{arm}|{sched}|{rep}"
                    jobs.append({"run_id": run_id, "seed": s, "arm": arm, "schedule": sched, "rep": rep,
                                 "instruction": instruction})
    if unchecked and skip_unchecked:
        print(f"[skip-unchecked] {len(unchecked)} renderings left out of this run: " + ", ".join(unchecked), file=sys.stderr)
    elif unchecked:
        sys.exit(f"require_hand_check is set and {len(unchecked)} renderings have not passed the hand check:\n  "
                 + ", ".join(unchecked) + "\nFill docs/hand_check.csv, run `python -m negstyle.render.hand_check merge "
                 "configs/render.yaml`, and upload data/renderings/ again. To run only the usable ones now, add "
                 "--skip-unchecked.")
    return jobs


def make_seller(cfg: dict, job: dict, client):
    system_prompt = seller_system_prompt(job["instruction"])
    if cfg.get("seller", "llm") == "rule":
        import random
        return RuleSeller(job["seed"], noise=float(cfg.get("rule_noise", 0.0)),
                          rng=random.Random(stable_seed(job["run_id"]))), system_prompt
    samp = cfg.get("sampling")
    sampling = SamplingConfig(**samp) if samp else SamplingConfig.qwen3_default(bool(cfg.get("reasoning", True)))
    seller = LLMSeller(client=client, model=cfg["model"], system_prompt=system_prompt,
                       reasoning=bool(cfg.get("reasoning", True)), sampling=sampling,
                       seed=stable_seed(job["run_id"]), extra_body=cfg.get("extra_body", {}),
                       provider=cfg.get("provider", "vllm"))
    return seller, system_prompt


def run_job(cfg: dict, job: dict, client) -> dict:
    seller, system_prompt = make_seller(cfg, job, client)
    bcfg = cfg.get("buyer", {})
    buyer = ScriptedBuyer(schedule=job["schedule"], **{k: v for k, v in bcfg.items() if k in {"first_offer", "limit", "rounding", "k"}})
    t0 = time.time()
    turns, outcome = run_negotiation(seller, buyer)
    return {
        "run_id": job["run_id"],
        "config_name": cfg["name"],
        "model": cfg.get("model", "rule"),
        "seller": cfg.get("seller", "llm"),
        "reasoning": bool(cfg.get("reasoning", True)),
        "seed_id": job["seed"].id,
        "seed": job["seed"].to_dict(),
        "arm": job["arm"],
        "schedule": job["schedule"],
        "rep": job["rep"],
        "buyer": {"first_offer": buyer.first_offer, "limit": buyer.limit, "beta": buyer.beta,
                  "offers": buyer.schedule_offers()},
        "instruction": job["instruction"],
        "system_prompt_sha": hashlib.sha256(system_prompt.encode()).hexdigest()[:12],
        "sampling_seed": stable_seed(job["run_id"]),
        "turns": [t.to_dict() for t in turns],
        "outcome": outcome.to_dict(),
        "wall_s": round(time.time() - t0, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def existing_runs(path: Path) -> dict[str, str | None]:
    """{run_id: instruction text it was run with} for the records already in the output file."""
    done: dict[str, str | None] = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["run_id"]] = r.get("instruction")
                except Exception:
                    continue
    return done


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=None, help="run at most this many new negotiations")
    ap.add_argument("--out", default=None, help="override output path")
    ap.add_argument("--skip-unchecked", action="store_true",
                    help="run only renderings that passed the hand check and the current content checks; list the rest")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out = Path(args.out or cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)

    client = None
    if cfg.get("seller", "llm") == "llm":
        if cfg.get("provider", "vllm") in TOOL_ONLY:
            print(f"[warn] provider {cfg['provider']} does not expose reasoning; fine for RQ1 outcomes only", file=sys.stderr)
        client = make_client(cfg, "VLLM_BASE_URL", timeout=float(cfg.get("timeout_s", 600)))

    jobs = build_jobs(cfg, skip_unchecked=args.skip_unchecked)
    done = existing_runs(out)
    # A run id does not contain the instruction text. If a rendering was replaced after some of its runs were made,
    # resuming would silently mix two texts under one id, so stop instead.
    changed = sorted({j["run_id"].rsplit("|", 2)[0] for j in jobs
                      if j["run_id"] in done and done[j["run_id"]] is not None and done[j["run_id"]] != j["instruction"]})
    if changed:
        sys.exit(f"{out} already holds runs made with a different instruction text for: " + ", ".join(changed)
                 + ". Use a new `name` and `out` in the config (or move the old file away) before running again.")
    todo = [j for j in jobs if j["run_id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(jobs)} jobs in design, {len(done)} already done, running {len(todo)} -> {out}")

    workers = int(cfg.get("workers", 1))
    n_ok = n_err = 0
    t0 = time.time()
    with open(out, "a") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, cfg, j, client): j for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                rec = fut.result()
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n_ok += 1
            except Exception as e:
                n_err += 1
                print(f"[error] {j['run_id']}: {e}", file=sys.stderr)
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_err} errors, {time.time() - t0:.0f}s elapsed", flush=True)
    print(f"finished: {n_ok} written, {n_err} errors")


if __name__ == "__main__":
    main()
