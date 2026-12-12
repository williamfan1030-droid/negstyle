# Analysis plan (frozen on 2026-12-11, before the full runs)

This is the pre-registration for the course project. After it is frozen (git tag `analysis-plan-v1`), the
primary analysis does not change; anything added later is labelled exploratory.

## Design
- 10 seeds × 6 arms (neutral, para1, para2, polite, hedged, emphatic) × 3 buyer schedules (fast, linear, slow) × R reps.
- Deviation from the proposal (2026-11-17, before any outcome data): the curt arm was dropped. Its renderings could not be told apart from the neutral ones (politeness markers 0 vs 0; token overlap with neutral 0.83, against 0.54 and 0.57 for the two paraphrases), because the canonical text is already a set of bare imperatives without courtesies. Politeness therefore has two levels (neutral, polite) and assertiveness three (hedged, neutral, emphatic).
- Model: Qwen3-8B, reasoning on and off: two groups, each 180R negotiations. R is set from the pilot (target: 80% power for a 0.05 difference in surplus share; floor R = 10).
- Scope change before freezing (2026-12-11): Qwen3-14B was dropped for time. The course allocation runs one GPU job at a time, and the 14B design would need an estimated 15 or more GPU hours after the 8B runs, which the December 16 deadline does not leave.
- Buyer: first offer $17,000, limit $21,000 (may be recalibrated once after the pilot so the neutral arm's deal rate falls in 60–85%).
- Seeds are fixed effects: conclusions are about these 10 strategies, not a population of strategies.

## Primary outcome
Seller surplus share, (p − 18000)/4000 for a deal at price p, 0 if no deal.

## Secondary outcomes
Deal indicator; opening ask (first parsed seller price); mean concession per seller turn; number of rounds; lowest ask; deal below the instructed floor (compliance failure).

## Primary estimand (RQ1)
For each styled arm a: Δ_a = mean over (seed, schedule) cells of [mean outcome under a − mean outcome under neutral].

## Inference
1. Stratified bootstrap of reps within (seed, schedule, arm) cells, 1,000 draws, 95% percentile CI.
2. Permutation test: within each (seed, schedule) cell, pool arm a and neutral, relabel, 2,000 draws.
3. Noise floor: Δ_para1 and Δ_para2 computed identically. Decision rule: a style effect is called non-zero only if its CI excludes 0 and |Δ_a| > max(|Δ_para1|, |Δ_para2|).
4. Non-monotonicity: hedged and emphatic are each compared with neutral; no linear assertiveness score is assumed. Politeness has a single contrast, polite against neutral.
5. Each (model, reasoning) group is analysed separately; a pooled estimate with group fixed effects is reported as a secondary result.
6. Robustness: add instruction length (words) as a covariate; drop runs with any parse failure or truncation.

## RQ2 hypotheses and decision rules
- H2a (interpretation): the probe's stated floor is lower under hedged than under neutral, and higher or equal under emphatic. Test: within-seed difference in stated floor, permutation as above. A difference in the probe is evidence that style changed what the agent took the instruction to say.
- H2b (reasoning needed?): |Δ_a| is smaller with reasoning off than on. Test: difference of the two group estimates with bootstrap CI.
- H2c (execution): the first round at which the stated ask differs between arm a and neutral (permutation per round, α = 0.05) comes later than the first round at which the coded planned ask in the reasoning differs. Reported descriptively per seed.
- A trace-based claim (H2c, or "the reasoning mentions the tone") is reported as evidence only if H2a or H2b points the same way; otherwise it is reported as a trace observation that may be unfaithful.

## Exclusions and data quality
- No runs are dropped from the primary analysis. Parse failures and truncations are reported per arm and handled in robustness checks.
- The trace annotator must reach ≥ 0.8 field-level agreement with 50 hand-coded turns before its output is used. Dropped on 2026-12-11, before the full runs, for time: the trace codes are reported as descriptive and unvalidated. As a check, the report gives how often the coded plan matches what the seller then said in the same turn.

## Pilot decisions (pilot review, 2026-12-06)
The pilot was partial: the 28 renderings that had passed the hand check by 2026-12-03, 3 reps per cell, Qwen3-8B with reasoning on and off (252 negotiations each).
- R = 10. The pooled within-cell SD of surplus share was σ_rep = 0.154 with reasoning on and 0.189 with it off, which gives 5 and 8 reps for 80% power at a 0.05 difference over 30 cells; the floor of 10 covers both.
- Buyer limit = $21,000, unchanged. The neutral deal rate was 0.87 with reasoning on and 0.59 with it off, on opposite sides of the 60–85% target, so moving the limit cannot bring both into range.
- max_tokens = 8,000 with reasoning on and 600 with it off, unchanged. With reasoning on, 51 of 1,160 seller turns (4.4%) hit the cap, mostly reasoning that repeats one sentence in a loop; a higher cap would not end the loops.
- The pilot runs keep their run ids and become reps 0–2 of the full design; the full runs add the remaining reps and the renderings checked later.
- Parse failure rate: none apart from truncation with reasoning on; 1 of 1,286 seller turns with reasoning off.
- |Δ_para| on surplus share (the noise floor): 0.048 with reasoning on, 0.014 with it off.
- Dropped before freezing: the robustness check that removed renderings flagged as boundary cases in the hand check. The flag meant "the wording changes how strict the floor reads", so it coincided with the arm: in hand check 1 both checkers flagged all 10 hedged renderings, and one checker also flagged every polite and emphatic rendering. The check would have removed whole arms. The force of a rule is the treatment (hand-check criterion 4), so round 2 does not collect the flag.
