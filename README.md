# Same Strategy, Different Words

Code and data for "Same Strategy, Different Words: Instruction Style and the Behavior of LLM Negotiation Agents", the
final project of Team 33 in CSE 595 (Natural Language Processing), University of Michigan, Fall 2026.

Team: Yiwei Fan, Naima Samreen Ali, Mohammed Almakrami, Dennis Yang.

## What the study does

**The negotiation.** An LLM seller (Qwen3-8B, with reasoning on and off) sells a used car to a scripted buyer that
reads only prices.

**What varies.** The seller's instruction fixes a strategy: opening ask, floor, concession rule and disclosure rule.
Only the wording changes, in six versions:

- neutral;
- two neutral paraphrases;
- polite;
- hedged;
- emphatic.

**Design.** 10 strategies × 6 wordings × 3 buyer schedules × 10 repetitions = 1,800 negotiations per reasoning mode.

**How effects are judged.** The two paraphrases set a noise floor; a style effect counts only if it exceeds that floor.

**Where a difference arises.** Three instruments address this:

- an interpretation probe;
- a contrast between reasoning on and off;
- coding of the seller's reasoning traces.

## Layout

| Path | Contents |
|---|---|
| `src/negstyle/` | `env.py` (12-round protocol), `buyers.py` (scripted buyer with fast, linear and slow concession schedules), `seeds.py`, `prompts.py` (every prompt), `agents.py` (LLM seller through an OpenAI-compatible API, and a rule-based seller), `runner.py` |
| `src/negstyle/render/` | Rendering the instructions in each wording, and the validation checks |
| `src/negstyle/analysis/` | `full_analysis.py` (every analysis in the plan), `probe.py`, `trace_code.py` |
| `configs/` | Run configs. `pilot_qwen3_8b_{on,off}.yaml` hold the full design (10 repetitions); they kept the pilot's name, so the pilot runs became repetitions 0 to 2. |
| `scripts/` | Slurm scripts, `make_full_figures.py`. |
| `data/` | The 10 strategies, the 60 validated instructions, every negotiation, the probe answers, the trace codes, and a rule-based reference |
| `docs/analysis_plan.md` | The analysis plan, fixed before the full runs |
| `docs/hand_check.csv` | The two-person hand check of every instruction |
| `tests/` | pytest suite |

The Slurm scripts serve a model with vLLM inside a job:

- `serve_and_run.slurm` runs one config against the served model.
- `render_job.slurm` renders the instructions.
- `trace_job.slurm` codes the reasoning traces.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Reproduce the analysis from the released data

```bash
gunzip -k data/transcripts/qwen3-8b/on/pilot.jsonl.gz data/transcripts/qwen3-8b/off/pilot.jsonl.gz \
  data/probes/*.jsonl.gz data/traces/*.jsonl.gz
python -m negstyle.analysis.full_analysis --on data/transcripts/qwen3-8b/on/pilot.jsonl \
  --off data/transcripts/qwen3-8b/off/pilot.jsonl --probe-on data/probes/qwen3-8b_on.jsonl \
  --probe-off data/probes/qwen3-8b_off.jsonl --traces data/traces/qwen3-8b_on.jsonl \
  --rule data/transcripts/rule/baseline.jsonl --out results/full
python3 scripts/make_full_figures.py      # needs matplotlib
```

Each table is written to `results/full/` as a CSV, and `summary.txt` prints them all. Random seeds are fixed, so the
numbers reproduce exactly.

## Run the experiments

**Requirements.** A GPU (we used one NVIDIA A40) and vLLM; the version is pinned in `scripts/setup_greatlakes.sh`.

**Account and partition.** The `#SBATCH` account and partition lines are those of our course allocation. Change them
for another cluster.

**Negotiations and probe.** On a Slurm cluster:

```bash
PROBE_REPS=5 sbatch scripts/serve_and_run.slurm configs/pilot_qwen3_8b_on.yaml    # negotiations and probe
PROBE_REPS=5 sbatch scripts/serve_and_run.slurm configs/pilot_qwen3_8b_off.yaml
sbatch scripts/trace_job.slurm                                                     # trace coding
```

Every step resumes where it stopped if the job is resubmitted.

**Rendering.** Rendering and validating the instructions uses `scripts/render_job.slurm` with `configs/render.yaml`.
It needs the packages in `requirements-validate.txt`.

## Data

| File | Contents |
|---|---|
| `data/seeds/seeds.yaml` | The 10 strategies |
| `data/renderings/renderings.jsonl` | The 60 instructions with their validation results and hand-check verdicts |
| `data/transcripts/qwen3-8b/{on,off}/pilot.jsonl.gz` | One line per negotiation: identifiers, the instruction, every turn (message, parsed action and price, reasoning text, token usage) and the outcome |
| `data/probes/qwen3-8b_{on,off}.jsonl.gz` | Interpretation probe answers |
| `data/traces/qwen3-8b_on.jsonl.gz` | Trace codes, one line per coded seller turn; the coverage is described in the report |
| `data/transcripts/rule/baseline.jsonl` | A scripted seller that executes each strategy literally |

## Acknowledgments

- **Negotiation protocol and seller template:** Imas, Lee and Misra (2025), Appendix A.
- **Models:**
  - Qwen3-8B is the seller.
  - Qwen3-32B-AWQ does the rendering, the parameter extraction and the trace coding.
  - Both were served with vLLM.
- **Entailment check:** roberta-large-mnli.
- **Politeness features:** after Danescu-Niculescu-Mizil et al. (2013), through ConvoKit.
- **Computing:** the University of Michigan Great Lakes cluster.
