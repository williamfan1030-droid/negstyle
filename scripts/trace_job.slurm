#!/bin/bash
# RQ2 trace coding: serve the tool model (Qwen3-32B, AWQ 4-bit) and code every seller turn's reasoning in the
# reasoning-on transcripts. Resumes on resubmit. Submit after the negotiation jobs, e.g.
#
#   sbatch --dependency=afterany:<last negotiation job id> scripts/trace_job.slurm
#
# Output: data/traces/qwen3-8b_on.jsonl (one line per seller turn; see src/negstyle/analysis/trace_code.py).
#SBATCH --job-name=negstyle-trace
#SBATCH --account=cse595f26_class   # course account; coursework only
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail   # (no -u: Lmod and venv scripts reference unset variables)
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source scripts/env_greatlakes.sh
SERVED=${SERVED:-Qwen/Qwen3-32B}
WEIGHTS=${WEIGHTS:-Qwen/Qwen3-32B-AWQ}
TRANSCRIPTS=${TRANSCRIPTS:-data/transcripts/qwen3-8b/on/pilot.jsonl}
OUT=${OUT:-data/traces/qwen3-8b_on.jsonl}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 10000))}
export TRACE_BASE_URL="http://127.0.0.1:${PORT}/v1"

# The longest reasoning is about 8,000 tokens (kept to its last 30,000 characters) plus up to 3,000 for the answer.
vllm serve "$WEIGHTS" --served-model-name "$SERVED" --port "$PORT" --reasoning-parser qwen3 \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-prefix-caching --max-num-seqs 32 \
  > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
UP=0
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then echo "vLLM up after $((i * 10))s"; UP=1; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died; see logs/vllm-${SLURM_JOB_ID}.log"; exit 1; fi
  sleep 10
done
[ "$UP" = 1 ] || { echo "vLLM not healthy after 40 min"; exit 1; }

python -m negstyle.analysis.trace_code "$TRANSCRIPTS" --out "$OUT" --model "$SERVED" --workers 32
echo "trace job finished"
