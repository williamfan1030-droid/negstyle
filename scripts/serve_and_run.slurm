#!/bin/bash
# Start a vLLM server inside the job, wait until it is healthy, run one runner config against it, then exit.
#
#   sbatch --account=<course_account> --time=01:00:00 scripts/serve_and_run.slurm configs/smoke_qwen3_8b_on.yaml
#   sbatch --account=<course_account> scripts/serve_and_run.slurm configs/pilot_qwen3_8b_on.yaml
#   sbatch --account=<course_account> scripts/serve_and_run.slurm configs/pilot_qwen3_14b_on.yaml
#
# The model is read from the config. Find your account with `my_accounts` on a login node.
# Partition notes (check `sinfo` and the ARC docs): spgpu = A40 48GB. Qwen3-8B and Qwen3-14B in bf16 fit on
# one A40 with --max-model-len 16384.
#SBATCH --job-name=negstyle
#SBATCH --account=cse595f26_class   # course account; coursework only
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00              # course account limit: 4 hours per job; the runner resumes on resubmit
#SBATCH --output=logs/%x-%j.out
set -eo pipefail   # (no -u: Lmod and venv scripts reference unset variables)
CONFIG=${1:?usage: serve_and_run.slurm CONFIG_YAML}
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source scripts/env_greatlakes.sh   # python module, venv, HF_HOME; before any python call
MODEL=${MODEL:-$(python -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['model'])" "$CONFIG")}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 10000))}
MAX_LEN=${MAX_LEN:-16384}   # prompt (under 1,000 tokens) + max_tokens 8000 must fit
export VLLM_BASE_URL="http://127.0.0.1:${PORT}/v1"

vllm serve "$MODEL" --port "$PORT" --reasoning-parser qwen3 --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization 0.92 --enable-prefix-caching --max-num-seqs 64 \
  > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM ($MODEL) on port $PORT ..."
UP=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then echo "vLLM up after $((i * 10))s"; UP=1; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died; see logs/vllm-${SLURM_JOB_ID}.log"; exit 1; fi
  sleep 10
done
[ "$UP" = 1 ] || { echo "vLLM not healthy after 30 min; see logs/vllm-${SLURM_JOB_ID}.log"; exit 1; }
curl -s "http://127.0.0.1:${PORT}/v1/models" | head -c 400; echo

# Optional: the RQ2 interpretation probe on the same server, PROBE_REPS calls per rendering. It runs first because it
# is short; a failure does not stop the negotiations. Both steps resume if the job is resubmitted.
#   PROBE_REPS=5 sbatch scripts/serve_and_run.slurm configs/pilot_qwen3_8b_on.yaml
if [ -n "${PROBE_REPS:-}" ]; then
  REASONING=$(python -c "import yaml,sys;print('on' if yaml.safe_load(open(sys.argv[1])).get('reasoning', True) else 'off')" "$CONFIG")
  timeout 45m python -m negstyle.analysis.probe --model "$MODEL" --reasoning "$REASONING" --reps "$PROBE_REPS" \
    || echo "probe failed or timed out (see above); continuing with the negotiations"
fi

python -m negstyle.runner "$CONFIG" ${RUNNER_ARGS:-}
echo "runner finished"
