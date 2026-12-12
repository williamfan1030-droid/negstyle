#!/bin/bash
# Serve the rendering model (Qwen3-32B) and run render -> validate rounds until 60/60 or max_attempts per pair.
#
#   sbatch scripts/render_job.slurm
#
# Default: Qwen's official AWQ (4-bit) checkpoint on one A40, about 19 GB of weights. The class account caps
# each student at one GPU (GrpTRES gres/gpu=1, checked 2026-11-16), so bf16 on 2 A40s cannot be scheduled.
# With a multi-GPU account: WEIGHTS=Qwen/Qwen3-32B sbatch --gpus=2 scripts/render_job.slurm
# The server always answers under the name in configs/render.yaml (`model`), whatever weights are loaded.
#SBATCH --job-name=negstyle-render
#SBATCH --account=cse595f26_class   # course account; coursework only
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail   # (no -u: Lmod and venv scripts reference unset variables)
CONFIG=${CONFIG:-configs/render.yaml}
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source scripts/env_greatlakes.sh
SERVED=$(python -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['model'])" "$CONFIG")
WEIGHTS=${WEIGHTS:-Qwen/Qwen3-32B-AWQ}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 10000))}
TP=${TP:-${SLURM_GPUS_ON_NODE:-1}}
export RENDER_BASE_URL="http://127.0.0.1:${PORT}/v1"
export RENDER_WEIGHTS="$WEIGHTS"   # recorded in each candidate: the quantized checkpoint is not the same model as bf16
export NLI_DEVICE=cpu              # the GPUs are full; roberta-large-mnli on 60 pairs is fine on CPU

vllm serve "$WEIGHTS" --served-model-name "$SERVED" --port "$PORT" --reasoning-parser qwen3 \
  --tensor-parallel-size "$TP" --max-model-len 8192 --gpu-memory-utilization 0.92 \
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

# Neutral first (the other arms are judged relative to it), then everything, eight rounds.
python -m negstyle.render.render "$CONFIG" --only neutral
python -m negstyle.render.validate "$CONFIG"
for round in 1 2 3 4 5 6 7 8; do
  echo "=== render/validate round $round ==="
  python -m negstyle.render.render "$CONFIG"
  python -m negstyle.render.validate "$CONFIG"
done
python -m negstyle.render.hand_check make "$CONFIG"
echo "render job finished; see the 'accepted N/60' line above and data/renderings/validated.jsonl for failures"
