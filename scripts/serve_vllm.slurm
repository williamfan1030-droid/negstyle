#!/bin/bash
# Serve a model for interactive use (rendering, validation, probes, trace coding) and write its address to
# logs/vllm-<jobid>.addr. From a login node: export RENDER_BASE_URL=http://$(cat logs/vllm-<jobid>.addr)/v1
#
#   MODEL=Qwen/Qwen3-32B sbatch --account=<acct> --gpus=2 scripts/serve_vllm.slurm
#SBATCH --job-name=vllm-serve
#SBATCH --account=cse595f26_class   # course account; coursework only
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00              # course account limit: 4 hours per job
#SBATCH --output=logs/%x-%j.out
set -eo pipefail   # (no -u: Lmod and venv scripts reference unset variables)
MODEL=${MODEL:-Qwen/Qwen3-8B}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 10000))}
TP=${TP:-${SLURM_GPUS_ON_NODE:-1}}
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
source scripts/env_greatlakes.sh
echo "$(hostname):${PORT}" > "logs/vllm-${SLURM_JOB_ID}.addr"
exec vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --reasoning-parser qwen3 --tensor-parallel-size "$TP" \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-prefix-caching --max-num-seqs 64
