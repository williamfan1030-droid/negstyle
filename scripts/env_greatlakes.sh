# Sourced by setup_greatlakes.sh and by every Slurm script (run sbatch from the top of the repo).
# Same layout as the HW3 setup that already ran on Great Lakes: python module, venv in home, vLLM sampler flag.
module load python/3.11.5
export VENV=${VENV:-$HOME/venvs/negstyle}   # in home: the course does not allow environments in course scratch
export HF_HOME=${HF_HOME:-${SCRATCH_ROOT:-$HOME}/hf_cache}   # model weights; set SCRATCH_ROOT in ~/.bashrc to use scratch
export VLLM_USE_FLASHINFER_SAMPLER=0   # vLLM's FlashInfer sampler JIT-compiles and needs nvcc, absent on compute nodes
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" logs
if [ -z "${NEGSTYLE_NO_VENV:-}" ]; then
  source "$VENV/bin/activate"   # fails loudly if setup_greatlakes.sh has not been run
fi
