#!/bin/bash
# One-time setup on Great Lakes (run on a login node, from anywhere):   bash scripts/setup_greatlakes.sh
# Creates the venv at $VENV (default ~/venvs/negstyle) with vLLM and this package.
set -eo pipefail   # (no -u: Lmod and venv scripts reference unset variables)
cd "$(dirname "$0")/.."
NEGSTYLE_NO_VENV=1 source scripts/env_greatlakes.sh
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install vllm==0.30.0    # the version HW3 ran on Great Lakes A40 nodes; pulls in torch and transformers
pip install -e ".[dev]"     # this package plus pytest
python -m pytest -q
echo "core install OK: enough for the smoke test and the pilot."

# Rendering validation (NLI model + ConvoKit). Constrained so it cannot change the torch/transformers vLLM needs.
pip freeze | grep -iE '^(torch|transformers|tokenizers|numpy|vllm)==' > "$VENV/pins.txt"
if pip install -r requirements-validate.txt -c "$VENV/pins.txt" && python -m spacy download en_core_web_sm; then
  echo "validation deps OK: ready for the rendering job."
else
  echo "WARNING: validation deps did not install. The smoke test still works; fix this before rendering."
fi
