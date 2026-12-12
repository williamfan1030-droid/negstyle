#!/bin/bash
# Local (macOS) quick start: no GPU needed for tests, the rule-seller baseline, or the analysis code.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q
python -m negstyle.runner configs/smoke_rule.yaml
python -m negstyle.analysis.rq1 data/transcripts/rule/baseline.jsonl --outcome share --n-boot 50 --n-perm 50 || true
