#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
METAQA_KB=${METAQA_KB:?Set METAQA_KB to the public MetaQA kb.txt}
METAQA_QUESTIONS=${METAQA_QUESTIONS:?Set METAQA_QUESTIONS to the mixed-hop JSON file}
OUT=${OUT:-"$ROOT/results/metaqa_sensitivity"}

"$PYTHON" "$ROOT/experiments/metaqa/run_sensitivity.py" \
  --kb "$METAQA_KB" \
  --questions "$METAQA_QUESTIONS" \
  --output "$OUT" \
  --max-hops 3 \
  --skip-first 100 \
  --taus 0.02,0.05,0.10,0.20,0.35 \
  --deltas 0.50,0.65,0.80,0.95,0.99 \
  --skip-budgets 1,2,3
