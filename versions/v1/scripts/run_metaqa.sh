#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
METAQA_KB=${METAQA_KB:?Set METAQA_KB to the public MetaQA kb.txt}
METAQA_QUESTIONS=${METAQA_QUESTIONS:?Set METAQA_QUESTIONS to the mixed-hop JSON file}
OUT=${OUT:-"$ROOT/results/metaqa_adaptiveaec"}

"$PYTHON" "$ROOT/experiments/metaqa/run_metaqa.py" \
  --kb "$METAQA_KB" \
  --questions "$METAQA_QUESTIONS" \
  --output "$OUT" \
  --mode adaptive \
  --max-hops 3 \
  --skip-first 100 \
  --tau 0.05 \
  --delta 0.95 \
  --skip-budget 2
