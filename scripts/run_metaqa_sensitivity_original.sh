#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}

if [[ ${1:-} == --help ]]; then
  exec "$PYTHON" "$REPO_ROOT/code/metaqa/run_metaqa_hyperparameter_sensitivity.py" --help
fi
if (( $# > 0 )); then
  echo 'This frozen launcher accepts no arguments; set METAQA_DATA_ROOT, METAQA_MIXED_FILE, OUT, or PYTHON.' >&2
  exit 2
fi

METAQA_DATA_ROOT=${METAQA_DATA_ROOT:?Set METAQA_DATA_ROOT to the public MetaQA directory containing kg/kb.txt}
METAQA_MIXED_FILE=${METAQA_MIXED_FILE:-"$METAQA_DATA_ROOT/mixed_test_all.json"}
OUT=${OUT:-"$REPO_ROOT/results/metaqa_sensitivity_original"}

exec "$PYTHON" -u "$REPO_ROOT/code/metaqa/run_metaqa_hyperparameter_sensitivity.py" \
  --data_root "$METAQA_DATA_ROOT" \
  --mixed_file "$METAQA_MIXED_FILE" \
  --output_dir "$OUT" \
  --taus 0.02,0.05,0.10,0.20,0.35 \
  --deltas 0.50,0.65,0.80,0.95,0.99 \
  --patiences 1,2,3 \
  --default_tau 0.05 \
  --default_delta 0.95 \
  --default_patience 2 \
  --utility_lambda 0.20 \
  --max_hops 3 \
  --min_hops_before_stop 1 \
  --skip 100 \
  --progress_every 1000
