#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
WORKSPACE=${WORKSPACE:?Set WORKSPACE to a prebuilt graph workspace}
QUESTIONS=${QUESTIONS:?Set QUESTIONS to a benchmark question JSON file}
SOURCE=${SOURCE:-Medical}
OUT=${OUT:-"$ROOT/results/adaptiveaec_h6"}
NO_LLM=${NO_LLM:-1}

ARGS=(
  --mode adaptive_aec
  --workspace "$WORKSPACE"
  --questions "$QUESTIONS"
  --output_root "$OUT"
  --run_name adaptiveaec_h6
  --source "$SOURCE"
  --fixed_hops 6
  --aec_tau 0.35
  --aec_delta 0.65
  --aec_skip_budget 2
)

if [[ "$NO_LLM" == "1" ]]; then
  ARGS+=(--no_llm)
fi

"$PYTHON" "$ROOT/experiments/fixed_hop_graphrag/run_graphrag.py" "${ARGS[@]}"
