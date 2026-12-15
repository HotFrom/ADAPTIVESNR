#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
WORKSPACE=${WORKSPACE:?Set WORKSPACE to a prebuilt graph workspace}
QUESTIONS=${QUESTIONS:?Set QUESTIONS to a benchmark question JSON file}
SOURCE=${SOURCE:-Medical}
HOPS=${HOPS:-6}
OUT=${OUT:-"$ROOT/results/fixed_hop_${HOPS}"}
NO_LLM=${NO_LLM:-1}

ARGS=(
  --mode fixed
  --workspace "$WORKSPACE"
  --questions "$QUESTIONS"
  --output_root "$OUT"
  --run_name "fixed_hop_${HOPS}"
  --source "$SOURCE"
  --fixed_hops "$HOPS"
)

if [[ "$NO_LLM" == "1" ]]; then
  ARGS+=(--no_llm)
fi

"$PYTHON" "$ROOT/experiments/fixed_hop_graphrag/run_graphrag.py" "${ARGS[@]}"
