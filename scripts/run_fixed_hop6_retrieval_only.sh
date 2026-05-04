#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:?Set WORKSPACE to a prebuilt KG workspace directory}
QUESTIONS=${QUESTIONS:?Set QUESTIONS to a questions JSON file}
SOURCE=${SOURCE:-Medical}
OUT=${OUT:-results/fixed_hop6_retrieval_only}

python code/fixed_hop_graphrag/run_fixed_hop_graphrag.py \
  --mode fixed \
  --workspace "$WORKSPACE" \
  --questions "$QUESTIONS" \
  --output_root "$OUT" \
  --run_name fixed_hop6 \
  --source "$SOURCE" \
  --fixed_hops 6 \
  --no_llm
