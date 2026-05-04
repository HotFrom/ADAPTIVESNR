#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:?Set WORKSPACE to a prebuilt KG workspace directory}
QUESTIONS=${QUESTIONS:?Set QUESTIONS to a questions JSON file}
SOURCE=${SOURCE:-Medical}
OUT=${OUT:-results/adaptivesnr_h6_retrieval_only}

python code/fixed_hop_graphrag/run_fixed_hop_graphrag.py \
  --mode adaptive_snr \
  --workspace "$WORKSPACE" \
  --questions "$QUESTIONS" \
  --output_root "$OUT" \
  --run_name adaptivesnr_h6 \
  --source "$SOURCE" \
  --fixed_hops 6 \
  --snr_tau 0.35 \
  --snr_delta 0.65 \
  --chunk_utility_floor 0.10 \
  --snr_stop_patience 2 \
  --snr_min_steps 0 \
  --snr_min_relations 0 \
  --snr_min_chunks 0 \
  --no_llm
