#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python3}

"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" examples/demo_controller.py
"$PYTHON" experiments/metaqa/run_metaqa.py \
  --kb examples/toy_metaqa/kb.txt \
  --questions examples/toy_metaqa/mixed_questions.json \
  --output results/smoke/metaqa \
  --mode adaptive \
  --max-hops 3 \
  --skip-first 1 \
  --tau 0.05 \
  --delta 0.95 \
  --skip-budget 2 \
  --progress-every 0
"$PYTHON" experiments/fixed_hop_graphrag/run_graphrag.py \
  --mode adaptive_aec \
  --workspace examples/toy_workspace \
  --questions examples/toy_questions.json \
  --output_root results/smoke \
  --run_name adaptiveaec_toy \
  --source Toy \
  --fixed_hops 3 \
  --seed_top_k 1 \
  --frontier_cap 8 \
  --relation_scan_k 8 \
  --relation_top_k 8 \
  --chunk_scan_k 8 \
  --chunk_top_k 4 \
  --entity_top_k 8 \
  --aec_tau 0.35 \
  --aec_delta 0.65 \
  --aec_skip_budget 2 \
  --no_llm
