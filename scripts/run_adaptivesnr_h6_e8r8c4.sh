#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODE=adaptive_snr HOPS=6
export ENTITY_TOP_K=8 RELATION_TOP_K=8 CHUNK_TOP_K=4
export OUT=${OUT:-results/adaptivesnr_h6_e8r8c4}
export RUN_NAME=adaptivesnr_h6_e8r8c4
# Preserve this historical example's generation default. Set NO_LLM=1 to
# inspect retrieval without sending requests; the normal launcher defaults off.
export NO_LLM=${NO_LLM:-0}
exec bash "$SCRIPT_DIR/run_graphrag_original.sh" "$@"
