#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODE=adaptive_snr HOPS=6 NO_LLM=1
export OUT=${OUT:-results/adaptivesnr_h6_retrieval_only}
export RUN_NAME=adaptivesnr_h6
exec bash "$SCRIPT_DIR/run_graphrag_original.sh" "$@"
