#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODE=fixed HOPS=6 NO_LLM=1
export OUT=${OUT:-results/fixed_hop6_retrieval_only}
export RUN_NAME=fixed_hop6
exec bash "$SCRIPT_DIR/run_graphrag_original.sh" "$@"
