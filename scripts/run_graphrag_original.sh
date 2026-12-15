#!/usr/bin/env bash
# Portable launcher; all scientific behavior remains in the unchanged runner.
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec "$PYTHON" "$REPO_ROOT/code/fixed_hop_graphrag/run_fixed_hop_graphrag.py" --help
fi
WORKSPACE=${WORKSPACE:?Set WORKSPACE to the graph used by these questions}
QUESTIONS=${QUESTIONS:?Set QUESTIONS to a JSON list for this graph only}
SOURCE=${SOURCE:-Medical}
MODE=${MODE:-adaptive_snr}
HOPS=${HOPS:-6}
OUT=${OUT:-"$REPO_ROOT/results/original_graphrag"}
RUN_NAME=${RUN_NAME:-"${MODE}_h${HOPS}"}

args=(
  "$REPO_ROOT/code/fixed_hop_graphrag/run_fixed_hop_graphrag.py"
  --mode "$MODE"
  --workspace "$WORKSPACE"
  --questions "$QUESTIONS"
  --output_root "$OUT"
  --run_name "$RUN_NAME"
  --source "$SOURCE"
  --start_index "${START_INDEX:-0}"
  --fixed_hops "$HOPS"
  --seed_top_k "${SEED_TOP_K:-8}"
  --frontier_cap "${FRONTIER_CAP:-128}"
  --relation_scan_k "${RELATION_SCAN_K:-64}"
  --relation_top_k "${RELATION_TOP_K:-64}"
  --chunk_scan_k "${CHUNK_SCAN_K:-16}"
  --chunk_top_k "${CHUNK_TOP_K:-8}"
  --entity_top_k "${ENTITY_TOP_K:-64}"
  --snr_tau 0.35
  --snr_delta 0.65
  --snr_stop_patience "${PATIENCE:-2}"
  --snr_min_steps 0
  --snr_min_relations 0
  --snr_min_chunks 0
  --chunk_utility_floor 0.10
  --llm_model "${LLM_MODEL:-deepseek-v4-flash}"
  --llm_base_url "${LLM_BASE_URL:-${OPENAI_BASE_URL:-${DEEPSEEK_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}}}"
  --max_answer_tokens "${MAX_ANSWER_TOKENS:-512}"
  --llm_timeout "${LLM_TIMEOUT:-120}"
)

if [[ ${NO_LLM:-1} == 1 ]]; then
  args+=(--no_llm)
fi
if [[ ${RESUME:-0} == 1 ]]; then
  args+=(--resume)
fi
if [[ -n ${LIMIT:-} ]]; then
  args+=(--limit "$LIMIT")
fi
if [[ -n ${LLM_API_KEY_FILE:-} ]]; then
  args+=(--api_key_file "$LLM_API_KEY_FILE")
fi

# Keep the caller's working directory so its input/output paths remain valid.
# Never print expanded arguments: they may contain a private key-file path.
exec "$PYTHON" "${args[@]}" "$@"
