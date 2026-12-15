#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/eval_graphrag_original.sh PREDICTIONS_JSON OUTPUT_JSON [original evaluator arguments...]' \
        '' \
        'This explicitly runs the original GraphRAG-Bench LLM evaluator and incurs API usage.' \
        'Required: LLM_API_KEY and one of EVAL_BASE_URL, LLM_BASE_URL, OPENAI_BASE_URL.' \
        'Defaults: EVAL_MODEL=deepseek-v4-flash, EVAL_EMBEDDING_MODEL=BAAI/bge-m3,' \
        '          EVAL_MAX_CONCURRENT=10, PYTHON_BIN=python3.' \
        'The embedding model must already be cached locally, or set EVAL_EMBEDDING_MODEL to its local path.' \
        'No arguments or --help print this message without starting Python, an API call, or a model download.'
}

if [[ "${1:-}" == '-h' || "${1:-}" == '--help' ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

evaluation_predictions=$1
evaluation_output=$2
shift 2
if [[ ! -f "$evaluation_predictions" ]]; then
    printf 'Prediction file does not exist: %s\n' "$evaluation_predictions" >&2
    exit 2
fi

: "${LLM_API_KEY:?Set LLM_API_KEY in the environment; do not put credentials in command-line arguments.}"
evaluation_base_url=${EVAL_BASE_URL:-${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}}
if [[ -z "$evaluation_base_url" ]]; then
    printf '%s\n' 'Set EVAL_BASE_URL, LLM_BASE_URL, or OPENAI_BASE_URL for your evaluation provider.' >&2
    exit 2
fi

evaluation_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_repo_root=$(cd -- "$evaluation_script_dir/.." && pwd)
export PYTHONPATH="$evaluation_repo_root${PYTHONPATH:+:$PYTHONPATH}"

exec "${PYTHON_BIN:-python3}" \
    "$evaluation_repo_root/code/fixed_hop_graphrag/generation_eval_fixedhop_metrics.py" \
    --mode API \
    --model "${EVAL_MODEL:-deepseek-v4-flash}" \
    --base_url "$evaluation_base_url" \
    --embedding_model "${EVAL_EMBEDDING_MODEL:-BAAI/bge-m3}" \
    --data_file "$evaluation_predictions" \
    --output_file "$evaluation_output" \
    --max_concurrent "${EVAL_MAX_CONCURRENT:-10}" \
    --sample_timeout 900 \
    --request_timeout 180 \
    --sample_retries 5 \
    --retry_base_sleep 5 \
    --disable_thinking \
    --detailed_output \
    "$@"
