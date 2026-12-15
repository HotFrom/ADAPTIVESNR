#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PATTERN='(/Users/|/home/|[0-9]{1,3}(\.[0-9]{1,3}){3}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY|sk-[A-Za-z0-9_-]{12,}|api[_-]?key[[:space:]]*=[[:space:]]*[^<[:space:]]+)'

if grep -RInE \
  --exclude-dir='__pycache__' \
  --exclude-dir='results' \
  --exclude='*.pyc' \
  --exclude='audit_anonymity.sh' \
  "$PATTERN" .; then
  echo "Potential identifying or secret material found." >&2
  exit 1
fi

if [[ -d .git ]]; then
  echo "Unexpected .git history in submission directory." >&2
  exit 1
fi

echo "Anonymity audit passed."
