#!/usr/bin/env python3
"""Check every restored historical source against the committed SHA256 ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    manifest = json.loads((ROOT / "original_sources.json").read_text(encoding="utf-8"))
    failures = []
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != entry["sha256"]:
            failures.append(entry["path"])
            print(f"MISMATCH {entry['path']}", file=sys.stderr)
        else:
            print(f"OK {entry['path']}")
    if failures:
        print(f"Failed: {len(failures)} original source(s) changed or missing.", file=sys.stderr)
        return 1
    print(f"Verified {len(manifest['files'])} byte-identical historical sources.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
