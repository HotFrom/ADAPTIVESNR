#!/usr/bin/env python3
"""Prepare the original MetaQA test order through the archived input loader."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "code" / "metaqa"))

from inputs import SETUP_COUNT, load_mixed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overwrite", action="store_true", help="Explicitly replace an existing prepared JSON file."
    )
    args = parser.parse_args()

    items = load_mixed(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.output.open(mode, encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "source_questions": len(items),
                "setup_prefix_excluded_by_evaluation": SETUP_COUNT,
                "held_out_questions": len(items) - SETUP_COUNT,
            }
        )
    )


if __name__ == "__main__":
    main()
