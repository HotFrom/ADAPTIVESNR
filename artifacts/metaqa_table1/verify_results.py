"""Verify the published AdaptiveAEC row of Table 1 using only the two adjacent files."""

import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
RATES = ("exact_match", "precision", "recall", "f1")
COUNTS = ("predicted_count", "accepted_hops", "scanned_edges",
          "accepted_edges", "accepted_context_nodes")


def verify():
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    # Normalize line endings for Git checkouts on Windows.
    text = (HERE / "query_metrics.csv").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != summary["sha256_lf"]:
        raise ValueError("CSV checksum mismatch")

    rows = csv.DictReader(io.StringIO(text))
    if rows.fieldnames != ["source_index", "id", "hop", *RATES, *COUNTS]:
        raise ValueError("Unexpected CSV columns")

    totals = dict.fromkeys(RATES + COUNTS, 0.0)
    ids = set()
    by_hop = Counter()
    for index, row in enumerate(rows, start=summary["setup_excluded"]):
        if int(row["source_index"]) != index or row["id"] in ids:
            raise ValueError(f"Unexpected source index or duplicate ID at {index}")
        ids.add(row["id"])
        by_hop[row["hop"]] += 1
        for key in totals:
            totals[key] += float(row[key])

    n = len(ids)
    if (n != 38993 or n != summary["evaluated_questions"]
            or n + summary["setup_excluded"] != summary["source_questions"]
            or dict(by_hop) != summary["questions_by_hop"]):
        raise ValueError(f"Unexpected evaluation split: {n} rows, {dict(by_hop)}")

    for key, total in totals.items():
        mean = total / n
        expected = summary["metrics"][key]
        displayed = format(mean * (100 if key in RATES else 1), ".2f")
        if (not math.isclose(mean, expected["mean"], rel_tol=0, abs_tol=1e-10)
                or displayed != expected["table_value"]):
            raise ValueError(f"{key}: computed {mean} ({displayed}), expected {expected}")
        print(f"{key:24s} {displayed:>8s}")
    print(f"PASS: {n:,} unique questions; all 9 AdaptiveAEC metrics match Table 1.")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        sys.exit(f"FAIL: {error}")
