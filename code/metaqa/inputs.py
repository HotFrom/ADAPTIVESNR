"""Input provenance and count-only budget matching for the MetaQA diagnostic.

This module contains no retrieval scorer and never uses answer quality to choose K.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path


HOP_COUNTS = {1: 9947, 2: 14872, 3: 14274}
SETUP_COUNT = 100
TOTAL_COUNT = sum(HOP_COUNTS.values())
MATCH_PROTOCOL = "post-hoc label-free aggregate edge-budget match on heldout counts"


def file_sha(path):
    """Return a file's SHA-256 without loading the full file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hashes(directory):
    """Hash regular files by relative POSIX path, excluding Python bytecode."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    return {
        path.relative_to(root).as_posix(): file_sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.relative_to(root).parts
        and path.suffix != ".pyc"
    }


def load_mixed(data_root):
    """Recreate the historical round-robin test stream, including its setup prefix."""
    root = Path(data_root)
    groups = {}
    for hop, expected in HOP_COUNTS.items():
        text = (root / f"{hop}-hop/vanilla/qa_test.txt").read_text(encoding="utf-8").splitlines()
        types = (root / f"{hop}-hop/qa_test_qtype.txt").read_text(encoding="utf-8").splitlines()
        if len(text) != expected or len(types) != expected:
            raise ValueError(
                f"{hop}-hop input count mismatch: questions={len(text)}, "
                f"types={len(types)}, expected={expected}"
            )
        items = []
        for index, (line, qtype) in enumerate(zip(text, types)):
            if "\t" not in line:
                raise ValueError(f"Missing question/answer delimiter at {hop}-hop index {index}")
            question, answer = line.split("\t", 1)
            qtype = qtype.strip()
            if len(qtype.split("_to_")) - 1 != hop:
                raise ValueError(f"Invalid qtype at {hop}-hop index {index}: {qtype!r}")
            items.append({
                "id": f"MetaQA-{hop}hop-test-{index}",
                "hop": hop,
                "question": question,
                "answer": answer.split("|"),
                "qtype": qtype,
            })
        groups[hop] = items
    mixed = [
        groups[hop][index]
        for index in range(max(HOP_COUNTS.values()))
        for hop in (1, 2, 3)
        if index < len(groups[hop])
    ]
    if len(mixed) != TOTAL_COUNT:
        raise ValueError(f"Mixed input must contain {TOTAL_COUNT} questions")
    return mixed


def audit_reference(mixed, reference_json):
    """Verify every held-out source index, ID, hop, and distinct gold count.

    Historical files contain multiple method rows for each source index. Repeated
    rows are allowed only when all four identity fields agree. Their ordering in
    the JSON is immaterial; source_index defines the original query order.
    """
    if len(mixed) != TOTAL_COUNT:
        raise ValueError(f"Expected {TOTAL_COUNT} mixed questions, got {len(mixed)}")
    path = Path(reference_json)
    rows = json.loads(path.read_text(encoding="utf-8"))["per_question"]
    by_index = {}
    for row in rows:
        index = row["source_index"]
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"Invalid source_index: {index!r}")
        identity = (row["id"], row["hop"], row["gold_count"])
        if index in by_index and by_index[index] != identity:
            raise ValueError(f"Conflicting reference identity at source_index {index}")
        by_index[index] = identity
    expected_indices = set(range(SETUP_COUNT, TOTAL_COUNT))
    if set(by_index) != expected_indices:
        raise ValueError("Reference source indices must cover exactly 100..39092")
    for index, item in enumerate(mixed[SETUP_COUNT:], SETUP_COUNT):
        expected = (item["id"], item["hop"], len(set(item["answer"])))
        if by_index[index] != expected:
            raise ValueError(
                f"Reference identity mismatch at source_index {index}: "
                f"reference={by_index[index]!r}, input={expected!r}"
            )
    return {
        "heldout_ids_order_and_gold_counts_verified": len(by_index),
        "reference_sha256": file_sha(path),
    }


def choose_mean_matched_k(pool_lengths, target_total_accepted):
    """Choose the smallest integer K minimizing |sum(min(K, n_q)) - target|.

    Only candidate-pool lengths and the aggregate accepted-edge target enter this
    selection. K is chosen post hoc on held-out retrieval counts, not a setup set.
    """
    lengths = list(pool_lengths)
    if not lengths:
        raise ValueError("pool_lengths must not be empty")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in lengths):
        raise ValueError("pool_lengths must contain nonnegative integers")
    if (
        isinstance(target_total_accepted, bool)
        or not isinstance(target_total_accepted, Real)
        or not math.isfinite(target_total_accepted)
        or target_total_accepted < 0
    ):
        raise ValueError("target_total_accepted must be finite and nonnegative")
    target = target_total_accepted

    def total(k):
        return sum(min(k, n) for n in lengths)

    lo, hi = 0, max(lengths)
    while lo < hi:
        mid = (lo + hi) // 2
        if total(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    candidates = {lo, max(0, lo - 1)}
    k = min(candidates, key=lambda candidate: (abs(total(candidate) - target), candidate))
    selected_total = total(k)
    return {
        "k": int(k),
        "selected_total": int(selected_total),
        "target_total": target,
        "absolute_mismatch": abs(selected_total - target),
        "selection_uses_answer_labels": False,
        "protocol": MATCH_PROTOCOL,
    }
