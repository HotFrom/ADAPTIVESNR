"""Observable signal/noise instantiations used by the two paper interfaces."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-/]*")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def unit_mean(values: Iterable[float]) -> float:
    items = [clip01(value) for value in values]
    return clip01(sum(items) / len(items)) if items else 0.0


def informative_terms(text: Any) -> set[str]:
    if text is None:
        return set()
    return {
        token
        for token in TOKEN_RE.findall(str(text).lower())
        if len(token) > 1 and token not in STOPWORDS
    }


def query_overlap(query_terms: set[str], evidence_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    return clip01(len(query_terms & evidence_terms) / len(query_terms))


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def novelty_against_retained(
    current_terms: set[str],
    retained_term_sets: Iterable[set[str]],
) -> float:
    retained = list(retained_term_sets)
    if not retained:
        return 1.0
    redundancy = max(
        (jaccard(current_terms, previous) for previous in retained),
        default=0.0,
    )
    return clip01(1.0 - redundancy)


@dataclass(frozen=True)
class SignalNoise:
    signal: float
    noise: float
    statistics: dict[str, float]


def llm_signal_noise(
    *,
    relation_scores: Iterable[float],
    next_frontier_scores: Iterable[float],
    chunk_query_overlaps: Iterable[float],
    current_terms: set[str],
    retained_term_sets: Iterable[set[str]],
) -> SignalNoise:
    """LLM GraphRAG statistics from already exposed backbone records."""

    relation_values = [clip01(v) for v in relation_scores]
    frontier_values = [clip01(v) for v in next_frontier_scores]
    chunk_values = [clip01(v) for v in chunk_query_overlaps]
    relation_support = unit_mean(relation_values)
    frontier_support = unit_mean(frontier_values)
    chunk_overlap = max(chunk_values, default=0.0)
    novelty = novelty_against_retained(current_terms, retained_term_sets)
    repeat_ratio = clip01(1.0 - novelty)
    signal = unit_mean(
        (relation_support, frontier_support, chunk_overlap, novelty)
    )
    noise = unit_mean((1.0 - signal, 1.0 - novelty, repeat_ratio))
    return SignalNoise(
        signal=signal,
        noise=noise,
        statistics={
            "relation_support": relation_support,
            "frontier_support": frontier_support,
            "chunk_query_overlap": chunk_overlap,
            "novelty": novelty,
            "repeat_ratio": repeat_ratio,
        },
    )


def metaqa_signal_noise(
    *,
    relation_label_overlap: float,
    candidate_counts: Mapping[str, int],
    retained_nodes: set[str],
    edge_count: int,
    hop: int,
    setup_mass_max: int,
) -> SignalNoise:
    """MetaQA statistics without answer labels, gold paths, or true depth."""

    nodes = set(candidate_counts)
    new_nodes = nodes - retained_nodes
    novelty = len(new_nodes) / len(nodes) if nodes else 0.0
    total_support = sum(int(value) for value in candidate_counts.values())
    concentration = (
        max(candidate_counts.values(), default=0) / total_support
        if total_support
        else 0.0
    )
    depth_normalization = 1.0 / math.sqrt(max(hop, 1))
    denominator = math.log1p(max(int(setup_mass_max), 1))
    mass = clip01(
        math.log1p(max(0, int(edge_count)) + len(nodes)) / denominator
    )
    signal = unit_mean(
        (
            relation_label_overlap,
            novelty,
            concentration,
            depth_normalization,
        )
    )
    noise = unit_mean((1.0 - signal, 1.0 - novelty, mass))
    return SignalNoise(
        signal=signal,
        noise=noise,
        statistics={
            "relation_label_overlap": clip01(relation_label_overlap),
            "novelty": clip01(novelty),
            "concentration": clip01(concentration),
            "depth_normalization": clip01(depth_normalization),
            "frontier_mass": mass,
        },
    )
