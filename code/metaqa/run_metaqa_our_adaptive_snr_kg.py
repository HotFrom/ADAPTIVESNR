from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TYPE_TO_RELATION = {
    "actor": "starred_actors",
    "director": "directed_by",
    "genre": "has_genre",
    "language": "in_language",
    "rating": "has_imdb_rating",
    "tag": "has_tags",
    "votes": "has_imdb_votes",
    "writer": "written_by",
    "year": "release_year",
}


@dataclass
class AdaptiveSNRSettings:
    tau: float = 0.10
    delta: float = 0.90
    utility_lambda: float = 0.20
    patience: int = 4
    score_floor: float = 0.05
    score_ceiling: float = 0.95
    support_weight: float = 0.55
    query_overlap_weight: float = 0.15
    novelty_weight: float = 0.15
    rank_weight: float = 0.15
    cost_weight: float = 0.05
    redundancy_weight: float = 0.10
    eps: float = 1e-8
    zero_selected_fallback: bool = True


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def normalize_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def parse_subject(question: str) -> str:
    match = re.search(r"\[([^\]]+)\]", question)
    if not match:
        raise ValueError(f"Cannot parse bracket entity from question: {question}")
    return match.group(1)


def load_kg(kb_path: Path) -> tuple[dict[str, dict[str, set[str]]], dict[str, dict[str, set[str]]]]:
    forward: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    reverse: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    with kb_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            subject, relation, obj = line.split("|")
            forward[relation][subject].add(obj)
            reverse[relation][obj].add(subject)
    return forward, reverse


def relation_for_step(src_type: str, dst_type: str) -> tuple[str, str]:
    if dst_type == "movie":
        return TYPE_TO_RELATION[src_type], "reverse"
    return TYPE_TO_RELATION[dst_type], "forward"


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def adaptive_select(
    candidates: Counter[str],
    question_tokens: set[str],
    settings: AdaptiveSNRSettings,
) -> tuple[set[str], dict[str, Any]]:
    ordered = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
    if not ordered:
        return set(), {
            "default_candidate_count": 0,
            "selected_count": 0,
            "stopped_reason": "empty_candidate_set",
            "step_traces": [],
        }

    raw_support = [float(count) for _, count in ordered]
    support_scores = [
        settings.score_floor + (settings.score_ceiling - settings.score_floor) * value
        for value in minmax(raw_support)
    ]

    selected: list[str] = []
    selected_terms: list[set[str]] = []
    snr_history: list[float] = []
    continue_history: list[float] = []
    low_rounds = 0
    stopped_reason = "exhausted_default_trajectory"
    traces: list[dict[str, Any]] = []

    for rank, ((entity, support), support_score) in enumerate(zip(ordered, support_scores), start=1):
        entity_terms = normalize_tokens(entity)
        query_overlap = (
            len(entity_terms & question_tokens) / len(entity_terms)
            if entity_terms
            else 0.0
        )
        redundancy = max((jaccard(entity_terms, prior) for prior in selected_terms), default=0.0)
        novelty = 1.0 - redundancy
        token_cost = min(len(entity_terms) / 8.0, 2.0)
        rank_score = 1.0 / math.sqrt(rank)
        signal = max(
            0.0,
            min(
                1.0,
                settings.support_weight * support_score
                + settings.query_overlap_weight * query_overlap
                + settings.novelty_weight * novelty
                + settings.rank_weight * rank_score
                - settings.cost_weight * token_cost
                - settings.redundancy_weight * redundancy,
            ),
        )
        noise = max(1.0 - signal, 0.0) + settings.cost_weight * token_cost + settings.redundancy_weight * redundancy
        snr = signal / max(noise, settings.eps)
        best_snr = max(snr_history) if snr_history else None
        absolute_low = snr < settings.tau
        relative_low = best_snr is not None and snr < (1.0 - settings.delta) * best_snr
        keep = not (absolute_low or relative_low)
        if keep:
            selected.append(entity)
            selected_terms.append(entity_terms)
            snr_history.append(snr)

        marginal_utility = signal - settings.utility_lambda * noise
        best_continue = max(continue_history) if continue_history else None
        stop_absolute = snr < settings.tau
        stop_relative = best_continue is not None and snr < (1.0 - settings.delta) * best_continue
        stop_utility = marginal_utility < 0.0
        if stop_absolute or stop_relative or stop_utility:
            low_rounds += 1
        else:
            low_rounds = 0
            continue_history.append(snr)

        should_stop = low_rounds >= max(settings.patience, 1)
        trace = {
            "rank": rank,
            "entity": entity,
            "support": support,
            "support_score": support_score,
            "signal": signal,
            "noise": noise,
            "snr": snr,
            "marginal_utility": marginal_utility,
            "query_overlap": query_overlap,
            "redundancy": redundancy,
            "keep": keep,
            "low_rounds": low_rounds,
            "stop": should_stop,
        }
        traces.append(trace)
        if should_stop:
            if stop_utility:
                stopped_reason = "negative_marginal_utility"
            elif stop_absolute:
                stopped_reason = "adaptive_floor"
            else:
                stopped_reason = "relative_drop"
            break

    if not selected and settings.zero_selected_fallback:
        selected = [ordered[0][0]]
        stopped_reason = f"{stopped_reason}_top1_fallback"

    return set(selected), {
        "default_candidate_count": len(ordered),
        "selected_count": len(selected),
        "selected_ratio": len(selected) / len(ordered) if ordered else 0.0,
        "stopped_reason": stopped_reason,
        "tau": settings.tau,
        "delta": settings.delta,
        "utility_lambda": settings.utility_lambda,
        "patience": settings.patience,
        "step_traces": traces,
    }


def expand_one_hop(
    frontier: set[str],
    src_type: str,
    dst_type: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
) -> tuple[Counter[str], dict[str, Any]]:
    relation, direction = relation_for_step(src_type, dst_type)
    adjacency = forward[relation] if direction == "forward" else reverse[relation]
    counts: Counter[str] = Counter()
    edge_count = 0
    for node in frontier:
        neighbors = adjacency.get(node, set())
        edge_count += len(neighbors)
        for neighbor in neighbors:
            counts[neighbor] += 1
    return counts, {
        "src_type": src_type,
        "dst_type": dst_type,
        "relation": relation,
        "direction": direction,
        "input_frontier_size": len(frontier),
        "expanded_edge_count": edge_count,
        "default_output_frontier_size": len(counts),
    }


def score_hop_marginal_utility(
    candidates: Counter[str],
    edge_count: int,
    hop: int,
    question_tokens: set[str],
    seen_nodes: set[str],
    settings: AdaptiveSNRSettings,
) -> dict[str, Any]:
    candidate_nodes = set(candidates)
    candidate_terms: set[str] = set()
    for node in candidate_nodes:
        candidate_terms.update(normalize_tokens(node))
    new_nodes = candidate_nodes - seen_nodes
    support_total = sum(candidates.values())
    support_peak = max(candidates.values(), default=0)
    support_score = min(math.log1p(support_total + support_peak) / math.log1p(512.0), 1.0)
    query_overlap = len(candidate_terms & question_tokens) / len(question_tokens) if question_tokens else 0.0
    novelty = len(new_nodes) / len(candidate_nodes) if candidate_nodes else 0.0
    redundancy = 1.0 - novelty
    rank_score = 1.0 / math.sqrt(max(hop, 1))
    candidate_cost = min(math.log1p(len(candidate_nodes)) / math.log1p(4096.0), 2.0)
    edge_cost = min(math.log1p(edge_count) / math.log1p(16384.0), 2.0)
    token_cost = 0.5 * candidate_cost + 0.5 * edge_cost
    signal = max(
        0.0,
        min(
            1.0,
            settings.support_weight * support_score
            + settings.query_overlap_weight * query_overlap
            + settings.novelty_weight * novelty
            + settings.rank_weight * rank_score
            - settings.cost_weight * token_cost
            - settings.redundancy_weight * redundancy,
        ),
    )
    noise = max(1.0 - signal, 0.0) + settings.cost_weight * token_cost + settings.redundancy_weight * redundancy
    snr = signal / max(noise, settings.eps)
    marginal_utility = signal - settings.utility_lambda * noise
    return {
        "support_total": support_total,
        "support_peak": support_peak,
        "support_score": support_score,
        "query_overlap": query_overlap,
        "novelty": novelty,
        "redundancy": redundancy,
        "rank_score": rank_score,
        "token_cost": token_cost,
        "signal": signal,
        "noise": noise,
        "snr": snr,
        "marginal_utility": marginal_utility,
    }


def follow_path_adaptive(
    question: str,
    start_entity: str,
    qtype: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    settings: AdaptiveSNRSettings,
) -> tuple[set[str], list[dict[str, Any]]]:
    types = qtype.strip().split("_to_")
    frontier = {start_entity}
    question_tokens = normalize_tokens(question)
    trace: list[dict[str, Any]] = []
    for hop, (src_type, dst_type) in enumerate(zip(types, types[1:]), start=1):
        candidates, hop_meta = expand_one_hop(frontier, src_type, dst_type, forward, reverse)
        selected, adaptive_trace = adaptive_select(candidates, question_tokens, settings)
        hop_meta.update(
            {
                "hop": hop,
                "selected_frontier_size": len(selected),
                "adaptive_snr": adaptive_trace,
            }
        )
        trace.append(hop_meta)
        frontier = selected
        if not frontier:
            break
    return frontier, trace


def follow_path_default_with_counts(
    start_entity: str,
    qtype: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
) -> tuple[Counter[str], list[dict[str, Any]]]:
    types = qtype.strip().split("_to_")
    frontier = {start_entity}
    trace: list[dict[str, Any]] = []
    final_counts: Counter[str] = Counter()
    for hop, (src_type, dst_type) in enumerate(zip(types, types[1:]), start=1):
        candidates, hop_meta = expand_one_hop(frontier, src_type, dst_type, forward, reverse)
        hop_meta.update(
            {
                "hop": hop,
                "selected_frontier_size": len(candidates),
                "selection_policy": "default_full_frontier",
            }
        )
        trace.append(hop_meta)
        frontier = set(candidates)
        final_counts = candidates
    return final_counts, trace


def follow_path_final_trajectory_adaptive(
    question: str,
    start_entity: str,
    qtype: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    settings: AdaptiveSNRSettings,
) -> tuple[set[str], list[dict[str, Any]]]:
    question_tokens = normalize_tokens(question)
    final_counts, trace = follow_path_default_with_counts(start_entity, qtype, forward, reverse)
    selected, adaptive_trace = adaptive_select(final_counts, question_tokens, settings)
    if trace:
        trace[-1]["adaptive_snr"] = adaptive_trace
        trace[-1]["selected_frontier_size"] = len(selected)
        trace[-1]["selection_policy"] = "final_default_trajectory_adaptive_snr"
    return selected, trace


def follow_path_hop_marginal_stop(
    question: str,
    start_entity: str,
    qtype: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    settings: AdaptiveSNRSettings,
    hop_patience: int,
    min_hops_before_stop: int,
) -> tuple[set[str], list[dict[str, Any]]]:
    types = qtype.strip().split("_to_")
    frontier = {start_entity}
    seen_nodes = {start_entity}
    question_tokens = normalize_tokens(question)
    trace: list[dict[str, Any]] = []
    continue_snr_history: list[float] = []
    low_rounds = 0
    stopped = False

    for hop, (src_type, dst_type) in enumerate(zip(types, types[1:]), start=1):
        candidates, hop_meta = expand_one_hop(frontier, src_type, dst_type, forward, reverse)
        hop_score = score_hop_marginal_utility(
            candidates=candidates,
            edge_count=int(hop_meta["expanded_edge_count"]),
            hop=hop,
            question_tokens=question_tokens,
            seen_nodes=seen_nodes,
            settings=settings,
        )
        best_continue_snr = max(continue_snr_history) if continue_snr_history else None
        absolute_stop = hop_score["snr"] < settings.tau
        relative_stop = (
            best_continue_snr is not None
            and hop_score["snr"] < (1.0 - settings.delta) * best_continue_snr
        )
        utility_stop = hop_score["marginal_utility"] < 0.0
        if absolute_stop or relative_stop or utility_stop:
            low_rounds += 1
        else:
            low_rounds = 0
            continue_snr_history.append(float(hop_score["snr"]))

        should_stop = (
            hop >= max(min_hops_before_stop, 1)
            and low_rounds >= max(hop_patience, 1)
        )
        stop_reason = None
        if should_stop:
            stopped = True
            if utility_stop:
                stop_reason = "negative_marginal_utility"
            elif absolute_stop and relative_stop:
                stop_reason = "adaptive_floor_and_relative_drop"
            elif absolute_stop:
                stop_reason = "adaptive_floor"
            else:
                stop_reason = "relative_drop"

        hop_meta.update(
            {
                "hop": hop,
                "selected_frontier_size": len(candidates),
                "selection_policy": "hop_marginal_utility_snr_stop",
                "hop_snr": hop_score,
                "best_continue_snr": best_continue_snr,
                "absolute_stop": absolute_stop,
                "relative_stop": relative_stop,
                "utility_stop": utility_stop,
                "low_rounds": low_rounds,
                "stop": should_stop,
                "stop_reason": stop_reason,
            }
        )
        trace.append(hop_meta)
        frontier = set(candidates)
        if should_stop or not frontier:
            break
        seen_nodes.update(frontier)

    if trace and not stopped:
        trace[-1]["stop_reason"] = "exhausted_default_3hop_trajectory"
    return frontier, trace


def prf(prediction: set[str], gold: set[str]) -> dict[str, float]:
    true_positive = len(prediction & gold)
    precision = true_positive / len(prediction) if prediction else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_match = 1.0 if prediction == gold else 0.0
    return {
        "exact_match": exact_match,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/home/hotform/nips/datasets/metaqa")
    parser.add_argument("--split_dir", default="3-hop/vanilla")
    parser.add_argument("--qtype_file", default="/home/hotform/nips/datasets/metaqa/3-hop/qa_test_qtype.txt")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output_dir", default="/home/hotform/nips/results/metaqa/our_adaptive_snr_structured_kg_3hop_test_first100")
    parser.add_argument("--tau", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.90)
    parser.add_argument("--utility_lambda", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--hop_patience", type=int, default=1)
    parser.add_argument("--min_hops_before_stop", type=int, default=1)
    parser.add_argument(
        "--scope",
        choices=["all_hops", "final_only", "hop_stop"],
        default="final_only",
        help="all_hops prunes every frontier; final_only preserves the default 3-hop trajectory and prunes only final answer candidates; hop_stop preserves each default frontier and stops only by hop-level marginal utility.",
    )
    args = parser.parse_args()

    settings = AdaptiveSNRSettings(
        tau=args.tau,
        delta=args.delta,
        utility_lambda=args.utility_lambda,
        patience=args.patience,
    )
    data_root = Path(args.data_root)
    kb_path = data_root / "kg/kb.txt"
    qa_path = data_root / args.split_dir / "qa_test.txt"
    qtype_path = Path(args.qtype_file)
    output_dir = Path(args.output_dir)

    build_start = time.perf_counter()
    forward, reverse = load_kg(kb_path)
    build_seconds = time.perf_counter() - build_start

    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    with qa_path.open("r", encoding="utf-8") as qa_f, qtype_path.open("r", encoding="utf-8") as qt_f:
        for index, (qa_line, qtype_line) in enumerate(zip(qa_f, qt_f)):
            if args.limit is not None and index >= args.limit:
                break
            question, answer_text = qa_line.rstrip("\n").split("\t")
            gold = set(answer_text.split("|")) if answer_text else set()
            qtype = qtype_line.strip()
            subject = parse_subject(question)
            start = time.perf_counter()
            if args.scope == "all_hops":
                prediction, trace = follow_path_adaptive(
                    question=question,
                    start_entity=subject,
                    qtype=qtype,
                    forward=forward,
                    reverse=reverse,
                    settings=settings,
                )
            elif args.scope == "hop_stop":
                prediction, trace = follow_path_hop_marginal_stop(
                    question=question,
                    start_entity=subject,
                    qtype=qtype,
                    forward=forward,
                    reverse=reverse,
                    settings=settings,
                    hop_patience=args.hop_patience,
                    min_hops_before_stop=args.min_hops_before_stop,
                )
            else:
                prediction, trace = follow_path_final_trajectory_adaptive(
                    question=question,
                    start_entity=subject,
                    qtype=qtype,
                    forward=forward,
                    reverse=reverse,
                    settings=settings,
                )
            latency = time.perf_counter() - start
            score = prf(prediction, gold)
            default_candidates = [row["default_output_frontier_size"] for row in trace]
            selected_candidates = [row["selected_frontier_size"] for row in trace]
            expanded_edges = sum(int(row.get("expanded_edge_count", 0)) for row in trace)
            predictions.append(
                {
                    "id": f"MetaQA-3hop-test-{index}",
                    "question": question,
                    "source": subject,
                    "qtype": qtype,
                    "generated_answer": "|".join(sorted(prediction)),
                    "ground_truth": answer_text,
                    "predicted_answers": sorted(prediction),
                    "gold_answers": sorted(gold),
                    "trace": trace,
                }
            )
            metrics.append(
                {
                    "id": f"MetaQA-3hop-test-{index}",
                    "latency_seconds": latency,
                    "retrieval_latency_seconds": latency,
                    "predicted_count": len(prediction),
                    "gold_count": len(gold),
                    "default_frontier_sizes": default_candidates,
                    "selected_frontier_sizes": selected_candidates,
                    "final_default_candidate_count": default_candidates[-1] if default_candidates else 0,
                    "final_selected_candidate_count": selected_candidates[-1] if selected_candidates else 0,
                    "expanded_hops": len(trace),
                    "expanded_edges": expanded_edges,
                    **score,
                }
            )

    def avg(field: str) -> float | None:
        values = [row[field] for row in metrics if isinstance(row.get(field), (int, float))]
        return sum(values) / len(values) if values else None

    summary = {
        "dataset": "MetaQA 3-hop test",
        "method": "adaptive_snr_structured_kg",
        "scope": args.scope,
        "limit": len(metrics),
        "settings": asdict(settings),
        "hop_patience": args.hop_patience,
        "min_hops_before_stop": args.min_hops_before_stop,
        "kg_build_seconds": build_seconds,
        "exact_match": avg("exact_match"),
        "precision": avg("precision"),
        "recall": avg("recall"),
        "f1": avg("f1"),
        "retrieval_latency_seconds": avg("retrieval_latency_seconds"),
        "avg_predicted_count": avg("predicted_count"),
        "avg_gold_count": avg("gold_count"),
        "avg_final_default_candidate_count": avg("final_default_candidate_count"),
        "avg_final_selected_candidate_count": avg("final_selected_candidate_count"),
        "avg_final_selected_ratio": (
            avg("final_selected_candidate_count") / avg("final_default_candidate_count")
            if avg("final_default_candidate_count")
            else None
        ),
        "avg_expanded_hops": avg("expanded_hops"),
        "avg_expanded_edges": avg("expanded_edges"),
        "metric_definitions": {
            "exact_match": "Set equality between predicted answer set and gold answer set.",
            "f1": "Answer set F1.",
            "retrieval_latency_seconds": "Structured KG path traversal plus adaptive SNR frontier selection time after KG adjacency is built.",
            "avg_final_selected_ratio": "Final-hop selected candidates divided by default final-hop candidates.",
            "avg_expanded_hops": "Number of qtype path hops actually expanded. The hop_stop scope can stop before the fixed 3-hop trajectory.",
        },
    }

    suffix = "our_adaptive_snr" if args.scope != "hop_stop" else "our_hop_marginal_stop"
    limit_label = f"first{len(metrics)}" if args.limit is not None else "all"
    save_json(output_dir / f"predictions_MetaQA_3hop_test_{limit_label}_{suffix}.json", predictions)
    save_json(output_dir / f"query_metrics_MetaQA_3hop_test_{limit_label}_{suffix}.json", {"summary": summary, "per_question": metrics})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
