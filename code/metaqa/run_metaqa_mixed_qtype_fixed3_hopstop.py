from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_metaqa_our_adaptive_snr_kg import AdaptiveSNRSettings, prf  # noqa: E402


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

TYPE_ALIASES = {
    "imdbrating": "rating",
    "imdbvotes": "votes",
    "tags": "tag",
}

REL_TO_TYPE = {
    "directed_by": "director",
    "has_genre": "genre",
    "has_imdb_rating": "rating",
    "has_imdb_votes": "votes",
    "has_tags": "tag",
    "in_language": "language",
    "release_year": "year",
    "starred_actors": "actor",
    "written_by": "writer",
}

RELATION_HINTS = {
    "directed_by": {"directed", "director", "directors", "person", "people"},
    "has_genre": {"genre", "genres", "type", "category"},
    "has_imdb_rating": {"rating", "ratings", "rated", "imdb"},
    "has_imdb_votes": {"votes", "voted", "vote", "imdb"},
    "has_tags": {"tag", "tags", "keyword", "keywords"},
    "in_language": {"language", "languages"},
    "release_year": {"year", "released", "release", "when"},
    "starred_actors": {"actor", "actors", "starred", "stars", "appear", "appears", "appeared", "cast"},
    "written_by": {"writer", "writers", "written", "wrote", "screenplay"},
}


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def normalize_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def parse_subject(item: dict[str, Any]) -> str:
    if item.get("topic_entity"):
        return str(item["topic_entity"])
    question = str(item.get("question", ""))
    match = re.search(r"\[([^\]]+)\]", question)
    if not match:
        raise ValueError(f"Cannot parse bracket entity from question: {question}")
    return match.group(1)


def load_kg(
    kb_path: Path,
) -> tuple[
    dict[str, dict[str, set[str]]],
    dict[str, dict[str, set[str]]],
    dict[str, list[tuple[str, str, str]]],
    dict[str, set[str]],
]:
    forward: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    reverse: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    adjacency: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    node_types: dict[str, set[str]] = defaultdict(set)
    with kb_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            subject, relation, obj = line.split("|")
            obj_type = REL_TO_TYPE.get(relation, relation)
            forward[relation][subject].add(obj)
            reverse[relation][obj].add(subject)
            node_types[subject].add("movie")
            node_types[obj].add(obj_type)
            adjacency[subject].append((obj, relation, obj_type))
            adjacency[obj].append((subject, f"reverse:{relation}", "movie"))
    return forward, reverse, adjacency, node_types


def relation_for_step(src_type: str, dst_type: str) -> tuple[str, str]:
    src_type = TYPE_ALIASES.get(src_type, src_type)
    dst_type = TYPE_ALIASES.get(dst_type, dst_type)
    if dst_type == "movie":
        return TYPE_TO_RELATION[src_type], "reverse"
    return TYPE_TO_RELATION[dst_type], "forward"


def expand_qtype_hop(
    frontier: set[str],
    src_type: str,
    dst_type: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
) -> tuple[Counter[str], int, Counter[str], dict[str, Any]]:
    relation, direction = relation_for_step(src_type, dst_type)
    adjacency = forward[relation] if direction == "forward" else reverse[relation]
    counts: Counter[str] = Counter()
    edge_count = 0
    for node in frontier:
        neighbors = adjacency.get(node, set())
        edge_count += len(neighbors)
        for neighbor in neighbors:
            counts[neighbor] += 1
    return counts, edge_count, Counter({f"{direction}:{relation}": edge_count}), {
        "relation": relation,
        "direction": direction,
        "src_type": src_type,
        "dst_type": dst_type,
        "hop_role": "qtype_path",
    }


def expand_noise_hop(
    frontier: set[str],
    adjacency: dict[str, list[tuple[str, str, str]]],
) -> tuple[Counter[str], int, Counter[str], dict[str, Any]]:
    counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    edge_count = 0
    for node in frontier:
        for neighbor, relation, _neighbor_type in adjacency.get(node, []):
            counts[neighbor] += 1
            relation_counts[relation] += 1
            edge_count += 1
    return counts, edge_count, relation_counts, {
        "relation": "all_relations",
        "direction": "mixed",
        "hop_role": "fixed3_padding",
    }


def target_counts(
    candidates: Counter[str],
    target_type: str,
    node_types: dict[str, set[str]],
) -> Counter[str]:
    return Counter({node: count for node, count in candidates.items() if target_type in node_types.get(node, set())})


def relation_overlap(relation_counts: Counter[str], question_tokens: set[str]) -> float:
    if not relation_counts or not question_tokens:
        return 0.0
    total = sum(relation_counts.values())
    matched = 0.0
    for relation, count in relation_counts.items():
        base_relation = relation.split(":", 1)[-1]
        relation_tokens = normalize_tokens(base_relation.replace("_", " "))
        hint_tokens = RELATION_HINTS.get(base_relation, set())
        overlap = len((relation_tokens | hint_tokens) & question_tokens) / max(len(question_tokens), 1)
        matched += count * overlap
    return matched / max(total, 1)


def hop_utility(
    candidates: Counter[str],
    edge_count: int,
    relation_counts: Counter[str],
    hop: int,
    question_tokens: set[str],
    seen_nodes: set[str],
    settings: AdaptiveSNRSettings,
) -> dict[str, Any]:
    candidate_nodes = set(candidates)
    new_nodes = candidate_nodes - seen_nodes
    novelty = len(new_nodes) / len(candidate_nodes) if candidate_nodes else 0.0
    redundancy = 1.0 - novelty
    rel_overlap = relation_overlap(relation_counts, question_tokens)
    concentration = max(candidates.values(), default=0) / max(sum(candidates.values()), 1)
    rank_score = 1.0 / math.sqrt(max(hop, 1))
    edge_cost_units = math.log1p(edge_count) / math.log1p(50.0)
    node_cost_units = math.log1p(len(candidate_nodes)) / math.log1p(50.0)
    cost_units = 0.55 * edge_cost_units + 0.45 * node_cost_units
    signal = max(
        0.0,
        min(
            1.0,
            0.40 * rel_overlap
            + 0.20 * novelty
            + 0.20 * concentration
            + 0.20 * rank_score,
        ),
    )
    noise = max(1.0 - signal, 0.0) + 0.25 * redundancy + cost_units
    snr = signal / max(noise, settings.eps)
    marginal_utility = signal - settings.utility_lambda * noise
    return {
        "relation_overlap": rel_overlap,
        "novelty": novelty,
        "redundancy": redundancy,
        "concentration": concentration,
        "rank_score": rank_score,
        "edge_cost_units": edge_cost_units,
        "node_cost_units": node_cost_units,
        "cost_units": cost_units,
        "signal": signal,
        "noise": noise,
        "snr": snr,
        "marginal_utility": marginal_utility,
    }


def expand_step(
    frontier: set[str],
    types: list[str],
    hop: int,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    adjacency: dict[str, list[tuple[str, str, str]]],
) -> tuple[Counter[str], int, Counter[str], dict[str, Any]]:
    if hop <= len(types) - 1:
        return expand_qtype_hop(frontier, types[hop - 1], types[hop], forward, reverse)
    return expand_noise_hop(frontier, adjacency)


def run_fixed_hops(
    start: str,
    qtype: str,
    target_type: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    adjacency: dict[str, list[tuple[str, str, str]]],
    node_types: dict[str, set[str]],
    max_hops: int,
    stop_reason: str,
) -> tuple[set[str], dict[str, Any]]:
    types = qtype.strip().split("_to_")
    frontier = {start}
    answer_counts: Counter[str] = Counter()
    trace: list[dict[str, Any]] = []
    expanded_edges = 0
    accepted_edges = 0
    accepted_context_nodes = 0
    for hop in range(1, max_hops + 1):
        candidates, edge_count, relation_counts, meta = expand_step(frontier, types, hop, forward, reverse, adjacency)
        hop_targets = target_counts(candidates, target_type, node_types)
        answer_counts.update(hop_targets)
        expanded_edges += edge_count
        accepted_edges += edge_count
        accepted_context_nodes += len(candidates)
        trace.append(
            {
                "hop": hop,
                **meta,
                "input_frontier_size": len(frontier),
                "output_frontier_size": len(candidates),
                "expanded_edge_count": edge_count,
                "accepted": True,
                "target_candidate_count": len(hop_targets),
                "relation_counts": dict(relation_counts),
            }
        )
        frontier = set(candidates)
    return set(answer_counts), {
        "expanded_hops": max_hops,
        "accepted_hops": max_hops,
        "expanded_edges": expanded_edges,
        "accepted_edges": accepted_edges,
        "accepted_context_nodes": accepted_context_nodes,
        "default_answer_candidate_count": len(answer_counts),
        "selected_answer_candidate_count": len(answer_counts),
        "stop_reason": stop_reason,
        "trace": trace,
    }


def true_hop_count(qtype: str) -> int:
    return max(len(qtype.strip().split("_to_")) - 1, 0)


def target_type_for_qtype(qtype: str) -> str:
    raw_type = qtype.split("_to_")[-1]
    return TYPE_ALIASES.get(raw_type, raw_type)


def run_hop_stop(
    question: str,
    start: str,
    qtype: str,
    target_type: str,
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    adjacency: dict[str, list[tuple[str, str, str]]],
    node_types: dict[str, set[str]],
    max_hops: int,
    settings: AdaptiveSNRSettings,
    hop_patience: int,
    min_hops_before_stop: int,
) -> tuple[set[str], dict[str, Any]]:
    types = qtype.strip().split("_to_")
    topic_tokens = normalize_tokens(start)
    question_tokens = normalize_tokens(question) - topic_tokens
    frontier = {start}
    seen_nodes = {start}
    answer_counts: Counter[str] = Counter()
    trace: list[dict[str, Any]] = []
    expanded_edges = 0
    accepted_edges = 0
    accepted_context_nodes = 0
    accepted_hops = 0
    low_rounds = 0
    continue_snr_history: list[float] = []
    stop_reason = "fixed_3hop_exhausted"

    for hop in range(1, max_hops + 1):
        input_frontier_size = len(frontier)
        candidates, edge_count, relation_counts, meta = expand_step(frontier, types, hop, forward, reverse, adjacency)
        hop_score = hop_utility(candidates, edge_count, relation_counts, hop, question_tokens, seen_nodes, settings)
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
            and accepted_hops > 0
            and low_rounds >= max(hop_patience, 1)
        )
        expanded_edges += edge_count
        accepted = not should_stop
        hop_targets = target_counts(candidates, target_type, node_types)
        if accepted:
            answer_counts.update(hop_targets)
            accepted_edges += edge_count
            accepted_context_nodes += len(candidates)
            accepted_hops += 1
            seen_nodes.update(candidates)
            frontier = set(candidates)
        trace.append(
            {
                "hop": hop,
                **meta,
                "input_frontier_size": input_frontier_size,
                "output_frontier_size": len(candidates),
                "expanded_edge_count": edge_count,
                "accepted": accepted,
                "target_candidate_count": len(hop_targets),
                "relation_counts": dict(relation_counts),
                "hop_snr": hop_score,
                "best_continue_snr": best_continue_snr,
                "absolute_stop": absolute_stop,
                "relative_stop": relative_stop,
                "utility_stop": utility_stop,
                "low_rounds": low_rounds,
                "stop": should_stop,
                "stop_reason": None,
            }
        )
        if should_stop:
            if utility_stop:
                stop_reason = "negative_marginal_utility"
            elif absolute_stop and relative_stop:
                stop_reason = "adaptive_floor_and_relative_drop"
            elif absolute_stop:
                stop_reason = "adaptive_floor"
            else:
                stop_reason = "relative_drop"
            trace[-1]["stop_reason"] = stop_reason
            break
    return set(answer_counts), {
        "expanded_hops": len(trace),
        "accepted_hops": accepted_hops,
        "expanded_edges": expanded_edges,
        "accepted_edges": accepted_edges,
        "accepted_context_nodes": accepted_context_nodes,
        "default_answer_candidate_count": len(answer_counts),
        "selected_answer_candidate_count": len(answer_counts),
        "stop_reason": stop_reason,
        "trace": trace,
    }


def average(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if isinstance(row.get(field), (int, float))]
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "exact_match": average(rows, "exact_match"),
        "precision": average(rows, "precision"),
        "recall": average(rows, "recall"),
        "f1": average(rows, "f1"),
        "retrieval_latency_seconds": average(rows, "retrieval_latency_seconds"),
        "avg_predicted_count": average(rows, "predicted_count"),
        "avg_gold_count": average(rows, "gold_count"),
        "avg_expanded_hops": average(rows, "expanded_hops"),
        "avg_accepted_hops": average(rows, "accepted_hops"),
        "avg_expanded_edges": average(rows, "expanded_edges"),
        "avg_accepted_edges": average(rows, "accepted_edges"),
        "avg_accepted_context_nodes": average(rows, "accepted_context_nodes"),
        "avg_default_answer_candidate_count": average(rows, "default_answer_candidate_count"),
        "avg_selected_answer_candidate_count": average(rows, "selected_answer_candidate_count"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/home/hotform/nips/datasets/metaqa")
    parser.add_argument(
        "--mixed_file",
        default="/home/hotform/nips/datasets/metaqa/mixed_test_200_each/metaqa_mixed_1_2_3hop_test_200_each_interleaved.json",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", choices=["oracle_true_hop", "default_fixed3", "hop_stop"], required=True)
    parser.add_argument("--max_hops", type=int, default=3)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.95)
    parser.add_argument("--utility_lambda", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--hop_patience", type=int, default=1)
    parser.add_argument("--min_hops_before_stop", type=int, default=1)
    parser.add_argument("--skip_predictions", action="store_true")
    parser.add_argument("--dataset_label", default="mixed_200_each")
    args = parser.parse_args()

    settings = AdaptiveSNRSettings(
        tau=args.tau,
        delta=args.delta,
        utility_lambda=args.utility_lambda,
        patience=args.patience,
    )
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    items = json.loads(Path(args.mixed_file).read_text(encoding="utf-8"))
    forward, reverse, adjacency, node_types = load_kg(data_root / "kg/kb.txt")

    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        qid = str(item.get("id") or f"MetaQA-mixed-{index}")
        question = str(item["question"])
        qtype = str(item["qtype"])
        target_type = target_type_for_qtype(qtype)
        hop = int(item.get("hop") or len(qtype.split("_to_")) - 1)
        subject = parse_subject(item)
        answers = item.get("answer", [])
        if isinstance(answers, str):
            gold = set(answers.split("|")) if answers else set()
            answer_text = answers
        else:
            gold = {str(value) for value in answers}
            answer_text = "|".join(str(value) for value in answers)

        start_time = time.perf_counter()
        if args.method == "oracle_true_hop":
            prediction, run_trace = run_fixed_hops(
                subject,
                qtype,
                target_type,
                forward,
                reverse,
                adjacency,
                node_types,
                true_hop_count(qtype),
                "oracle_true_hop_exhausted",
            )
        elif args.method == "default_fixed3":
            prediction, run_trace = run_fixed_hops(
                subject,
                qtype,
                target_type,
                forward,
                reverse,
                adjacency,
                node_types,
                args.max_hops,
                "fixed_3hop_exhausted",
            )
        else:
            prediction, run_trace = run_hop_stop(
                question=question,
                start=subject,
                qtype=qtype,
                target_type=target_type,
                forward=forward,
                reverse=reverse,
                adjacency=adjacency,
                node_types=node_types,
                max_hops=args.max_hops,
                settings=settings,
                hop_patience=args.hop_patience,
                min_hops_before_stop=args.min_hops_before_stop,
            )
        latency = time.perf_counter() - start_time
        scores = prf(prediction, gold)
        if not args.skip_predictions:
            predictions.append(
                {
                    "id": qid,
                    "hop": hop,
                    "question": question,
                    "source": subject,
                    "qtype": qtype,
                    "target_type": target_type,
                    "generated_answer": "|".join(sorted(prediction)),
                    "ground_truth": answer_text,
                    "predicted_answers": sorted(prediction),
                    "gold_answers": sorted(gold),
                    "trace": run_trace,
                }
            )
        metrics.append(
            {
                "id": qid,
                "hop": hop,
                "latency_seconds": latency,
                "retrieval_latency_seconds": latency,
                "predicted_count": len(prediction),
                "gold_count": len(gold),
                "expanded_hops": run_trace["expanded_hops"],
                "accepted_hops": run_trace["accepted_hops"],
                "expanded_edges": run_trace["expanded_edges"],
                "accepted_edges": run_trace["accepted_edges"],
                "accepted_context_nodes": run_trace["accepted_context_nodes"],
                "default_answer_candidate_count": run_trace["default_answer_candidate_count"],
                "selected_answer_candidate_count": run_trace["selected_answer_candidate_count"],
                **scores,
            }
        )

    per_hop = {
        f"{hop}-hop": summarize([row for row in metrics if row["hop"] == hop])
        for hop in sorted({row["hop"] for row in metrics})
    }
    summary = {
        "dataset": f"MetaQA {args.dataset_label} 1/2/3-hop test",
        "dataset_label": args.dataset_label,
        "method": args.method,
        "trajectory": "qtype_path_then_fixed3_padding_noise",
        "mixed_file": args.mixed_file,
        "max_hops": args.max_hops,
        "total": len(metrics),
        "predictions_saved": not args.skip_predictions,
        "settings": {
            "tau": settings.tau,
            "delta": settings.delta,
            "utility_lambda": settings.utility_lambda,
            "patience": settings.patience,
            "hop_patience": args.hop_patience,
            "min_hops_before_stop": args.min_hops_before_stop,
        },
        **summarize(metrics),
        "per_hop": per_hop,
        "metric_definitions": {
            "expanded_hops": "Number of hop expansions executed, including the probe hop that may trigger stop.",
            "accepted_hops": "Number of hop frontiers kept in final retrieval context.",
            "accepted_edges": "Edges from accepted hop frontiers only.",
            "accepted_context_nodes": "Nodes from accepted hop frontiers only.",
            "oracle_true_hop": "Upper bound that expands exactly the known qtype hop length.",
            "default_fixed3": "Fixed-depth baseline that always expands max_hops without knowing true hop length.",
            "hop_stop": "AdaptiveSNR with max_hops budget; same qtype path, adaptive stopping only.",
        },
    }

    suffix = args.method
    if args.method == "hop_stop":
        suffix += "_tau005_delta095_lam020_hopp1"
    if not args.skip_predictions:
        save_json(output_dir / f"predictions_MetaQA_{args.dataset_label}_qtype_fixed3_{suffix}.json", predictions)
    save_json(output_dir / f"query_metrics_MetaQA_{args.dataset_label}_qtype_fixed3_{suffix}.json", {"summary": summary, "per_question": metrics})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
