#!/usr/bin/env python3
"""MetaQA fixed-hop and AdaptiveAEC retrieval evaluation.

Expected inputs are the public MetaQA ``kb.txt`` file and a JSON list with the
fields ``question``, ``qtype``, ``answer``, and either ``topic_entity`` or a
bracketed topic entity in the question. The first ``--skip-first`` examples are
used only to determine the label-free frontier-mass normalization constant and
are excluded from reported evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptiveaec import AdaptiveAEC, ControllerConfig, metaqa_signal_noise
from adaptiveaec.features import informative_terms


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
REL_TO_TYPE = {relation: kind for kind, relation in TYPE_TO_RELATION.items()}
RELATION_HINTS = {
    "directed_by": {"directed", "director", "directors"},
    "has_genre": {"genre", "genres", "type", "category"},
    "has_imdb_rating": {"rating", "ratings", "rated", "imdb"},
    "has_imdb_votes": {"votes", "voted", "vote", "imdb"},
    "has_tags": {"tag", "tags", "keyword", "keywords"},
    "in_language": {"language", "languages"},
    "release_year": {"year", "released", "release", "when"},
    "starred_actors": {
        "actor",
        "actors",
        "starred",
        "stars",
        "cast",
    },
    "written_by": {"writer", "writers", "written", "wrote", "screenplay"},
}


@dataclass
class KnowledgeGraph:
    forward: dict[str, dict[str, set[str]]]
    reverse: dict[str, dict[str, set[str]]]
    adjacency: dict[str, list[tuple[str, str, str]]]
    node_types: dict[str, set[str]]


@dataclass
class Frontier:
    hop: int
    candidates: Counter[str]
    edge_count: int
    relation_counts: Counter[str]
    role: str


def load_kg(path: Path) -> KnowledgeGraph:
    forward: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    reverse: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    adjacency: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    node_types: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("|")
            if len(fields) != 3:
                raise ValueError(
                    f"{path}:{line_number}: expected subject|relation|object"
                )
            subject, relation, obj = fields
            obj_type = REL_TO_TYPE.get(relation, relation)
            forward[relation][subject].add(obj)
            reverse[relation][obj].add(subject)
            node_types[subject].add("movie")
            node_types[obj].add(obj_type)
            adjacency[subject].append((obj, relation, obj_type))
            adjacency[obj].append((subject, f"reverse:{relation}", "movie"))
    return KnowledgeGraph(forward, reverse, adjacency, node_types)


def load_questions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Question file must contain a JSON list")
    return payload


def parse_subject(item: dict[str, Any]) -> str:
    if item.get("topic_entity"):
        return str(item["topic_entity"])
    question = str(item.get("question", ""))
    left = question.find("[")
    right = question.find("]", left + 1)
    if left < 0 or right < 0:
        raise ValueError("Missing topic_entity and bracketed subject")
    return question[left + 1 : right]


def parse_gold(item: dict[str, Any]) -> set[str]:
    values = item.get("answer", [])
    if isinstance(values, str):
        return {value for value in values.split("|") if value}
    return {str(value) for value in values}


def true_hop(item: dict[str, Any]) -> int:
    if item.get("hop") is not None:
        return int(item["hop"])
    return max(1, len(str(item["qtype"]).split("_to_")) - 1)


def target_type_for_qtype(qtype: str) -> str:
    target = qtype.strip().split("_to_")[-1]
    return TYPE_ALIASES.get(target, target)


def relation_for_step(source_type: str, target_type: str) -> tuple[str, str]:
    source_type = TYPE_ALIASES.get(source_type, source_type)
    target_type = TYPE_ALIASES.get(target_type, target_type)
    if target_type == "movie":
        return TYPE_TO_RELATION[source_type], "reverse"
    return TYPE_TO_RELATION[target_type], "forward"


def expand_qtype_hop(
    frontier: set[str],
    source_type: str,
    target_type: str,
    graph: KnowledgeGraph,
) -> tuple[Counter[str], int, Counter[str]]:
    relation, direction = relation_for_step(source_type, target_type)
    table = (
        graph.forward[relation]
        if direction == "forward"
        else graph.reverse[relation]
    )
    candidates: Counter[str] = Counter()
    edge_count = 0
    for node in frontier:
        neighbors = table.get(node, set())
        edge_count += len(neighbors)
        candidates.update(neighbors)
    return (
        candidates,
        edge_count,
        Counter({f"{direction}:{relation}": edge_count}),
    )


def expand_padding_hop(
    frontier: set[str],
    graph: KnowledgeGraph,
) -> tuple[Counter[str], int, Counter[str]]:
    candidates: Counter[str] = Counter()
    relations: Counter[str] = Counter()
    edge_count = 0
    for node in frontier:
        for neighbor, relation, _neighbor_type in graph.adjacency.get(node, []):
            candidates[neighbor] += 1
            relations[relation] += 1
            edge_count += 1
    return candidates, edge_count, relations


def expose_frontiers(
    item: dict[str, Any],
    graph: KnowledgeGraph,
    max_hops: int,
) -> list[Frontier]:
    types = str(item["qtype"]).strip().split("_to_")
    frontier = {parse_subject(item)}
    exposed: list[Frontier] = []
    for hop in range(1, max_hops + 1):
        if hop <= len(types) - 1:
            candidates, edge_count, relations = expand_qtype_hop(
                frontier,
                types[hop - 1],
                types[hop],
                graph,
            )
            role = "qtype_path"
        else:
            candidates, edge_count, relations = expand_padding_hop(
                frontier, graph
            )
            role = "fixed_hop_padding"
        exposed.append(
            Frontier(hop, candidates, edge_count, relations, role)
        )
        frontier = set(candidates)
        if not frontier:
            break
    return exposed


def relation_overlap(
    relation_counts: Counter[str],
    question_terms: set[str],
) -> float:
    total = sum(relation_counts.values())
    if not total or not question_terms:
        return 0.0
    weighted = 0.0
    for relation, count in relation_counts.items():
        base = relation.split(":", 1)[-1]
        relation_terms = informative_terms(base.replace("_", " "))
        relation_terms.update(RELATION_HINTS.get(base, set()))
        weighted += count * (
            len(relation_terms & question_terms) / len(question_terms)
        )
    return min(1.0, weighted / total)


def target_nodes(
    candidates: Iterable[str],
    target_type: str,
    graph: KnowledgeGraph,
) -> set[str]:
    return {
        node
        for node in candidates
        if target_type in graph.node_types.get(node, set())
    }


def precision_recall_f1(
    predicted: set[str], gold: set[str]
) -> dict[str, float]:
    correct = len(predicted & gold)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(gold) if gold else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "exact_match": float(predicted == gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def infer_setup_mass_max(
    setup_items: list[dict[str, Any]],
    graph: KnowledgeGraph,
    max_hops: int,
) -> int:
    maximum = 1
    for item in setup_items:
        for frontier in expose_frontiers(item, graph, max_hops):
            maximum = max(
                maximum,
                frontier.edge_count + len(frontier.candidates),
            )
    return maximum


def evaluate_question(
    item: dict[str, Any],
    graph: KnowledgeGraph,
    *,
    mode: str,
    max_hops: int,
    setup_mass_max: int,
    config: ControllerConfig,
) -> dict[str, Any]:
    question = str(item["question"])
    question_terms = informative_terms(question) - informative_terms(
        parse_subject(item)
    )
    target_type = target_type_for_qtype(str(item["qtype"]))
    gold = parse_gold(item)
    frontiers = expose_frontiers(item, graph, max_hops)
    controller = AdaptiveAEC(config)
    retained_nodes: set[str] = set()
    prediction: set[str] = set()
    trace: list[dict[str, Any]] = []
    scanned_edges = 0
    accepted_edges = 0
    accepted_context_nodes = 0
    accepted_hops = 0

    for frontier in frontiers:
        scanned_edges += frontier.edge_count
        is_last_cap = frontier.hop >= max_hops
        if mode == "adaptive":
            features = metaqa_signal_noise(
                relation_label_overlap=relation_overlap(
                    frontier.relation_counts, question_terms
                ),
                candidate_counts=frontier.candidates,
                retained_nodes=retained_nodes,
                edge_count=frontier.edge_count,
                hop=frontier.hop,
                setup_mass_max=setup_mass_max,
            )
            decision = controller.observe(
                features.signal,
                features.noise,
                frontier_nonempty=bool(frontier.candidates),
                has_next=bool(frontier.candidates),
                at_max_hop=is_last_cap,
            )
            retain = decision.retain
            decision_record = decision.to_dict()
            statistics = features.statistics
        else:
            retain = bool(frontier.candidates)
            decision_record = {
                "hop": frontier.hop,
                "retain": retain,
                "action": "retain" if retain else "skip",
                "stop": is_last_cap or not frontier.candidates,
                "stop_reason": (
                    "max_hop_reached"
                    if is_last_cap
                    else "no_next_frontier"
                    if not frontier.candidates
                    else None
                ),
            }
            statistics = {}

        if retain:
            accepted_hops += 1
            accepted_edges += frontier.edge_count
            accepted_context_nodes += len(frontier.candidates)
            retained_nodes.update(frontier.candidates)
            prediction.update(
                target_nodes(frontier.candidates, target_type, graph)
            )

        trace.append(
            {
                "hop": frontier.hop,
                "role": frontier.role,
                "frontier_nodes": len(frontier.candidates),
                "scanned_edges": frontier.edge_count,
                "accepted_edges": frontier.edge_count if retain else 0,
                "statistics": statistics,
                "decision": decision_record,
            }
        )
        if decision_record["stop"]:
            break

    scores = precision_recall_f1(prediction, gold)
    return {
        "id": item.get("id"),
        "true_hop": true_hop(item),
        **scores,
        "predicted_count": len(prediction),
        "gold_count": len(gold),
        "expanded_hops": len(trace),
        "accepted_hops": accepted_hops,
        "scanned_edges": scanned_edges,
        "accepted_edges": accepted_edges,
        "accepted_context_nodes": accepted_context_nodes,
        "prediction": sorted(prediction),
        "trace": trace,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_fields = [
        "exact_match",
        "precision",
        "recall",
        "f1",
        "predicted_count",
        "gold_count",
        "expanded_hops",
        "accepted_hops",
        "scanned_edges",
        "accepted_edges",
        "accepted_context_nodes",
    ]
    if not rows:
        return {"count": 0}
    return {
        "count": len(rows),
        **{
            field: sum(float(row[field]) for row in rows) / len(rows)
            for field in metric_fields
        },
    }


def evaluate_dataset(
    items: list[dict[str, Any]],
    graph: KnowledgeGraph,
    *,
    mode: str,
    max_hops: int,
    setup_mass_max: int,
    config: ControllerConfig,
    progress_every: int = 1000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        rows.append(
            evaluate_question(
                item,
                graph,
                mode=mode,
                max_hops=max_hops,
                setup_mass_max=setup_mass_max,
                config=config,
            )
        )
        if progress_every and index % progress_every == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "completed": index,
                        "total": len(items),
                    }
                ),
                flush=True,
            )
    by_hop = {
        str(hop): summarize(
            [row for row in rows if int(row["true_hop"]) == hop]
        )
        for hop in (1, 2, 3)
    }
    summary = {
        "mode": mode,
        "config": asdict(config),
        "setup_mass_max": setup_mass_max,
        "overall": summarize(rows),
        "by_true_hop": by_hop,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return summary, rows


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", default="results/metaqa")
    parser.add_argument("--mode", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--max-hops", type=int, default=3)
    parser.add_argument("--skip-first", type=int, default=100)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.95)
    parser.add_argument("--skip-budget", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    graph = load_kg(Path(args.kb))
    all_items = load_questions(Path(args.questions))
    setup_items = all_items[: args.skip_first]
    evaluation_items = all_items[args.skip_first :]
    if args.limit is not None:
        evaluation_items = evaluation_items[: args.limit]
    setup_mass_max = infer_setup_mass_max(
        setup_items or all_items[:1],
        graph,
        args.max_hops,
    )
    config = ControllerConfig(
        tau=args.tau,
        delta=args.delta,
        skip_budget=args.skip_budget,
    )
    summary, rows = evaluate_dataset(
        evaluation_items,
        graph,
        mode=args.mode,
        max_hops=args.max_hops,
        setup_mass_max=setup_mass_max,
        config=config,
        progress_every=args.progress_every,
    )
    output = Path(args.output)
    save_json(output / "summary.json", summary)
    save_json(output / "per_question.json", rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
