#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from run_metaqa_mixed_qtype_fixed3_hopstop import (
    expand_step,
    hop_utility,
    load_kg,
    normalize_tokens,
    parse_subject,
    save_json,
    target_counts,
    target_type_for_qtype,
)
from run_metaqa_our_adaptive_snr_kg import AdaptiveSNRSettings, prf


METRIC_FIELDS = (
    "exact_match",
    "precision",
    "recall",
    "f1",
    "predicted_count",
    "gold_count",
    "expanded_hops",
    "accepted_hops",
    "expanded_edges",
    "accepted_edges",
    "accepted_context_nodes",
)


@dataclass(frozen=True)
class GridConfig:
    tau: float
    delta: float
    patience: int

    @property
    def config_id(self) -> str:
        tau_text = f"{self.tau:.3f}".rstrip("0").rstrip(".")
        delta_text = f"{self.delta:.3f}".rstrip("0").rstrip(".")
        return f"tau={tau_text}|delta={delta_text}|p={self.patience}"


@dataclass
class QueryState:
    active: bool = True
    keep_mask: int = 0
    low_rounds: int = 0
    snr_history: list[float] = field(default_factory=list)
    expanded_hops: int = 0
    stop_reason: str = "max_hops_exhausted"


def parse_float_list(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("Expected at least one float")
    return result


def parse_int_list(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    if any(item < 1 for item in result):
        raise argparse.ArgumentTypeError("Patience values must be >= 1")
    return result


def parse_gold(item: dict[str, Any]) -> set[str]:
    answers = item.get("answer", [])
    if isinstance(answers, str):
        return set(answers.split("|")) if answers else set()
    return {str(value) for value in answers}


def true_hop(item: dict[str, Any]) -> int:
    return int(
        item.get("hop")
        or len(str(item["qtype"]).strip().split("_to_")) - 1
    )


def new_aggregate() -> dict[str, Any]:
    return {
        "count": 0,
        "sums": {field: 0.0 for field in METRIC_FIELDS},
        "stop_reasons": Counter(),
    }


def add_to_aggregate(
    aggregate: dict[str, Any],
    outcome: dict[str, float | int],
    stop_reason: str,
) -> None:
    aggregate["count"] += 1
    for field in METRIC_FIELDS:
        aggregate["sums"][field] += float(outcome[field])
    aggregate["stop_reasons"][stop_reason] += 1


def summarize_aggregate(aggregate: dict[str, Any]) -> dict[str, Any]:
    count = int(aggregate["count"])
    if count == 0:
        return {"count": 0}
    sums = aggregate["sums"]
    return {
        "count": count,
        "exact_match": sums["exact_match"] / count,
        "precision": sums["precision"] / count,
        "recall": sums["recall"] / count,
        "f1": sums["f1"] / count,
        "avg_predicted_count": sums["predicted_count"] / count,
        "avg_gold_count": sums["gold_count"] / count,
        "avg_expanded_hops": sums["expanded_hops"] / count,
        "avg_accepted_hops": sums["accepted_hops"] / count,
        "avg_expanded_edges": sums["expanded_edges"] / count,
        "avg_accepted_edges": sums["accepted_edges"] / count,
        "avg_accepted_context_nodes": (
            sums["accepted_context_nodes"] / count
        ),
        "stop_reasons": dict(aggregate["stop_reasons"].most_common()),
    }


def seen_nodes_for_mask(
    start: str,
    prior_candidate_nodes: list[set[str]],
    keep_mask: int,
) -> set[str]:
    seen = {start}
    for hop_index, nodes in enumerate(prior_candidate_nodes):
        if keep_mask & (1 << hop_index):
            seen.update(nodes)
    return seen


def evaluate_question_grid(
    item: dict[str, Any],
    configs: list[GridConfig],
    forward: dict[str, dict[str, set[str]]],
    reverse: dict[str, dict[str, set[str]]],
    adjacency: dict[str, list[tuple[str, str, str]]],
    node_types: dict[str, set[str]],
    utility_settings: AdaptiveSNRSettings,
    max_hops: int,
    min_hops_before_stop: int,
) -> tuple[list[dict[str, float | int]], list[str]]:
    question = str(item["question"])
    qtype = str(item["qtype"])
    types = qtype.strip().split("_to_")
    start = parse_subject(item)
    gold = parse_gold(item)
    target_type = target_type_for_qtype(qtype)
    question_tokens = normalize_tokens(question) - normalize_tokens(start)

    states = [QueryState() for _ in configs]
    fixed_frontier = {start}
    candidate_nodes_by_hop: list[set[str]] = []
    target_sets_by_hop: list[set[str]] = []
    edge_counts: list[int] = []
    context_node_counts: list[int] = []

    for hop in range(1, max_hops + 1):
        if not any(state.active for state in states):
            break
        candidates, edge_count, relation_counts, _meta = expand_step(
            fixed_frontier,
            types,
            hop,
            forward,
            reverse,
            adjacency,
        )
        candidate_nodes = set(candidates)
        hop_targets = set(target_counts(candidates, target_type, node_types))
        candidate_nodes_by_hop.append(candidate_nodes)
        target_sets_by_hop.append(hop_targets)
        edge_counts.append(edge_count)
        context_node_counts.append(len(candidate_nodes))

        score_by_mask: dict[int, dict[str, Any]] = {}
        active_masks = {state.keep_mask for state in states if state.active}
        for keep_mask in active_masks:
            seen_nodes = seen_nodes_for_mask(
                start, candidate_nodes_by_hop[:-1], keep_mask
            )
            score_by_mask[keep_mask] = hop_utility(
                candidates,
                edge_count,
                relation_counts,
                hop,
                question_tokens,
                seen_nodes,
                utility_settings,
            )

        for config, state in zip(configs, states):
            if not state.active:
                continue
            score = score_by_mask[state.keep_mask]
            snr = float(score["snr"])
            best_snr = max(state.snr_history) if state.snr_history else None
            absolute_low = snr < config.tau
            relative_low = (
                best_snr is not None
                and snr < (1.0 - config.delta) * best_snr
            )
            utility_low = float(score["marginal_utility"]) < 0.0
            is_low = absolute_low or relative_low or utility_low
            state.expanded_hops += 1

            if is_low:
                state.low_rounds += 1
            else:
                state.snr_history.append(snr)

            should_stop = (
                hop >= max(min_hops_before_stop, 1)
                and state.low_rounds >= config.patience
            )
            keep_hop = bool(candidate_nodes) and not is_low and not should_stop
            if keep_hop:
                state.keep_mask |= 1 << (hop - 1)

            if should_stop:
                state.active = False
                if utility_low:
                    state.stop_reason = "negative_marginal_utility"
                elif absolute_low and relative_low:
                    state.stop_reason = "adaptive_floor_and_relative_drop"
                elif absolute_low:
                    state.stop_reason = "adaptive_floor"
                else:
                    state.stop_reason = "relative_drop"
            elif not candidate_nodes:
                state.active = False
                state.stop_reason = "empty_frontier"

        fixed_frontier = candidate_nodes
        if not fixed_frontier:
            break

    outcome_cache: dict[tuple[int, int], dict[str, float | int]] = {}
    outcomes: list[dict[str, float | int]] = []
    stop_reasons: list[str] = []
    for state in states:
        cache_key = (state.keep_mask, state.expanded_hops)
        if cache_key not in outcome_cache:
            selected_targets: set[str] = set()
            for hop_index, hop_targets in enumerate(target_sets_by_hop):
                if state.keep_mask & (1 << hop_index):
                    selected_targets.update(hop_targets)
            answer_scores = prf(selected_targets, gold)
            expanded_hops = min(state.expanded_hops, len(edge_counts))
            outcome_cache[cache_key] = {
                **answer_scores,
                "predicted_count": len(selected_targets),
                "gold_count": len(gold),
                "expanded_hops": expanded_hops,
                "accepted_hops": state.keep_mask.bit_count(),
                "expanded_edges": sum(edge_counts[:expanded_hops]),
                "accepted_edges": sum(
                    edge_count
                    for hop_index, edge_count in enumerate(edge_counts)
                    if state.keep_mask & (1 << hop_index)
                ),
                "accepted_context_nodes": sum(
                    node_count
                    for hop_index, node_count in enumerate(
                        context_node_counts
                    )
                    if state.keep_mask & (1 << hop_index)
                ),
            }
        outcomes.append(outcome_cache[cache_key])
        stop_reasons.append(state.stop_reason)
    return outcomes, stop_reasons


def config_row(
    config: GridConfig,
    summary: dict[str, Any],
    default_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "config_id": config.config_id,
        "tau": config.tau,
        "delta": config.delta,
        "patience": config.patience,
        **{
            key: value
            for key, value in summary.items()
            if key != "stop_reasons"
        },
        "recall_change_vs_default": (
            summary["recall"] - default_summary["recall"]
        ),
        "f1_change_vs_default": summary["f1"] - default_summary["f1"],
        "accepted_edges_ratio_vs_default": (
            summary["avg_accepted_edges"]
            / default_summary["avg_accepted_edges"]
            if default_summary["avg_accepted_edges"]
            else None
        ),
        "stop_reasons": json.dumps(
            summary.get("stop_reasons", {}), ensure_ascii=False, sort_keys=True
        ),
    }


def metric_point(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        round(float(row["recall"]), 12),
        round(float(row["f1"]), 12),
        round(float(row["avg_accepted_edges"]), 12),
    )


def pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points: dict[tuple[float, float, float], list[str]] = {}
    representative: dict[tuple[float, float, float], dict[str, Any]] = {}
    for row in rows:
        point = metric_point(row)
        points.setdefault(point, []).append(str(row["config_id"]))
        representative.setdefault(point, row)

    result: list[dict[str, Any]] = []
    for point, config_ids in points.items():
        recall_a, f1_a, edges_a = point
        dominated = False
        for other in points:
            if other == point:
                continue
            recall_b, f1_b, edges_b = other
            no_worse = (
                recall_b >= recall_a
                and f1_b >= f1_a
                and edges_b <= edges_a
            )
            strictly_better = (
                recall_b > recall_a
                or f1_b > f1_a
                or edges_b < edges_a
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            row = representative[point]
            result.append(
                {
                    "config_ids": sorted(config_ids),
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "avg_accepted_edges": row["avg_accepted_edges"],
                    "avg_accepted_context_nodes": row[
                        "avg_accepted_context_nodes"
                    ],
                }
            )
    result.sort(
        key=lambda row: (
            -float(row["recall"]),
            -float(row["f1"]),
            float(row["avg_accepted_edges"]),
        )
    )
    return result


def region_summary(
    rows: list[dict[str, Any]],
    predicate: Any,
) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    return {
        "count": len(selected),
        "config_ids": [row["config_id"] for row in selected],
        "tau_values": sorted({row["tau"] for row in selected}),
        "delta_values": sorted({row["delta"] for row in selected}),
        "patience_values": sorted({row["patience"] for row in selected}),
        "recall_range": (
            [
                min(row["recall"] for row in selected),
                max(row["recall"] for row in selected),
            ]
            if selected
            else None
        ),
        "f1_range": (
            [
                min(row["f1"] for row in selected),
                max(row["f1"] for row in selected),
            ]
            if selected
            else None
        ),
        "accepted_edges_range": (
            [
                min(row["avg_accepted_edges"] for row in selected),
                max(row["avg_accepted_edges"] for row in selected),
            ]
            if selected
            else None
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root", default="/home/hotform/nips/datasets/metaqa"
    )
    parser.add_argument(
        "--mixed_file",
        default="/home/hotform/nips/datasets/metaqa/mixed_test_all/metaqa_mixed_1_2_3hop_test_all_interleaved.json",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/hotform/nips/results/metaqa/hyperparameter_sensitivity_mixed_test",
    )
    parser.add_argument(
        "--taus",
        type=parse_float_list,
        default=parse_float_list("0.02,0.05,0.10,0.20,0.35"),
    )
    parser.add_argument(
        "--deltas",
        type=parse_float_list,
        default=parse_float_list("0.50,0.65,0.80,0.95,0.99"),
    )
    parser.add_argument(
        "--patiences",
        type=parse_int_list,
        default=parse_int_list("1,2,3"),
    )
    parser.add_argument("--default_tau", type=float, default=0.05)
    parser.add_argument("--default_delta", type=float, default=0.95)
    parser.add_argument("--default_patience", type=int, default=2)
    parser.add_argument("--utility_lambda", type=float, default=0.20)
    parser.add_argument("--max_hops", type=int, default=3)
    parser.add_argument("--min_hops_before_stop", type=int, default=1)
    parser.add_argument(
        "--skip",
        type=int,
        default=100,
        help="Exclude the label-free setup examples from final evaluation.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress_every", type=int, default=1000)
    args = parser.parse_args()

    configs = [
        GridConfig(tau=tau, delta=delta, patience=patience)
        for tau in args.taus
        for delta in args.deltas
        for patience in args.patiences
    ]
    default_config = GridConfig(
        args.default_tau, args.default_delta, args.default_patience
    )
    if default_config not in configs:
        raise ValueError(
            f"Default config {default_config.config_id} is not in the grid"
        )
    default_index = configs.index(default_config)

    mixed_file = Path(args.mixed_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_items = json.loads(mixed_file.read_text(encoding="utf-8"))
    items = all_items[args.skip :]
    if args.limit is not None:
        items = items[: args.limit]
    print(
        json.dumps(
            {
                "event": "dataset_loaded",
                "source_questions": len(all_items),
                "skip": args.skip,
                "evaluation_questions": len(items),
                "grid_configs": len(configs),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    forward, reverse, adjacency, node_types = load_kg(
        Path(args.data_root) / "kg/kb.txt"
    )
    print(json.dumps({"event": "kg_loaded"}, ensure_ascii=False), flush=True)

    utility_settings = AdaptiveSNRSettings(
        tau=0.0,
        delta=0.0,
        utility_lambda=args.utility_lambda,
        patience=max(args.patiences),
    )
    overall = [new_aggregate() for _ in configs]
    by_hop = [
        {hop: new_aggregate() for hop in (1, 2, 3)}
        for _ in configs
    ]
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, item in enumerate(items):
        try:
            outcomes, stop_reasons = evaluate_question_grid(
                item,
                configs,
                forward,
                reverse,
                adjacency,
                node_types,
                utility_settings,
                args.max_hops,
                args.min_hops_before_stop,
            )
            depth = true_hop(item)
            for config_index, (outcome, stop_reason) in enumerate(
                zip(outcomes, stop_reasons)
            ):
                add_to_aggregate(
                    overall[config_index], outcome, stop_reason
                )
                add_to_aggregate(
                    by_hop[config_index][depth], outcome, stop_reason
                )
        except Exception as exc:
            failures.append(
                {
                    "evaluation_index": index,
                    "source_index": index + args.skip,
                    "id": item.get("id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        done = index + 1
        if (
            done == 1
            or done % max(args.progress_every, 1) == 0
            or done == len(items)
        ):
            partial_default = summarize_aggregate(overall[default_index])
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "questions_done": done,
                        "questions_total": len(items),
                        "failures": len(failures),
                        "elapsed_seconds": round(
                            time.perf_counter() - started, 3
                        ),
                        "default_config": default_config.config_id,
                        "default_recall": partial_default.get("recall"),
                        "default_f1": partial_default.get("f1"),
                        "default_accepted_edges": partial_default.get(
                            "avg_accepted_edges"
                        ),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    summaries = [summarize_aggregate(aggregate) for aggregate in overall]
    default_summary = summaries[default_index]
    rows = [
        config_row(config, summary, default_summary)
        for config, summary in zip(configs, summaries)
    ]
    rows.sort(
        key=lambda row: (
            float(row["tau"]),
            float(row["delta"]),
            int(row["patience"]),
        )
    )
    per_hop = {
        config.config_id: {
            f"{hop}-hop": summarize_aggregate(by_hop[index][hop])
            for hop in (1, 2, 3)
        }
        for index, config in enumerate(configs)
    }
    default_row = next(
        row for row in rows if row["config_id"] == default_config.config_id
    )
    paper_reference = {
        "evaluation_questions": 38993,
        "recall": 0.9951,
        "f1": 0.9193,
        "avg_accepted_hops": 2.57,
        "avg_accepted_edges": 48.19,
        "avg_accepted_context_nodes": 42.37,
    }
    paper_reference_delta = {
        key: (
            default_row[key] - expected
            if key in default_row and isinstance(default_row[key], (int, float))
            else None
        )
        for key, expected in paper_reference.items()
        if key != "evaluation_questions"
    }

    analysis = {
        "experiment": "MetaQA AdaptiveAEC three-hyperparameter sensitivity",
        "dataset": "MetaQA mixed 1/2/3-hop held-out test",
        "mixed_file": str(mixed_file),
        "source_questions": len(all_items),
        "skip": args.skip,
        "evaluation_questions": len(items),
        "failures": len(failures),
        "grid": {
            "taus": args.taus,
            "deltas": args.deltas,
            "patiences": args.patiences,
            "config_count": len(configs),
            "utility_lambda": args.utility_lambda,
            "max_hops": args.max_hops,
            "min_hops_before_stop": args.min_hops_before_stop,
            "cumulative_skip_noreset": True,
        },
        "default_config": default_config.config_id,
        "default_result": default_row,
        "paper_reference_rounded": paper_reference,
        "default_minus_paper_reference": paper_reference_delta,
        "stable_regions": {
            "recall_at_least_0.99_and_f1_at_least_0.90": region_summary(
                rows,
                lambda row: row["recall"] >= 0.99 and row["f1"] >= 0.90,
            ),
            "within_0.5_recall_point_and_1_f1_point_of_default": region_summary(
                rows,
                lambda row: (
                    row["recall"] >= default_row["recall"] - 0.005
                    and row["f1"] >= default_row["f1"] - 0.01
                ),
            ),
            "near_default_and_no_more_than_25_percent_extra_edges": region_summary(
                rows,
                lambda row: (
                    row["recall"] >= default_row["recall"] - 0.005
                    and row["f1"] >= default_row["f1"] - 0.01
                    and row["avg_accepted_edges"]
                    <= default_row["avg_accepted_edges"] * 1.25
                ),
            ),
        },
        "one_factor_slices": {
            "tau": [
                row
                for row in rows
                if math.isclose(row["delta"], default_config.delta)
                and row["patience"] == default_config.patience
            ],
            "delta": [
                row
                for row in rows
                if math.isclose(row["tau"], default_config.tau)
                and row["patience"] == default_config.patience
            ],
            "patience": [
                row
                for row in rows
                if math.isclose(row["tau"], default_config.tau)
                and math.isclose(row["delta"], default_config.delta)
            ],
        },
        "pareto_frontier": pareto_frontier(rows),
        "runtime_seconds": time.perf_counter() - started,
    }

    write_csv(output_dir / "grid_results.csv", rows)
    save_json(output_dir / "analysis.json", analysis)
    save_json(output_dir / "per_hop_results.json", per_hop)
    save_json(output_dir / "failures.json", failures)
    print(
        json.dumps(
            {
                "event": "done",
                "evaluation_questions": len(items),
                "grid_configs": len(configs),
                "failures": len(failures),
                "runtime_seconds": analysis["runtime_seconds"],
                "default_config": default_config.config_id,
                "default_result": {
                    key: default_row[key]
                    for key in (
                        "recall",
                        "f1",
                        "avg_accepted_hops",
                        "avg_expanded_edges",
                        "avg_accepted_edges",
                        "avg_accepted_context_nodes",
                    )
                },
                "stable_config_count": analysis["stable_regions"][
                    "recall_at_least_0.99_and_f1_at_least_0.90"
                ]["count"],
                "pareto_point_count": len(analysis["pareto_frontier"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
