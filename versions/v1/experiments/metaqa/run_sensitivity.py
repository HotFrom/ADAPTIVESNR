#!/usr/bin/env python3
"""Run the paper's 5 x 5 x 3 MetaQA controller grid."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict
from pathlib import Path

from run_metaqa import (
    ControllerConfig,
    evaluate_dataset,
    infer_setup_mass_max,
    load_kg,
    load_questions,
    save_json,
)


def parse_float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", default="results/metaqa_sensitivity")
    parser.add_argument("--skip-first", type=int, default=100)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-hops", type=int, default=3)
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
        "--skip-budgets",
        type=parse_int_list,
        default=parse_int_list("1,2,3"),
    )
    args = parser.parse_args()

    graph = load_kg(Path(args.kb))
    all_items = load_questions(Path(args.questions))
    setup_items = all_items[: args.skip_first] or all_items[:1]
    evaluation_items = all_items[args.skip_first :]
    if args.limit is not None:
        evaluation_items = evaluation_items[: args.limit]
    mass_max = infer_setup_mass_max(setup_items, graph, args.max_hops)
    rows: list[dict[str, object]] = []
    for tau, delta, skip_budget in itertools.product(
        args.taus, args.deltas, args.skip_budgets
    ):
        config = ControllerConfig(tau, delta, skip_budget)
        summary, _details = evaluate_dataset(
            evaluation_items,
            graph,
            mode="adaptive",
            max_hops=args.max_hops,
            setup_mass_max=mass_max,
            config=config,
            progress_every=0,
        )
        rows.append(
            {
                **asdict(config),
                **summary["overall"],
            }
        )
        print(json.dumps(rows[-1]), flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(
        output / "summary.json",
        {
            "config_count": len(rows),
            "setup_mass_max": mass_max,
            "rows": rows,
        },
    )
    with (output / "grid.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
