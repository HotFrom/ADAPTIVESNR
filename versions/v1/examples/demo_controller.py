#!/usr/bin/env python3
"""Small deterministic trace showing retain--skip--retain--skip/stop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptiveaec import AdaptiveAEC, ControllerConfig


def main() -> None:
    controller = AdaptiveAEC(
        ControllerConfig(tau=0.35, delta=0.65, skip_budget=2)
    )
    observations = [
        (0.90, 0.10),
        (0.02, 0.98),
        (0.80, 0.20),
        (0.01, 0.99),
    ]
    trace = []
    for index, (signal, noise) in enumerate(observations, start=1):
        decision = controller.observe(
            signal,
            noise,
            has_next=True,
            at_max_hop=index == len(observations),
        )
        trace.append(decision.to_dict())
        if decision.stop:
            break
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
