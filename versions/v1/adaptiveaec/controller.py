"""Backbone-independent retain--skip--stop controller.

The implementation follows the equations in the paper:

  rho_h = S_h / (N_h + epsilon)

A frontier is low density when rho_h is below ``tau`` or its relative drop
from the best previously observed density is greater than ``delta``. Low
frontiers are skipped. The controller stops when the cumulative number of
skips reaches ``skip_budget``. Retained frontiers do not reset that counter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any


def _clip01(value: float) -> float:
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"Expected a finite statistic, got {value!r}")
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class ControllerConfig:
    """The three controller hyperparameters used in the paper."""

    tau: float
    delta: float
    skip_budget: int
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if self.tau < 0:
            raise ValueError("tau must be non-negative")
        if not 0 <= self.delta <= 1:
            raise ValueError("delta must lie in [0, 1]")
        if self.skip_budget < 1:
            raise ValueError("skip_budget must be at least one")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")


@dataclass(frozen=True)
class FrontierDecision:
    hop: int
    signal: float
    noise: float
    density: float
    previous_best_density: float | None
    relative_drop: float
    low_absolute: bool
    low_relative: bool
    low_density: bool
    retain: bool
    action: str
    cumulative_skips: int
    stop: bool
    stop_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptiveAEC:
    """Stateful controller for one query's exposed frontier stream."""

    def __init__(self, config: ControllerConfig):
        self.config = config
        self._densities: list[float] = []
        self._skip_count = 0
        self._hop = 0
        self._stopped = False

    @property
    def cumulative_skips(self) -> int:
        return self._skip_count

    @property
    def densities(self) -> tuple[float, ...]:
        return tuple(self._densities)

    def observe(
        self,
        signal: float,
        noise: float,
        *,
        frontier_nonempty: bool = True,
        has_next: bool = True,
        at_max_hop: bool = False,
    ) -> FrontierDecision:
        """Score one exposed frontier and return its admission/stop decision.

        ``has_next`` describes whether the unchanged backbone can expose a
        later frontier. The current frontier is admitted or skipped before the
        stop condition is evaluated.
        """

        if self._stopped:
            raise RuntimeError("Cannot observe another frontier after stopping")

        self._hop += 1
        signal = _clip01(signal)
        noise = _clip01(noise)
        density = signal / (noise + self.config.epsilon)
        previous_best = max(self._densities) if self._densities else None

        low_absolute = density < self.config.tau
        if previous_best is None:
            relative_drop = 0.0
            low_relative = False
        else:
            relative_drop = max(
                0.0,
                (previous_best - density)
                / (previous_best + self.config.epsilon),
            )
            low_relative = relative_drop > self.config.delta

        low_density = bool(
            frontier_nonempty and (low_absolute or low_relative)
        )
        retain = bool(frontier_nonempty and not low_density)
        if low_density:
            self._skip_count += 1
        if frontier_nonempty:
            self._densities.append(density)

        stop_reason: str | None = None
        if not frontier_nonempty or not has_next:
            stop_reason = "no_next_frontier"
        elif self._skip_count >= self.config.skip_budget:
            stop_reason = "skip_budget_exhausted"
        elif at_max_hop:
            stop_reason = "max_hop_reached"

        stop = stop_reason is not None
        self._stopped = stop
        return FrontierDecision(
            hop=self._hop,
            signal=signal,
            noise=noise,
            density=density,
            previous_best_density=previous_best,
            relative_drop=relative_drop,
            low_absolute=low_absolute,
            low_relative=low_relative,
            low_density=low_density,
            retain=retain,
            action="retain" if retain else "skip",
            cumulative_skips=self._skip_count,
            stop=stop,
            stop_reason=stop_reason,
        )
