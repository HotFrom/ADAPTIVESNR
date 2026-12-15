"""Minimal reference implementation of AdaptiveAEC."""

from .controller import AdaptiveAEC, ControllerConfig, FrontierDecision
from .features import (
    SignalNoise,
    informative_terms,
    llm_signal_noise,
    metaqa_signal_noise,
)

__all__ = [
    "AdaptiveAEC",
    "ControllerConfig",
    "FrontierDecision",
    "SignalNoise",
    "informative_terms",
    "llm_signal_noise",
    "metaqa_signal_noise",
]
