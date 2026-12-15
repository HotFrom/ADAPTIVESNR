from __future__ import annotations

import unittest

from adaptiveaec import AdaptiveAEC, ControllerConfig


class ControllerTests(unittest.TestCase):
    def test_skip_does_not_block_a_later_retain(self) -> None:
        controller = AdaptiveAEC(
            ControllerConfig(tau=0.35, delta=0.65, skip_budget=2)
        )
        first = controller.observe(0.90, 0.10)
        second = controller.observe(0.02, 0.98)
        third = controller.observe(0.80, 0.20)
        self.assertTrue(first.retain)
        self.assertFalse(second.retain)
        self.assertFalse(second.stop)
        self.assertTrue(third.retain)
        self.assertEqual(third.cumulative_skips, 1)

    def test_retain_does_not_reset_cumulative_skip_count(self) -> None:
        controller = AdaptiveAEC(
            ControllerConfig(tau=0.35, delta=0.65, skip_budget=2)
        )
        controller.observe(0.90, 0.10)
        controller.observe(0.02, 0.98)
        middle = controller.observe(0.80, 0.20)
        final = controller.observe(0.01, 0.99)
        self.assertTrue(middle.retain)
        self.assertEqual(middle.cumulative_skips, 1)
        self.assertTrue(final.stop)
        self.assertEqual(final.stop_reason, "skip_budget_exhausted")

    def test_relative_drop_is_ignored_on_first_frontier(self) -> None:
        controller = AdaptiveAEC(
            ControllerConfig(tau=0.05, delta=0.95, skip_budget=2)
        )
        decision = controller.observe(0.20, 0.80)
        self.assertFalse(decision.low_relative)


if __name__ == "__main__":
    unittest.main()
