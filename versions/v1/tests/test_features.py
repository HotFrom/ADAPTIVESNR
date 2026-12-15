from __future__ import annotations

import unittest

from adaptiveaec.features import llm_signal_noise, metaqa_signal_noise


class FeatureTests(unittest.TestCase):
    def test_llm_features_use_unit_weight_means(self) -> None:
        result = llm_signal_noise(
            relation_scores=[1.0, 0.5],
            next_frontier_scores=[0.5],
            chunk_query_overlaps=[0.25],
            current_terms={"new"},
            retained_term_sets=[],
        )
        self.assertAlmostEqual(result.signal, 0.625)
        self.assertAlmostEqual(result.noise, 0.125)
        self.assertAlmostEqual(result.statistics["novelty"], 1.0)

    def test_metaqa_features_are_label_free(self) -> None:
        result = metaqa_signal_noise(
            relation_label_overlap=0.5,
            candidate_counts={"new": 3, "seen": 1},
            retained_nodes={"seen"},
            edge_count=4,
            hop=1,
            setup_mass_max=20,
        )
        self.assertAlmostEqual(result.statistics["novelty"], 0.5)
        self.assertAlmostEqual(result.statistics["concentration"], 0.75)
        self.assertAlmostEqual(result.statistics["depth_normalization"], 1.0)
        self.assertGreaterEqual(result.signal, 0.0)
        self.assertLessEqual(result.signal, 1.0)
        self.assertGreaterEqual(result.noise, 0.0)
        self.assertLessEqual(result.noise, 1.0)


if __name__ == "__main__":
    unittest.main()
