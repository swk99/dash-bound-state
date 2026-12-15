"""Regression tests for precision-recall threshold indexing."""
import unittest

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from train_2 import choose_threshold


class ThresholdAlignment(unittest.TestCase):
    def test_known_optimum(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        scores = np.arange(1, 7) / 10
        result = choose_threshold(y, scores)
        self.assertAlmostEqual(result["thr"], 0.2)
        self.assertAlmostEqual(result["f1"], 0.75)

    def test_metrics_match_decisions_including_ties(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6])
        for policy in ("f1", "fbeta", "precision_at_recall", "recall_at_precision"):
            with self.subTest(policy=policy):
                result = choose_threshold(y, scores, policy=policy, beta=2,
                                          min_precision=0.5, min_recall=0.5)
                predicted = scores >= result["thr"]
                self.assertAlmostEqual(result["precision"], precision_score(y, predicted))
                self.assertAlmostEqual(result["recall"], recall_score(y, predicted))
                self.assertAlmostEqual(result["f1"], f1_score(y, predicted))


if __name__ == "__main__":
    unittest.main()
