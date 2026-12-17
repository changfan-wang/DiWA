import math
import unittest

import numpy as np

from diwa.metrics import classification_metrics, summarize


class ClassificationTests(unittest.TestCase):
    def test_binary_imbalanced_with_ties(self):
        # The positive class scores alone rank all negatives above all positives.
        logits = [[12, 10], [9, 10], [9, 10], [0, 1], [0, 2]]
        metrics = classification_metrics([0, 0, 0, 1, 1], logits)
        self.assertAlmostEqual(metrics["bacc"], 2 / 3)
        self.assertAlmostEqual(metrics["auc"], 5 / 6)

    def test_binary_uses_unsaturated_logit_differences(self):
        metrics = classification_metrics([0, 1], [[0, 1000], [0, 1001]])
        self.assertEqual(metrics, {"bacc": 0.5, "auc": 1.0})

    def test_multiclass_macro_auc_and_prediction_ties(self):
        logits = [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]]
        metrics = classification_metrics([0, 1, 2, 0], logits)
        self.assertAlmostEqual(metrics["bacc"], 1 / 6)
        # Per-class AUC values are 1/2, 1/2 and 5/6.
        self.assertAlmostEqual(metrics["auc"], 11 / 18)

    def test_multiclass_softmax_is_invariant_to_row_offsets(self):
        logits = np.array([[1, 0, 0], [3, 5, 0], [0, 0, 1]], dtype=float)
        logits += np.array([[2000], [-3000], [4000]])
        original = logits.copy()
        self.assertEqual(
            classification_metrics([0, 1, 2], logits), {"bacc": 1.0, "auc": 1.0}
        )
        np.testing.assert_array_equal(logits, original)

    def test_invalid_inputs(self):
        for labels, logits in [
            ([0], [[1]]),
            ([0, 1], [1, 2]),
            ([0, 1], [[0, 1]]),
            ([[0], [1]], np.eye(2)),
            ([0.5, 1.0], np.eye(2)),
            ([-1, 1], np.eye(2)),
            ([0, 2], np.eye(2)),
            ([1, 1], np.eye(2)),
            ([0, 1], np.ones((2, 3))),
            ([0, 1], [[0, np.nan], [0, 1]]),
            ([0, 1], [[np.inf, 1], [0, 1]]),
        ]:
            with self.subTest(labels=labels, logits=logits), self.assertRaises(ValueError):
                classification_metrics(labels, logits)


class SummaryTests(unittest.TestCase):
    def test_sample_sd_across_splits(self):
        rows = [{"bacc": 0.5, "auc": 0.8}, {"bacc": 1.0, "auc": 0.8}]
        summary = summarize(iter(rows))
        self.assertEqual(summary["bacc"]["mean"], 0.75)
        self.assertAlmostEqual(summary["bacc"]["sd"], 0.5 / math.sqrt(2))
        self.assertEqual(summary["auc"], {"mean": 0.8, "sd": 0.0})

    def test_invalid_results(self):
        row = {"bacc": 0.5, "auc": 0.5}
        for rows in [[], [row], [row, {}], [row, dict(row, auc=np.nan)],
                     [row, dict(row, bacc=95)], [row, dict(row, auc=-0.5)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
