"""Focused checks for Step 7 metrics and normalization behavior."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "step_7c_training-evaluation.py"
SPEC = importlib.util.spec_from_file_location("step7_training_evaluation", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
step7 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = step7
SPEC.loader.exec_module(step7)


class Step7MetricsTests(unittest.TestCase):
    def test_score_curves_calculate_expected_auc_and_average_precision(self) -> None:
        probabilities = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 0, 1, 0])
        curves = step7.score_curves(probabilities, labels)
        self.assertAlmostEqual(curves["roc_auc"], 0.75)
        self.assertAlmostEqual(curves["average_precision"], 5.0 / 6.0)
        self.assertEqual(float(curves["fpr"][0]), 0.0)
        self.assertEqual(float(curves["tpr"][0]), 0.0)

    def test_threshold_caps_validation_fpr_and_maximizes_recall(self) -> None:
        probabilities = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 0, 1, 0])
        threshold, metrics = step7.choose_threshold_at_fpr(probabilities, labels, 0.0)
        self.assertEqual(threshold, 0.9)
        self.assertEqual(metrics["false_positive_rate"], 0.0)
        self.assertEqual(metrics["recall"], 0.5)

    def test_normalization_statistics_are_calculated_from_supplied_training_pixels(self) -> None:
        training_images = np.array([0.0, 2.0], dtype=np.float32).reshape(2, 1, 1, 1)
        mean, std = step7.compute_train_normalization(training_images)
        self.assertEqual(mean, 1.0)
        self.assertEqual(std, 1.0)

    def test_wilson_interval_handles_zero_trials_and_nonzero_counts(self) -> None:
        self.assertIsNone(step7.wilson_interval(0, 0))
        low, high = step7.wilson_interval(5, 100)
        self.assertLess(low, 0.05)
        self.assertGreater(high, 0.05)


if __name__ == "__main__":
    unittest.main()
