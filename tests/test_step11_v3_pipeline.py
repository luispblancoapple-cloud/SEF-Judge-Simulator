"""Unit tests for Step 11 v3 PSF-blended elliptical features and anti-overfitting helpers."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from step11_train_and_adapt import get_three_channel_model
from step11_v2_features import build_three_channel_v2_cutout
from step11_v3_features import build_three_channel_v3_batch, build_three_channel_v3_cutout
from step11_v3_pipeline import _add_head_dropout, _random_shift_3ch


class Step11V3Tests(unittest.TestCase):
    def test_off_center_host_subtraction_uncovers_arc(self) -> None:
        rng = np.random.default_rng(101)
        y, x = np.indices((96, 96), dtype=np.float64)
        cy, cx = 36.0, 35.0  # ~17 px from cutout center (47.5, 47.5), inside r <= 18 fallback
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        host = 25.0 * np.exp(-r / 4.5)
        arc = 2.2 * np.exp(-0.5 * ((r - 9.0) / 1.4) ** 2) * (np.abs(theta - 0.5) < 0.6)
        img = rng.normal(0.0, 0.06, size=(96, 96)) + host + arc

        f_v2 = build_three_channel_v2_cutout(img)
        f_v3 = build_three_channel_v3_cutout(img)
        quiet_host_ring = (r >= 4.0) & (r <= 8.0) & (np.abs(theta + 2.0) < 0.8)
        self.assertLess(float(np.abs(f_v3[1][quiet_host_ring]).mean()), float(np.abs(f_v2[1][quiet_host_ring]).mean()) * 0.35)

    def test_asinh_dog_avoids_negative_moat_around_bright_core(self) -> None:
        rng = np.random.default_rng(202)
        y, x = np.indices((96, 96), dtype=np.float64)
        r = np.hypot(x - 47.5, y - 47.5)
        img = rng.normal(0.0, 0.06, size=(96, 96)) + 35.0 * np.exp(-r / 2.2)

        f_v2 = build_three_channel_v2_cutout(img)
        f_v3 = build_three_channel_v3_cutout(img)
        moat = (r >= 3.5) & (r <= 6.5)
        self.assertGreater(float(f_v3[2][moat].min()), -0.8)
        self.assertGreater(float(f_v3[2][moat].mean()), float(f_v2[2][moat].mean()))

    def test_batch_and_regularization_helpers(self) -> None:
        batch = np.zeros((2, 1, 96, 96), dtype=np.float32)
        out = build_three_channel_v3_batch(batch)
        self.assertEqual(out.shape, (2, 3, 96, 96))
        shifted = _random_shift_3ch(out[0], np.random.default_rng(5), max_shift=4)
        self.assertEqual(shifted.shape, (3, 96, 96))
        self.assertTrue(np.all(np.isfinite(shifted)))

        model = _add_head_dropout(get_three_channel_model("resnet18", False), p=0.25)
        model.eval()
        logits = model(torch.zeros((2, 3, 96, 96)))
        self.assertEqual(tuple(logits.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
