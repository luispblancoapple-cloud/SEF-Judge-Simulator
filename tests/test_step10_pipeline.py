"""Unit tests for Step 10 preprocessing, dynamic range compression, and split isolation."""

from __future__ import annotations

import pathlib
import unittest

import numpy as np

from step10_preprocessing import (
    assert_zero_coordinate_overlap,
    measure_dev_lens_magnitude_bounds,
    normalize_batch_asinh,
    normalize_cutout_asinh,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class Step10PipelineTests(unittest.TestCase):
    def test_asinh_normalization_prevents_bright_core_saturation(self) -> None:
        rng = np.random.default_rng(7)
        sky = rng.normal(0.0, 0.07, size=(96, 96)).astype(np.float32)

        y, x = np.indices((96, 96), dtype=np.float32)
        r2 = (x - 47.5) ** 2 + (y - 47.5) ** 2

        bright_lens = sky + 15.0 * np.exp(-r2 / (2.0 * 3.5**2))
        faint_galaxy = sky + 0.25 * np.exp(-r2 / (2.0 * 4.0**2))

        norm_bright = normalize_cutout_asinh(bright_lens)
        norm_faint = normalize_cutout_asinh(faint_galaxy)

        self.assertTrue(np.all(np.isfinite(norm_bright)))
        self.assertTrue(np.all(np.isfinite(norm_faint)))
        self.assertGreater(float(np.max(norm_bright)), 3.0)
        self.assertLess(float(np.max(norm_bright)), 6.0)
        self.assertLess(abs(float(np.median(norm_faint[:8, :]))), 0.15)
        self.assertLess(float(np.std(norm_faint[:8, :])), 0.6)

    def test_batch_wrapper_preserves_shape_and_handles_channels(self) -> None:
        batch = np.zeros((4, 1, 96, 96), dtype=np.float32)
        out = normalize_batch_asinh(batch)
        self.assertEqual(out.shape, (4, 1, 96, 96))
        self.assertEqual(out.dtype, np.float32)

    def test_zero_overlap_guard_catches_id_and_sky_leakage(self) -> None:
        dev = [("DEV_1", 150.0000, 2.0000)]
        clean_test = [("TEST_1", 150.0100, 2.0100)]
        assert_zero_coordinate_overlap(dev, clean_test)

        with self.assertRaisesRegex(AssertionError, "object_id"):
            assert_zero_coordinate_overlap(dev, [("DEV_1", 180.0, -1.0)])

        with self.assertRaisesRegex(AssertionError, "Spatial proximity"):
            assert_zero_coordinate_overlap(dev, [("TEST_NEAR", 150.0002, 2.0002)], min_sep_arcsec=3.0)

    def test_dev_lens_magnitude_calibration_zero_leakage(self) -> None:
        audit_csv = REPO_ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
        if not audit_csv.exists():
            self.skipTest("Step 9 audit CSV not present.")
        cal = measure_dev_lens_magnitude_bounds(audit_csv, REPO_ROOT)
        self.assertEqual(cal["n_dev_lenses"], 45)
        self.assertGreaterEqual(cal["calibrated_lens_mag_range"][0], 18.0)
        self.assertLessEqual(cal["calibrated_lens_mag_range"][0], 20.0)
        self.assertGreaterEqual(cal["calibrated_lens_mag_range"][1], 22.0)
        self.assertGreaterEqual(cal["median_variance_scale"], 1.0)
        self.assertLessEqual(cal["median_variance_scale"], 1.3)


if __name__ == "__main__":
    unittest.main()
