"""Unit tests for Step 11 3-channel features, edge-star sky resilience, and folds."""

from __future__ import annotations

import unittest

import numpy as np

from step11_features import (
    build_three_channel_batch,
    build_three_channel_cutout,
    estimate_sky_robust,
)


class Step11FeatureTests(unittest.TestCase):
    def test_estimate_sky_robust_resists_bright_corner_star(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.normal(0.0, 0.07, size=(96, 96))
        med_clean, mad_clean = estimate_sky_robust(base)

        y, x = np.indices((96, 96), dtype=np.float64)
        # Inject a 40 DN bright star right on the bottom border (like HSC_NEG_B2_0061)
        corner_star = 40.0 * np.exp(-((y - 94.0) ** 2 + (x - 5.0) ** 2) / (2.0 * 2.5**2))
        med_corrupt, mad_corrupt = estimate_sky_robust(base + corner_star)

        self.assertLess(abs(med_corrupt - med_clean), 0.02)
        self.assertLess(abs(mad_corrupt - mad_clean) / mad_clean, 0.15)

    def test_azimuthal_residual_strips_smooth_host_and_keeps_arc(self) -> None:
        rng = np.random.default_rng(9)
        y, x = np.indices((96, 96), dtype=np.float64)
        r = np.hypot(x - 47.5, y - 47.5)
        theta = np.arctan2(y - 47.5, x - 47.5)

        sky = rng.normal(0.0, 0.06, size=(96, 96))
        bright_host = 15.0 * np.exp(-r / 4.5)
        # Tangential arc on one side at r = 10 px
        arc = 1.8 * np.exp(-0.5 * ((r - 10.0) / 1.5) ** 2) * (np.abs(theta) < 0.7)

        feats = build_three_channel_cutout(sky + bright_host + arc)
        self.assertEqual(feats.shape, (3, 96, 96))
        self.assertTrue(np.all(np.isfinite(feats)))

        # Channel 0 still sees bright core (> 4.0); Channel 1 cancels symmetric core (< 0.8)
        self.assertGreater(float(feats[0, 47:49, 47:49].mean()), 4.0)
        self.assertLess(abs(float(feats[1, 47:49, 47:49].mean())), 0.8)
        # Channel 1 preserves the asymmetric tangential arc strongly (> 1.5)
        arc_mask = (r > 8.5) & (r < 11.5) & (np.abs(theta) < 0.5)
        self.assertGreater(float(feats[1][arc_mask].mean()), 1.5)

    def test_center_dog_suppresses_corner_object(self) -> None:
        y, x = np.indices((96, 96), dtype=np.float64)
        corner_blob = 20.0 * np.exp(-((y - 2.0) ** 2 + (x - 2.0) ** 2) / (2.0 * 2.0**2))
        central_arc = 3.0 * np.exp(-((y - 47.5) ** 2 + (x - 56.0) ** 2) / (2.0 * 1.8**2))
        feats = build_three_channel_cutout(corner_blob + central_arc)
        self.assertGreater(float(feats[2, 42:54, 51:61].max()), float(feats[2, :10, :10].max()) * 2.0)

    def test_batch_conversion_shape(self) -> None:
        batch = np.zeros((5, 1, 96, 96), dtype=np.float32)
        out = build_three_channel_batch(batch)
        self.assertEqual(out.shape, (5, 3, 96, 96))
        self.assertEqual(out.dtype, np.float32)

    def test_stratified_5fold_disjoint_and_exhaustive(self) -> None:
        from step11_train_and_adapt import make_stratified_folds
        labels = np.array([1] * 45 + [0] * 70, dtype=np.int64)
        folds = make_stratified_folds(labels, n_folds=5, seed=20261219)
        self.assertEqual(len(folds), 5)
        seen_val = []
        for trn, val in folds:
            self.assertEqual(len(set(trn.tolist()) & set(val.tolist())), 0)
            seen_val.extend(val.tolist())
        self.assertEqual(sorted(seen_val), list(range(len(labels))))

    def test_expanded_real_manifest_zero_leakage_against_locked_test(self) -> None:
        import pathlib
        import pandas as pd
        from step10_preprocessing import assert_zero_coordinate_overlap

        root = pathlib.Path(__file__).resolve().parent.parent
        exp_csv = root / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv"
        audit_csv = root / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
        if not exp_csv.exists() or not audit_csv.exists():
            self.skipTest("Expanded manifest or Step 9 audit CSV not present.")

        edf = pd.read_csv(exp_csv)
        audit = pd.read_csv(audit_csv)
        assert_zero_coordinate_overlap(
            zip(edf["object_id"].astype(str), edf["ra_deg"].astype(float), edf["dec_deg"].astype(float)),
            zip(audit["object_id"].astype(str), audit["ra_deg"].astype(float), audit["dec_deg"].astype(float)),
            min_sep_arcsec=15.0,
        )


if __name__ == "__main__":
    unittest.main()
