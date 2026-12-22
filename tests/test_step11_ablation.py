"""Unit tests for Step 11 grouped CV, ablation shard settings, and blind test isolation."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from step10_generate_datasets import apply_calibrated_contrast_and_clutter
from step10_preprocessing import assert_zero_coordinate_overlap
from step11_grouped_cv_ablation import make_grouped_stratified_folds
from step11_generate_ablation_datasets import ABLATION_CONDITIONS


ROOT = Path(__file__).resolve().parent.parent


class Step11AblationTests(unittest.TestCase):
    def test_grouped_folds_keep_spatial_clusters_together(self) -> None:
        # 10 clusters separated by > 1 degree, with 3-4 objects within 30" in each cluster
        ra = []
        dec = []
        lbls = []
        rng = np.random.default_rng(12)
        for c in range(10):
            base_ra = 150.0 + c * 2.0
            base_dec = 1.0
            for j in range(4):
                ra.append(base_ra + rng.uniform(-0.004, 0.004))
                dec.append(base_dec + rng.uniform(-0.004, 0.004))
                lbls.append(c % 2)
        ra_a, dec_a, lbls_a = np.array(ra), np.array(dec), np.array(lbls)
        folds, gids = make_grouped_stratified_folds(ra_a, dec_a, lbls_a, n_folds=5, group_radius_arcsec=120.0)
        self.assertEqual(len(np.unique(gids)), 10)
        seen_val = []
        for trn, val in folds:
            self.assertEqual(len(set(gids[trn]) & set(gids[val])), 0)
            seen_val.extend(val.tolist())
        self.assertEqual(sorted(seen_val), list(range(len(lbls_a))))

    def test_blind_candidates_strictly_disjoint_from_repo_and_expansion(self) -> None:
        cand_csv = ROOT / "datasets" / "step11_blind_test" / "blind_test_candidates.csv"
        if not cand_csv.exists():
            self.skipTest("blind_test_candidates.csv not yet generated")
        cdf = pd.read_csv(cand_csv)
        audit = pd.read_csv(ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv").drop_duplicates("object_id")
        exp = pd.read_csv(ROOT / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv")
        touched = pd.concat([audit[["object_id", "ra_deg", "dec_deg"]], exp[["object_id", "ra_deg", "dec_deg"]]], ignore_index=True)
        assert_zero_coordinate_overlap(
            zip(cdf["object_id"].astype(str), cdf["ra"].astype(float), cdf["dec"].astype(float)),
            zip(touched["object_id"].astype(str), touched["ra_deg"].astype(float), touched["dec_deg"].astype(float)),
            min_sep_arcsec=15.0,
        )

    def test_ablation_condition_constants(self) -> None:
        self.assertEqual(
            ABLATION_CONDITIONS,
            ("without_blur_randomization", "without_noise_randomization", "without_contrast_randomization"),
        )

    def test_calibrated_contrast_preserves_foreground_and_clutter_invariance(self) -> None:
        fg_bright = np.zeros((32, 32), dtype=np.float64)
        fg_bright[14:18, 14:18] = 100.0  # sum = 1600
        fg_faint = fg_bright * 0.05      # sum = 80
        arc = np.zeros((32, 32), dtype=np.float64)
        arc[10:12, 14:18] = 20.0         # sum = 160
        edge_star = np.zeros((32, 32), dtype=np.float64)
        edge_star[0:4, 0:4] = 40.0       # sum = 640

        comb_no_star, meta_no_star = apply_calibrated_contrast_and_clutter(
            {"foreground": fg_bright, "feature": arc, "clutter": None}, ratio=2.0
        )
        comb_with_star, meta_with_star = apply_calibrated_contrast_and_clutter(
            {"foreground": fg_bright, "feature": arc, "clutter": edge_star}, ratio=2.0
        )
        # Central galaxy stays unchanged when edge star is added
        self.assertTrue(np.allclose(comb_no_star[14:18, 14:18], fg_bright[14:18, 14:18]))
        self.assertTrue(np.allclose(comb_with_star[14:18, 14:18], fg_bright[14:18, 14:18]))
        # Arc sum = fg_sum / ratio = 800
        self.assertAlmostEqual(float(meta_with_star["foreground_to_arc_flux_ratio"]), 2.0, places=5)
        self.assertAlmostEqual(float(comb_with_star[0:4, 0:4].sum()), 640.0, places=5)

        # Dimmed faint-field foreground stays dimmed (does NOT reset to bright)
        comb_faint, _ = apply_calibrated_contrast_and_clutter(
            {"foreground": fg_faint, "feature": arc, "clutter": edge_star}, ratio=1.0
        )
        self.assertAlmostEqual(float(comb_faint[14:18, 14:18].sum()), 80.0, places=5)


if __name__ == "__main__":
    unittest.main()
