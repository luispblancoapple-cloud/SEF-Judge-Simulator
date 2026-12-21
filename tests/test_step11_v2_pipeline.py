"""Unit tests for Step 11 v2 elliptical-host subtraction and sky-gradient fixes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from astropy.io import fits
import numpy as np

from step11_features import build_three_channel_cutout
from step11_v2_features import build_three_channel_v2_cutout, estimate_sky_plane_and_mad
from step11_v2_pipeline import compute_fits_qc_metrics


class Step11V2FeatureTests(unittest.TestCase):
    def test_sky_plane_removes_diagonal_bright_star_gradient(self) -> None:
        rng = np.random.default_rng(17)
        y, x = np.indices((96, 96), dtype=np.float64)
        gradient = 0.04 * x - 0.03 * y + 1.5
        raw = gradient + rng.normal(0.0, 0.06, size=(96, 96))
        plane, mad = estimate_sky_plane_and_mad(raw)
        resid = raw - plane
        self.assertLess(abs(float(np.median(resid))), 0.03)
        self.assertLess(float(np.std(resid)), 0.09)
        self.assertLess(mad, 0.09)

    def test_elliptical_subtraction_beats_circular_on_elongated_host(self) -> None:
        rng = np.random.default_rng(21)
        y, x = np.indices((96, 96), dtype=np.float64)
        dx, dy = x - 47.5, y - 47.5
        # Elongated elliptical host (axis ratio q = 0.48, rotated 35 deg)
        ca, sa = np.cos(0.6), np.sin(0.6)
        xr = ca * dx + sa * dy
        yr = -sa * dx + ca * dy
        r_ell = np.hypot(xr, yr / 0.48)
        elongated_host = 20.0 * np.exp(-r_ell / 5.0)

        r_circ = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        arc = 1.6 * np.exp(-0.5 * ((r_circ - 10.0) / 1.5) ** 2) * (np.abs(theta - 1.2) < 0.55)
        img = rng.normal(0.0, 0.06, size=(96, 96)) + elongated_host + arc

        f_v1 = build_three_channel_cutout(img)
        f_v2 = build_three_channel_v2_cutout(img)

        # In annulus r in [4, 9] where NO arc exists, v2 suppresses quadrupole lobes sharply vs v1
        host_ring = (r_circ >= 4.0) & (r_circ <= 8.5)
        self.assertLess(float(np.std(f_v2[1][host_ring])), float(np.std(f_v1[1][host_ring])) * 0.45)

        # The asymmetric arc at r=10, theta~1.2 remains strongly positive
        arc_mask = (r_circ >= 8.5) & (r_circ <= 11.5) & (np.abs(theta - 1.2) < 0.4)
        self.assertGreater(float(f_v2[1][arc_mask].mean()), 1.4)

    def test_compute_fits_qc_metrics_flags_nodata_and_passes_clean(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.fits"
            corrupt_path = Path(tmp) / "corrupt.fits"

            def _write_hsc_fits(path: Path, nodata_mask: np.ndarray, central_peak: float) -> None:
                img = rng.normal(0.0, 0.05, size=(96, 96)).astype(np.float32)
                img[44:52, 44:52] += central_peak
                var = np.full((96, 96), 0.0025, dtype=np.float32)
                mask = np.where(nodata_mask, 8, 0).astype(np.int32)
                m_hdr = fits.Header()
                m_hdr["MP_NO_DATA"] = 3
                hdul = fits.HDUList([
                    fits.PrimaryHDU(),
                    fits.ImageHDU(img, name="IMAGE"),
                    fits.ImageHDU(mask, header=m_hdr, name="MASK"),
                    fits.ImageHDU(var, name="VARIANCE"),
                ])
                hdul.writeto(path)

            _write_hsc_fits(clean_path, np.zeros((96, 96), dtype=bool), 5.0)
            bad = np.zeros((96, 96), dtype=bool)
            bad[:, :60] = True  # 62.5% NO_DATA bleed
            _write_hsc_fits(corrupt_path, bad, 0.05)

            qc_clean = compute_fits_qc_metrics(clean_path)
            qc_bad = compute_fits_qc_metrics(corrupt_path)
            self.assertLess(qc_clean["nodata_frac"], 0.01)
            self.assertGreater(qc_clean["center_peak_dn"], 1.0)
            self.assertFalse(qc_clean["flag_corrupt_cutout"])
            self.assertGreater(qc_bad["nodata_frac"], 0.60)
            self.assertTrue(qc_bad["flag_corrupt_cutout"])


if __name__ == "__main__":
    unittest.main()
