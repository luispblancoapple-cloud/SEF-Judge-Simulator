"""Step 10 shared preprocessing and zero-leakage development calibration.

Provides robust sky-subtracted, noise-scaled ``arcsinh`` normalization so both
synthetic cutouts and real Subaru HSC cutouts map onto a matched SNR-compressed
dynamic range without "+43 sigma" elliptical-core saturation or faint-sky noise
amplification.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np

from step_4b_noise_control import center_crop_or_pad, load_hsc_image_product


BORDER_WIDTH_PX = 8
MIN_SKY_MAD_DN = 0.03
ASINH_SOFTENING_SIGMA = 3.0


def estimate_sky_background(image: np.ndarray, border_px: int = BORDER_WIDTH_PX) -> tuple[float, float]:
    """Estimate robust sky median and MAD scatter from the outer cutout border."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D image array; got shape {arr.shape}.")
    h, w = arr.shape
    bp = min(border_px, max(1, min(h, w) // 4))
    border = np.concatenate([
        arr[:bp, :].ravel(),
        arr[-bp:, :].ravel(),
        arr[bp:-bp, :bp].ravel(),
        arr[bp:-bp, -bp:].ravel(),
    ])
    finite = border[np.isfinite(border)]
    if finite.size == 0:
        raise ValueError("Cutout border contains no finite pixels.")
    # Exclude brightest 20% border pixels to avoid contaminating objects near edges.
    med_raw = float(np.median(finite))
    keep = np.abs(finite - med_raw) <= np.quantile(np.abs(finite - med_raw), 0.80)
    sky = finite[keep] if np.any(keep) else finite
    sky_med = float(np.median(sky))
    sky_mad = float(1.4826 * np.median(np.abs(sky - sky_med)))
    return sky_med, max(sky_mad, MIN_SKY_MAD_DN)


def normalize_cutout_asinh(
    image: np.ndarray,
    *,
    softening_sigma: float = ASINH_SOFTENING_SIGMA,
    border_px: int = BORDER_WIDTH_PX,
) -> np.ndarray:
    """Normalize a 2-D or [1, H, W] cutout using sky-subtracted arcsinh(SNR / s)."""
    arr = np.asarray(image, dtype=np.float64)
    had_channel = arr.ndim == 3 and arr.shape[0] == 1
    img2d = arr[0] if had_channel else arr
    if img2d.ndim != 2:
        raise ValueError(f"Expected [H, W] or [1, H, W] image; got {arr.shape}.")
    clean = np.nan_to_num(img2d, nan=0.0, posinf=0.0, neginf=0.0)
    sky_med, sky_mad = estimate_sky_background(clean, border_px=border_px)
    snr = (clean - sky_med) / sky_mad
    compressed = np.arcsinh(snr / float(softening_sigma)).astype(np.float32)
    return compressed[None, :, :] if had_channel else compressed


def normalize_batch_asinh(images: np.ndarray) -> np.ndarray:
    """Vector-safe batch wrapper returning float32 [N, 1, H, W] normalized arrays."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.ndim != 4 or arr.shape[1] != 1:
        raise ValueError(f"Expected [N, 1, H, W] batch; got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        out[i] = normalize_cutout_asinh(arr[i])
    return out


def load_real_hsc_cutout_96(fits_path: str | Path) -> np.ndarray:
    """Load real HSC IMAGE plane and center-crop/pad to 96x96 in native DN/px."""
    prod = load_hsc_image_product(fits_path)
    crop, _ = center_crop_or_pad(prod.image, (96, 96))
    return np.nan_to_num(crop, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def assert_zero_coordinate_overlap(
    dev_coords: Iterable[tuple[str, float, float]],
    test_coords: Iterable[tuple[str, float, float]],
    *,
    min_sep_arcsec: float = 3.0,
) -> None:
    """Fail if any dev cutout matches a held-out test ID or falls within min_sep_arcsec."""
    dev_list = list(dev_coords)
    test_list = list(test_coords)
    dev_ids = {oid for oid, _, _ in dev_list}
    test_ids = {oid for oid, _, _ in test_list}
    id_overlap = dev_ids & test_ids
    if id_overlap:
        raise AssertionError(f"Dev/test object_id leakage detected: {sorted(id_overlap)[:5]}")

    if not dev_list or not test_list:
        return
    test_ra = np.array([ra for _, ra, _ in test_list], dtype=np.float64)
    test_dec = np.array([dec for _, _, dec in test_list], dtype=np.float64)
    cos_dec = np.cos(np.deg2rad(test_dec))
    for oid, ra, dec in dev_list:
        dra = (test_ra - ra) * cos_dec * 3600.0
        ddec = (test_dec - dec) * 3600.0
        sep = np.hypot(dra, ddec)
        min_sep = float(np.min(sep))
        if min_sep < min_sep_arcsec:
            raise AssertionError(
                f"Spatial proximity leakage ({min_sep:.2f} arcsec < {min_sep_arcsec}) for dev object {oid}."
            )


def _flux_to_mag(flux_dn: float, zero_point: float = 27.0) -> float:
    return float(zero_point - 2.5 * math.log10(max(flux_dn, 1e-3)))


def measure_dev_lens_magnitude_bounds(
    audit_csv: str | Path,
    repo_root: str | Path,
) -> dict[str, object]:
    """Calibrate HSC host lens_magnitude bounds strictly from existing dev lenses.

    Asserts zero ID or coordinate overlap against every test cutout in audit_csv.
    """
    import pandas as pd

    root = Path(repo_root)
    audit = pd.read_csv(audit_csv)
    dev_rows = audit[
        (audit["workbook_split"] == "development") & (audit["file_exists_on_disk"] == True)
    ].drop_duplicates(subset=["object_id"])
    test_rows = audit[audit["included_in_test_eval"] == True]

    assert_zero_coordinate_overlap(
        zip(dev_rows["object_id"].astype(str), dev_rows["ra_deg"].astype(float), dev_rows["dec_deg"].astype(float)),
        zip(test_rows["object_id"].astype(str), test_rows["ra_deg"].astype(float), test_rows["dec_deg"].astype(float)),
    )

    dev_lenses = dev_rows[dev_rows["object_category"] == "lens"]
    mags = []
    var_scales = []
    for _, row in dev_lenses.iterrows():
        prod = load_hsc_image_product(root / str(row["fits_path"]))
        crop, _ = center_crop_or_pad(prod.image, (96, 96))
        sky_med, _ = estimate_sky_background(crop)
        total_flux = float(np.sum(np.maximum(crop[18:78, 18:78] - sky_med, 0.0)))
        zp = prod.metadata.get("derived_zero_point_mag_per_dn") or 27.0
        mags.append(_flux_to_mag(total_flux, zero_point=float(zp)))
        if prod.metadata.get("variance_scale_header_unapplied"):
            var_scales.append(float(prod.metadata["variance_scale_header_unapplied"]))

    mag_arr = np.asarray(mags, dtype=np.float64)
    return {
        "n_dev_lenses": len(dev_lenses),
        "lens_mag_p10": float(np.quantile(mag_arr, 0.10)),
        "lens_mag_p50": float(np.quantile(mag_arr, 0.50)),
        "lens_mag_p90": float(np.quantile(mag_arr, 0.90)),
        "calibrated_lens_mag_range": (
            round(float(min(np.quantile(mag_arr, 0.05), 18.8)), 2),
            round(float(max(np.quantile(mag_arr, 0.95), 22.4)), 2),
        ),
        "median_variance_scale": float(np.median(var_scales)) if var_scales else 1.0,
    }
