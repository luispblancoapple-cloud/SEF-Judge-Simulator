"""Step 11 edge-immune sky estimation and 3-channel arc-emphasis features.

Channels produced for each 96x96 cutout ([3, 96, 96] float32):
  0: asinh_snr         - Sector-clipped sky-subtracted arcsinh((I - sky) / (3 * mad))
  1: azimuthal_resid   - Smooth radial-median host subtracted arcsinh((I - M(r)) / (2 * mad))
  2: center_dog_detail - Center-weighted Difference-of-Gaussians bandpass arc emphasis
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


MIN_SKY_MAD_DN = 0.03


def estimate_sky_robust(image: np.ndarray, border_px: int = 10) -> tuple[float, float]:
    """Estimate sky median and MAD scatter ignoring bright border stars/neighbors.

    Splits the outer border ring into 8 angular sectors and discards the 3 brightest
    sectors before computing median and MAD.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array; got shape {arr.shape}.")
    h, w = arr.shape
    bp = min(border_px, max(1, min(h, w) // 4))
    y, x = np.indices((h, w), dtype=np.float64)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    is_border = (y < bp) | (y >= h - bp) | (x < bp) | (x >= w - bp)
    finite = np.isfinite(arr) & is_border
    if not np.any(finite):
        raise ValueError("Cutout border contains no finite pixels.")

    angles = np.arctan2(y - cy, x - cx) + np.pi
    sector_ids = np.clip((angles / (2.0 * np.pi) * 8.0).astype(int), 0, 7)

    sector_scores = []
    sector_vals = []
    for s in range(8):
        vals = arr[finite & (sector_ids == s)]
        if vals.size:
            sector_scores.append((float(np.quantile(vals, 0.85)), s))
            sector_vals.append(vals)
        else:
            sector_scores.append((float("inf"), s))
            sector_vals.append(np.array([], dtype=np.float64))

    sector_scores.sort(key=lambda pair: pair[0])
    kept = [sector_vals[s] for _, s in sector_scores[:5] if sector_vals[s].size > 0]
    sky_pixels = np.concatenate(kept) if kept else arr[finite]

    med_raw = float(np.median(sky_pixels))
    mad_raw = float(1.4826 * np.median(np.abs(sky_pixels - med_raw)))
    # Clip residual isolated pixel outliers above 3.5 sigma
    thresh = max(3.5 * max(mad_raw, MIN_SKY_MAD_DN), 0.1)
    quiet = sky_pixels[np.abs(sky_pixels - med_raw) <= thresh]
    if quiet.size < max(16, sky_pixels.size // 4):
        quiet = sky_pixels
    sky_med = float(np.median(quiet))
    sky_mad = float(1.4826 * np.median(np.abs(quiet - sky_med)))
    return sky_med, max(sky_mad, MIN_SKY_MAD_DN)


def _find_profile_center(clean: np.ndarray, sky_med: float, sky_mad: float) -> tuple[float, float]:
    """Find subpixel flux-weighted centroid near cutout center when host is bright."""
    h, w = clean.shape
    cy0, cx0 = (h - 1) / 2.0, (w - 1) / 2.0
    smooth = gaussian_filter(clean, sigma=1.0)
    yc, xc = int(round(cy0)), int(round(cx0))
    patch = smooth[yc - 4 : yc + 5, xc - 4 : xc + 5]
    py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
    peak_val = float(patch[py, px])
    if peak_val - sky_med < 5.0 * sky_mad:
        return cy0, cx0

    # Refine subpixel center via 3x3 thresholded centroid around peak
    gy, gx = yc - 4 + py, xc - 4 + px
    sub = np.maximum(clean[gy - 1 : gy + 2, gx - 1 : gx + 2] - sky_med, 0.0)
    floor = float(np.min(sub))
    weights = np.maximum(sub - floor, 0.0)
    w_sum = float(weights.sum())
    if w_sum <= 0:
        return float(gy), float(gx)
    dy, dx = np.indices((3, 3), dtype=np.float64) - 1.0
    return float(gy + (weights * dy).sum() / w_sum), float(gx + (weights * dx).sum() / w_sum)


def compute_azimuthal_median_map(
    clean: np.ndarray,
    sky_med: float,
    sky_mad: float,
) -> np.ndarray:
    """Estimate continuous radial-median profile M(r) around host center."""
    h, w = clean.shape
    cy, cx = _find_profile_center(clean, sky_med, sky_mad)
    y, x = np.indices((h, w), dtype=np.float64)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # Use fine 0.5-pixel bins near core (r < 6) and 1.0-pixel bins beyond, then interpolate
    r_fine = np.concatenate([
        np.arange(0.0, 6.0, 0.5),
        np.arange(6.0, float(np.ceil(r.max())) + 2.0, 1.0),
    ])
    r_flat = r.ravel()
    v_flat = clean.ravel()
    profile_vals = np.empty_like(r_fine)
    for idx, rc in enumerate(r_fine):
        half_w = 0.45 if rc < 6.0 else 0.75
        mask = np.abs(r_flat - rc) <= half_w
        profile_vals[idx] = float(np.median(v_flat[mask])) if np.any(mask) else (
            profile_vals[idx - 1] if idx > 0 else sky_med
        )

    return np.interp(r, r_fine, profile_vals)


def build_three_channel_cutout(image: np.ndarray) -> np.ndarray:
    """Convert raw 2-D or [1, H, W] cutout into 3-channel [3, H, W] float32 array."""
    arr = np.asarray(image, dtype=np.float64)
    img2d = arr[0] if (arr.ndim == 3 and arr.shape[0] == 1) else arr
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2-D or [1, H, W] array; got {arr.shape}.")

    clean = np.nan_to_num(img2d, nan=0.0, posinf=0.0, neginf=0.0)
    sky_med, sky_mad = estimate_sky_robust(clean)

    # Channel 0: wide dynamic range SNR-compressed cutout
    snr = (clean - sky_med) / sky_mad
    ch0 = np.arcsinh(snr / 3.0)

    # Channel 1: azimuthal median host-subtracted residual isolating arcs/asymmetries
    radial_model = compute_azimuthal_median_map(clean, sky_med, sky_mad)
    resid_snr = (clean - radial_model) / sky_mad
    ch1 = np.arcsinh(resid_snr / 2.0)

    # Channel 2: center-weighted Difference-of-Gaussians detail map (suppresses corner stars)
    h, w = clean.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices((h, w), dtype=np.float64)
    r = np.hypot(x - cx, y - cy)
    center_weight = 1.0 / (1.0 + (r / 26.0) ** 4)
    dog = gaussian_filter(snr, sigma=1.2) - gaussian_filter(snr, sigma=4.5)
    ch2 = np.arcsinh(dog / 2.0) * center_weight

    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def build_three_channel_batch(images: np.ndarray) -> np.ndarray:
    """Convert [N, 1, H, W] or [N, H, W] arrays into [N, 3, H, W] float32 batch."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.ndim != 4 or arr.shape[1] != 1:
        raise ValueError(f"Expected [N, 1, H, W] batch; got {arr.shape}.")
    n, _, h, w = arr.shape
    out = np.empty((n, 3, h, w), dtype=np.float32)
    for i in range(n):
        out[i] = build_three_channel_cutout(arr[i])
    return out
