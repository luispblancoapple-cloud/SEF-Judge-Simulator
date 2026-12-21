"""Step 11 v3 physics feature extraction fixing residual failure modes without overfitting.

Fixes three physical failure modes uncovered in Step 11 v2 diagnostics:
  1. Inner-core speckle on elongated hosts: blends axis ratio smoothly with
     radius `q(r) = 1 - (1 - q_outer) * clip(r / 5.0, 0, 1)` to match the rounded
     PSF core inside r < 5 px while still canceling outer elliptical quadrupole lobes.
  2. Bright-core negative DoG moat hiding compact rings (e.g. 232833+024214):
     computes Channel 2 DoG bandpass on arcsinh-compressed SNR (`ch0`) rather than
     uncompressed linear SNR so a bright galaxy nucleus does not dig a dark hole
     over r ~ 4-6 px Einstein rings.
  3. Off-center lensing hosts (e.g. HSCJ2235-0047): widens primary-host search
     to r <= 18 px only when no >= 8 sigma nucleus sits within r <= 5 px, still
     ignoring bright stars/companions near cutout borders (r > 20 px).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from step11_v2_features import _estimate_host_ellipse, _refine_host_center, estimate_sky_plane_and_mad


def _find_primary_host_center(sky_sub: np.ndarray, sky_mad: float) -> tuple[float, float]:
    """Locate primary galaxy nucleus near center (<= 6 px, or <= 18 px if core is >2.5x center)."""
    h, w = sky_sub.shape
    cy0, cx0 = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices((h, w), dtype=np.float64)
    r = np.hypot(x - cx0, y - cy0)
    smooth = gaussian_filter(sky_sub, sigma=1.2)

    inner = np.where(r <= 5.5, smooth, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(inner)), inner.shape)
    m_inner = float(smooth[iy, ix])

    mid = np.where(r <= 18.0, smooth, -np.inf)
    my, mx = np.unravel_index(int(np.argmax(mid)), mid.shape)
    m_mid = float(smooth[my, mx])

    if m_mid >= 8.0 * sky_mad and (m_inner < 8.0 * sky_mad or m_mid > 2.5 * max(m_inner, sky_mad)):
        return _refine_host_center(sky_sub, float(my), float(mx), sky_mad)
    if m_inner >= 8.0 * sky_mad:
        return _refine_host_center(sky_sub, float(iy), float(ix), sky_mad)
    return cy0, cx0


def compute_psf_blended_elliptical_host_map(sky_sub: np.ndarray, sky_mad: float) -> np.ndarray:
    """Subtract smooth host model with PSF-rounded core and elliptical outer isophotes."""
    h, w = sky_sub.shape
    cy, cx = _find_primary_host_center(sky_sub, sky_mad)
    q_outer, angle = _estimate_host_ellipse(sky_sub, cy, cx, sky_mad)

    y, x = np.indices((h, w), dtype=np.float64)
    dx = x - cx
    dy = y - cy
    r_circ = np.hypot(dx, dy)
    ca, sa = np.cos(angle), np.sin(angle)
    xr = ca * dx + sa * dy
    yr = -sa * dx + ca * dy

    # Smooth transition from round PSF-dominated nucleus (q=1 at r=0) to q_outer by r=5 px
    blend = np.clip(r_circ / 5.0, 0.0, 1.0)
    q_eff = 1.0 - (1.0 - q_outer) * blend
    r_ell = np.hypot(xr, yr / q_eff)

    r_flat = r_ell.ravel()
    v_flat = sky_sub.ravel()
    r_grid = np.concatenate([
        np.arange(0.0, 6.0, 0.5),
        np.arange(6.0, float(np.ceil(r_ell.max())) + 2.0, 1.0),
    ])
    profile_vals = np.zeros_like(r_grid)
    for idx, rc in enumerate(r_grid):
        hw = 0.65 if rc < 6.0 else 0.85
        m = np.abs(r_flat - rc) <= hw
        profile_vals[idx] = float(np.median(v_flat[m])) if np.any(m) else (
            profile_vals[idx - 1] if idx > 0 else 0.0
        )
    return np.interp(r_ell, r_grid, profile_vals)


def build_three_channel_v3_cutout(image: np.ndarray) -> np.ndarray:
    """Convert raw 2-D or [1, H, W] cutout into Step 11 v3 [3, H, W] float32 array."""
    arr = np.asarray(image, dtype=np.float64)
    img2d = arr[0] if (arr.ndim == 3 and arr.shape[0] == 1) else arr
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2-D or [1, H, W] array; got {arr.shape}.")

    clean = np.nan_to_num(img2d, nan=0.0, posinf=0.0, neginf=0.0)
    sky_plane, sky_mad = estimate_sky_plane_and_mad(clean)
    sky_sub = clean - sky_plane

    snr = sky_sub / sky_mad
    ch0 = np.arcsinh(snr / 3.0)

    ellip_host = compute_psf_blended_elliptical_host_map(sky_sub, sky_mad)
    resid_snr = (sky_sub - ellip_host) / sky_mad
    ch1 = np.arcsinh(resid_snr / 2.0)

    # Bandpass DoG on asinh-compressed SNR prevents bright cores from digging dark moats
    h, w = clean.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices((h, w), dtype=np.float64)
    r = np.hypot(x - cx, y - cy)
    center_weight = 1.0 / (1.0 + (r / 26.0) ** 4)
    dog = (gaussian_filter(ch0, sigma=1.1) - gaussian_filter(ch0, sigma=3.5)) * 2.5
    ch2 = dog * center_weight

    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def build_three_channel_v3_batch(images: np.ndarray) -> np.ndarray:
    """Convert [N, 1, H, W] or [N, H, W] batch to [N, 3, H, W] float32."""
    arr = np.asarray(images)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected 3-D or 4-D batch; got shape {arr.shape}.")
    return np.stack([build_three_channel_v3_cutout(arr[i]) for i in range(len(arr))], axis=0)
