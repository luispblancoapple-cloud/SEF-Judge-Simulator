"""Step 11 v2 physics features fixing failure patterns observed in Step 11 error analysis.

Key upgrades over step11_features.py:
  1. Plane-tilt background removal on quiet border sectors (eliminates diagonal
     bright-star halo gradients like HSC_NEG_B2_RG_0108).
  2. Two-pass trimmed elliptical harmonic host subtraction (m=0 + m=2 per annulus),
     canceling elongated foreground hosts (q ~ 0.45-0.75) without leaving quadrupole
     false lobes while preserving asymmetric lensing arcs.
  3. Center-weighted DoG bandpass detail on tilt-corrected SNR.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from step11_features import MIN_SKY_MAD_DN, _find_profile_center


def estimate_sky_plane_and_mad(image: np.ndarray, border_px: int = 10) -> tuple[np.ndarray, float]:
    """Fit a robust linear sky plane over quiet outer border sectors."""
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
    for s in range(8):
        m = finite & (sector_ids == s)
        vals = arr[m]
        score = float(np.quantile(vals, 0.85)) if vals.size else float("inf")
        sector_scores.append((score, s))
    sector_scores.sort(key=lambda pair: pair[0])
    kept_sectors = {s for _, s in sector_scores[:5]}

    quiet_mask = finite & np.isin(sector_ids, list(kept_sectors))
    if quiet_mask.sum() < 24:
        quiet_mask = finite

    qy = (y[quiet_mask] - cy) / max(h / 2.0, 1.0)
    qx = (x[quiet_mask] - cx) / max(w / 2.0, 1.0)
    qv = arr[quiet_mask]

    # Two-pass trimmed OLS plane fit: a*x + b*y + c
    med_raw = float(np.median(qv))
    mad_raw = max(float(1.4826 * np.median(np.abs(qv - med_raw))), MIN_SKY_MAD_DN)
    inliers = np.abs(qv - med_raw) <= max(3.5 * mad_raw, 0.1)
    if inliers.sum() < 16:
        inliers = np.ones_like(qv, dtype=bool)

    design = np.column_stack([qx[inliers], qy[inliers], np.ones(inliers.sum(), dtype=np.float64)])
    coeffs, _, _, _ = np.linalg.lstsq(design, qv[inliers], rcond=None)

    # Guard against wild extrapolation if border coverage was partial
    if not np.all(np.isfinite(coeffs)) or abs(coeffs[0]) > 2.0 * mad_raw * 10 or abs(coeffs[1]) > 2.0 * mad_raw * 10:
        plane = np.full((h, w), float(np.median(qv[inliers])), dtype=np.float64)
    else:
        nx = (x - cx) / max(w / 2.0, 1.0)
        ny = (y - cy) / max(h / 2.0, 1.0)
        plane = coeffs[0] * nx + coeffs[1] * ny + coeffs[2]

    resid = qv[inliers] - (
        coeffs[0] * qx[inliers] + coeffs[1] * qy[inliers] + coeffs[2]
        if len(coeffs) == 3 and np.all(np.isfinite(coeffs))
        else float(np.median(qv[inliers]))
    )
    sky_mad = max(float(1.4826 * np.median(np.abs(resid - np.median(resid)))), MIN_SKY_MAD_DN)
    return plane, sky_mad


def _refine_host_center(sky_sub: np.ndarray, cy: float, cx: float, sky_mad: float) -> tuple[float, float]:
    """Symmetric subpixel flux-weighted centroid inside r <= 3.5 px around initial peak."""
    h, w = sky_sub.shape
    y, x = np.indices((h, w), dtype=np.float64)
    cur_y, cur_x = float(cy), float(cx)
    for _ in range(3):
        r = np.hypot(x - cur_x, y - cur_y)
        mask = r <= 3.5
        vals = sky_sub[mask]
        if vals.size == 0 or float(vals.max()) < 6.0 * sky_mad:
            return cy, cx
        floor = float(np.quantile(vals, 0.25))
        weights = np.where(mask, np.maximum(sky_sub - floor, 0.0), 0.0)
        w_sum = float(weights.sum())
        if w_sum <= 1e-9:
            break
        cur_y = float((weights * y).sum() / w_sum)
        cur_x = float((weights * x).sum() / w_sum)
    return cur_y, cur_x


def _estimate_host_ellipse(
    sky_sub: np.ndarray,
    cy: float,
    cx: float,
    sky_mad: float,
) -> tuple[float, float]:
    """Estimate central galaxy axis ratio q in [0.35, 1.0] and position angle."""
    h, w = sky_sub.shape
    y, x = np.indices((h, w), dtype=np.float64)
    dx = x - cx
    dy = y - cy
    r = np.hypot(dx, dy)
    # Use inner host core (r <= 6.5 px) for initial PA so outer arcs do not torque it
    core = r <= 6.5
    peak = float(sky_sub[core].max()) if np.any(core) else 0.0
    if peak < 8.0 * sky_mad:
        return 1.0, 0.0

    thresh = max(4.0 * sky_mad, 0.20 * peak)
    excess = np.maximum(sky_sub - thresh, 0.0)
    weights = np.where(core & (excess > 0.0), np.log1p(excess / sky_mad), 0.0)
    w_sum = float(weights.sum())
    if w_sum <= 1e-6:
        return 1.0, 0.0

    mxx = float((weights * dx * dx).sum() / w_sum)
    myy = float((weights * dy * dy).sum() / w_sum)
    mxy = float((weights * dx * dy).sum() / w_sum)
    angle0 = float(0.5 * np.arctan2(2.0 * mxy, mxx - myy))

    # Jointly refine (q, angle) by minimizing normalized trimmed azimuthal scatter
    # inside core host isophotes (r in [1.5, 9.0] where sky_sub > 3*sky_mad).
    fit_mask = (r >= 1.5) & (r <= 9.0) & (sky_sub > 3.0 * sky_mad)
    if fit_mask.sum() < 20:
        lam1 = max(0.5 * (mxx + myy + float(np.hypot(mxx - myy, 2.0 * mxy))), 1e-6)
        lam2 = max(0.5 * (mxx + myy - float(np.hypot(mxx - myy, 2.0 * mxy))), 1e-6)
        return float(np.clip(np.sqrt(lam2 / lam1), 0.40, 1.0)), angle0

    fdx, fdy = dx[fit_mask], dy[fit_mask]
    fv = np.log1p(np.maximum(sky_sub[fit_mask], 0.0) / sky_mad)
    best_q = 1.0
    best_angle = angle0
    best_err = float("inf")
    for da in np.linspace(-0.20, 0.20, 9):
        ang = angle0 + float(da)
        ca, sa = np.cos(ang), np.sin(ang)
        fx = ca * fdx + sa * fdy
        fy = -sa * fdx + ca * fdy
        for q_cand in np.linspace(0.35, 1.0, 14):
            re = np.hypot(fx, fy / q_cand)
            bins = np.rint(re).astype(int)
            err = 0.0
            total_cnt = 0
            for b in range(int(bins.min()), int(bins.max()) + 1):
                bm = bins == b
                cnt = int(bm.sum())
                if cnt >= 5:
                    vals_b = fv[bm]
                    med_b = float(np.median(vals_b))
                    err += float(np.median(np.abs(vals_b - med_b))) * float(cnt)
                    total_cnt += cnt
            if total_cnt >= int(0.5 * len(fv)):
                norm_err = err / float(total_cnt)
                if norm_err < best_err:
                    best_err = norm_err
                    best_q = float(q_cand)
                    best_angle = ang
    return best_q, best_angle


def compute_elliptical_host_map(
    sky_sub: np.ndarray,
    sky_mad: float,
) -> np.ndarray:
    """Estimate smooth elliptical isophote median M(r_ell) around host center."""
    h, w = sky_sub.shape
    cy0, cx0 = _find_profile_center(sky_sub, 0.0, sky_mad)
    cy, cx = _refine_host_center(sky_sub, cy0, cx0, sky_mad)
    q, angle = _estimate_host_ellipse(sky_sub, cy, cx, sky_mad)

    y, x = np.indices((h, w), dtype=np.float64)
    dx = x - cx
    dy = y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = ca * dx + sa * dy
    yr = -sa * dx + ca * dy
    r_ell = np.hypot(xr, yr / q)

    r_flat = r_ell.ravel()
    v_flat = sky_sub.ravel()
    r_grid = np.concatenate([
        np.arange(0.0, 6.0, 0.5),
        np.arange(6.0, float(np.ceil(r_ell.max())) + 2.0, 1.0),
    ])
    profile_vals = np.zeros_like(r_grid)
    for idx, rc in enumerate(r_grid):
        hw = 0.45 if rc < 6.0 else 0.75
        m = np.abs(r_flat - rc) <= hw
        profile_vals[idx] = float(np.median(v_flat[m])) if np.any(m) else (
            profile_vals[idx - 1] if idx > 0 else 0.0
        )
    return np.interp(r_ell, r_grid, profile_vals)


def build_three_channel_v2_cutout(image: np.ndarray) -> np.ndarray:
    """Convert raw 2-D or [1, H, W] cutout into Step 11 v2 [3, H, W] float32 array."""
    arr = np.asarray(image, dtype=np.float64)
    img2d = arr[0] if (arr.ndim == 3 and arr.shape[0] == 1) else arr
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2-D or [1, H, W] array; got {arr.shape}.")

    clean = np.nan_to_num(img2d, nan=0.0, posinf=0.0, neginf=0.0)
    sky_plane, sky_mad = estimate_sky_plane_and_mad(clean)
    sky_sub = clean - sky_plane

    snr = sky_sub / sky_mad
    ch0 = np.arcsinh(snr / 3.0)

    ellip_host = compute_elliptical_host_map(sky_sub, sky_mad)
    resid_snr = (sky_sub - ellip_host) / sky_mad
    ch1 = np.arcsinh(resid_snr / 2.0)

    h, w = clean.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices((h, w), dtype=np.float64)
    r = np.hypot(x - cx, y - cy)
    center_weight = 1.0 / (1.0 + (r / 26.0) ** 4)
    dog = gaussian_filter(snr, sigma=1.2) - gaussian_filter(snr, sigma=4.5)
    ch2 = np.arcsinh(dog / 2.0) * center_weight

    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def build_three_channel_v2_batch(images: np.ndarray) -> np.ndarray:
    """Convert [N, 1, H, W] or [N, H, W] arrays into [N, 3, H, W] float32 batch."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.ndim != 4 or arr.shape[1] != 1:
        raise ValueError(f"Expected [N, 1, H, W] batch; got {arr.shape}.")
    n, _, h, w = arr.shape
    out = np.empty((n, 3, h, w), dtype=np.float32)
    for i in range(n):
        out[i] = build_three_channel_v2_cutout(arr[i])
    return out
