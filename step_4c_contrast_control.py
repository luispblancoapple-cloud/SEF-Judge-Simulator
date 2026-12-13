"""Step 4C: control foreground-to-lensed-arc contrast in a simulated lens.

This deliberately changes only the simulated foreground galaxy's brightness.
The lens mass and source geometry stay fixed. The ratio is calculated from
the summed foreground and lensed-source light inside the finite image stamp.
It is a controlled experiment setting, not a measured ratio from HSC images.
"""

from __future__ import annotations

import numpy as np

from step_4a_psf_control import render_lenstronomy_sis_scene


def apply_contrast_control(
    foreground_image: np.ndarray,
    arc_image: np.ndarray,
    *,
    foreground_scale: float = 1.0,
    arc_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Scale the two simulated light components and measure their real ratio.

    The reported ratio uses summed pixel fluxes after scaling. It is therefore
    not confused with the ratio of the two scale factors. Keep both scales
    positive so a scene still contains foreground light and a lensed arc.
    """
    foreground = np.asarray(foreground_image, dtype=np.float64)
    arc = np.asarray(arc_image, dtype=np.float64)
    if foreground.ndim != 2 or arc.ndim != 2 or foreground.shape != arc.shape:
        raise ValueError("Foreground and arc images must be 2-D arrays with the same shape.")
    if not np.all(np.isfinite(foreground)) or not np.all(np.isfinite(arc)):
        raise ValueError("Foreground and arc images must contain only finite values.")
    if np.any(foreground < 0) or np.any(arc < 0):
        raise ValueError("Light components must be nonnegative; apply this before adding noise.")
    fg_scale = float(foreground_scale)
    arc_scale_value = float(arc_scale)
    if not np.isfinite(fg_scale) or not np.isfinite(arc_scale_value):
        raise ValueError("Brightness scales must be finite numbers.")
    if fg_scale <= 0 or arc_scale_value <= 0:
        raise ValueError("Brightness scales must be greater than zero.")

    fg_before = float(foreground.sum())
    arc_before = float(arc.sum())
    if fg_before <= 0 or arc_before <= 0:
        raise ValueError("Both input components must have positive total flux.")
    scaled_foreground = foreground * fg_scale
    scaled_arc = arc * arc_scale_value
    fg_after = float(scaled_foreground.sum())
    arc_after = float(scaled_arc.sum())
    measured_ratio = fg_after / arc_after
    combined = scaled_foreground + scaled_arc
    metadata = {
        "foreground_scale": fg_scale,
        "arc_scale": arc_scale_value,
        "foreground_flux_before_scale": fg_before,
        "arc_flux_before_scale": arc_before,
        "foreground_flux_after_scale": fg_after,
        "arc_flux_after_scale": arc_after,
        "foreground_to_arc_flux_ratio": measured_ratio,
        "ratio_definition": "sum(scaled foreground pixels) / sum(scaled lensed arc pixels)",
        "changes": ["foreground brightness", "arc brightness"],
        "measured_from_hsc": False,
    }
    return combined, metadata


def render_scene_at_contrast(ratio: float, **scene_settings):
    """Render a scene where foreground flux / lensed-arc flux equals ``ratio``.

    ``ratio=1`` means the two components have equal total flux inside the
    rendered image. Values above 1 make the foreground brighter; values below
    1 make the lensed source brighter.
    """
    scenes, metadata = render_lenstronomy_sis_scene(
        foreground_to_arc_flux_ratio=ratio,
        **scene_settings,
    )
    metadata["contrast_control"] = {
        "ratio": float(ratio),
        "definition": "sum(foreground) / sum(lensed source) within finite rendered stamp",
        "changes": "foreground light amplitude only",
        "does_not_change": ["lens mass", "source position", "source shape", "lens geometry"],
        "measured_from_hsc": False,
    }
    return scenes, metadata
