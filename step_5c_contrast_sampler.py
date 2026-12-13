"""Step 5C: reproducibly sample foreground/arc contrast settings.

The original GitHub notebook suggested foreground scales of 0.8–1.2 and arc
scales of 0.2–1.8. They have not been measured from this HSC dataset, so the
defaults here are explicitly exploratory. Supply different bounds after a
calibration study. Sampling both components changes total brightness as well
as contrast; for a contrast-only experiment, use ``sample_flux_ratio`` and
``render_scene_at_contrast`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScaleRange:
    """Positive lower/upper brightness multipliers for one light component."""

    minimum: float
    maximum: float

    def validate(self, label: str) -> None:
        if (not np.isfinite(self.minimum) or not np.isfinite(self.maximum)
                or self.minimum <= 0 or self.maximum < self.minimum):
            raise ValueError(f"{label} scale bounds must satisfy 0 < minimum <= maximum.")


class DevelopmentContrastSampler:
    """Draw reproducible experimental light scales using a private RNG."""

    def __init__(
        self,
        seed: int = 20261103,
        foreground_range: ScaleRange = ScaleRange(0.8, 1.2),
        arc_range: ScaleRange = ScaleRange(0.2, 1.8),
    ) -> None:
        foreground_range.validate("Foreground")
        arc_range.validate("Arc")
        self.seed = int(seed)
        self.foreground_range = foreground_range
        self.arc_range = arc_range
        self.rng = np.random.default_rng(self.seed)

    def sample(self) -> dict:
        """Return one pair of scales and metadata describing the draft bounds."""
        fg = float(self.rng.uniform(
            self.foreground_range.minimum, self.foreground_range.maximum
        ))
        arc = float(self.rng.uniform(self.arc_range.minimum, self.arc_range.maximum))
        return {
            "foreground_scale": fg,
            "arc_scale": arc,
            "contrast_multiplier_from_scales": fg / arc,
            "foreground_range": [self.foreground_range.minimum, self.foreground_range.maximum],
            "arc_range": [self.arc_range.minimum, self.arc_range.maximum],
            "seed": self.seed,
            "range_status": "exploratory; not calibrated from HSC data",
            "sampling_note": "Scaling both components changes total flux and contrast.",
        }


def sample_flux_ratio(
    rng: np.random.Generator,
    minimum: float,
    maximum: float,
) -> float:
    """Draw one explicit foreground/arc flux ratio, uniformly in log space.

    Bounds are caller-provided because the real-HSC contrast range has not
    been calibrated. Log-uniform sampling gives equal weight to equal
    multiplicative intervals (for example 1–2 and 2–4).
    """
    low, high = float(minimum), float(maximum)
    if not np.isfinite(low) or not np.isfinite(high) or low <= 0 or high < low:
        raise ValueError("Flux-ratio bounds must satisfy 0 < minimum <= maximum.")
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))
