"""Clean local entry point for Advaith's Step 4C/5C contrast work.

GitHub version pulled from commit ``c7038cf`` was an unfinished Colab notebook
export. Its Google Drive setup, duplicate scratch cells, broken indentation,
and demo arrays have been replaced by the reusable contrast functions in
``step_4c_contrast_control.py`` and the seeded sampler in
``step_5c_contrast_sampler.py``.

Run this file from the repository root to create one example synthetic scene:

    .venv/bin/python stronglens4_5.py

The default scale ranges are copied from the notebook draft and are marked
exploratory. They are not calibrated scientific limits.
"""

from __future__ import annotations

import json

import numpy as np

from step_4a_psf_control import render_lenstronomy_sis_scene
from step_4c_contrast_control import apply_contrast_control
from step_5c_contrast_sampler import DevelopmentContrastSampler


def make_example(seed: int = 20261103) -> tuple[np.ndarray, dict]:
    """Render a lens and apply one reproducible Step 5C foreground/arc draw."""
    components, scene_info = render_lenstronomy_sis_scene()
    sampled = DevelopmentContrastSampler(seed=seed).sample()
    combined, measured = apply_contrast_control(
        components["foreground"],
        components["lensed_source"],
        foreground_scale=sampled["foreground_scale"],
        arc_scale=sampled["arc_scale"],
    )
    return combined, {
        "scene": scene_info,
        "sample": sampled,
        "measured_component_fluxes": measured,
        "warning": "Exploratory range only; calibrate from appropriate data before research use.",
    }


if __name__ == "__main__":
    image, metadata = make_example()
    print(f"Generated simulated image with shape {image.shape}.")
    print(json.dumps(metadata["measured_component_fluxes"], indent=2))
