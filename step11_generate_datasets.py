"""Generate Step 11 SIE + Shear simulated datasets with edge-clutter realism.

Upgrades Step 10's isotropic SIS simulation to elliptical Singular Isothermal
Ellipsoid (SIE) + external SHEAR mass profiles with wider Einstein radii
[0.60", 2.40"], creating realistic quads, folds, cusps, and wide doubles,
plus bright edge stars/companions in both classes to eliminate edge-star FPs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from step10_generate_datasets import (
    AUDIT_CSV,
    STEP10_CONDITIONS,
    STEP10_CONTRAST_BOUNDS,
    _add_field_companions,
    _choose_step10_settings,
    _observe_step10_member,
)
from step10_preprocessing import measure_dev_lens_magnitude_bounds
from step6_generate_datasets import (
    DEFAULT_SEED,
    IMAGE_SIZE,
    NUM_BATCHES,
    PIXEL_SCALE,
    _load_population,
    _negative_feature,
    _plan_groups,
    _prepare_observing_conditions,
    _save_shard,
    _sersic_profile,
    _stable_seed,
    _transform_scene,
    _unit_flux,
)


ROOT = Path(__file__).resolve().parent


def _ellipticity_components(q: float, angle: float) -> tuple[float, float]:
    fac = (1.0 - q) / (1.0 + q)
    return float(fac * math.cos(2.0 * angle)), float(fac * math.sin(2.0 * angle))


def render_lenstronomy_sie_scene(
    *,
    num_pixels: int = IMAGE_SIZE,
    pixel_scale_arcsec_per_pixel: float = PIXEL_SCALE,
    supersampling_factor: int = 3,
    magnitude_zero_point: float = 27.0,
    lens_magnitude: float = 19.5,
    source_magnitude: float = 22.8,
    einstein_radius_arcsec: float = 1.15,
    source_position_arcsec: tuple[float, float] = (0.14, 0.05),
    lens_q: float = 0.78,
    lens_angle: float = 0.4,
    shear_gamma: tuple[float, float] = (0.03, -0.02),
    lens_r_sersic: float = 0.75,
    lens_n_sersic: float = 3.8,
    source_r_sersic: float = 0.18,
) -> tuple[dict[str, np.ndarray], dict]:
    """Render an elliptical SIE + external shear strong lens with Lenstronomy."""
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.LightModel.light_model import LightModel

    transform = np.array([
        [-pixel_scale_arcsec_per_pixel, 0.0],
        [0.0, pixel_scale_arcsec_per_pixel],
    ])
    half_width = (num_pixels - 1) * pixel_scale_arcsec_per_pixel / 2.0
    data = ImageData(
        image_data=np.zeros((num_pixels, num_pixels), dtype=np.float64),
        transform_pix2angle=transform,
        ra_at_xy_0=half_width,
        dec_at_xy_0=-half_width,
    )

    lens_model = LensModel(lens_model_list=["SIE", "SHEAR"])
    source_light = LightModel(light_model_list=["SERSIC_ELLIPSE"])
    foreground_light = LightModel(light_model_list=["SERSIC_ELLIPSE"])
    image_model = ImageModel(
        data,
        PSF(psf_type="NONE"),
        lens_model_class=lens_model,
        source_model_class=source_light,
        lens_light_model_class=foreground_light,
        kwargs_numerics={
            "supersampling_factor": supersampling_factor,
            "supersampling_convolution": False,
        },
    )

    e1, e2 = _ellipticity_components(lens_q, lens_angle)
    kwargs_lens = [
        {"theta_E": float(einstein_radius_arcsec), "e1": e1, "e2": e2, "center_x": 0.0, "center_y": 0.0},
        {"gamma1": float(shear_gamma[0]), "gamma2": float(shear_gamma[1])},
    ]
    kwargs_lens_light = [{
        "amp": 1.0,
        "R_sersic": float(lens_r_sersic),
        "n_sersic": float(lens_n_sersic),
        "e1": e1 * 0.85,
        "e2": e2 * 0.85,
        "center_x": 0.0,
        "center_y": 0.0,
    }]
    kwargs_source = [{
        "amp": 1.0,
        "R_sersic": float(source_r_sersic),
        "n_sersic": 1.2,
        "e1": 0.12,
        "e2": -0.08,
        "center_x": float(source_position_arcsec[0]),
        "center_y": float(source_position_arcsec[1]),
    }]

    fg_unit = image_model.lens_surface_brightness(kwargs_lens_light)
    arc_unit = image_model.source_surface_brightness(kwargs_source, kwargs_lens=kwargs_lens)

    fg_flux = 10.0 ** ((magnitude_zero_point - float(lens_magnitude)) / 2.5)
    arc_flux = 10.0 ** ((magnitude_zero_point - float(source_magnitude)) / 2.5)

    # Guard edge cases where extreme caustic position yields near-zero unmagnified arc flux
    if float(arc_unit.sum()) <= 1e-9 or float(fg_unit.sum()) <= 1e-9:
        raise ValueError("Empty Lenstronomy light component.")

    fg_arr = fg_unit * (fg_flux / float(fg_unit.sum()))
    arc_arr = arc_unit * (arc_flux / float(arc_unit.sum()))

    return {"foreground": fg_arr, "lensed_source": arc_arr}, {
        "lens_model": "SIE+SHEAR",
        "einstein_radius_arcsec": float(einstein_radius_arcsec),
        "lens_q": float(lens_q),
    }


def _add_edge_star_clutter(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Inject bright border star/companion (10-35 DN) near cutout edges."""
    if rng.random() > 0.35:
        return np.zeros(shape, dtype=np.float64)
    h, w = shape
    cy0, cx0 = (h - 1) / 2.0, (w - 1) / 2.0
    ang = float(rng.uniform(-math.pi, math.pi))
    dist = float(rng.uniform(34.0, 47.0))
    cy = float(np.clip(cy0 + dist * math.sin(ang), 1.0, h - 2.0))
    cx = float(np.clip(cx0 + dist * math.cos(ang), 1.0, w - 2.0))
    prof = _sersic_profile(
        shape,
        center_xy=(cx, cy),
        radius=float(rng.uniform(1.6, 3.2)),
        index=1.0,
        axis_ratio=float(rng.uniform(0.75, 1.0)),
        angle=0.0,
    )
    total_dn = float(rng.uniform(60.0, 420.0))
    return _unit_flux(prof, total_dn)


def _make_sie_pair(
    group: dict,
    seed: int,
    lens_mag_range: tuple[float, float],
) -> list[dict]:
    pair_id = group["pair_id"]
    scene_seed = _stable_seed(seed, pair_id, "step11-sie")
    neg_seed = _stable_seed(seed, pair_id, "step11-neg")
    rng = np.random.default_rng(scene_seed)

    einstein_radius = float(rng.uniform(0.60, 2.35))
    source_radius = float(rng.uniform(0.03, 0.38)) * einstein_radius
    source_angle = float(rng.uniform(-math.pi, math.pi))
    source_position = (
        source_radius * math.cos(source_angle),
        source_radius * math.sin(source_angle),
    )
    lens_magnitude = float(rng.uniform(*lens_mag_range))
    source_magnitude = float(np.clip(lens_magnitude + rng.uniform(1.4, 3.9), 20.5, 25.0))
    lens_q = float(rng.uniform(0.55, 0.95))
    lens_angle = float(rng.uniform(0.0, math.pi))
    shear_gamma = (float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)))

    components, renderer_params = render_lenstronomy_sie_scene(
        lens_magnitude=lens_magnitude,
        source_magnitude=source_magnitude,
        einstein_radius_arcsec=einstein_radius,
        source_position_arcsec=source_position,
        lens_q=lens_q,
        lens_angle=lens_angle,
        shear_gamma=shear_gamma,
        lens_r_sersic=float(rng.uniform(0.45, 1.15)),
        lens_n_sersic=float(rng.uniform(2.5, 4.5)),
        source_r_sersic=float(rng.uniform(0.12, 0.28)),
    )

    turns = int(rng.integers(0, 4))
    flip_x, flip_y = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
    foreground = _transform_scene(components["foreground"], turns, flip_x, flip_y)
    lensed_arc = _transform_scene(components["lensed_source"], turns, flip_x, flip_y)

    nonlens_rng = np.random.default_rng(neg_seed)
    is_faint_field_neg = nonlens_rng.random() < 0.35
    if is_faint_field_neg:
        neg_foreground = foreground * float(nonlens_rng.uniform(0.015, 0.16))
        neg_feature_flux = float(lensed_arc.sum()) * float(nonlens_rng.uniform(0.08, 0.45))
    else:
        neg_foreground = foreground.copy()
        neg_feature_flux = float(lensed_arc.sum())

    nonlens_feature = _negative_feature(
        group["negative_category"],
        foreground.shape,
        neg_feature_flux,
        nonlens_rng,
    )
    nonlens_feature = _transform_scene(nonlens_feature, turns, flip_x, flip_y)

    comp_flux_base = float(lensed_arc.sum())
    clutter_l = _add_field_companions(foreground.shape, rng, comp_flux_base) + _add_edge_star_clutter(foreground.shape, rng)
    clutter_n = _add_field_companions(foreground.shape, nonlens_rng, comp_flux_base) + _add_edge_star_clutter(foreground.shape, nonlens_rng)

    return [
        {
            "scene_id": f"{pair_id}-L",
            "pair_id": pair_id,
            "label": 1,
            "category": "lens",
            "foreground": foreground,
            "feature": lensed_arc,
            "clutter": clutter_l,
            "scene_parameters": {**renderer_params, "lens_magnitude": lens_magnitude},
        },
        {
            "scene_id": f"{pair_id}-N",
            "pair_id": pair_id,
            "label": 0,
            "category": group["negative_category"],
            "foreground": neg_foreground,
            "feature": nonlens_feature,
            "clutter": clutter_n,
            "scene_parameters": {"nonlens_morphology": group["negative_category"]},
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 11 SIE+Shear datasets.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets" / "step11_sie")
    parser.add_argument("--pairs-per-batch", type=int, default=450)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 11)
    args = parser.parse_args()

    t0 = time.time()
    cal = measure_dev_lens_magnitude_bounds(AUDIT_CSV, ROOT)
    lens_mag_range = tuple(cal["calibrated_lens_mag_range"])
    variance_scale = float(cal["median_variance_scale"])

    manifest_rows, psf_records, noise_sampler = _load_population()
    observation = _prepare_observing_conditions(psf_records, noise_sampler)

    groups = _plan_groups(args.pairs_per_batch * NUM_BATCHES, args.seed, manifest_rows)
    pair_cache = {g["pair_id"]: _make_sie_pair(g, args.seed, lens_mag_range) for g in groups}

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_metadata.json").write_text(
        json.dumps(
            {
                "dev_calibration": cal,
                "lens_model": "SIE+SHEAR",
                "einstein_radius_bounds_arcsec": [0.60, 2.35],
                "contrast_bounds": list(STEP10_CONTRAST_BOUNDS),
                "pairs_total": len(groups),
            },
            indent=2,
        )
    )

    for cond in STEP10_CONDITIONS:
        for split in ("train", "validation"):
            for b in range(1, NUM_BATCHES + 1):
                recs = []
                for g in groups:
                    if g["split"] == split and int(g["batch"]) == b:
                        settings = _choose_step10_settings(
                            cond,
                            g["pair_id"],
                            observation,
                            args.seed,
                            stressed_val=(split == "validation"),
                        )
                        for m in pair_cache[g["pair_id"]]:
                            recs.append(
                                _observe_step10_member(
                                    m, settings, f"{cond}_{split}", observation, variance_scale, args.seed
                                )
                            )
                assert recs
                _save_shard(recs, out_dir / "training_validation" / cond / split / f"batch_{b:02d}.npz")

    # Held-out Step 11 SIE test variants
    test_variants = {
        "sie_reference": {"psf": observation["psf_reference"], "noise_row": observation["noise_reference_row"], "contrast_ratio": 1.0},
        "sie_contrast_5x": {"psf": observation["psf_reference"], "noise_row": observation["noise_reference_row"], "contrast_ratio": 5.0},
        "sie_noise_stress": {"psf": observation["psf_reference"], "noise_row": observation["noise_stress_row"], "contrast_ratio": 1.0},
    }
    for vname, vset in test_variants.items():
        for b in range(1, NUM_BATCHES + 1):
            recs = []
            for g in groups:
                if g["split"] == "test" and int(g["batch"]) == b:
                    for m in pair_cache[g["pair_id"]]:
                        recs.append(_observe_step10_member(m, vset, vname, observation, variance_scale, args.seed))
            assert recs
            _save_shard(recs, out_dir / "heldout_controlled_test" / vname / f"batch_{b:02d}.npz")

    print(f"Step 11 SIE+Shear generation complete in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
