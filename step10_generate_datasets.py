"""Generate Step 10 HSC-calibrated synthetic datasets (training & stressed validation).

Fixes the three dataset root causes found in Step 9:
1. Calibrates lens_magnitude bounds strictly from the 45 real development lenses
   (expanding beyond Step 6's faint [20.6, 22.4] range to cover bright [18.36, 22.40]
   Grade A elliptical cores).
2. Expands contrast bounds to [0.3, 5.0] and applies FITS variance_scale (~1.156).
3. Adds realistic unlensed faint-host non-lenses and off-center background neighbor
   clutter so networks cannot rely on clean-field assumptions or core brightness alone,
   while composing a stressed validation split to avoid trivial AUC=1.0 thresholds.

All existing Step 6-9 directories remain untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from step10_preprocessing import measure_dev_lens_magnitude_bounds
from step_4a_psf_control import render_lenstronomy_sis_scene
from step_4b_noise_control import observe_simulated_scene
from step_4c_contrast_control import apply_contrast_control
from step_5c_contrast_sampler import sample_flux_ratio
from step6_generate_datasets import (
    DEFAULT_SEED,
    IMAGE_SIZE,
    NUM_BATCHES,
    PIXEL_SCALE,
    _contrast_scene,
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
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
STEP10_CONDITIONS = ("fixed", "full_randomization")
STEP10_CONTRAST_BOUNDS = (0.3, 5.0)


def _add_field_companions(
    shape: tuple[int, int],
    rng: np.random.Generator,
    total_companion_flux: float,
) -> np.ndarray:
    """Inject 1-3 realistic outer-field companion galaxies/stars beyond the core."""
    clutter = np.zeros(shape, dtype=np.float64)
    if rng.random() > 0.45:
        return clutter
    n_comp = int(rng.integers(1, 4))
    h, w = shape
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    for _ in range(n_comp):
        angle = float(rng.uniform(-math.pi, math.pi))
        dist = float(rng.uniform(18.0, 42.0))
        cx = cx0 + dist * math.cos(angle)
        cy = cy0 + dist * math.sin(angle)
        prof = _sersic_profile(
            shape,
            center_xy=(cx, cy),
            radius=float(rng.uniform(1.8, 5.5)),
            index=float(rng.uniform(0.8, 2.5)),
            axis_ratio=float(rng.uniform(0.5, 1.0)),
            angle=float(rng.uniform(0.0, math.pi)),
        )
        frac = float(rng.uniform(0.15, 0.70))
        clutter += _unit_flux(prof, total_companion_flux * frac)
    return clutter


def _make_calibrated_pair(
    group: dict,
    seed: int,
    lens_mag_range: tuple[float, float],
) -> list[dict]:
    """Render one HSC-calibrated lens and non-lens pair with field realism."""
    pair_id = group["pair_id"]
    scene_seed = _stable_seed(seed, pair_id, "step10-scene")
    neg_seed = _stable_seed(seed, pair_id, "step10-neg")
    rng = np.random.default_rng(scene_seed)

    einstein_radius = float(rng.uniform(0.55, 1.25))
    source_radius = float(rng.uniform(0.04, 0.36)) * einstein_radius
    source_angle = float(rng.uniform(-math.pi, math.pi))
    source_position = (
        source_radius * math.cos(source_angle),
        source_radius * math.sin(source_angle),
    )
    lens_magnitude = float(rng.uniform(*lens_mag_range))
    # Keep source arc visible across bright & moderate hosts (typically 1.5-4 mag fainter)
    source_magnitude = float(np.clip(lens_magnitude + rng.uniform(1.5, 3.8), 20.8, 25.0))

    turns = int(rng.integers(0, 4))
    flip_x, flip_y = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))

    components, renderer_params = render_lenstronomy_sis_scene(
        num_pixels=IMAGE_SIZE,
        pixel_scale_arcsec_per_pixel=PIXEL_SCALE,
        supersampling_factor=3,
        lens_magnitude=lens_magnitude,
        source_magnitude=source_magnitude,
        einstein_radius_arcsec=einstein_radius,
        source_position_arcsec=source_position,
    )
    foreground = _transform_scene(components["foreground"], turns, flip_x, flip_y)
    lensed_arc = _transform_scene(components["lensed_source"], turns, flip_x, flip_y)

    nonlens_rng = np.random.default_rng(neg_seed)
    # 65% retain full bright elliptical host + impostor arc/spiral/ring/merger (hard test
    # against brightness shortcut); 35% use faint field-galaxy foregrounds matching HSC Batch 2.
    is_faint_field_neg = nonlens_rng.random() < 0.35
    if is_faint_field_neg:
        neg_fg_scale = float(nonlens_rng.uniform(0.015, 0.15))
        neg_foreground = foreground * neg_fg_scale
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

    # Inject outer-field companion clutter into BOTH classes so clutter isn't a class leak
    comp_flux_base = float(lensed_arc.sum())
    clutter_l = _add_field_companions(foreground.shape, rng, comp_flux_base)
    clutter_n = _add_field_companions(foreground.shape, nonlens_rng, comp_flux_base)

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


def apply_calibrated_contrast_and_clutter(member: dict, ratio: float) -> tuple[np.ndarray, dict]:
    """Preserve calibrated foreground brightness, scale arc/feature to ratio, then add clutter."""
    fg_sum = float(member["foreground"].sum())
    feature_sum = float(member["feature"].sum())
    desired_feature = fg_sum / float(ratio)
    combined_core, meta = apply_contrast_control(
        member["foreground"],
        member["feature"],
        foreground_scale=1.0,
        arc_scale=desired_feature / max(feature_sum, 1e-12),
    )
    clutter = member.get("clutter")
    if clutter is not None:
        combined = combined_core + np.asarray(clutter, dtype=np.float64)
    else:
        combined = combined_core
    return combined, meta


def _choose_step10_settings(
    condition: str,
    pair_id: str,
    observation: dict,
    seed: int,
    *,
    stressed_val: bool = False,
) -> dict:
    settings_seed = _stable_seed(seed, pair_id, condition, "step10-cond")
    rng = np.random.default_rng(settings_seed)
    if condition == "fixed" and not stressed_val:
        return {
            "psf": observation["psf_reference"],
            "noise_row": observation["noise_reference_row"],
            "contrast_ratio": 1.0,
        }
    # Full randomization (and stressed validation) draws joint HSC PSF/noise pairs and wide contrast
    row = observation["paired_condition_rows"][
        int(rng.integers(len(observation["paired_condition_rows"])))
    ]
    return {
        "psf": observation["psf_by_row"][row],
        "noise_row": int(row),
        "contrast_ratio": sample_flux_ratio(rng, *STEP10_CONTRAST_BOUNDS),
    }


def _observe_step10_member(
    member: dict,
    settings: dict,
    variant_id: str,
    observation: dict,
    variance_scale: float,
    seed: int,
) -> dict:
    scene, _ = apply_calibrated_contrast_and_clutter(member, settings["contrast_ratio"])
    psf = settings["psf"]
    noise = observation["noise_cache"][settings["noise_row"]]
    noise_seed = _stable_seed(seed, member["scene_id"], settings["noise_row"], "step10-noise")
    observed, _ = observe_simulated_scene(
        scene,
        psf.kernel,
        noise["variance"] * float(variance_scale),
        pixel_scale_arcsec_per_pixel=PIXEL_SCALE,
        psf_id=psf.psf_id,
        psf_file=psf.path,
        noise_seed=noise_seed,
        scene_parameters=member["scene_parameters"],
        psf_has_negative_values=bool(np.any(psf.kernel < 0)),
        psf_kernel_sum_before_normalization=psf.normalization_sum_before,
        noise_correlation_kernel=np.asarray(noise["sample"]["correlation_kernel"], dtype=np.float64),
    )
    return {
        "image": observed,
        "example_id": f"{member['scene_id']}__{variant_id}",
        "label": int(member["label"]),
        "scene_id": member["scene_id"],
        "pair_id": member["pair_id"],
        "category": member["category"],
        "variant_id": variant_id,
        "sample_qc_pass": bool(np.all(np.isfinite(observed))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 10 HSC-calibrated datasets.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets" / "step10_calibrated")
    parser.add_argument("--pairs-per-batch", type=int, default=450)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 10)
    args = parser.parse_args()

    t0 = time.time()
    cal = measure_dev_lens_magnitude_bounds(AUDIT_CSV, ROOT)
    lens_mag_range = tuple(cal["calibrated_lens_mag_range"])
    variance_scale = float(cal["median_variance_scale"])
    print(f"Dev-only calibration (N={cal['n_dev_lenses']}): lens_mag={lens_mag_range}, var_scale={variance_scale:.4f}")

    manifest_rows, psf_records, noise_sampler = _load_population()
    observation = _prepare_observing_conditions(psf_records, noise_sampler)

    groups = _plan_groups(args.pairs_per_batch * NUM_BATCHES, args.seed, manifest_rows)
    pair_cache = {
        g["pair_id"]: _make_calibrated_pair(g, args.seed, lens_mag_range)
        for g in groups
    }

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_metadata.json").write_text(
        json.dumps(
            {
                "dev_calibration": cal,
                "contrast_bounds": list(STEP10_CONTRAST_BOUNDS),
                "pairs_total": len(groups),
                "seed": args.seed,
            },
            indent=2,
        )
    )

    # Save train/validation shards per condition (validation is always stressed to prevent AUC=1 threshold collapse)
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
                assert recs, f"Empty shard for {cond}/{split}/batch_{b:02d}"
                _save_shard(recs, out_dir / "training_validation" / cond / split / f"batch_{b:02d}.npz")

    # Save Step 10 calibrated held-out test variants (reference, contrast_5x, noise_stress)
    test_variants = {
        "reference": {
            "psf": observation["psf_reference"],
            "noise_row": observation["noise_reference_row"],
            "contrast_ratio": 1.0,
        },
        "contrast_5x": {
            "psf": observation["psf_reference"],
            "noise_row": observation["noise_reference_row"],
            "contrast_ratio": 5.0,
        },
        "noise_stress": {
            "psf": observation["psf_reference"],
            "noise_row": observation["noise_stress_row"],
            "contrast_ratio": 1.0,
        },
    }
    for vname, vset in test_variants.items():
        for b in range(1, NUM_BATCHES + 1):
            recs = []
            for g in groups:
                if g["split"] == "test" and int(g["batch"]) == b:
                    for m in pair_cache[g["pair_id"]]:
                        recs.append(
                            _observe_step10_member(m, vset, vname, observation, variance_scale, args.seed)
                        )
            assert recs, f"Empty shard for {vname}/batch_{b:02d}"
            _save_shard(recs, out_dir / "heldout_controlled_test" / vname / f"batch_{b:02d}.npz")

    print(f"Step 10 dataset generation complete in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
