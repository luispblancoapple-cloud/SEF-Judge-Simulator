"""Generate the three matched Step 6 dataset batches.

All examples are simulated. The real HSC FITS files are read only to sample
measured PSFs, variance maps, and blank-sky noise correlations. They are never
used as image backgrounds or modified.

This first complete generation is labeled provisional because the project
does not yet have an empirically calibrated foreground-to-arc range or a
working ResNet training script. The size defaults below are therefore a
measured-rendering/storage pilot size; update them after Step 7 measures the
actual training time and the contrast range is approved.

Run from the repository root:

    .venv/bin/python step6_generate_datasets.py --output-dir datasets/step6_provisional
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from step_4a_psf_control import render_lenstronomy_sis_scene
from step_4b_noise_control import (
    center_crop_or_pad,
    load_hsc_image_product,
    observe_simulated_scene,
)
from step_4c_contrast_control import apply_contrast_control
from step_5a_psf_sampler import PSFRecord, load_development_psfs
from step_5b_noise_sampler import DevelopmentNoiseSampler
from step_5c_contrast_sampler import sample_flux_ratio


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "development only final part 4 C.csv"
CUTOUT_DIR = ROOT / "development actual cutouts"
PSF_DIR = ROOT / "psf development"
NOISE_AUDIT_PATH = ROOT / "outputs/hsc_development_audit.json"

IMAGE_SIZE = 96
PIXEL_SCALE = 0.168
NUM_BATCHES = 3
DEFAULT_PAIRS_PER_BATCH = 600
DEFAULT_SEED = 20261106
# Measured once on this Mac with torchvision ResNet-18, 1x96x96 inputs,
# batch=32, CPU, two warm-up steps and eight timed optimizer steps. This is a
# planning benchmark on random tensors, not model training on project data.
RUNTIME_BENCHMARK = {
    "model": "torchvision ResNet-18 with one input channel and two output classes",
    "device": "CPU (MPS unavailable)",
    "platform": platform.platform(),
    "machine": platform.machine(),
    "image_shape_chw": [1, IMAGE_SIZE, IMAGE_SIZE],
    "batch_size": 32,
    "warmup_steps": 2,
    "timed_steps": 8,
    "measured_seconds_per_train_step": 0.6066,
    "measurement_note": "Random tensors only; no project data, checkpoint, or learned result.",
    "estimate_epochs": 10,
    "conditions_to_run": 5,
    "estimate_note": "Lower-bound compute estimate; excludes data loading, validation, and checkpoint saving.",
}

TRAIN_CONDITIONS = (
    "fixed",
    "full_randomization",
    "without_blur_randomization",
    "without_noise_randomization",
    "without_contrast_randomization",
)
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
# This draft range is not calibrated from HSC components. Every output records
# that fact and a user must set justified bounds before scientific training.
EXPLORATORY_CONTRAST_BOUNDS = (0.5, 2.0)
TEST_VARIANTS = (
    "reference",
    "blur_stress",
    "noise_stress",
    "contrast_low",
    "contrast_high",
)


def _stable_seed(*parts: object) -> int:
    """Make a stable 32-bit random seed from readable scene/condition IDs."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _unit_flux(array: np.ndarray, desired_total: float) -> np.ndarray:
    """Scale a nonnegative profile to a requested total DN inside the stamp."""
    result = np.maximum(np.asarray(array, dtype=np.float64), 0.0)
    total = float(result.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Cannot normalize an empty synthetic light component.")
    return result * (float(desired_total) / total)


def _sersic_profile(
    shape: tuple[int, int],
    *,
    center_xy: tuple[float, float],
    radius: float,
    index: float,
    axis_ratio: float,
    angle: float,
) -> np.ndarray:
    """Draw a simple elliptical Sérsic-like light profile for non-lens scenes."""
    height, width = shape
    y, x = np.indices(shape, dtype=np.float64)
    dx = x - center_xy[0]
    dy = y - center_xy[1]
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    xr = cos_a * dx + sin_a * dy
    yr = -sin_a * dx + cos_a * dy
    q = float(axis_ratio)
    r_ell = np.sqrt(xr**2 + (yr / q) ** 2)
    n = float(index)
    b_n = max(2.0 * n - 0.324, 0.5)
    return np.exp(-b_n * ((r_ell / max(radius, 0.5)) ** (1.0 / n) - 1.0))


def _spiral_feature(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Make a disk with two smooth spiral arms (a hard non-lens example)."""
    h, w = shape
    y, x = np.indices(shape, dtype=np.float64)
    cx = (w - 1) / 2 + rng.uniform(-2.0, 2.0)
    cy = (h - 1) / 2 + rng.uniform(-2.0, 2.0)
    dx, dy = x - cx, y - cy
    radius = np.sqrt(dx**2 + dy**2) + 1e-4
    theta = np.arctan2(dy, dx)
    pitch = rng.uniform(1.2, 2.0)
    phase = rng.uniform(-math.pi, math.pi)
    arm_distances = []
    for arm_phase in (phase, phase + math.pi):
        arm_angle = arm_phase + pitch * np.log(radius / 4.0)
        delta = np.arctan2(np.sin(theta - arm_angle), np.cos(theta - arm_angle))
        arm_distances.append(radius * delta)
    arms = np.exp(-np.minimum(np.abs(arm_distances[0]), np.abs(arm_distances[1])) ** 2 / 3.0)
    disk = np.exp(-radius / rng.uniform(10.0, 18.0))
    return disk * (0.18 + arms)


def _ring_feature(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Make a clumpy, incomplete-looking ring that is not lens-generated."""
    h, w = shape
    y, x = np.indices(shape, dtype=np.float64)
    cx = (w - 1) / 2 + rng.uniform(-2.0, 2.0)
    cy = (h - 1) / 2 + rng.uniform(-2.0, 2.0)
    dx, dy = x - cx, y - cy
    radius = np.sqrt(dx**2 + dy**2)
    angle = np.arctan2(dy, dx)
    ring_radius = rng.uniform(7.0, 19.0)
    width = rng.uniform(1.0, 2.8)
    clumps = 0.55 + 0.45 * np.maximum(
        0.0, np.cos(rng.integers(2, 6) * angle + rng.uniform(-math.pi, math.pi))
    )
    return np.exp(-0.5 * ((radius - ring_radius) / width) ** 2) * clumps


def _merger_feature(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Make two merging cores plus a broad tidal tail."""
    h, w = shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    angle = rng.uniform(-math.pi, math.pi)
    sep = rng.uniform(4.0, 11.0)
    offset = (sep * math.cos(angle) / 2, sep * math.sin(angle) / 2)
    core_a = _sersic_profile(
        shape, center_xy=(cx - offset[0], cy - offset[1]), radius=3.5,
        index=1.5, axis_ratio=0.75, angle=angle,
    )
    core_b = _sersic_profile(
        shape, center_xy=(cx + offset[0], cy + offset[1]), radius=4.5,
        index=1.0, axis_ratio=0.65, angle=angle + 0.4,
    )
    y, x = np.indices(shape, dtype=np.float64)
    dx, dy = x - (cx + offset[0]), y - (cy + offset[1])
    along = math.cos(angle) * dx + math.sin(angle) * dy
    across = -math.sin(angle) * dx + math.cos(angle) * dy
    tail = np.exp(-0.5 * (along / 24.0) ** 2 - 0.5 * (across / 2.4) ** 2)
    tail *= (along > 0)
    return core_a + core_b + 0.45 * tail


def _negative_feature(
    category: str, shape: tuple[int, int], target_flux: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a non-lensed companion/structure matched to the positive arc flux."""
    h, w = shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if category == "hard_negative_spiral":
        profile = _spiral_feature(shape, rng)
    elif category == "hard_negative_ring":
        profile = _ring_feature(shape, rng)
    elif category == "hard_negative_merger_tidal":
        profile = _merger_feature(shape, rng)
    elif category == "ordinary_galaxy":
        profile = _sersic_profile(
            shape, center_xy=(cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3)),
            radius=rng.uniform(4.5, 10.0), index=rng.uniform(2.0, 4.0),
            axis_ratio=rng.uniform(0.45, 0.9), angle=rng.uniform(0, math.pi),
        )
    else:  # random_galaxy and any explicitly unknown non-lens type
        profile = _sersic_profile(
            shape, center_xy=(cx + rng.uniform(-9, 9), cy + rng.uniform(-9, 9)),
            radius=rng.uniform(5.0, 12.0), index=rng.uniform(0.8, 2.0),
            axis_ratio=rng.uniform(0.4, 1.0), angle=rng.uniform(0, math.pi),
        )
    return _unit_flux(profile, target_flux)


def _transform_scene(
    component: np.ndarray, turns: int, flip_x: bool, flip_y: bool,
) -> np.ndarray:
    """Apply a rotation/reflection shared by all components in a scene pair."""
    result = np.rot90(component, k=turns)
    if flip_x:
        result = np.fliplr(result)
    if flip_y:
        result = np.flipud(result)
    return np.ascontiguousarray(result, dtype=np.float64)


def _load_population() -> tuple[list[dict], list[PSFRecord], DevelopmentNoiseSampler]:
    """Load fixed development-only PSF/noise pools and category proportions."""
    with MANIFEST_PATH.open(newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    noise_records = json.loads(NOISE_AUDIT_PATH.read_text())
    for record in noise_records:
        record["file"] = str((ROOT / record["file"]).resolve())
    psf_records = load_development_psfs(PSF_DIR, MANIFEST_PATH, CUTOUT_DIR)
    if not manifest_rows or not noise_records or not psf_records:
        raise RuntimeError("Step 6 needs the frozen manifest plus development PSF/noise data.")
    return manifest_rows, psf_records, DevelopmentNoiseSampler(noise_records)


def _prepare_observing_conditions(
    psf_records: list[PSFRecord], noise_sampler: DevelopmentNoiseSampler,
) -> dict:
    """Choose measured reference, median, and high-stress PSF/noise conditions."""
    psf_sorted = sorted(psf_records, key=lambda record: record.fwhm_arcsec)
    psf_stress = psf_sorted[min(int(0.90 * (len(psf_sorted) - 1)), len(psf_sorted) - 1)]

    noise_sorted = sorted(noise_sampler.records,
                          key=lambda record: record["noise_sigma_median_dn"])
    noise_stress = noise_sorted[min(int(0.90 * (len(noise_sorted) - 1)), len(noise_sorted) - 1)]
    rows = {int(record["manifest_row"]): record for record in noise_sampler.records}
    psf_by_row = {int(record.manifest_row): record for record in psf_records}
    paired_rows = sorted(set(rows) & set(psf_by_row))
    if not paired_rows:
        raise RuntimeError("No HSC development rows have both a PSF and noise measurement.")
    # Use a genuinely paired HSC row for the reference condition. Choose the
    # shared row closest to the development medians in both blur and noise.
    target_fwhm = float(np.median([record.fwhm_arcsec for record in psf_records]))
    target_noise = float(np.median([rows[row]["noise_sigma_median_dn"] for row in paired_rows]))
    fwhm_scale = max(float(np.std([record.fwhm_arcsec for record in psf_records])), 1e-12)
    noise_scale = max(float(np.std([rows[row]["noise_sigma_median_dn"] for row in paired_rows])), 1e-12)
    reference_row = min(
        paired_rows,
        key=lambda row: (
            ((psf_by_row[row].fwhm_arcsec - target_fwhm) / fwhm_scale) ** 2
            + ((rows[row]["noise_sigma_median_dn"] - target_noise) / noise_scale) ** 2,
            row,
        ),
    )
    psf_reference = psf_by_row[reference_row]

    def materialize(record: dict) -> dict:
        sample = noise_sampler.sample(manifest_row=int(record["manifest_row"]))
        variance, variance_meta = noise_sampler.variance_map_with_metadata(
            sample, (IMAGE_SIZE, IMAGE_SIZE),
            target_pixel_scale_arcsec_per_pixel=PIXEL_SCALE,
        )
        return {
            "sample": sample,
            "variance": variance,
            "variance_meta": variance_meta,
            "record": record,
        }

    # Cache maps once so image generation reads each FITS file at most once.
    cache = {row: materialize(record) for row, record in rows.items()}
    return {
        "psf_reference": psf_reference,
        "psf_stress": psf_stress,
        "psf_pool": psf_records,
        "psf_by_row": psf_by_row,
        "reference_row": reference_row,
        "noise_reference_row": reference_row,
        "noise_stress_row": int(noise_stress["manifest_row"]),
        "noise_pool_rows": sorted(cache),
        "paired_condition_rows": paired_rows,
        "noise_cache": cache,
    }


def _plan_groups(
    total_pairs: int, seed: int, manifest_rows: list[dict],
) -> list[dict]:
    """Create a weighted negative-category list and split paired groups once."""
    counts = Counter(row["object_category"] for row in manifest_rows)
    negative_categories = sorted(key for key in counts if key != "lens")
    if not negative_categories:
        raise ValueError("The frozen development manifest contains no non-lens categories.")
    probabilities = np.array([counts[key] for key in negative_categories], dtype=float)
    probabilities /= probabilities.sum()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(negative_categories, size=total_pairs, p=probabilities)

    groups = []
    for index, category in enumerate(chosen, start=1):
        batch = min((index - 1) // (total_pairs // NUM_BATCHES), NUM_BATCHES - 1)
        groups.append({
            "pair_id": f"S6-G{index:06d}",
            "batch": batch + 1,
            "negative_category": str(category),
            "split": "",
        })

    # Stratify by the non-lens type. Both members of a pair get the same split,
    # so a scene or its foreground cannot leak from train into validation/test.
    for category in negative_categories:
        indices = [i for i, group in enumerate(groups)
                   if group["negative_category"] == category]
        rng.shuffle(indices)
        n_train = int(round(len(indices) * SPLIT_FRACTIONS["train"]))
        n_validation = int(round(len(indices) * SPLIT_FRACTIONS["validation"]))
        # The remainder goes to held-out test, preserving every generated group.
        assignment = (
            ["train"] * n_train
            + ["validation"] * n_validation
            + ["test"] * (len(indices) - n_train - n_validation)
        )
        for group_index, split in zip(indices, assignment):
            groups[group_index]["split"] = split
    return groups


def _make_base_pair(group: dict, seed: int) -> tuple[list[dict], dict]:
    """Render one lens and one matched non-lens scene from one stable seed."""
    pair_id = group["pair_id"]
    scene_seed = _stable_seed(seed, pair_id, "scene")
    negative_shape_seed = _stable_seed(seed, pair_id, "negative-shape")
    rng = np.random.default_rng(scene_seed)
    einstein_radius = float(rng.uniform(0.55, 1.05))
    source_radius = float(rng.uniform(0.04, 0.34)) * einstein_radius
    source_angle = float(rng.uniform(-math.pi, math.pi))
    source_position = (source_radius * math.cos(source_angle),
                       source_radius * math.sin(source_angle))
    lens_magnitude = float(rng.uniform(20.6, 22.4))
    source_magnitude = float(rng.uniform(23.2, 25.0))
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
    nonlens_rng = np.random.default_rng(negative_shape_seed)
    nonlens_feature = _negative_feature(
        group["negative_category"], foreground.shape,
        float(lensed_arc.sum()), nonlens_rng,
    )
    nonlens_feature = _transform_scene(nonlens_feature, turns, flip_x, flip_y)

    common = {
        "pair_id": pair_id,
        "batch": group["batch"],
        "split": group["split"],
        "einstein_radius_arcsec": einstein_radius,
        "source_position_arcsec": list(source_position),
        "foreground_magnitude_input": lens_magnitude,
        "source_magnitude_input": source_magnitude,
        "image_size_pixels": IMAGE_SIZE,
        "image_units": "DN/pixel",
        "pixel_scale_arcsec_per_pixel": PIXEL_SCALE,
        "supersampling_factor": 3,
        "rotation_quarter_turns": turns,
        "flip_x": flip_x,
        "flip_y": flip_y,
        "rng_seed_scene": scene_seed,
        "rng_seed_negative_morphology": negative_shape_seed,
    }
    members = [
        {
            "scene_id": f"{pair_id}-L",
            "pair_id": pair_id,
            "label": 1,
            "category": "lens",
            "foreground": foreground,
            "feature": lensed_arc,
            "feature_name": "lensed_source_arc",
            "scene_parameters": {**common, **renderer_params},
        },
        {
            "scene_id": f"{pair_id}-N",
            "pair_id": pair_id,
            "label": 0,
            "category": group["negative_category"],
            "foreground": foreground.copy(),
            "feature": nonlens_feature,
            "feature_name": "unlensed_nonlens_structure",
            "scene_parameters": {
                **common,
                "renderer": "synthetic non-lens morphology paired to the same foreground",
                "nonlens_morphology": group["negative_category"],
                "source_position_arcsec": None,
            },
        },
    ]
    return members, common


def _contrast_scene(member: dict, ratio: float) -> tuple[np.ndarray, dict]:
    """Set foreground/arc-like feature flux to the requested actual ratio."""
    fg_sum = float(member["foreground"].sum())
    feature_sum = float(member["feature"].sum())
    desired_fg = float(ratio) * feature_sum
    combined, contrast_meta = apply_contrast_control(
        member["foreground"], member["feature"],
        foreground_scale=desired_fg / fg_sum,
        arc_scale=1.0,
    )
    measured_component_ratio = contrast_meta.pop("foreground_to_arc_flux_ratio")
    contrast_meta["foreground_to_feature_flux_ratio"] = measured_component_ratio
    contrast_meta["foreground_to_arc_flux_ratio"] = (
        measured_component_ratio if member["label"] == 1 else None
    )
    contrast_meta["ratio_definition"] = (
        "sum(foreground) / sum(lensed arc) within the image stamp"
        if member["label"] == 1 else
        "sum(foreground) / sum(non-lens morphology feature) within the image stamp"
    )
    return combined, contrast_meta


def _choose_training_settings(
    condition: str, pair_id: str, observation: dict, seed: int,
) -> dict:
    """Choose one condition draw per pair so lens/non-lens stay matched."""
    settings_seed = _stable_seed(seed, pair_id, condition, "conditions")
    rng = np.random.default_rng(settings_seed)
    fixed_blur = condition in {"fixed", "without_blur_randomization"}
    fixed_noise = condition in {"fixed", "without_noise_randomization"}
    fixed_contrast = condition in {"fixed", "without_contrast_randomization"}
    if not fixed_blur and not fixed_noise:
        # When both effects vary, draw them from the same HSC development row
        # wherever both measurements exist, preserving observed PSF/noise
        # relationships instead of pairing unrelated conditions at random.
        row = observation["paired_condition_rows"][
            int(rng.integers(len(observation["paired_condition_rows"])))]
        psf = observation["psf_by_row"][row]
        noise_row = row
    else:
        psf = observation["psf_reference"] if fixed_blur else observation["psf_pool"][int(rng.integers(len(observation["psf_pool"])))]
        noise_row = observation["noise_reference_row"] if fixed_noise else observation["noise_pool_rows"][int(rng.integers(len(observation["noise_pool_rows"])))]
    if fixed_contrast:
        ratio = 1.0
    else:
        ratio = sample_flux_ratio(
            rng, *EXPLORATORY_CONTRAST_BOUNDS
        )
    return {
        "psf": psf,
        "noise_row": int(noise_row),
        "contrast_ratio": ratio,
        "settings_seed": settings_seed,
    }


def _choose_test_settings(variant: str, observation: dict) -> dict:
    """Set exactly one stress effect away from the common reference setting."""
    settings = {
        "psf": observation["psf_reference"],
        "noise_row": observation["noise_reference_row"],
        "contrast_ratio": 1.0,
    }
    if variant == "blur_stress":
        settings["psf"] = observation["psf_stress"]
    elif variant == "noise_stress":
        settings["noise_row"] = observation["noise_stress_row"]
    elif variant == "contrast_low":
        settings["contrast_ratio"] = EXPLORATORY_CONTRAST_BOUNDS[0]
    elif variant == "contrast_high":
        settings["contrast_ratio"] = EXPLORATORY_CONTRAST_BOUNDS[1]
    elif variant != "reference":
        raise ValueError(f"Unknown held-out test variant: {variant}")
    return settings


def _save_shard(records: list[dict], path: Path) -> None:
    """Save image arrays and aligned identity/label columns in one compressed shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        # Empty split/category shards are omitted; the CSV/QC still records 0.
        return
    images = np.stack([record["image"] for record in records]).astype(np.float32)
    np.savez_compressed(
        path,
        images=images[:, None, :, :],
        example_ids=np.asarray([record["example_id"] for record in records]),
        labels=np.asarray([record["label"] for record in records], dtype=np.uint8),
        scene_ids=np.asarray([record["scene_id"] for record in records]),
        pair_ids=np.asarray([record["pair_id"] for record in records]),
        categories=np.asarray([record["category"] for record in records]),
        variant_ids=np.asarray([record["variant_id"] for record in records]),
        sample_qc_pass=np.asarray([record["sample_qc_pass"] for record in records], dtype=np.bool_),
    )


def _observe_member(
    member: dict,
    settings: dict,
    condition_name: str,
    variant_id: str,
    observation: dict,
    seed: int,
) -> dict:
    """Apply contrast, the selected measured PSF, and HSC-based noise."""
    scene, contrast_meta = _contrast_scene(member, settings["contrast_ratio"])
    psf: PSFRecord = settings["psf"]
    noise = observation["noise_cache"][settings["noise_row"]]
    # Reuse the same noise realization whenever the same noise condition is
    # selected for this scene. Then a blur/contrast stress test cannot quietly
    # change a second effect through a fresh noise draw.
    noise_seed = _stable_seed(seed, member["scene_id"], settings["noise_row"], "noise")
    observed, observation_meta = observe_simulated_scene(
        scene,
        psf.kernel,
        noise["variance"],
        pixel_scale_arcsec_per_pixel=PIXEL_SCALE,
        psf_id=psf.psf_id,
        psf_file=psf.path,
        noise_seed=noise_seed,
        scene_parameters=member["scene_parameters"],
        psf_has_negative_values=bool(np.any(psf.kernel < 0)),
        psf_kernel_sum_before_normalization=psf.normalization_sum_before,
        noise_correlation_kernel=np.asarray(
            noise["sample"]["correlation_kernel"], dtype=np.float64
        ),
    )
    full_meta = {
        "example_id": f"{member['scene_id']}__{condition_name}__{variant_id}",
        "scene_id": member["scene_id"],
        "pair_id": member["pair_id"],
        "batch": member["scene_parameters"]["batch"],
        "split": member["scene_parameters"]["split"],
        "condition": condition_name,
        "variant_id": variant_id,
        "label": member["label"],
        "category": member["category"],
        "feature_name": member["feature_name"],
        "scene_generation_parameters": member["scene_parameters"],
        "contrast": contrast_meta,
        "observation": observation_meta,
        "psf_manifest_row": psf.manifest_row,
        "psf_fwhm_arcsec": psf.fwhm_arcsec,
        "noise_manifest_row": settings["noise_row"],
        "noise_sigma_median_dn": noise["sample"]["noise_sigma_median_dn"],
        "variance_map_handling": noise["variance_meta"],
        "rng_seed_noise": noise_seed,
        "condition_sampling_seed": settings.get("settings_seed"),
        "contrast_bounds_status": "exploratory; not calibrated from HSC component measurements",
    }
    image32 = observed.astype(np.float32)
    sample_qc = {
        "image_is_96_by_96": image32.shape == (IMAGE_SIZE, IMAGE_SIZE),
        "image_has_only_finite_pixels": bool(np.isfinite(image32).all()),
        "variance_map_matches_image_and_is_positive": bool(
            noise["variance"].shape == image32.shape
            and np.isfinite(noise["variance"]).all()
            and np.all(noise["variance"] > 0)
        ),
        "binary_lens_label": member["label"] in {0, 1},
        "contrast_ratio_is_positive_finite": bool(
            np.isfinite(contrast_meta["foreground_to_feature_flux_ratio"])
            and contrast_meta["foreground_to_feature_flux_ratio"] > 0
        ),
        "contrast_ratio_matches_requested_value": bool(np.isclose(
            contrast_meta["foreground_to_feature_flux_ratio"],
            settings["contrast_ratio"], rtol=0, atol=1e-8,
        )),
        "psf_has_finite_unit_sum": bool(
            np.isfinite(psf.kernel).all() and np.isclose(psf.kernel.sum(), 1.0, atol=1e-6)
        ),
        "noise_seed_is_integer": isinstance(noise_seed, int),
    }
    sample_qc["status"] = "PASS" if all(sample_qc.values()) else "FAIL"
    full_meta["sample_quality_check"] = sample_qc
    if sample_qc["status"] != "PASS":
        raise RuntimeError(f"Sample QC failed for {member['scene_id']}: {sample_qc}")
    return {
        "image": image32,
        "example_id": full_meta["example_id"],
        "scene_id": member["scene_id"],
        "pair_id": member["pair_id"],
        "batch": member["scene_parameters"]["batch"],
        "split": member["scene_parameters"]["split"],
        "condition": condition_name,
        "variant_id": variant_id,
        "image_units": "DN/pixel",
        "label": member["label"],
        "category": member["category"],
        "sample_qc_pass": True,
        "metadata": full_meta,
    }


def generate(
    output_dir: Path,
    *,
    pairs_per_batch: int = DEFAULT_PAIRS_PER_BATCH,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Run all three batches and write datasets, manifests, and QC reports."""
    if pairs_per_batch < 1:
        raise ValueError("pairs_per_batch must be positive")
    total_pairs = pairs_per_batch * NUM_BATCHES
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows, psf_records, noise_sampler = _load_population()
    observation = _prepare_observing_conditions(psf_records, noise_sampler)
    groups = _plan_groups(total_pairs, seed, manifest_rows)

    config = {
        "status": "provisional research dataset; not approved/calibrated for final claims",
        "generator_version": 1,
        "seed": seed,
        "scene_pair_count": total_pairs,
        "underlying_scene_count_with_labels": total_pairs * 2,
        "pairs_per_batch": pairs_per_batch,
        "batch_count": NUM_BATCHES,
        "batch_definition": "three consecutive equal-size ranges of pair IDs; each is one third of the population",
        "image_size_pixels": IMAGE_SIZE,
        "image_channels": 1,
        "image_units": "DN/pixel",
        "pixel_scale_arcsec_per_pixel": PIXEL_SCALE,
        "supersampling_factor": 3,
        "split_fractions_requested": SPLIT_FRACTIONS,
        "split_assignment": "stratified by negative morphology category at pair-group level before any image variant is rendered",
        "train_conditions": list(TRAIN_CONDITIONS),
        "test_variants": list(TEST_VARIANTS),
        "contrast_bounds": list(EXPLORATORY_CONTRAST_BOUNDS),
        "contrast_bounds_status": "exploratory; not calibrated from HSC component measurements",
        "hsc_cutouts_used_as_images": False,
        "hsc_data_used_for": ["development PSF pool", "development variance maps", "blank-sky noise correlations"],
        "paired_psf_noise_sampling": "When both blur and noise vary, sample a shared development manifest row; fixed/single-varying conditions are set as required by the ablation.",
        "reference_psf_noise_manifest_row": observation["reference_row"],
        "reference_psf_fwhm_arcsec": observation["psf_reference"].fwhm_arcsec,
        "reference_noise_sigma_median_dn": observation["noise_cache"][observation["reference_row"]]["sample"]["noise_sigma_median_dn"],
        "training_time_measurement": "ResNet pilot is measured in the accompanying runtime_estimate.json; final training script is not present.",
        "runtime_benchmark": RUNTIME_BENCHMARK,
        "size_choice_note": "Three 600-pair batches were chosen from the measured ResNet step time and compressed-image pilot footprint; benchmark is an estimate, not a full training run.",
        "available_storage_at_start_bytes": shutil.disk_usage(output_dir).free,
    }
    (output_dir / "generation_config.json").write_text(json.dumps(config, indent=2) + "\n")
    start_all = time.perf_counter()

    all_metadata: list[dict] = []
    all_qc_batches = []
    for batch in range(1, NUM_BATCHES + 1):
        batch_groups = [group for group in groups if group["batch"] == batch]
        started = time.perf_counter()
        train_validation_records: dict[tuple[str, str], list[dict]] = defaultdict(list)
        test_records: dict[str, list[dict]] = defaultdict(list)
        for group in batch_groups:
            members, _ = _make_base_pair(group, seed)
            if group["split"] in {"train", "validation"}:
                for condition in TRAIN_CONDITIONS:
                    settings = _choose_training_settings(condition, group["pair_id"], observation, seed)
                    for member in members:
                        record = _observe_member(
                            member, settings, condition, condition, observation, seed
                        )
                        train_validation_records[(condition, group["split"])].append(record)
                        all_metadata.append(record["metadata"])
            else:
                # All test variants start from the exact same held-out scene.
                for variant in TEST_VARIANTS:
                    settings = _choose_test_settings(variant, observation)
                    for member in members:
                        record = _observe_member(
                            member, settings, "heldout_controlled_test", variant, observation, seed
                        )
                        test_records[variant].append(record)
                        all_metadata.append(record["metadata"])

        for (condition, split), records in train_validation_records.items():
            _save_shard(
                records,
                output_dir / "training_validation" / condition / split / f"batch_{batch:02d}.npz",
            )
        for variant, records in test_records.items():
            _save_shard(
                records,
                output_dir / "heldout_controlled_test" / variant / f"batch_{batch:02d}.npz",
            )

        # Batch QC uses records already in memory and never silently drops a row.
        batch_label_counts = {
            f"{condition}/{split}/label_{label}": sum(
                record["label"] == label
                for record in train_validation_records.get((condition, split), [])
            )
            for condition in TRAIN_CONDITIONS
            for split in ("train", "validation")
            for label in (0, 1)
        }
        batch_test_label_counts = {
            f"{variant}/label_{label}": sum(
                record["label"] == label for record in test_records.get(variant, [])
            )
            for variant in TEST_VARIANTS for label in (0, 1)
        }
        batch_balanced = all(
            batch_label_counts[f"{condition}/{split}/label_0"]
            == batch_label_counts[f"{condition}/{split}/label_1"]
            for condition in TRAIN_CONDITIONS for split in ("train", "validation")
        ) and all(
            batch_test_label_counts[f"{variant}/label_0"]
            == batch_test_label_counts[f"{variant}/label_1"]
            for variant in TEST_VARIANTS
        )
        qc = {
            "batch": batch,
            "pair_groups": len(batch_groups),
            "pair_groups_by_split": dict(Counter(group["split"] for group in batch_groups)),
            "all_three_splits_present": set(group["split"] for group in batch_groups) == set(SPLIT_FRACTIONS),
            "configured_pair_count_met": len(batch_groups) == pairs_per_batch,
            "pair_groups_by_negative_category": dict(Counter(group["negative_category"] for group in batch_groups)),
            "balanced_lens_and_nonlens": batch_balanced,
            "label_counts": {**batch_label_counts, **batch_test_label_counts},
            "all_images_finite_and_96_square": all(
                np.isfinite(record["image"]).all() and record["image"].shape == (IMAGE_SIZE, IMAGE_SIZE)
                for records in list(train_validation_records.values()) + list(test_records.values())
                for record in records
            ),
            "train_validation_image_count_per_condition": {
                condition: sum(len(train_validation_records.get((condition, split), []))
                               for split in ("train", "validation"))
                for condition in TRAIN_CONDITIONS
            },
            "test_image_count_per_variant": {variant: len(records) for variant, records in test_records.items()},
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        all_qc_batches.append(qc)
        batch_dir = output_dir / "quality_checks"
        batch_dir.mkdir(parents=True, exist_ok=True)
        (batch_dir / f"batch_{batch:02d}.json").write_text(json.dumps(qc, indent=2) + "\n")

    # One global metadata table carries parameters, seeds, and split assignments.
    manifest_path = output_dir / "sample_manifest.csv"
    fieldnames = [
        "scene_id", "pair_id", "batch", "split", "condition", "variant_id",
        "example_id",
        "label", "category", "feature_name", "psf_manifest_row", "psf_fwhm_arcsec",
        "noise_manifest_row", "noise_sigma_median_dn", "rng_seed_noise",
        "foreground_to_feature_flux_ratio", "foreground_to_arc_flux_ratio",
        "sample_qc_status", "quality_checks_json",
        "generation_parameters_json",
    ]
    with manifest_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for metadata in all_metadata:
            obs = metadata["observation"]
            contrast = metadata["contrast"]
            writer.writerow({
                "scene_id": metadata["scene_id"],
                "example_id": metadata["example_id"],
                "pair_id": metadata["pair_id"],
                "batch": metadata["batch"],
                "split": metadata["split"],
                "condition": metadata["condition"],
                "variant_id": metadata["variant_id"],
                "label": metadata["label"],
                "category": metadata["category"],
                "feature_name": metadata["feature_name"],
                "psf_manifest_row": metadata["psf_manifest_row"],
                "psf_fwhm_arcsec": metadata["psf_fwhm_arcsec"],
                "noise_manifest_row": metadata["noise_manifest_row"],
                "noise_sigma_median_dn": metadata["noise_sigma_median_dn"],
                "rng_seed_noise": metadata["rng_seed_noise"],
                "foreground_to_feature_flux_ratio": contrast["foreground_to_feature_flux_ratio"],
                "foreground_to_arc_flux_ratio": contrast["foreground_to_arc_flux_ratio"],
                "sample_qc_status": metadata["sample_quality_check"]["status"],
                "quality_checks_json": json.dumps(metadata["sample_quality_check"], sort_keys=True),
                "generation_parameters_json": json.dumps(metadata, sort_keys=True),
            })

    # Global checks prove equal training budgets, class balance, unique IDs,
    # disjoint splits, and one-factor changes in the held-out test set.
    by_condition_split = Counter((m["condition"], m["split"], m["label"]) for m in all_metadata
                                 if m["split"] in {"train", "validation"})
    training_equal = all(
        len({by_condition_split[(condition, split, label)]
             for condition in TRAIN_CONDITIONS}) == 1
        for split in ("train", "validation") for label in (0, 1)
    )
    pair_split = {}
    for group in groups:
        pair_split[group["pair_id"]] = group["split"]
    split_disjoint = all(
        not ({group["pair_id"] for group in groups if group["split"] == first}
             & {group["pair_id"] for group in groups if group["split"] == second})
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test"))
    )
    unique_example_ids = len({m["example_id"] for m in all_metadata}) == len(all_metadata)
    underlying_scene_ids = {m["scene_id"] for m in all_metadata}
    unique_underlying_scene_ids = len(underlying_scene_ids) == total_pairs * 2
    scene_populations = {
        (condition, split): {
            m["scene_id"] for m in all_metadata
            if m["condition"] == condition and m["split"] == split
        }
        for condition in TRAIN_CONDITIONS
        for split in ("train", "validation")
    }
    same_scene_population = all(
        scene_populations[(condition, split)] == scene_populations[(TRAIN_CONDITIONS[0], split)]
        for condition in TRAIN_CONDITIONS for split in ("train", "validation")
    )
    class_balance = all(
        by_condition_split[(condition, split, 0)] == by_condition_split[(condition, split, 1)]
        for condition in TRAIN_CONDITIONS for split in ("train", "validation")
    )
    stress_groups = defaultdict(dict)
    for metadata in all_metadata:
        if metadata["condition"] == "heldout_controlled_test":
            stress_groups[metadata["pair_id"]].setdefault(metadata["variant_id"], []).append(metadata)
    controlled_test_complete = bool(stress_groups) and all(
        set(variants) == set(TEST_VARIANTS)
        and all(len(variants[name]) == 2 for name in TEST_VARIANTS)
        for variants in stress_groups.values()
    )
    controlled_effects_only = controlled_test_complete
    controlled_noise_seed = controlled_test_complete
    for variants in stress_groups.values():
        def signature(name: str) -> set[tuple]:
            return {
                (m["psf_manifest_row"], m["noise_manifest_row"],
                 round(float(m["contrast"]["foreground_to_feature_flux_ratio"]), 8))
                for m in variants[name]
            }
        ref = signature("reference")
        ref_psf, ref_noise, ref_ratio = next(iter(ref))
        ref_noise_seeds = {m["rng_seed_noise"] for m in variants["reference"]}
        for variant in TEST_VARIANTS[1:]:
            current = signature(variant)
            if len(current) != 1:
                controlled_effects_only = False
                continue
            psf_row, noise_row, ratio = next(iter(current))
            variant_noise_seeds = {m["rng_seed_noise"] for m in variants[variant]}
            if variant == "blur_stress":
                controlled_effects_only &= noise_row == ref_noise and ratio == ref_ratio and psf_row != ref_psf
            elif variant == "noise_stress":
                controlled_effects_only &= psf_row == ref_psf and ratio == ref_ratio and noise_row != ref_noise
            else:
                controlled_effects_only &= psf_row == ref_psf and noise_row == ref_noise and ratio != ref_ratio
            if variant in {"blur_stress", "contrast_low", "contrast_high"}:
                controlled_noise_seed &= variant_noise_seeds == ref_noise_seeds
    batch_checks_ok = all(
        qc["balanced_lens_and_nonlens"] and qc["all_images_finite_and_96_square"]
        and qc["all_three_splits_present"] and qc["configured_pair_count_met"]
        for qc in all_qc_batches
    )
    archive_paths = list(output_dir.rglob("*.npz"))
    archive_bytes = sum(path.stat().st_size for path in archive_paths)
    sample_qcs_pass = all(
        m["sample_quality_check"]["status"] == "PASS" for m in all_metadata
    )
    reference_settings_paired = (
        observation["psf_reference"].manifest_row
        == observation["noise_reference_row"] == observation["reference_row"]
    )
    train_examples_per_condition = sum(
        by_condition_split[(TRAIN_CONDITIONS[0], "train", label)] for label in (0, 1)
    )
    steps_per_epoch = math.ceil(train_examples_per_condition / RUNTIME_BENCHMARK["batch_size"])
    estimated_ten_epoch_five_condition_minutes = (
        steps_per_epoch * RUNTIME_BENCHMARK["estimate_epochs"]
        * RUNTIME_BENCHMARK["conditions_to_run"]
        * RUNTIME_BENCHMARK["measured_seconds_per_train_step"] / 60.0
    )
    runtime_estimate = {
        **RUNTIME_BENCHMARK,
        "scene_pairs": total_pairs,
        "scene_pairs_per_batch": pairs_per_batch,
        "train_examples_per_condition": train_examples_per_condition,
        "estimated_steps_per_epoch": steps_per_epoch,
        "estimated_five_condition_runtime_minutes": round(estimated_ten_epoch_five_condition_minutes, 1),
        "uncompressed_image_bytes": len(all_metadata) * IMAGE_SIZE * IMAGE_SIZE * 4,
        "compressed_image_archive_bytes": archive_bytes,
        "available_storage_at_start_bytes": config["available_storage_at_start_bytes"],
        "measured_generation_seconds_for_this_run": round(time.perf_counter() - start_all, 3),
    }
    global_qc = {
        "status": "PASS" if (training_equal and split_disjoint and unique_example_ids
                               and unique_underlying_scene_ids and same_scene_population
                               and class_balance and controlled_effects_only
                               and controlled_noise_seed and batch_checks_ok
                               and sample_qcs_pass and reference_settings_paired) else "FAIL",
        "scene_pair_count": total_pairs,
        "groups_by_split": dict(Counter(group["split"] for group in groups)),
        "groups_by_batch": dict(Counter(group["batch"] for group in groups)),
        "training_counts_by_condition_split_label": {
            f"{condition}/{split}/label_{label}": by_condition_split[(condition, split, label)]
            for condition in TRAIN_CONDITIONS for split in ("train", "validation") for label in (0, 1)
        },
        "same_training_budgets_across_conditions": training_equal,
        "balanced_lens_and_nonlens": class_balance,
        "paired_scene_splits_disjoint": split_disjoint,
        "unique_sample_variant_ids": unique_example_ids,
        "unique_underlying_scene_ids": unique_underlying_scene_ids,
        "same_underlying_scene_population_across_conditions": same_scene_population,
        "sample_quality_checks_pass": sample_qcs_pass,
        "heldout_test_has_all_one_factor_variants": controlled_test_complete and controlled_effects_only,
        "heldout_blur_and_contrast_reuse_noise_draw": controlled_noise_seed,
        "fixed_reference_psf_and_noise_are_paired": reference_settings_paired,
        "all_batch_quality_checks_pass": batch_checks_ok,
        "hsc_images_modified": False,
        "contrast_range_calibrated": False,
        "batch_quality_checks": all_qc_batches,
        "total_generation_seconds": round(time.perf_counter() - start_all, 3),
        "generated_image_count": len(all_metadata),
        "uncompressed_float32_image_bytes_estimate": len(all_metadata) * IMAGE_SIZE * IMAGE_SIZE * 4,
        "compressed_archive_bytes": archive_bytes,
        "compressed_archive_count": len(archive_paths),
        "estimated_five_condition_training_minutes_for_10_epochs": runtime_estimate["estimated_five_condition_runtime_minutes"],
        "available_storage_at_start_bytes": config["available_storage_at_start_bytes"],
        "manifest_path": str(manifest_path),
    }
    qcs_dir = output_dir / "quality_checks"
    (qcs_dir / "combined.json").write_text(json.dumps(global_qc, indent=2) + "\n")
    (output_dir / "runtime_estimate.json").write_text(json.dumps(runtime_estimate, indent=2) + "\n")
    readme = f"""# Step 6 simulated datasets (provisional)

This run contains three equal batches of {pairs_per_batch} matched scene pairs
({total_pairs} pairs total). Every pair has one simulated lens and one simulated
non-lens. A pair is assigned to train, validation, or held-out test before any
versions are rendered; both examples and every altered version stay together.

## Files

- `training_validation/<condition>/<split>/batch_XX.npz` contains images for
  each of the five training conditions.
- `heldout_controlled_test/<variant>/batch_XX.npz` contains the held-out
  reference and one-effect-at-a-time stress versions.
- `sample_manifest.csv` records IDs, labels, categories, split, batch, all
  sampled observing settings, random seeds, and the full generation-parameter
  JSON for every image.
- `quality_checks/` contains per-batch and combined automated QC results.
- `generation_config.json` records shared settings; `runtime_estimate.json`
  records rendering, storage, and training-step pilot measurements.

Images are float32 1×{IMAGE_SIZE}×{IMAGE_SIZE} simulated DN/pixel arrays.
HSC FITS files were read only to sample development PSFs, variance maps, and
blank-sky noise correlations. No HSC image was modified or used as a background.

## Conditions

`fixed`, `full_randomization`, `without_blur_randomization`,
`without_noise_randomization`, and `without_contrast_randomization` use the
same scene IDs and equal image counts. Related lens/non-lens examples share a
pair ID and split. Where both blur and noise vary, the sampler keeps their HSC
development row paired. The fixed reference blur and noise also come from one
shared HSC row selected near the joint medians.

The held-out test variants are `reference`, `blur_stress`, `noise_stress`,
`contrast_low`, and `contrast_high`. Blur/contrast variants reuse the same
noise draw as the reference. The noise-stress variant changes the noise source.

## Limits

This is a provisional pipeline dataset. The contrast interval
{EXPLORATORY_CONTRAST_BOUNDS[0]}–{EXPLORATORY_CONTRAST_BOUNDS[1]} is illustrative,
not calibrated from measured HSC foreground/arc components. Negative
morphologies are analytic simulations, not a complete physical galaxy model.
The ResNet timing is a small random-input benchmark only; no experiment model
was trained. See `quality_checks/combined.json` for the checks and
`runtime_estimate.json` for the dataset-size basis.
"""
    (output_dir / "README.md").write_text(readme)
    if global_qc["status"] != "PASS":
        raise RuntimeError("At least one Step 6 quality check failed; see quality_checks/combined.json")
    return global_qc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/step6_provisional")
    parser.add_argument("--pairs-per-batch", type=int, default=DEFAULT_PAIRS_PER_BATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    summary = generate(
        args.output_dir.resolve(), pairs_per_batch=args.pairs_per_batch, seed=args.seed
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
