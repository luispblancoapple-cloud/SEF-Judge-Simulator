"""Generate missing Step 11 SIE+Shear augmentation ablation training sets.

Adds `without_blur_randomization`, `without_noise_randomization`, and
`without_contrast_randomization` to `datasets/step11_sie/training_validation/`
plus `sie_blur_stress` to `datasets/step11_sie/heldout_controlled_test/`,
WITHOUT overwriting existing `fixed` or `full_randomization` shards.

Scene geometry, train/val/test splits, and stressed validation draws are kept
100% identical to `step11_generate_datasets.py` for strict ablation matching.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from step10_generate_datasets import (
    AUDIT_CSV,
    STEP10_CONTRAST_BOUNDS,
    _choose_step10_settings,
    _observe_step10_member,
)
from step10_preprocessing import measure_dev_lens_magnitude_bounds
from step11_generate_datasets import _make_sie_pair
from step_5c_contrast_sampler import sample_flux_ratio
from step6_generate_datasets import (
    DEFAULT_SEED,
    NUM_BATCHES,
    _load_population,
    _plan_groups,
    _prepare_observing_conditions,
    _save_shard,
    _stable_seed,
)


ROOT = Path(__file__).resolve().parent
ABLATION_CONDITIONS = (
    "without_blur_randomization",
    "without_noise_randomization",
    "without_contrast_randomization",
)


def _choose_step11_ablation_settings(
    condition: str,
    pair_id: str,
    observation: dict,
    seed: int,
    *,
    stressed_val: bool = False,
) -> dict:
    """Choose matched observing settings for Step 11 SIE ablation conditions."""
    if stressed_val or condition in {"fixed", "full_randomization"}:
        return _choose_step10_settings(
            condition,
            pair_id,
            observation,
            seed,
            stressed_val=stressed_val,
        )

    settings_seed = _stable_seed(seed, pair_id, condition, "step10-cond")
    rng = np.random.default_rng(settings_seed)
    fixed_blur = condition == "without_blur_randomization"
    fixed_noise = condition == "without_noise_randomization"
    fixed_contrast = condition == "without_contrast_randomization"

    if not fixed_blur and not fixed_noise:
        row = observation["paired_condition_rows"][
            int(rng.integers(len(observation["paired_condition_rows"])))
        ]
        psf = observation["psf_by_row"][row]
        noise_row = int(row)
    else:
        psf = (
            observation["psf_reference"]
            if fixed_blur
            else observation["psf_pool"][int(rng.integers(len(observation["psf_pool"])))]
        )
        noise_row = (
            observation["noise_reference_row"]
            if fixed_noise
            else int(
                observation["noise_pool_rows"][
                    int(rng.integers(len(observation["noise_pool_rows"])))
                ]
            )
        )

    ratio = 1.0 if fixed_contrast else sample_flux_ratio(rng, *STEP10_CONTRAST_BOUNDS)
    return {
        "psf": psf,
        "noise_row": int(noise_row),
        "contrast_ratio": ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate missing Step 11 SIE ablation shards.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets" / "step11_sie")
    parser.add_argument("--pairs-per-batch", type=int, default=450)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 11)
    parser.add_argument("--overwrite", action="store_true")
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

    for cond in ABLATION_CONDITIONS:
        for split in ("train", "validation"):
            for b in range(1, NUM_BATCHES + 1):
                out_path = out_dir / "training_validation" / cond / split / f"batch_{b:02d}.npz"
                if out_path.exists() and not args.overwrite:
                    continue
                recs = []
                for g in groups:
                    if g["split"] == split and int(g["batch"]) == b:
                        settings = _choose_step11_ablation_settings(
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
                _save_shard(recs, out_path)
        print(f"Saved Step 11 SIE ablation shards for {cond}", flush=True)

    # Also add sie_blur_stress held-out controlled variant if missing
    blur_dir = out_dir / "heldout_controlled_test" / "sie_blur_stress"
    blur_set = {
        "psf": observation["psf_stress"],
        "noise_row": observation["noise_reference_row"],
        "contrast_ratio": 1.0,
    }
    for b in range(1, NUM_BATCHES + 1):
        out_path = blur_dir / f"batch_{b:02d}.npz"
        if out_path.exists() and not args.overwrite:
            continue
        recs = []
        for g in groups:
            if g["split"] == "test" and int(g["batch"]) == b:
                for m in pair_cache[g["pair_id"]]:
                    recs.append(_observe_step10_member(m, blur_set, "sie_blur_stress", observation, variance_scale, args.seed))
        assert recs
        _save_shard(recs, out_path)

    print(f"Step 11 SIE ablation datasets complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
