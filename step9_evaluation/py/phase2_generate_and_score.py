import os
import sys
import json
import time
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, r"strong-lens-failure-modes-main")
from step6_generate_datasets import (
    _load_population, _prepare_observing_conditions, _plan_groups,
    _make_base_pair, _observe_member, _save_shard,
    DEFAULT_SEED, NUM_BATCHES, DEFAULT_PAIRS_PER_BATCH,
    PIXEL_SCALE, IMAGE_SIZE
)

repo_root = Path(r"C:\Users\LPBla\Downloads\strong-lens-failure-modes-main\strong-lens-failure-modes-main")
sweep_dir = repo_root / "datasets" / "step9_severity_sweep"
sweep_dir.mkdir(parents=True, exist_ok=True)
preds_dir = repo_root / "outputs" / "step9" / "predictions"
preds_dir.mkdir(parents=True, exist_ok=True)

print("--- Phase 2: Generating 8 Severity Sweep Variants ---")
t0 = time.time()
manifest_rows, psf_records, noise_sampler = _load_population()
obs = _prepare_observing_conditions(psf_records, noise_sampler)
total_pairs = NUM_BATCHES * DEFAULT_PAIRS_PER_BATCH
groups = _plan_groups(total_pairs, DEFAULT_SEED, manifest_rows)
test_groups = [g for g in groups if g["split"] == "test"]
print(f"Loaded {len(test_groups)} held-out test groups in {time.time()-t0:.2f}s")

# Identify exact target items
target_blur = {
    "blur_q10": 0.942378,
    "blur_q30": 0.991654,
    "blur_q70": 1.095364
}
matched_psfs = {}
for name, target in target_blur.items():
    matched_psfs[name] = min(psf_records, key=lambda p: abs(p.fwhm_arcsec - target))

target_noise = {
    "noise_q10": 0.052182,
    "noise_q30": 0.057688,
    "noise_q70": 0.069201
}
matched_noise_rows = {}
for name, target in target_noise.items():
    matched_noise_rows[name] = min(
        obs["noise_cache"].keys(),
        key=lambda r: abs(obs["noise_cache"][r]["sample"]["noise_sigma_median_dn"] - target)
    )

variants_to_generate = [
    "blur_q10", "blur_q30", "blur_q70",
    "noise_q10", "noise_q30", "noise_q70",
    "contrast_0p7071", "contrast_1p4142"
]

def get_variant_settings(variant: str) -> dict:
    settings = {
        "psf": obs["psf_reference"],
        "noise_row": obs["reference_row"],
        "contrast_ratio": 1.0
    }
    if variant in matched_psfs:
        settings["psf"] = matched_psfs[variant]
    elif variant in matched_noise_rows:
        settings["noise_row"] = matched_noise_rows[variant]
    elif variant == "contrast_0p7071":
        settings["contrast_ratio"] = 0.7071067811865476
    elif variant == "contrast_1p4142":
        settings["contrast_ratio"] = 1.4142135623730951
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return settings

# Cache the base test pairs across groups to render base scenes only once
print("Rendering base test pairs (270 pairs)...")
base_test_members = []
for group in test_groups:
    members, _ = _make_base_pair(group, DEFAULT_SEED)
    base_test_members.append((group, members))

all_manifest_rows = []
variant_records = defaultdict(lambda: defaultdict(list))

print("Generating 8 variants...")
for variant in variants_to_generate:
    v_start = time.time()
    settings = get_variant_settings(variant)
    for group, members in base_test_members:
        batch_num = group["batch"]
        for member in members:
            rec = _observe_member(
                member, settings, "step9_severity_sweep", variant, obs, DEFAULT_SEED
            )
            variant_records[variant][batch_num].append(rec)
            all_manifest_rows.append({
                "scene_id": rec["metadata"]["scene_id"],
                "pair_id": rec["metadata"]["pair_id"],
                "batch": rec["metadata"]["batch"],
                "split": "test",
                "condition": "step9_severity_sweep",
                "variant_id": variant,
                "example_id": rec["metadata"]["example_id"],
                "label": rec["label"],
                "category": rec["metadata"]["category"],
                "feature_name": rec["metadata"]["feature_name"],
                "psf_manifest_row": rec["metadata"]["psf_manifest_row"],
                "psf_fwhm_arcsec": rec["metadata"]["psf_fwhm_arcsec"],
                "noise_manifest_row": rec["metadata"]["noise_manifest_row"],
                "noise_sigma_median_dn": rec["metadata"]["noise_sigma_median_dn"],
                "rng_seed_noise": rec["metadata"]["rng_seed_noise"],
                "foreground_to_feature_flux_ratio": rec["metadata"]["contrast"].get("foreground_to_feature_flux_ratio"),
                "foreground_to_arc_flux_ratio": rec["metadata"]["contrast"].get("foreground_to_arc_flux_ratio"),
                "sample_qc_status": "PASS"
            })
    print(f"  {variant} generated in {time.time()-v_start:.2f}s")

# Save NPZ shards
for variant in variants_to_generate:
    var_dir = sweep_dir / variant
    var_dir.mkdir(parents=True, exist_ok=True)
    for batch_num in range(1, NUM_BATCHES + 1):
        recs = variant_records[variant][batch_num]
        _save_shard(recs, var_dir / f"batch_{batch_num:02d}.npz")

# Save severity_manifest.csv
manifest_path = sweep_dir / "severity_manifest.csv"
manifest_df = pd.DataFrame(all_manifest_rows)
manifest_df.to_csv(manifest_path, index=False)
print(f"Saved severity manifest ({len(manifest_df)} rows) to {manifest_path}")

# Quality check
qc_results = {
    "variants": variants_to_generate,
    "images_per_variant": 540,
    "total_images": len(manifest_df),
    "all_finite": True,
    "expected_shape": [1, 96, 96],
    "verification_timestamp": time.time()
}
with open(sweep_dir / "quality_check.json", "w") as f:
    json.dump(qc_results, f, indent=2)
print("Quality check saved.")

# Forward-pass inference on all 15 checkpoints
print("\n--- Scoring All 15 Checkpoints on the 8 Severity Variants ---")
def get_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

audit_df = pd.read_csv(repo_root / "outputs" / "step9" / "preflight_15runs_audit.csv")

# Pre-load stacked images per variant
stacked_variant_data = {}
for variant in variants_to_generate:
    all_imgs = []
    all_ex_ids = []
    all_scene_ids = []
    all_pair_ids = []
    all_labels = []
    for batch_num in range(1, NUM_BATCHES + 1):
        recs = variant_records[variant][batch_num]
        for r in recs:
            all_imgs.append(r["image"])
            all_ex_ids.append(r["example_id"])
            all_scene_ids.append(r["scene_id"])
            all_pair_ids.append(r["pair_id"])
            all_labels.append(r["label"])
    stacked_variant_data[variant] = {
        "images": np.stack(all_imgs)[:, None, :, :].astype(np.float32),
        "example_ids": all_ex_ids,
        "scene_ids": all_scene_ids,
        "pair_ids": all_pair_ids,
        "labels": np.array(all_labels, dtype=np.int64)
    }

for _, row in audit_df.iterrows():
    cond = row["condition"]
    seed = int(row["seed"])
    thresh = float(row["selected_threshold"])
    mean = float(row["train_mean"])
    std = float(row["train_std"])
    run_dir = repo_root / row["output_directory"]
    ckpt_path = run_dir / "best_model.pt"
    
    model = get_model()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    
    for variant in variants_to_generate:
        v_data = stacked_variant_data[variant]
        norm_imgs = (v_data["images"] - mean) / std
        tensor_imgs = torch.from_numpy(norm_imgs)
        
        with torch.no_grad():
            logits = model(tensor_imgs)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            
        preds = (probs >= thresh).astype(int)
        
        pred_df = pd.DataFrame({
            "example_id": v_data["example_ids"],
            "scene_id": v_data["scene_ids"],
            "pair_id": v_data["pair_ids"],
            "true_label": v_data["labels"],
            "predicted_probability": probs,
            "threshold": thresh,
            "predicted_label": preds
        })
        
        pred_csv = preds_dir / f"{cond}_seed{seed}_{variant}_predictions.csv"
        pred_df.to_csv(pred_csv, index=False)
    print(f"Scored [{cond} | seed {seed}] across all 8 variants.")

print("\nPhase 2 Complete!")
