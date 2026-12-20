import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, r"strong-lens-failure-modes-main")
from step_4b_noise_control import load_hsc_image_product, center_crop_or_pad

repo_root = Path(r"C:\Users\LPBla\Downloads\strong-lens-failure-modes-main\strong-lens-failure-modes-main")
out_step9 = repo_root / "outputs" / "step9"
preds_dir = out_step9 / "predictions"
out_step9.mkdir(parents=True, exist_ok=True)
preds_dir.mkdir(parents=True, exist_ok=True)

print("--- Phase 3: Reconciling Real-HSC Workbooks & FITS Cutouts ---")

# Paths
ga_fits_dir = repo_root / "SEF" / "05 Data" / "FITS" / "Grade A Lenses"
b2_fits_dir = repo_root / "SEF" / "05 Data" / "FITS" / "Batch 2"
dev_fits_dir = repo_root / "SEF" / "05 Data" / "FITS" / "development cutouts"
a_path = repo_root / "SEF" / "05 Data" / "Step 3" / "Step 3 - Lens Positives (A).xlsx"
b_path = repo_root / "SEF" / "05 Data" / "Step 3" / "Step 3 - Hard Negatives (B).xlsx"
dev_csv_path = repo_root / "development only final part 4 C.csv"

# Index all FITS files with WCS centers
def index_fits(folder):
    records = []
    for f in os.listdir(folder):
        if not f.endswith(".fits"): continue
        p = os.path.join(folder, f)
        with fits.open(p) as hdul:
            w = WCS(hdul[1].header)
            ny, nx = hdul[1].data.shape
            sky = w.pixel_to_world(nx / 2, ny / 2)
            filt = str(hdul[0].header.get("FILTER", ""))
            records.append({
                "file": f,
                "path": str(p),
                "folder": os.path.basename(folder),
                "center_ra": float(sky.ra.deg),
                "center_dec": float(sky.dec.deg),
                "filter": filt,
                "shape": hdul[1].data.shape
            })
    return pd.DataFrame(records)

df_ga_fits = index_fits(ga_fits_dir)
df_b2_fits = index_fits(b2_fits_dir)
df_dev_fits = index_fits(dev_fits_dir)
print(f"Indexed FITS cutouts: Grade A={len(df_ga_fits)}, Batch 2={len(df_b2_fits)}, Dev={len(df_dev_fits)}")

# 1. Audit Grade A Lenses (Positives)
df_a = pd.read_excel(a_path, sheet_name="proposed split")
audit_rows = []

test_positives_for_eval = []

for idx, row in df_a.iterrows():
    fn = str(row["matched_i_band_fits_file"])
    split = str(row["split"])
    hit = df_ga_fits[df_ga_fits["file"] == fn]
    exists = len(hit) > 0
    fits_path = hit.iloc[0]["path"] if exists else None
    filt = hit.iloc[0]["filter"] if exists else None
    
    in_test = (split == "test" and exists)
    excl_reason = None
    if split != "test":
        excl_reason = f"Split is {split} (not test)"
    elif not exists:
        excl_reason = "FITS file not found on disk"
        
    audit_rows.append({
        "sample_stream": "positives_grade_a",
        "manifest_row": idx,
        "object_id": row["name"],
        "ra_deg": row["ra"],
        "dec_deg": row["dec"],
        "object_category": "lens",
        "workbook_split": split,
        "group_id": row.get("group_id"),
        "assigned_file": fn,
        "file_exists_on_disk": exists,
        "fits_path": fits_path,
        "filter": filt,
        "is_duplicate_development": (split == "development"),
        "included_in_test_eval": in_test,
        "exclusion_or_missing_reason": excl_reason
    })
    
    if in_test:
        test_positives_for_eval.append({
            "object_id": row["name"],
            "ra_deg": row["ra"],
            "dec_deg": row["dec"],
            "object_category": "lens",
            "true_label": 1,
            "filter": filt,
            "fits_path": fits_path
        })

print(f"Grade A audit complete: {len(test_positives_for_eval)} test positives confirmed for evaluation.")

# 2. Audit Hard Negatives (Workbook B)
df_b = pd.read_excel(b_path, sheet_name="final B split")
test_negatives_for_eval = []

for idx, row in df_b.iterrows():
    split = str(row["split"])
    cat = str(row["object_category"])
    obj_id = str(row["object_id"])
    
    # Coordinate match in Batch 2
    cosdec = np.cos(np.radians(row["dec_deg"]))
    dra = (df_b2_fits["center_ra"] - row["ra_deg"]) * cosdec * 3600.0
    ddec = (df_b2_fits["center_dec"] - row["dec_deg"]) * 3600.0
    dist = np.sqrt(dra**2 + ddec**2)
    min_dist = dist.min()
    
    exists = min_dist < 5.0
    matched_hit = df_b2_fits.loc[dist.idxmin()] if exists else None
    fits_path = matched_hit["path"] if exists else None
    fn = matched_hit["file"] if exists else None
    filt = matched_hit["filter"] if exists else None
    
    # Check if this cutout is also in development cutouts
    is_dup_dev = (split == "development")
    
    in_test = (split == "test" and exists)
    excl_reason = None
    if split == "development":
        excl_reason = "Excluded: development split cutout (present in Batch 2 as duplicate)"
    elif not exists:
        excl_reason = f"MISSING TEST NEGATIVE: {cat} cutout not downloaded/present in Batch 2"
        
    audit_rows.append({
        "sample_stream": "negatives_batch2",
        "manifest_row": idx,
        "object_id": obj_id,
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "object_category": cat,
        "workbook_split": split,
        "group_id": row.get("group_id"),
        "assigned_file": fn,
        "file_exists_on_disk": exists,
        "fits_path": fits_path,
        "filter": filt,
        "is_duplicate_development": is_dup_dev,
        "included_in_test_eval": in_test,
        "exclusion_or_missing_reason": excl_reason
    })
    
    if in_test:
        test_negatives_for_eval.append({
            "object_id": obj_id,
            "ra_deg": row["ra_deg"],
            "dec_deg": row["dec_deg"],
            "object_category": cat,
            "true_label": 0,
            "filter": filt,
            "fits_path": fits_path
        })

print(f"Batch 2 audit complete: {len(test_negatives_for_eval)} test negatives confirmed for evaluation.")

# 3. Audit Development Manifest C
df_dev = pd.read_csv(dev_csv_path)
for idx, row in df_dev.iterrows():
    obj_id = str(row["object_id"])
    cat = str(row["object_category"])
    
    # Serial is idx + 2
    serial = idx + 2
    matched_dev = df_dev_fits[df_dev_fits["file"].str.startswith(f"{serial}-")]
    exists = len(matched_dev) > 0
    fn = matched_dev.iloc[0]["file"] if exists else None
    fits_path = matched_dev.iloc[0]["path"] if exists else None
    filt = matched_dev.iloc[0]["filter"] if exists else None
    
    excl_reason = "Development sample (not test)" if exists else f"MISSING DEV CUTOUT: {cat} file not found in development cutouts"
    
    audit_rows.append({
        "sample_stream": "development_manifest_c",
        "manifest_row": idx,
        "object_id": obj_id,
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "object_category": cat,
        "workbook_split": "development",
        "group_id": None,
        "assigned_file": fn,
        "file_exists_on_disk": exists,
        "fits_path": fits_path,
        "filter": filt,
        "is_duplicate_development": True,
        "included_in_test_eval": False,
        "exclusion_or_missing_reason": excl_reason
    })

# Save step9_hsc_sample_audit.csv
audit_df = pd.DataFrame(audit_rows)
audit_path = out_step9 / "step9_hsc_sample_audit.csv"
audit_df.to_csv(audit_path, index=False)
print(f"Saved complete HSC sample audit to {audit_path}")

# Verify cross-list overlap between test lenses and development lenses
dev_lenses = df_dev[df_dev["object_category"] == "lens"]
overlap_lenses = set(d["object_id"] for d in test_positives_for_eval) & set(dev_lenses["object_id"])
assert len(overlap_lenses) == 0, f"LEAKAGE DETECTED: {overlap_lenses}"
print("Cross-list overlap verification: PASSED (zero test/development lens leakage).")

# 4. Prepare Evaluation Dataset
all_test_eval_cutouts = test_positives_for_eval + test_negatives_for_eval
n_pos_eval = len(test_positives_for_eval)
n_neg_eval = len(test_negatives_for_eval)
n_missing_test_neg = int(((audit_df["sample_stream"] == "negatives_batch2") & (audit_df["workbook_split"] == "test") & (~audit_df["file_exists_on_disk"])).sum())
hsc_status_label = (
    "locked_complete"
    if n_missing_test_neg == 0
    else f"exploratory / incomplete - pending {n_missing_test_neg} missing negatives"
)
print(f"\nTotal real-HSC test evaluation cutouts: {len(all_test_eval_cutouts)} ({n_pos_eval} lenses + {n_neg_eval} negatives; {n_missing_test_neg} test negatives missing)")

# Load, center-crop/pad all cutouts to 1x96x96
eval_images = []
eval_labels = []
eval_obj_ids = []
eval_categories = []
eval_filters = []

for item in all_test_eval_cutouts:
    prod = load_hsc_image_product(item["fits_path"])
    crop, _ = center_crop_or_pad(prod.image, (96, 96))
    eval_images.append(crop.astype(np.float32))
    eval_labels.append(item["true_label"])
    eval_obj_ids.append(item["object_id"])
    eval_categories.append(item["object_category"])
    eval_filters.append(item["filter"])

eval_images_tensor = torch.from_numpy(np.stack(eval_images)[:, None, :, :])
eval_labels_arr = np.array(eval_labels, dtype=np.int64)

# 5. Forward-pass scoring across all 15 checkpoints
def get_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

preflight_df = pd.read_csv(out_step9 / "preflight_15runs_audit.csv")

hsc_metrics_rows = []

print("Scoring all 15 models on real-HSC evaluation sample...")
for _, row in preflight_df.iterrows():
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
    
    # Normalize with model's frozen stats
    norm_tensor = (eval_images_tensor - mean) / std
    
    with torch.no_grad():
        logits = model(norm_tensor)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        
    preds = (probs >= thresh).astype(int)
    
    # Save per-run real HSC prediction CSV
    pred_df = pd.DataFrame({
        "object_id": eval_obj_ids,
        "object_category": eval_categories,
        "filter": eval_filters,
        "true_label": eval_labels_arr,
        "predicted_probability": probs,
        "threshold": thresh,
        "predicted_label": preds
    })
    pred_csv_path = preds_dir / f"hsc_real_eval_{cond}_seed{seed}_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)
    
    # Compute metrics overall and by subgroup
    tp = int(((preds == 1) & (eval_labels_arr == 1)).sum())
    fp = int(((preds == 1) & (eval_labels_arr == 0)).sum())
    tn = int(((preds == 0) & (eval_labels_arr == 0)).sum())
    fn = int(((preds == 0) & (eval_labels_arr == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(eval_labels_arr, probs))
    ap = float(average_precision_score(eval_labels_arr, probs))
    
    hsc_metrics_rows.append({
        "status": hsc_status_label,
        "condition": cond,
        "seed": seed,
        "subgroup": "overall_real_hsc",
        "n_examples": len(eval_labels_arr),
        "n_positives": int((eval_labels_arr == 1).sum()),
        "n_negatives": int((eval_labels_arr == 0).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall,
        "fpr": fpr,
        "roc_auc": auc,
        "average_precision": ap
    })
    
    # Breakdown by negative subtype
    for cat in ["random_galaxy", "ordinary_galaxy", "hard_negative_spiral", "hard_negative_ring", "hard_negative_merger_tidal"]:
        cat_mask = (np.array(eval_categories) == cat)
        sub_fp = int(((preds == 1) & cat_mask).sum())
        sub_tn = int(((preds == 0) & cat_mask).sum())
        sub_fpr = sub_fp / (sub_fp + sub_tn) if (sub_fp + sub_tn) > 0 else 0.0
        hsc_metrics_rows.append({
            "status": hsc_status_label,
            "condition": cond,
            "seed": seed,
            "subgroup": f"negative_subtype_{cat}",
            "n_examples": int(cat_mask.sum()),
            "n_positives": 0,
            "n_negatives": int(cat_mask.sum()),
            "tp": 0, "fp": sub_fp, "tn": sub_tn, "fn": 0,
            "recall": np.nan,
            "fpr": sub_fpr,
            "roc_auc": np.nan,
            "average_precision": np.nan
        })
        
    # Breakdown by filter (lenses only)
    for filt_name in ["i", "i2"]:
        filt_mask = (eval_labels_arr == 1) & (np.array(eval_filters) == filt_name)
        if filt_mask.sum() > 0:
            filt_tp = int(((preds == 1) & filt_mask).sum())
            filt_fn = int(((preds == 0) & filt_mask).sum())
            filt_rec = filt_tp / (filt_tp + filt_fn) if (filt_tp + filt_fn) > 0 else 0.0
            hsc_metrics_rows.append({
                "status": hsc_status_label,
                "condition": cond,
                "seed": seed,
                "subgroup": f"lens_filter_{filt_name}",
                "n_examples": int(filt_mask.sum()),
                "n_positives": int(filt_mask.sum()),
                "n_negatives": 0,
                "tp": filt_tp, "fp": 0, "tn": 0, "fn": filt_fn,
                "recall": filt_rec,
                "fpr": np.nan,
                "roc_auc": np.nan,
                "average_precision": np.nan
            })

# Save step9_hsc_exploratory_metrics.csv
hsc_metrics_df = pd.DataFrame(hsc_metrics_rows)
hsc_metrics_path = out_step9 / "step9_hsc_exploratory_metrics.csv"
hsc_metrics_df.to_csv(hsc_metrics_path, index=False)
print(f"Saved real-HSC exploratory metrics to {hsc_metrics_path}")
print("\nPhase 3 Complete!")
