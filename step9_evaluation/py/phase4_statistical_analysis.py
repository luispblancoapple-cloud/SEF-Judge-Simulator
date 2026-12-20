import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Setup paths
repo_root = pathlib.Path(r"C:\Users\LPBla\Downloads\strong-lens-failure-modes-main\strong-lens-failure-modes-main")
out_step9 = repo_root / "outputs" / "step9"
figs_dir = out_step9 / "figures"
figs_dir.mkdir(parents=True, exist_ok=True)
preds_dir = out_step9 / "predictions"

preflight_df = pd.read_csv(out_step9 / "preflight_15runs_audit.csv")

# 1. Parameter maps
VARIANTS_ALL = [
    "reference",
    "blur_q10", "blur_q30", "blur_q70", "blur_stress",
    "noise_q10", "noise_q30", "noise_q70", "noise_stress",
    "contrast_low", "contrast_0p7071", "contrast_1p4142", "contrast_high"
]

PARAM_MAP = {
    "blur_q10": ("blur", "psf_fwhm_arcsec", 0.942378, "q10", "final_controlled"),
    "blur_q30": ("blur", "psf_fwhm_arcsec", 0.991654, "q30", "final_controlled"),
    "reference": ("reference", "reference", 1.0, "reference", "final_controlled"),
    "blur_q70": ("blur", "psf_fwhm_arcsec", 1.095364, "q70", "final_controlled"),
    "blur_stress": ("blur", "psf_fwhm_arcsec", 1.157362, "stress", "final_controlled"),
    "noise_q10": ("noise", "noise_sigma_dn", 0.052182, "q10", "final_controlled"),
    "noise_q30": ("noise", "noise_sigma_dn", 0.057688, "q30", "final_controlled"),
    "noise_q70": ("noise", "noise_sigma_dn", 0.069201, "q70", "final_controlled"),
    "noise_stress": ("noise", "noise_sigma_dn", 0.092203, "stress", "final_controlled"),
    "contrast_low": ("contrast", "flux_ratio", 0.500000, "low", "exploratory"),
    "contrast_0p7071": ("contrast", "flux_ratio", 0.707107, "q25", "exploratory"),
    "contrast_1p4142": ("contrast", "flux_ratio", 1.414214, "q75", "exploratory"),
    "contrast_high": ("contrast", "flux_ratio", 2.000000, "high", "exploratory")
}

# Add reference into each sweep with its sweep parameter
SWEEP_PARAMS = {
    "blur": [
        ("blur_q10", 0.942378),
        ("blur_q30", 0.991654),
        ("reference", 1.048900),
        ("blur_q70", 1.095364),
        ("blur_stress", 1.157362),
    ],
    "noise": [
        ("noise_q10", 0.052182),
        ("noise_q30", 0.057688),
        ("reference", 0.065184),
        ("noise_q70", 0.069201),
        ("noise_stress", 0.092203),
    ],
    "contrast": [
        ("contrast_low", 0.500000),
        ("contrast_0p7071", 0.707107),
        ("reference", 1.000000),
        ("contrast_1p4142", 1.414214),
        ("contrast_high", 2.000000),
    ]
}

def wilson_ci(k, n, z=1.95996398454):
    if n == 0 or np.isnan(k) or np.isnan(n):
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    margin = (z / denom) * np.sqrt((p * (1.0 - p) / n) + ((z**2) / (4.0 * (n**2))))
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))

def rank_auc(y_true, y_score):
    ranks = rankdata(y_score)
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def fast_ap(y_true, y_score):
    order = np.argsort(-y_score)
    yt = y_true[order]
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return np.nan
    tp_cumsum = np.cumsum(yt)
    prec = tp_cumsum / np.arange(1, len(yt) + 1)
    return float(np.sum(prec * yt) / n_pos)

print("Step 1: Loading all predictions across 15 models...")
# Data structure to hold predictions:
# preds_dict[(cond, seed)][variant] -> DataFrame
preds_dict = {}

baselines_step8 = ["reference", "blur_stress", "noise_stress", "contrast_low", "contrast_high"]
intermediate_step9 = ["blur_q10", "blur_q30", "blur_q70", "noise_q10", "noise_q30", "noise_q70", "contrast_0p7071", "contrast_1p4142"]

for _, row in preflight_df.iterrows():
    cond = row["condition"]
    seed = int(row["seed"])
    run_dir = repo_root / row["output_directory"]
    key = (cond, seed)
    preds_dict[key] = {}
    
    # 1. Step 8 baselines
    for b in baselines_step8:
        b_path = run_dir / "predictions" / f"{b}_predictions.csv"
        df_b = pd.read_csv(b_path)
        preds_dict[key][b] = df_b
        
    # 2. Step 9 intermediate
    for inter in intermediate_step9:
        i_path = preds_dir / f"{cond}_seed{seed}_{inter}_predictions.csv"
        df_i = pd.read_csv(i_path)
        preds_dict[key][inter] = df_i
        
    # 3. Real HSC
    hsc_path = preds_dir / f"hsc_real_eval_{cond}_seed{seed}_predictions.csv"
    df_hsc = pd.read_csv(hsc_path)
    preds_dict[key]["real_hsc"] = df_hsc

# Dynamic HSC missing status
audit_hsc = pd.read_csv(out_step9 / "step9_hsc_sample_audit.csv")
n_missing_hsc_neg = int(((audit_hsc["sample_stream"] == "negatives_batch2") & (audit_hsc["workbook_split"] == "test") & (~audit_hsc["file_exists_on_disk"])).sum())
hsc_status_str = (
    "locked_complete"
    if n_missing_hsc_neg == 0
    else f"exploratory / incomplete - pending {n_missing_hsc_neg} missing negatives"
)

print(f"Loaded all predictions for {len(preds_dict)} models.")

# 2. Compute Long Metrics
print("Step 2: Computing step9_long_metrics.csv...")
long_rows = []

# Evaluate synthetic variants
for (cond, seed), var_dict in preds_dict.items():
    thresh = float(preflight_df[(preflight_df["condition"] == cond) & (preflight_df["seed"] == seed)]["selected_threshold"].iloc[0])
    
    for var in VARIANTS_ALL:
        df = var_dict[var]
        y_true = df["true_label"].values
        y_score = df["predicted_probability"].values
        y_pred = df["predicted_label"].values
        
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        
        n_pos = tp + fn
        n_neg = fp + tn
        n_tot = len(y_true)
        
        rec = tp / n_pos if n_pos > 0 else np.nan
        rec_lo, rec_hi = wilson_ci(tp, n_pos)
        
        fpr = fp / n_neg if n_neg > 0 else np.nan
        fpr_lo, fpr_hi = wilson_ci(fp, n_neg)
        
        auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
        ap = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
        
        sw_fam, p_name, p_val, sev_lvl, status = PARAM_MAP[var]
        # Adjust p_val for reference if part of sweep
        long_rows.append({
            "condition": cond,
            "seed": str(seed),
            "dataset_type": "synthetic",
            "variant": var,
            "subgroup": "all",
            "sweep_family": sw_fam,
            "severity_level": sev_lvl,
            "physical_parameter_name": p_name,
            "physical_parameter_value": p_val,
            "status": status,
            "threshold": thresh,
            "n_total": n_tot,
            "n_positives": n_pos,
            "n_negatives": n_neg,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": rec, "recall_ci_lower": rec_lo, "recall_ci_upper": rec_hi,
            "fpr": fpr, "fpr_ci_lower": fpr_lo, "fpr_ci_upper": fpr_hi,
            "roc_auc": auc, "average_precision": ap
        })

    # Evaluate Real HSC overall and subgroups
    df_hsc = var_dict["real_hsc"]
    hsc_groups = [
        ("overall_real_hsc", "all", None, None),
        ("negative_subtype_random_galaxy", "negative_subtype", "object_category", "random_galaxy"),
        ("negative_subtype_ordinary_galaxy", "negative_subtype", "object_category", "ordinary_galaxy"),
        ("negative_subtype_hard_negative_spiral", "negative_subtype", "object_category", "hard_negative_spiral"),
        ("negative_subtype_hard_negative_ring", "negative_subtype", "object_category", "hard_negative_ring"),
        ("negative_subtype_hard_negative_merger_tidal", "negative_subtype", "object_category", "hard_negative_merger_tidal"),
        ("lens_filter_i", "lens_filter", "filter", "i"),
        ("lens_filter_i2", "lens_filter", "filter", "i2"),
    ]
    
    for var_name, grp_fam, filter_col, filter_val in hsc_groups:
        if filter_col is None:
            sub_df = df_hsc
        else:
            if grp_fam == "lens_filter":
                sub_df = df_hsc[(df_hsc["true_label"] == 1) & (df_hsc[filter_col] == filter_val)]
            else:
                sub_df = df_hsc[df_hsc[filter_col] == filter_val]
                
        y_true = sub_df["true_label"].values
        y_score = sub_df["predicted_probability"].values
        y_pred = sub_df["predicted_label"].values
        
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        n_pos = tp + fn
        n_neg = fp + tn
        n_tot = len(y_true)
        
        rec = tp / n_pos if n_pos > 0 else np.nan
        rec_lo, rec_hi = wilson_ci(tp, n_pos) if n_pos > 0 else (np.nan, np.nan)
        
        fpr = fp / n_neg if n_neg > 0 else np.nan
        fpr_lo, fpr_hi = wilson_ci(fp, n_neg) if n_neg > 0 else (np.nan, np.nan)
        
        auc = float(roc_auc_score(y_true, y_score)) if (n_pos > 0 and n_neg > 0) else np.nan
        ap = float(average_precision_score(y_true, y_score)) if (n_pos > 0 and n_neg > 0) else np.nan
        
        long_rows.append({
            "condition": cond,
            "seed": str(seed),
            "dataset_type": "real_hsc",
            "variant": var_name,
            "subgroup": grp_fam,
            "sweep_family": "real_hsc",
            "severity_level": "hsc_cutouts",
            "physical_parameter_name": "none",
            "physical_parameter_value": np.nan,
            "status": hsc_status_str,
            "threshold": thresh,
            "n_total": n_tot,
            "n_positives": n_pos,
            "n_negatives": n_neg,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": rec, "recall_ci_lower": rec_lo, "recall_ci_upper": rec_hi,
            "fpr": fpr, "fpr_ci_lower": fpr_lo, "fpr_ci_upper": fpr_hi,
            "roc_auc": auc, "average_precision": ap
        })

df_long_seeds = pd.DataFrame(long_rows)

# Compute condition aggregates (mean & sd across seeds 11, 22, 33)
metric_cols = ["threshold", "n_total", "n_positives", "n_negatives", "tp", "fp", "tn", "fn", "recall", "fpr", "roc_auc", "average_precision"]
agg_rows = []

conditions = df_long_seeds["condition"].unique()
variants = df_long_seeds["variant"].unique()

for cond in conditions:
    for var in variants:
        sub = df_long_seeds[(df_long_seeds["condition"] == cond) & (df_long_seeds["variant"] == var)]
        if len(sub) == 0:
            continue
        first = sub.iloc[0]
        
        # Mean row
        mean_row = {
            "condition": cond,
            "seed": "condition_mean",
            "dataset_type": first["dataset_type"],
            "variant": var,
            "subgroup": first["subgroup"],
            "sweep_family": first["sweep_family"],
            "severity_level": first["severity_level"],
            "physical_parameter_name": first["physical_parameter_name"],
            "physical_parameter_value": first["physical_parameter_value"],
            "status": first["status"],
            "threshold": sub["threshold"].mean(),
            "n_total": int(round(sub["n_total"].mean())),
            "n_positives": int(round(sub["n_positives"].mean())),
            "n_negatives": int(round(sub["n_negatives"].mean())),
            "tp": sub["tp"].mean(),
            "fp": sub["fp"].mean(),
            "tn": sub["tn"].mean(),
            "fn": sub["fn"].mean(),
            "recall": sub["recall"].mean(),
            "recall_ci_lower": sub["recall"].mean() - sub["recall"].std(),
            "recall_ci_upper": sub["recall"].mean() + sub["recall"].std(),
            "fpr": sub["fpr"].mean(),
            "fpr_ci_lower": sub["fpr"].mean() - sub["fpr"].std(),
            "fpr_ci_upper": sub["fpr"].mean() + sub["fpr"].std(),
            "roc_auc": sub["roc_auc"].mean(),
            "average_precision": sub["average_precision"].mean()
        }
        agg_rows.append(mean_row)
        
        # SD row
        sd_row = {
            "condition": cond,
            "seed": "condition_sd",
            "dataset_type": first["dataset_type"],
            "variant": var,
            "subgroup": first["subgroup"],
            "sweep_family": first["sweep_family"],
            "severity_level": first["severity_level"],
            "physical_parameter_name": first["physical_parameter_name"],
            "physical_parameter_value": first["physical_parameter_value"],
            "status": first["status"],
            "threshold": sub["threshold"].std(),
            "n_total": 0, "n_positives": 0, "n_negatives": 0,
            "tp": sub["tp"].std(),
            "fp": sub["fp"].std(),
            "tn": sub["tn"].std(),
            "fn": sub["fn"].std(),
            "recall": sub["recall"].std(),
            "recall_ci_lower": np.nan,
            "recall_ci_upper": np.nan,
            "fpr": sub["fpr"].std(),
            "fpr_ci_lower": np.nan,
            "fpr_ci_upper": np.nan,
            "roc_auc": sub["roc_auc"].std(),
            "average_precision": sub["average_precision"].std()
        }
        agg_rows.append(sd_row)

df_long_final = pd.concat([df_long_seeds, pd.DataFrame(agg_rows)], ignore_index=True)
long_csv_path = out_step9 / "step9_long_metrics.csv"
df_long_final.to_csv(long_csv_path, index=False)
print(f"Saved step9_long_metrics.csv with {len(df_long_final)} rows to {long_csv_path}")

# 3. Paired Bootstrap Analysis (10,000 iterations)
print("\nStep 3: Running 10,000-iteration paired bootstrap resampling for step9_paired_changes.csv...")
N_BOOT = 10000
rng = np.random.default_rng(42)

# Pre-generate bootstrap resample index tables for fast vectorized bootstrap
lens_indices_synth = rng.integers(0, 270, size=(N_BOOT, 270))
neg_indices_synth = rng.integers(0, 270, size=(N_BOOT, 270))
all_indices_synth = rng.integers(0, 540, size=(N_BOOT, 540))

# For real HSC (dynamic from actual prediction dataframe)
sample_hsc_df = next(iter(preds_dict.values()))["real_hsc"]
n_hsc_lens = int((sample_hsc_df["true_label"] == 1).sum())
n_hsc_neg = int((sample_hsc_df["true_label"] == 0).sum())
n_hsc_tot = len(sample_hsc_df)
hsc_lens_idx = rng.integers(0, n_hsc_lens, size=(N_BOOT, n_hsc_lens))
hsc_neg_idx = rng.integers(0, n_hsc_neg, size=(N_BOOT, n_hsc_neg))
hsc_all_idx = rng.integers(0, n_hsc_tot, size=(N_BOOT, n_hsc_tot))

def bootstrap_paired_diffs(y_true, y_pred_A, y_score_A, y_pred_B, y_score_B, is_hsc=False):
    # Separate positives and negatives
    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)
    
    # 1. Delta Recall (on positives)
    rec_diff = y_pred_B[pos_mask] - y_pred_A[pos_mask]
    n_pos = len(rec_diff)
    pt_rec = float(np.mean(rec_diff))
    
    idx_pos = hsc_lens_idx if is_hsc else lens_indices_synth
    # Vectorized bootstrap
    rec_boot = rec_diff[idx_pos].mean(axis=1)
    rec_ci_lo, rec_ci_hi = float(np.percentile(rec_boot, 2.5)), float(np.percentile(rec_boot, 97.5))
    rec_pval = 2.0 * min(float((rec_boot <= 0).mean()), float((rec_boot >= 0).mean()))
    rec_pval = min(1.0, rec_pval)
    
    # 2. Delta FPR (on negatives)
    fpr_diff = y_pred_B[neg_mask] - y_pred_A[neg_mask]
    n_neg = len(fpr_diff)
    pt_fpr = float(np.mean(fpr_diff))
    
    idx_neg = hsc_neg_idx if is_hsc else neg_indices_synth
    fpr_boot = fpr_diff[idx_neg].mean(axis=1)
    fpr_ci_lo, fpr_ci_hi = float(np.percentile(fpr_boot, 2.5)), float(np.percentile(fpr_boot, 97.5))
    fpr_pval = 2.0 * min(float((fpr_boot <= 0).mean()), float((fpr_boot >= 0).mean()))
    fpr_pval = min(1.0, fpr_pval)
    
    # 3. Delta ROC AUC & Delta AP
    pt_auc_A = roc_auc_score(y_true, y_score_A)
    pt_auc_B = roc_auc_score(y_true, y_score_B)
    pt_auc_diff = float(pt_auc_B - pt_auc_A)
    
    pt_ap_A = average_precision_score(y_true, y_score_A)
    pt_ap_B = average_precision_score(y_true, y_score_B)
    pt_ap_diff = float(pt_ap_B - pt_ap_A)
    
    # Fast sub-bootstrap for AUC and AP (1,000 iterations)
    idx_all = (hsc_all_idx if is_hsc else all_indices_synth)[:1000]
    auc_diffs = []
    ap_diffs = []
    for b_i in range(1000):
        b_idx = idx_all[b_i]
        yt_b = y_true[b_idx]
        n_p = np.sum(yt_b == 1)
        if n_p == 0 or n_p == len(yt_b):
            continue
        auc_a = rank_auc(yt_b, y_score_A[b_idx])
        auc_b = rank_auc(yt_b, y_score_B[b_idx])
        auc_diffs.append(auc_b - auc_a)
        
        ap_a = fast_ap(yt_b, y_score_A[b_idx])
        ap_b = fast_ap(yt_b, y_score_B[b_idx])
        ap_diffs.append(ap_b - ap_a)
        
    auc_ci_lo = float(np.percentile(auc_diffs, 2.5)) if auc_diffs else np.nan
    auc_ci_hi = float(np.percentile(auc_diffs, 97.5)) if auc_diffs else np.nan
    ap_ci_lo = float(np.percentile(ap_diffs, 2.5)) if ap_diffs else np.nan
    ap_ci_hi = float(np.percentile(ap_diffs, 97.5)) if ap_diffs else np.nan
    
    return {
        "delta_recall": pt_rec, "delta_recall_ci_lower": rec_ci_lo, "delta_recall_ci_upper": rec_ci_hi, "p_val_recall": rec_pval,
        "delta_fpr": pt_fpr, "delta_fpr_ci_lower": fpr_ci_lo, "delta_fpr_ci_upper": fpr_ci_hi, "p_val_fpr": fpr_pval,
        "delta_roc_auc": pt_auc_diff, "delta_auc_ci_lower": auc_ci_lo, "delta_auc_ci_upper": auc_ci_hi,
        "delta_average_precision": pt_ap_diff, "delta_ap_ci_lower": ap_ci_lo, "delta_ap_ci_upper": ap_ci_hi
    }

paired_rows = []

# Part A: Severity Progression vs Reference (Within Model)
print("Computing Part A: Severity Progression vs Reference...", flush=True)
for (cond, seed), var_dict in preds_dict.items():
    df_ref = var_dict["reference"]
    y_true = df_ref["true_label"].values
    y_pred_ref = df_ref["predicted_label"].values
    y_score_ref = df_ref["predicted_probability"].values
    
    for var in VARIANTS_ALL:
        if var == "reference":
            continue
        df_var = var_dict[var]
        y_pred_var = df_var["predicted_label"].values
        y_score_var = df_var["predicted_probability"].values
        
        diff_stats = bootstrap_paired_diffs(y_true, y_pred_ref, y_score_ref, y_pred_var, y_score_var, is_hsc=False)
        
        sw_fam, p_name, p_val, sev_lvl, status = PARAM_MAP[var]
        paired_rows.append({
            "comparison_category": "severity_response_within_model",
            "condition": cond,
            "seed": str(seed),
            "baseline_variant": "reference",
            "comparison_variant": var,
            "baseline_condition": cond,
            "comparison_condition": cond,
            "sweep_family": sw_fam,
            "severity_level": sev_lvl,
            "physical_parameter_name": p_name,
            "physical_parameter_value": p_val,
            "status": status,
            "matched_fpr_flag": False,
            "note": "Empirical FPR varies by severity level; recall evaluated at frozen validation threshold, not matched-FPR.",
            **diff_stats
        })
        if len(paired_rows) % 50 == 0:
            print(f"  Part A: {len(paired_rows)} comparisons computed...", flush=True)

# Part B: Condition Comparisons on Same Variant
print("Computing Part B: Condition Comparisons on Same Variant...", flush=True)
CONDITION_PAIRS = [
    ("fixed", "full_randomization", "Domain Randomization vs Baseline"),
    ("full_randomization", "without_blur_randomization", "Blur Randomization Ablation"),
    ("full_randomization", "without_noise_randomization", "Noise Randomization Ablation"),
    ("full_randomization", "without_contrast_randomization", "Contrast Randomization Ablation"),
    ("fixed", "without_blur_randomization", "Without Blur vs Fixed"),
    ("fixed", "without_noise_randomization", "Without Noise vs Fixed"),
    ("fixed", "without_contrast_randomization", "Without Contrast vs Fixed"),
]

seeds = [11, 22, 33]

for cond_A, cond_B, pair_desc in CONDITION_PAIRS:
    for var in VARIANTS_ALL:
        sw_fam, p_name, p_val, sev_lvl, status = PARAM_MAP[var]
        
        # Per seed
        for seed in seeds:
            df_A = preds_dict[(cond_A, seed)][var]
            df_B = preds_dict[(cond_B, seed)][var]
            
            y_true = df_A["true_label"].values
            diff_stats = bootstrap_paired_diffs(y_true, df_A["predicted_label"].values, df_A["predicted_probability"].values,
                                                df_B["predicted_label"].values, df_B["predicted_probability"].values, is_hsc=False)
            paired_rows.append({
                "comparison_category": "condition_comparison",
                "condition": f"{cond_B}_vs_{cond_A}",
                "seed": str(seed),
                "baseline_variant": var,
                "comparison_variant": var,
                "baseline_condition": cond_A,
                "comparison_condition": cond_B,
                "sweep_family": sw_fam,
                "severity_level": sev_lvl,
                "physical_parameter_name": p_name,
                "physical_parameter_value": p_val,
                "status": status,
                "matched_fpr_flag": False,
                "note": f"{pair_desc}. Empirical FPR differs between conditions; recall evaluated at frozen validation thresholds.",
                **diff_stats
            })
            if len(paired_rows) % 50 == 0:
                print(f"  Total: {len(paired_rows)} comparisons computed...", flush=True)

    # Also Condition Comparison on Real HSC overall
    for seed in seeds:
        df_A = preds_dict[(cond_A, seed)]["real_hsc"]
        df_B = preds_dict[(cond_B, seed)]["real_hsc"]
        y_true = df_A["true_label"].values
        diff_stats = bootstrap_paired_diffs(y_true, df_A["predicted_label"].values, df_A["predicted_probability"].values,
                                            df_B["predicted_label"].values, df_B["predicted_probability"].values, is_hsc=True)
        paired_rows.append({
            "comparison_category": "condition_comparison",
            "condition": f"{cond_B}_vs_{cond_A}",
            "seed": str(seed),
            "baseline_variant": "overall_real_hsc",
            "comparison_variant": "overall_real_hsc",
            "baseline_condition": cond_A,
            "comparison_condition": cond_B,
            "sweep_family": "real_hsc",
            "severity_level": "hsc_cutouts",
            "physical_parameter_name": "none",
            "physical_parameter_value": np.nan,
            "status": hsc_status_str,
            "matched_fpr_flag": False,
            "note": f"{pair_desc} on Real HSC. Empirical FPR differs between conditions.",
            **diff_stats
        })

df_paired = pd.DataFrame(paired_rows)
paired_csv_path = out_step9 / "step9_paired_changes.csv"
df_paired.to_csv(paired_csv_path, index=False)
print(f"Saved step9_paired_changes.csv with {len(df_paired)} rows to {paired_csv_path}")

# 4. Publication Figures
print("\nStep 4: Generating Publication Figures...")

# Style configuration
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
})

COND_COLORS = {
    "fixed": "#1f77b4",                     # Blue
    "full_randomization": "#2ca02c",        # Green
    "without_blur_randomization": "#d62728", # Red
    "without_noise_randomization": "#ff7f0e",# Orange
    "without_contrast_randomization": "#9467bd" # Purple
}

COND_LABELS = {
    "fixed": "Fixed",
    "full_randomization": "Full Randomization",
    "without_blur_randomization": "No-Blur Rand.",
    "without_noise_randomization": "No-Noise Rand.",
    "without_contrast_randomization": "No-Contrast Rand."
}

# --- Figure 1: Blur Severity Response ---
fig, (ax_rec, ax_fpr) = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)

blur_levels = SWEEP_PARAMS["blur"]
blur_vars = [x[0] for x in blur_levels]
blur_x = [x[1] for x in blur_levels]

for cond in COND_COLORS.keys():
    # Get mean and seeds
    sub_mean = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"].isin(blur_vars))]
    sub_mean = sub_mean.set_index("variant").loc[blur_vars].reset_index()
    
    # Plot individual seeds lightly
    for seed in [11, 22, 33]:
        sub_s = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == str(seed)) & (df_long_final["variant"].isin(blur_vars))]
        sub_s = sub_s.set_index("variant").loc[blur_vars].reset_index()
        ax_rec.plot(blur_x, sub_s["recall"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        ax_fpr.plot(blur_x, sub_s["fpr"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        
    # Plot mean
    ax_rec.plot(blur_x, sub_mean["recall"], color=COND_COLORS[cond], marker="o", label=COND_LABELS[cond])
    ax_fpr.plot(blur_x, sub_mean["fpr"], color=COND_COLORS[cond], marker="s", label=COND_LABELS[cond])

# Annotate Reference and Stress
ax_rec.axvline(1.048900, color="gray", linestyle="--", alpha=0.6, label="Reference (1.049\")")
ax_rec.axvline(1.157362, color="black", linestyle="--", alpha=0.6, label="Stress (1.157\")")
ax_fpr.axvline(1.048900, color="gray", linestyle="--", alpha=0.6)
ax_fpr.axvline(1.157362, color="black", linestyle="--", alpha=0.6)

ax_rec.set_title("Recall vs. PSF Blur (FWHM)")
ax_rec.set_xlabel("PSF FWHM (arcseconds)")
ax_rec.set_ylabel("Empirical Recall")
ax_rec.set_ylim(-0.02, 1.02)
ax_rec.grid(True, linestyle="--", alpha=0.5)
ax_rec.legend(loc="lower left", framealpha=0.9)

ax_fpr.set_title("False Positive Rate vs. PSF Blur (FWHM)")
ax_fpr.set_xlabel("PSF FWHM (arcseconds)")
ax_fpr.set_ylabel("Empirical False Positive Rate")
ax_fpr.set_ylim(-0.02, 0.40)
ax_fpr.grid(True, linestyle="--", alpha=0.5)
ax_fpr.legend(loc="upper left", framealpha=0.9)

fig.suptitle("Figure 1: Detection Robustness across Controlled PSF Blur Severity Sweep", fontweight="bold", y=0.98)
fig.tight_layout()
fig1_path = figs_dir / "fig1_blur_severity_response.png"
fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {fig1_path}")

# --- Figure 2: Noise Severity Response ---
fig, (ax_rec, ax_fpr) = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)

noise_levels = SWEEP_PARAMS["noise"]
noise_vars = [x[0] for x in noise_levels]
noise_x = [x[1] for x in noise_levels]

for cond in COND_COLORS.keys():
    sub_mean = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"].isin(noise_vars))]
    sub_mean = sub_mean.set_index("variant").loc[noise_vars].reset_index()
    
    for seed in [11, 22, 33]:
        sub_s = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == str(seed)) & (df_long_final["variant"].isin(noise_vars))]
        sub_s = sub_s.set_index("variant").loc[noise_vars].reset_index()
        ax_rec.plot(noise_x, sub_s["recall"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        ax_fpr.plot(noise_x, sub_s["fpr"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        
    ax_rec.plot(noise_x, sub_mean["recall"], color=COND_COLORS[cond], marker="o", label=COND_LABELS[cond])
    ax_fpr.plot(noise_x, sub_mean["fpr"], color=COND_COLORS[cond], marker="s", label=COND_LABELS[cond])

ax_rec.axvline(0.065184, color="gray", linestyle="--", alpha=0.6, label="Reference (0.065 DN/px)")
ax_rec.axvline(0.092203, color="black", linestyle="--", alpha=0.6, label="Stress (0.092 DN/px)")
ax_fpr.axvline(0.065184, color="gray", linestyle="--", alpha=0.6)
ax_fpr.axvline(0.092203, color="black", linestyle="--", alpha=0.6)

ax_rec.set_title("Recall vs. Background Noise Standard Deviation")
ax_rec.set_xlabel("Noise Standard Deviation $\\sigma$ (DN/pixel)")
ax_rec.set_ylabel("Empirical Recall")
ax_rec.set_ylim(-0.02, 1.02)
ax_rec.grid(True, linestyle="--", alpha=0.5)
ax_rec.legend(loc="lower left", framealpha=0.9)

ax_fpr.set_title("False Positive Rate vs. Background Noise")
ax_fpr.set_xlabel("Noise Standard Deviation $\\sigma$ (DN/pixel)")
ax_fpr.set_ylabel("Empirical False Positive Rate")
ax_fpr.set_ylim(-0.02, 0.40)
ax_fpr.grid(True, linestyle="--", alpha=0.5)
ax_fpr.legend(loc="upper left", framealpha=0.9)

fig.suptitle("Figure 2: Detection Robustness across Controlled Noise Severity Sweep", fontweight="bold", y=0.98)
fig.tight_layout()
fig2_path = figs_dir / "fig2_noise_severity_response.png"
fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {fig2_path}")

# --- Figure 3: Contrast Severity Response ---
fig, (ax_rec, ax_fpr) = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)

contrast_levels = SWEEP_PARAMS["contrast"]
contrast_vars = [x[0] for x in contrast_levels]
contrast_x = [x[1] for x in contrast_levels]

for cond in COND_COLORS.keys():
    sub_mean = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"].isin(contrast_vars))]
    sub_mean = sub_mean.set_index("variant").loc[contrast_vars].reset_index()
    
    for seed in [11, 22, 33]:
        sub_s = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == str(seed)) & (df_long_final["variant"].isin(contrast_vars))]
        sub_s = sub_s.set_index("variant").loc[contrast_vars].reset_index()
        ax_rec.plot(contrast_x, sub_s["recall"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        ax_fpr.plot(contrast_x, sub_s["fpr"], color=COND_COLORS[cond], alpha=0.25, linestyle=":", marker=".")
        
    ax_rec.plot(contrast_x, sub_mean["recall"], color=COND_COLORS[cond], marker="o", label=COND_LABELS[cond])
    ax_fpr.plot(contrast_x, sub_mean["fpr"], color=COND_COLORS[cond], marker="s", label=COND_LABELS[cond])

ax_rec.axvline(1.0, color="gray", linestyle="--", alpha=0.6, label="Reference (1.0x)")
ax_fpr.axvline(1.0, color="gray", linestyle="--", alpha=0.6)

ax_rec.set_xscale("log")
ax_fpr.set_xscale("log")
ax_rec.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
ax_fpr.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

ax_rec.set_title("Recall vs. Lens-to-Arc Flux Ratio (Exploratory)")
ax_rec.set_xlabel("Foreground-to-Arc Flux Ratio (log scale)")
ax_rec.set_ylabel("Empirical Recall")
ax_rec.set_ylim(-0.02, 1.02)
ax_rec.grid(True, linestyle="--", alpha=0.5)
ax_rec.legend(loc="lower left", framealpha=0.9)

ax_fpr.set_title("False Positive Rate vs. Flux Ratio (Exploratory)")
ax_fpr.set_xlabel("Foreground-to-Arc Flux Ratio (log scale)")
ax_fpr.set_ylabel("Empirical False Positive Rate")
ax_fpr.set_ylim(-0.02, 0.40)
ax_fpr.grid(True, linestyle="--", alpha=0.5)
ax_fpr.legend(loc="upper left", framealpha=0.9)

fig.suptitle("Figure 3: Detection Robustness across Contrast Sweep (Exploratory Flux Ratio)", fontweight="bold", y=0.98)
fig.tight_layout()
fig3_path = figs_dir / "fig3_contrast_severity_response.png"
fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {fig3_path}")

# --- Figure 4: Ablation and Real-HSC Comparison ---
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
ax_stress_rec = axes[0, 0]
ax_stress_fpr = axes[0, 1]
ax_hsc_main = axes[1, 0]
ax_hsc_sub = axes[1, 1]

stress_regimes = ["reference", "blur_stress", "noise_stress", "contrast_low", "contrast_high"]
stress_labels = ["Reference", "Blur Stress", "Noise Stress", "Contrast Low", "Contrast High"]
x_indices = np.arange(len(stress_regimes))
bar_width = 0.15

for i, cond in enumerate(COND_COLORS.keys()):
    sub_mean = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"].isin(stress_regimes))]
    sub_mean = sub_mean.set_index("variant").loc[stress_regimes].reset_index()
    sub_sd = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_sd") & (df_long_final["variant"].isin(stress_regimes))]
    sub_sd = sub_sd.set_index("variant").loc[stress_regimes].reset_index()
    
    offset = (i - 2) * bar_width
    ax_stress_rec.bar(x_indices + offset, sub_mean["recall"], width=bar_width, yerr=sub_sd["recall"], capsize=3,
                      label=COND_LABELS[cond], color=COND_COLORS[cond], alpha=0.85)
    ax_stress_fpr.bar(x_indices + offset, sub_mean["fpr"], width=bar_width, yerr=sub_sd["fpr"], capsize=3,
                      label=COND_LABELS[cond], color=COND_COLORS[cond], alpha=0.85)

ax_stress_rec.set_title("A: Recall across Synthetic Stress Regimes")
ax_stress_rec.set_xticks(x_indices)
ax_stress_rec.set_xticklabels(stress_labels, rotation=15)
ax_stress_rec.set_ylabel("Empirical Recall")
ax_stress_rec.set_ylim(0, 1.05)
ax_stress_rec.grid(True, axis="y", linestyle="--", alpha=0.5)
ax_stress_rec.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

ax_stress_fpr.set_title("B: False Positive Rate across Synthetic Stress Regimes")
ax_stress_fpr.set_xticks(x_indices)
ax_stress_fpr.set_xticklabels(stress_labels, rotation=15)
ax_stress_fpr.set_ylabel("Empirical False Positive Rate")
ax_stress_fpr.set_ylim(0, 0.40)
ax_stress_fpr.grid(True, axis="y", linestyle="--", alpha=0.5)
ax_stress_fpr.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

# Panel C: Real HSC Overall
hsc_x = np.arange(len(COND_COLORS))
rec_means = []
rec_sds = []
fpr_means = []
fpr_sds = []

for cond in COND_COLORS.keys():
    sub_mean = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"] == "overall_real_hsc")]
    sub_sd = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_sd") & (df_long_final["variant"] == "overall_real_hsc")]
    rec_means.append(sub_mean["recall"].values[0])
    rec_sds.append(sub_sd["recall"].values[0])
    fpr_means.append(sub_mean["fpr"].values[0])
    fpr_sds.append(sub_sd["fpr"].values[0])

ax_hsc_main.bar(hsc_x - 0.18, rec_means, width=0.35, yerr=rec_sds, capsize=4, label=f"Recall (Lenses, N={n_hsc_lens})", color="#2ca02c", alpha=0.85)
ax_hsc_main.bar(hsc_x + 0.18, fpr_means, width=0.35, yerr=fpr_sds, capsize=4, label=f"FPR (Negatives, N={n_hsc_neg})", color="#d62728", alpha=0.85)
ax_hsc_main.set_xticks(hsc_x)
ax_hsc_main.set_xticklabels([COND_LABELS[c] for c in COND_COLORS.keys()], rotation=15)
ax_hsc_main.set_ylabel("Metric Value")
ax_hsc_main.set_ylim(0, 1.05)
ax_hsc_main.set_title("C: Real HSC Evaluation (Exploratory / Incomplete Sample)")
ax_hsc_main.grid(True, axis="y", linestyle="--", alpha=0.5)
ax_hsc_main.legend(loc="upper right", framealpha=0.9)

# Panel D: Real HSC Negative Subtypes FPR (dynamic N counts)
def _sub_n(var_name):
    return int(df_long_final[(df_long_final["condition"] == "fixed") & (df_long_final["seed"] == "11") & (df_long_final["variant"] == var_name)]["n_negatives"].values[0])

neg_subtypes = [
    ("negative_subtype_random_galaxy", f"Random Gal.\n(N={_sub_n('negative_subtype_random_galaxy')})"),
    ("negative_subtype_ordinary_galaxy", f"Ordinary Gal.\n(N={_sub_n('negative_subtype_ordinary_galaxy')})"),
    ("negative_subtype_hard_negative_spiral", f"Spiral\n(N={_sub_n('negative_subtype_hard_negative_spiral')})"),
    ("negative_subtype_hard_negative_ring", f"Ring\n(N={_sub_n('negative_subtype_hard_negative_ring')})"),
    ("negative_subtype_hard_negative_merger_tidal", f"Merger/Tidal\n(N={_sub_n('negative_subtype_hard_negative_merger_tidal')})"),
]
x_sub = np.arange(len(neg_subtypes))
for i, cond in enumerate(COND_COLORS.keys()):
    sub_fprs = []
    sub_errs = []
    for var_st, _ in neg_subtypes:
        sm = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_mean") & (df_long_final["variant"] == var_st)]["fpr"].values[0]
        ss = df_long_final[(df_long_final["condition"] == cond) & (df_long_final["seed"] == "condition_sd") & (df_long_final["variant"] == var_st)]["fpr"].values[0]
        sub_fprs.append(sm)
        sub_errs.append(ss)
    offset = (i - 2) * bar_width
    ax_hsc_sub.bar(x_sub + offset, sub_fprs, width=bar_width, yerr=sub_errs, capsize=3,
                   label=COND_LABELS[cond], color=COND_COLORS[cond], alpha=0.85)

ax_hsc_sub.set_xticks(x_sub)
ax_hsc_sub.set_xticklabels([lbl for _, lbl in neg_subtypes])
ax_hsc_sub.set_ylabel("Empirical False Positive Rate")
ax_hsc_sub.set_ylim(0, 0.65)
ax_hsc_sub.set_title("D: Real HSC FPR by Negative Subtype (Exploratory)")
ax_hsc_sub.grid(True, axis="y", linestyle="--", alpha=0.5)
ax_hsc_sub.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

fig.suptitle(f"Figure 4: Ablation Analysis across Synthetic Regimes and Real HSC Cutouts\n[Note: Real-HSC sample is exploratory / incomplete pending {n_missing_hsc_neg} missing negatives]", fontweight="bold", y=0.99)
fig.tight_layout()
fig4_path = figs_dir / "fig4_ablation_and_real_hsc_comparison.png"
fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {fig4_path}")

print("\nPhase 4 computation & figures complete!")
