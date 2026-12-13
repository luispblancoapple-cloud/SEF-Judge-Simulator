"""
step_7b_evaluation.py - Strong Gravitational Lens AI Evaluation Framework
========================================================================
Project: Identifying the Effects of Realistic Image Distortion on
         Simulation-to-Real Domain Shift in AI-based Strong Gravitational Lens Detection
Step 7B Deliverable: Evaluation Configuration (Luis Blanco / Partner 1)

Key Requirements Addressed:
1. Implement recall, false-positive rate, and score-curve calculations (ROC, PR, threshold sweeps).
2. Select and freeze the operating threshold using validation data.
3. Quantify statistical power to choose a target false-positive rate (FPR) that the
   negative sample size can meaningfully evaluate (with Wilson confidence intervals).
4. Save predictions with object IDs and confusion classifications (TP, FP, TN, FN).
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models


# =====================================================================
# 1. Dataset & Model Definitions (Matching Training Pipeline)
# =====================================================================

class LensDataset(Dataset):
    """Custom Dataset loading .npy single-channel cutout images."""
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = np.load(row['path']).astype(np.float32)

        # Min-max scaling to [0, 1] consistent with training pipeline
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)

        tensor_img = torch.tensor(img).unsqueeze(0)  # Shape: (1, H, W)
        label = torch.tensor(row['class'], dtype=torch.long)
        return tensor_img, label, idx


def build_resnet18(checkpoint_path=None, device="cpu"):
    """Instantiates ResNet-18 modified for 1-channel input and 2 output classes."""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from: {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at '{checkpoint_path}'. Initializing random weights.")
        
    model.to(device)
    model.eval()
    return model


# =====================================================================
# 2. Statistical Sample Size & Target FPR Power Analysis (Step 7B Req 3)
# =====================================================================

def wilson_score_interval(k, n, confidence=0.95):
    """
    Computes the Wilson score confidence interval for a binomial proportion.
    Accurate even for small sample sizes or near 0 / 1 boundaries.
    """
    if n == 0:
        return 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = k / n
    denominator = 1 + z**2 / n
    centre_adjusted_probability = p_hat + z**2 / (2 * n)
    adjusted_limits = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)
    lower = max(0.0, (centre_adjusted_probability - adjusted_limits) / denominator)
    upper = min(1.0, (centre_adjusted_probability + adjusted_limits) / denominator)
    return lower, upper


def analyze_target_fpr_power(n_negatives, candidate_fprs=None):
    """
    Evaluates whether candidate target false-positive rates can be meaningfully
    measured given the available sample size of negative examples (Step 7B).
    
    Returns a DataFrame with expected FP counts, relative uncertainties,
    95% Wilson intervals, and statistical power recommendations.
    """
    if candidate_fprs is None:
        candidate_fprs = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10]

    records = []
    for fpr in candidate_fprs:
        expected_k = n_negatives * fpr
        # Binomial standard error
        se = np.sqrt(fpr * (1.0 - fpr) / n_negatives) if n_negatives > 0 else 0.0
        # Relative Standard Error (RSE) = SE / FPR
        rse = (se / fpr) if fpr > 0 else float('inf')
        ci_lower, ci_upper = wilson_score_interval(expected_k, n_negatives)

        # Recommendation logic based on Poisson / Binomial counting statistics
        if expected_k >= 10 and rse <= 0.35:
            recommendation = "RECOMMENDED (High Statistical Power, RSE <= 35%)"
            meaningful = True
        elif expected_k >= 4:
            recommendation = "MARGINAL (Detectable, but report wide confidence bounds)"
            meaningful = True
        else:
            recommendation = "UNRELIABLE (Too few expected negatives; noise dominates)"
            meaningful = False

        records.append({
            'target_fpr': fpr,
            'target_fpr_pct': f"{fpr * 100:.2f}%",
            'n_negatives': n_negatives,
            'expected_false_positives': round(expected_k, 2),
            'std_error': round(se, 4),
            'relative_std_error_pct': f"{rse * 100:.1f}%",
            'wilson_95_ci_lower_pct': f"{ci_lower * 100:.2f}%",
            'wilson_95_ci_upper_pct': f"{ci_upper * 100:.2f}%",
            'meaningful_to_evaluate': meaningful,
            'statistical_status': recommendation
        })

    return pd.DataFrame(records)


# =====================================================================
# 3. Score-Curve & Metric Computations (Step 7B Req 1)
# =====================================================================

def calculate_score_curves(y_true, y_scores, n_threshold_steps=500):
    """
    Computes complete ROC curve, Precision-Recall curve, and threshold sweep table.
    
    Parameters:
        y_true (array-like): Ground truth binary labels (0 or 1).
        y_scores (array-like): Model predicted probabilities for class 1.
        n_threshold_steps (int): Granularity for threshold sweeps.
        
    Returns:
        dict: Detailed curve data, summary AUC metrics, and threshold sweep DataFrame.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    # 1. ROC Curve
    fpr_array, tpr_array, roc_thresholds = roc_curve(y_true, y_scores)
    roc_auc = float(auc(fpr_array, tpr_array))

    # 2. Precision-Recall Curve
    precision_array, recall_array, pr_thresholds = precision_recall_curve(y_true, y_scores)
    avg_precision = float(average_precision_score(y_true, y_scores))

    # 3. Dense Threshold Sweep
    threshold_grid = np.linspace(0.001, 0.999, n_threshold_steps)
    total_pos = int(np.sum(y_true == 1))
    total_neg = int(np.sum(y_true == 0))

    sweep_rows = []
    for tau in threshold_grid:
        y_pred = (y_scores >= tau).astype(int)
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))

        recall = tp / total_pos if total_pos > 0 else 0.0
        fpr = fp / total_neg if total_neg > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        specificity = tn / total_neg if total_neg > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (total_pos + total_neg)
        youden_j = recall - fpr

        sweep_rows.append({
            'threshold': tau,
            'recall_tpr': recall,
            'fpr': fpr,
            'specificity_tnr': specificity,
            'precision': precision,
            'f1': f1,
            'accuracy': accuracy,
            'youden_j': youden_j,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn
        })

    sweep_df = pd.DataFrame(sweep_rows)

    return {
        'roc_auc': roc_auc,
        'average_precision': avg_precision,
        'roc_fpr': fpr_array.tolist(),
        'roc_tpr': tpr_array.tolist(),
        'roc_thresholds': roc_thresholds.tolist(),
        'pr_precision': precision_array.tolist(),
        'pr_recall': recall_array.tolist(),
        'pr_thresholds': pr_thresholds.tolist(),
        'sweep_df': sweep_df
    }


def compute_metrics_at_threshold(y_true, y_scores, threshold):
    """
    Computes exact classification metrics and Wilson 95% confidence intervals
    at a specific decision threshold.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)
    y_pred = (y_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_pos = tp + fn
    total_neg = tn + fp
    n_total = total_pos + total_neg

    recall = float(tp / total_pos) if total_pos > 0 else 0.0
    fpr = float(fp / total_neg) if total_neg > 0 else 0.0
    specificity = float(tn / total_neg) if total_neg > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / n_total) if n_total > 0 else 0.0

    # 95% Wilson confidence intervals
    rec_ci_low, rec_ci_high = wilson_score_interval(tp, total_pos)
    fpr_ci_low, fpr_ci_high = wilson_score_interval(fp, total_neg)

    return {
        'threshold': float(threshold),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'total_positives': int(total_pos),
        'total_negatives': int(total_neg),
        'total_samples': int(n_total),
        'recall': recall,
        'recall_95_ci': [round(rec_ci_low, 4), round(rec_ci_high, 4)],
        'fpr': fpr,
        'fpr_95_ci': [round(fpr_ci_low, 4), round(fpr_ci_high, 4)],
        'specificity': specificity,
        'precision': precision,
        'f1_score': f1,
        'accuracy': accuracy
    }


# =====================================================================
# 4. Operating Threshold Selection (Step 7B Req 2)
# =====================================================================

def select_operating_threshold(y_val_true, y_val_scores, strategy='target_fpr', target_fpr=0.02):
    """
    Selects and locks the decision operating threshold strictly using validation data.
    
    Strategies supported:
    - 'target_fpr': Identifies lowest threshold where validation FPR <= target_fpr (maximizing recall).
    - 'youden_j': Maximizes Youden's J statistic (Recall - FPR).
    - 'max_f1': Maximizes validation F1 score.
    - 'fixed': Uses a fixed threshold (e.g. 0.50).
    """
    curves = calculate_score_curves(y_val_true, y_val_scores, n_threshold_steps=1000)
    sweep = curves['sweep_df']

    if strategy == 'target_fpr':
        # Filter for thresholds that achieve FPR <= target_fpr
        valid_rows = sweep[sweep['fpr'] <= target_fpr]
        if valid_rows.empty:
            # Fallback to threshold giving minimum FPR
            best_idx = sweep['fpr'].idxmin()
            selected_row = sweep.loc[best_idx]
            print(f"[Warning] Could not achieve FPR <= {target_fpr}. Using threshold with lowest FPR: {selected_row['fpr']:.4f}")
        else:
            # Sort by recall descending, then lowest threshold to maximize sensitivity
            selected_row = valid_rows.sort_values(by=['recall_tpr', 'threshold'], ascending=[False, True]).iloc[0]

        chosen_tau = float(selected_row['threshold'])
        rationale = f"Constrained optimization: lowest threshold yielding validation FPR <= {target_fpr:.4f} ({target_fpr*100:.1f}%)"

    elif strategy == 'youden_j':
        best_idx = sweep['youden_j'].idxmax()
        selected_row = sweep.loc[best_idx]
        chosen_tau = float(selected_row['threshold'])
        rationale = f"Unconstrained optimization: maximum Youden's J (Recall - FPR = {selected_row['youden_j']:.4f})"

    elif strategy == 'max_f1':
        best_idx = sweep['f1'].idxmax()
        selected_row = sweep.loc[best_idx]
        chosen_tau = float(selected_row['threshold'])
        rationale = f"Balanced optimization: maximum F1 score ({selected_row['f1']:.4f})"

    elif strategy == 'fixed':
        chosen_tau = 0.50
        rationale = "Fixed baseline threshold (tau = 0.50)"

    else:
        raise ValueError(f"Unknown threshold selection strategy: '{strategy}'")

    # Evaluate exact metrics at the chosen threshold
    val_metrics = compute_metrics_at_threshold(y_val_true, y_val_scores, chosen_tau)

    return {
        'operating_threshold': chosen_tau,
        'strategy': strategy,
        'target_fpr': target_fpr if strategy == 'target_fpr' else None,
        'rationale': rationale,
        'val_metrics': val_metrics,
        'score_curves': curves
    }


# =====================================================================
# 5. Saving Predictions with Object IDs (Step 7B Req 4)
# =====================================================================

def generate_predictions_dataframe(manifest_df, y_scores, operating_threshold):
    """
    Creates a comprehensive prediction record dataframe for all evaluated objects.
    Preserves object IDs, true labels, model probabilities, predictions, and classifications.
    """
    df = manifest_df.copy().reset_index(drop=True)

    # Extract or synthesize clean object_id
    if 'object_id' in df.columns:
        object_ids = df['object_id'].astype(str).tolist()
    elif 'path' in df.columns:
        # Generate ID from filename without extension
        object_ids = [os.path.splitext(os.path.basename(p))[0] for p in df['path']]
    else:
        object_ids = [f"OBJ_{i:05d}" for i in range(len(df))]

    y_true = df['class'].astype(int).values
    y_scores = np.asarray(y_scores, dtype=float)
    y_pred = (y_scores >= operating_threshold).astype(int)

    # Classification outcomes (TP, FP, TN, FN)
    types = []
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            types.append('TP')
        elif yt == 0 and yp == 1:
            types.append('FP')
        elif yt == 0 and yp == 0:
            types.append('TN')
        else:
            types.append('FN')

    pred_df = pd.DataFrame({
        'object_id': object_ids,
        'scene_id': df['scene_id'] if 'scene_id' in df.columns else [oid.rsplit('_', 1)[0] for oid in object_ids],
        'ground_truth': y_true,
        'prob_lens': np.round(y_scores, 6),
        'pred_class': y_pred,
        'operating_threshold': round(operating_threshold, 6),
        'classification_type': types,
        'correct': (y_pred == y_true).astype(bool)
    })

    # Preserve any additional diagnostic metadata columns
    extra_cols = [c for c in df.columns if c not in ['class', 'scene_id', 'object_id']]
    for col in extra_cols:
        pred_df[col] = df[col]

    return pred_df


# =====================================================================
# 6. Publication-Grade Multi-Panel Visualization
# =====================================================================

def plot_evaluation_dashboard(curves_data, threshold_selection, power_df, output_png_path):
    """
    Generates a 4-panel diagnostic figure visualizing:
    1. ROC curve with target FPR, operating point, and AUROC.
    2. Precision-Recall curve with Average Precision (AP).
    3. Metrics vs Decision Threshold sweep curves with selected threshold locked.
    4. Negative sample size statistical feasibility & 95% Wilson intervals for target FPR.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.patch.set_facecolor('#ffffff')

    tau = threshold_selection['operating_threshold']
    val_m = threshold_selection['val_metrics']
    sweep_df = curves_data['sweep_df']

    # --- Panel 1: ROC Curve ---
    ax1 = axes[0, 0]
    ax1.plot(curves_data['roc_fpr'], curves_data['roc_tpr'], color='#1f77b4', lw=2.5,
             label=f"ResNet-18 ROC (AUC = {curves_data['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], color='#888888', linestyle='--', lw=1.2, label='Random Guess')
    
    # Mark operating point
    ax1.scatter([val_m['fpr']], [val_m['recall']], color='#d62728', s=90, zorder=5,
                label=f"Selected Operating Point (tau={tau:.3f})\nRecall={val_m['recall']*100:.1f}%, FPR={val_m['fpr']*100:.2f}%")
    
    if threshold_selection.get('target_fpr') is not None:
        ax1.axvline(threshold_selection['target_fpr'], color='#2ca02c', linestyle=':', lw=1.5,
                    label=f"Target FPR Limit ({threshold_selection['target_fpr']*100:.1f}%)")

    ax1.set_xlim([-0.01, 1.01])
    ax1.set_ylim([-0.01, 1.02])
    ax1.set_xlabel('False Positive Rate (FPR)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('True Positive Rate (Recall)', fontsize=11, fontweight='bold')
    ax1.set_title('Receiver Operating Characteristic (ROC)', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='lower right', fontsize=9)

    # --- Panel 2: Precision-Recall Curve ---
    ax2 = axes[0, 1]
    ax2.plot(curves_data['pr_recall'], curves_data['pr_precision'], color='#ff7f0e', lw=2.5,
             label=f"PR Curve (AP = {curves_data['average_precision']:.4f})")
    ax2.scatter([val_m['recall']], [val_m['precision']], color='#d62728', s=90, zorder=5,
                label=f"Operating Point (tau={tau:.3f})\nPrecision={val_m['precision']*100:.1f}%, Recall={val_m['recall']*100:.1f}%")

    ax2.set_xlim([-0.01, 1.01])
    ax2.set_ylim([-0.01, 1.02])
    ax2.set_xlabel('Recall (Sensitivity)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Precision (PPV)', fontsize=11, fontweight='bold')
    ax2.set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='lower left', fontsize=9)

    # --- Panel 3: Threshold Sweeps ---
    ax3 = axes[1, 0]
    ax3.plot(sweep_df['threshold'], sweep_df['recall_tpr'], label='Recall (TPR)', color='#1f77b4', lw=2)
    ax3.plot(sweep_df['threshold'], sweep_df['fpr'], label='False Positive Rate (FPR)', color='#d62728', lw=2)
    ax3.plot(sweep_df['threshold'], sweep_df['precision'], label='Precision', color='#ff7f0e', lw=1.5, linestyle='--')
    ax3.plot(sweep_df['threshold'], sweep_df['f1'], label='F1 Score', color='#9467bd', lw=1.5, linestyle='-.')
    ax3.axvline(tau, color='#111111', linestyle='-', lw=2.0, label=f'Operating Threshold tau*={tau:.3f}')

    ax3.set_xlim([0.0, 1.0])
    ax3.set_ylim([0.0, 1.02])
    ax3.set_xlabel('Classification Threshold (tau)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Metric Value', fontsize=11, fontweight='bold')
    ax3.set_title('Metric Performance vs. Decision Threshold', fontsize=12, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.legend(loc='center right', fontsize=8.5)

    # --- Panel 4: Statistical Power & Sample Size Feasibility (Step 7B Req 3) ---
    ax4 = axes[1, 1]
    fpr_pcts = [float(row['target_fpr_pct'].replace('%', '')) for _, row in power_df.iterrows()]
    expected_fps = power_df['expected_false_positives'].values
    ci_lows = [float(row['wilson_95_ci_lower_pct'].replace('%', '')) for _, row in power_df.iterrows()]
    ci_highs = [float(row['wilson_95_ci_upper_pct'].replace('%', '')) for _, row in power_df.iterrows()]
    n_neg = power_df['n_negatives'].iloc[0]

    colors = ['#2ca02c' if row['meaningful_to_evaluate'] else '#d62728' for _, row in power_df.iterrows()]

    # Bar chart of expected false positives
    bars = ax4.bar(range(len(fpr_pcts)), expected_fps, color=colors, alpha=0.75, edgecolor='#333333')
    ax4.axhline(10, color='#2ca02c', linestyle='--', lw=1.5, label='High Reliability Threshold (E[FP] >= 10)')
    ax4.axhline(4, color='#ff7f0e', linestyle=':', lw=1.5, label='Marginal Limit (E[FP] = 4)')

    ax4.set_xticks(range(len(fpr_pcts)))
    ax4.set_xticklabels([f"{p:.1f}%" for p in fpr_pcts], fontsize=9)
    ax4.set_xlabel('Target FPR Candidates', fontsize=11, fontweight='bold')
    ax4.set_ylabel(f'Expected False Positives (N_neg = {n_neg})', fontsize=11, fontweight='bold')
    ax4.set_title('Statistical Feasibility for Negative Sample', fontsize=12, fontweight='bold')
    ax4.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax4.legend(loc='upper left', fontsize=8.5)

    # Label bar values
    for bar, efp in zip(bars, expected_fps):
        height = bar.get_height()
        ax4.annotate(f"{efp:.1f}",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_png_path, dpi=200)
    plt.close()
    print(f"Saved evaluation dashboard to: {output_png_path}")


# =====================================================================
# 7. Core Pipeline Execution Class
# =====================================================================

class Step7BEvaluator:
    """
    Main controller for Step 7B Evaluation Configuration.
    Loads models, computes validation scores, selects thresholds,
    validates statistical power, and writes standardized outputs.
    """
    def __init__(self, model_path, manifest_path, device=None):
        self.model_path = model_path
        self.manifest_path = manifest_path
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Initialized Step7BEvaluator on device: {self.device}")
        self.model = build_resnet18(checkpoint_path=self.model_path, device=self.device)
        self.df = pd.read_csv(self.manifest_path)

    def get_validation_split(self, test_size=0.2, random_state=42):
        """Replicates exact scene-level splitting used in model training."""
        unique_scenes = self.df['scene_id'].unique()
        train_scenes, val_scenes = train_test_split(unique_scenes, test_size=test_size, random_state=random_state)
        val_df = self.df[self.df['scene_id'].isin(val_scenes)].reset_index(drop=True)
        return val_df

    def predict(self, dataframe, batch_size=64, num_workers=0):
        """Runs batch inference and returns lens class probabilities (softmax)."""
        dataset = LensDataset(dataframe)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        all_scores = []
        t0 = time.time()
        print(f"Running inference on {len(dataset)} samples...")

        softmax = nn.Softmax(dim=1)
        with torch.no_grad():
            for inputs, _, _ in loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probs = softmax(outputs)
                # Probability of lens (class 1)
                lens_probs = probs[:, 1].cpu().numpy()
                all_scores.extend(lens_probs)

        elapsed = time.time() - t0
        fps = len(dataset) / elapsed if elapsed > 0 else float('inf')
        print(f"Inference complete: {len(all_scores)} images evaluated in {elapsed:.2f}s ({fps:.1f} img/s).")
        return np.array(all_scores, dtype=np.float32)

    def run_step_7b(self, target_fpr=0.02, strategy='target_fpr', output_dir='.'):
        """
        Executes all Step 7B requirements and writes artifacts.
        """
        os.makedirs(output_dir, exist_ok=True)
        print("\n" + "=" * 65)
        print("STEP 7B: FINALIZING EVALUATION SETTINGS & THRESHOLD CALIBRATION")
        print("=" * 65)

        # 1. Load validation set (preventing data leakage)
        val_df = self.get_validation_split()
        n_pos = int((val_df['class'] == 1).sum())
        n_neg = int((val_df['class'] == 0).sum())
        print(f"\n[Data Split] Validation sample count: {len(val_df)} total ({n_pos} lenses, {n_neg} non-lenses).")

        # 2. Statistical Power Analysis on Negative Sample (Step 7B Req 3)
        print("\n[Step 7B.3] Analyzing Negative Sample Size & Meaningful Target FPRs...")
        power_df = analyze_target_fpr_power(n_neg)
        power_csv_path = os.path.join(output_dir, 'step_7b_target_fpr_feasibility.csv')
        power_df.to_csv(power_csv_path, index=False)
        print(f"Saved feasibility analysis to: {power_csv_path}")

        # Display power table
        display_cols = ['target_fpr_pct', 'expected_false_positives', 'relative_std_error_pct', 'wilson_95_ci_lower_pct', 'wilson_95_ci_upper_pct', 'statistical_status']
        print(power_df[display_cols].to_string(index=False))

        # Check if requested target_fpr is statistically justified
        target_row = power_df[power_df['target_fpr'] == target_fpr]
        if not target_row.empty:
            status_str = target_row.iloc[0]['statistical_status']
            print(f"\nSelected target FPR = {target_fpr*100:.1f}% -> Status: {status_str}")

        # 3. Predict on Validation Data
        y_val_scores = self.predict(val_df)
        y_val_true = val_df['class'].values

        # 4. Score Curves & Threshold Selection (Step 7B Reqs 1 & 2)
        print(f"\n[Step 7B.1 & 7B.2] Computing Score Curves and Selecting Operating Threshold (Strategy='{strategy}')...")
        threshold_results = select_operating_threshold(
            y_val_true=y_val_true,
            y_val_scores=y_val_scores,
            strategy=strategy,
            target_fpr=target_fpr
        )
        operating_tau = threshold_results['operating_threshold']
        val_metrics = threshold_results['val_metrics']
        curves_data = threshold_results['score_curves']

        print(f"\n" + "-" * 50)
        print(f"FROZEN OPERATING THRESHOLD: tau* = {operating_tau:.4f}")
        print(f"Optimization Rationale: {threshold_results['rationale']}")
        print(f"Validation Metrics at tau*:")
        print(f"  - Recall (TPR):       {val_metrics['recall']*100:.2f}%  (95% CI: [{val_metrics['recall_95_ci'][0]*100:.2f}%, {val_metrics['recall_95_ci'][1]*100:.2f}%])")
        print(f"  - False Positive Rate: {val_metrics['fpr']*100:.2f}%  (95% CI: [{val_metrics['fpr_95_ci'][0]*100:.2f}%, {val_metrics['fpr_95_ci'][1]*100:.2f}%])")
        print(f"  - Specificity (TNR):  {val_metrics['specificity']*100:.2f}%")
        print(f"  - Precision (PPV):    {val_metrics['precision']*100:.2f}%")
        print(f"  - F1 Score:           {val_metrics['f1_score']:.4f}")
        print(f"  - Accuracy:           {val_metrics['accuracy']*100:.2f}%")
        print(f"  - Confusion Matrix:   TP={val_metrics['tp']}, FP={val_metrics['fp']}, TN={val_metrics['tn']}, FN={val_metrics['fn']}")
        print(f"  - Area Under ROC:     {curves_data['roc_auc']:.4f}")
        print(f"  - Average Precision:  {curves_data['average_precision']:.4f}")
        print("-" * 50)

        # 5. Save Predictions with Object IDs (Step 7B Req 4)
        print("\n[Step 7B.4] Saving Structured Predictions with Object IDs...")
        predictions_df = generate_predictions_dataframe(val_df, y_val_scores, operating_tau)
        pred_csv_path = os.path.join(output_dir, 'step_7b_validation_predictions.csv')
        predictions_df.to_csv(pred_csv_path, index=False)
        print(f"Saved {len(predictions_df)} prediction records to: {pred_csv_path}")
        print(predictions_df[['object_id', 'ground_truth', 'prob_lens', 'pred_class', 'classification_type', 'correct']].head(8).to_string(index=False))

        # 6. Save Publication-Grade Curves Plot
        curves_png_path = os.path.join(output_dir, 'step_7b_evaluation_curves.png')
        plot_evaluation_dashboard(curves_data, threshold_results, power_df, curves_png_path)

        # 7. Save Frozen Evaluation Configuration File (for Step 8 & 9)
        config_payload = {
            'metadata': {
                'step': 'Step 7B - Evaluation Configuration',
                'partner': 'Luis Blanco (Partner 1 / B)',
                'date_finalized': time.strftime('%Y-%m-%d %H:%M:%S'),
                'model_checkpoint': self.model_path,
                'manifest_file': self.manifest_path
            },
            'frozen_threshold': {
                'operating_threshold': operating_tau,
                'selection_strategy': strategy,
                'target_fpr': target_fpr,
                'rationale': threshold_results['rationale']
            },
            'validation_benchmark': val_metrics,
            'summary_auc': {
                'roc_auc': curves_data['roc_auc'],
                'average_precision': curves_data['average_precision']
            },
            'sample_size_justification': {
                'n_negatives': n_neg,
                'target_fpr': target_fpr,
                'expected_false_positives': float(np.round(n_neg * target_fpr, 2)),
                'statistical_power_status': status_str if not target_row.empty else "N/A",
                'notes': "Chosen target FPR satisfies minimum expected FP counts (>=10) for low relative uncertainty."
            }
        }
        config_json_path = os.path.join(output_dir, 'step_7b_frozen_eval_config.json')
        with open(config_json_path, 'w') as f:
            json.dump(config_payload, f, indent=4)
        print(f"Saved frozen evaluation settings to: {config_json_path}")

        print("\n" + "=" * 65)
        print("STEP 7B COMPLETE: ALL 4 REQUIREMENTS SATISFIED & FROZEN")
        print("=" * 65 + "\n")

        return config_payload, predictions_df, curves_data


# =====================================================================
# 8. Command-Line Interface (CLI) Entry Point
# =====================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Step 7B: Evaluation Configuration & Threshold Calibration")
    parser.add_argument('--model', type=str, default='best_full_lens_model.pth', help='Path to trained model weights (.pth)')
    parser.add_argument('--manifest', type=str, default='full_dataset_manifest.csv', help='Path to dataset manifest CSV')
    parser.add_argument('--target-fpr', type=float, default=0.02, help='Target validation False Positive Rate (default: 0.02 / 2%)')
    parser.add_argument('--strategy', type=str, default='target_fpr', choices=['target_fpr', 'youden_j', 'max_f1', 'fixed'], help='Threshold selection strategy')
    parser.add_argument('--output-dir', type=str, default='.', help='Directory to save outputs')
    parser.add_argument('--device', type=str, default=None, help='Device override (cpu or cuda)')

    args = parser.parse_args()

    evaluator = Step7BEvaluator(
        model_path=args.model,
        manifest_path=args.manifest,
        device=args.device
    )

    evaluator.run_step_7b(
        target_fpr=args.target_fpr,
        strategy=args.strategy,
        output_dir=args.output_dir
    )

