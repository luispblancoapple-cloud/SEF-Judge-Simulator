"""Step 10 comparative benchmark against frozen Step 9 baselines.

Evaluates all Step 10 checkpoints (Zero-Shot fixed, Zero-Shot full_randomization,
and zero-leakage Dev-115 adapted) across:
  1. Step 6 / Step 9 controlled held-out variants (reference, blur_stress,
     noise_stress, contrast_low, contrast_high).
  2. Step 10 HSC-calibrated held-out variants (reference, contrast_5x, noise_stress).
  3. Locked Real-HSC test evaluation cutouts (N = 271: 105 Grade A + 166 Batch 2).

Writes comparison tables, 10,000-iteration paired bootstrap deltas vs. Step 9,
diagnostic figures, and outputs/step10/STEP10_SUMMARY.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from step10_preprocessing import load_real_hsc_cutout_96, normalize_batch_asinh
from step10_train_and_eval import probs_from_logits, step7


ROOT = Path(__file__).resolve().parent
STEP9_DIR = ROOT / "outputs" / "step9"
STEP10_DIR = ROOT / "outputs" / "step10"
AUDIT_CSV = STEP9_DIR / "step9_hsc_sample_audit.csv"


def _load_step6_variant(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if variant in {"reference", "blur_stress", "noise_stress", "contrast_low", "contrast_high"}:
        shards = sorted((ROOT / "datasets" / "step6_provisional" / "heldout_controlled_test" / variant).glob("*.npz"))
    else:
        shards = sorted((ROOT / "datasets" / "step10_calibrated" / "heldout_controlled_test" / variant).glob("*.npz"))
    arrs = step7.load_split_arrays(shards)
    return arrs["images"], arrs["labels"], arrs["scene_ids"]


def _load_real_hsc_test() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    audit = pd.read_csv(AUDIT_CSV)
    test_df = audit[audit["included_in_test_eval"] == True].reset_index(drop=True)
    imgs = [load_real_hsc_cutout_96(ROOT / str(r["fits_path"])) for _, r in test_df.iterrows()]
    labels = (test_df["sample_stream"] == "positives_grade_a").astype(np.int64).values
    obj_ids = test_df["object_id"].astype(str).values
    cats = test_df["object_category"].astype(str).values
    filts = test_df["filter"].astype(str).values
    return np.stack(imgs)[:, None, :, :], labels, obj_ids, cats, filts


def _score_arrays(model: torch.nn.Module, raw_images: np.ndarray, temperature: float) -> np.ndarray:
    norm_imgs = normalize_batch_asinh(raw_images)
    tensor = torch.from_numpy(norm_imgs)
    model.eval()
    probs_all = []
    with torch.inference_mode():
        for start in range(0, len(tensor), 128):
            logits = model(tensor[start : start + 128]).numpy()
            probs_all.append(probs_from_logits(logits, temperature))
    return np.concatenate(probs_all, axis=0)


def _compute_row(
    *,
    pipeline: str,
    condition: str,
    seed: str,
    dataset_type: str,
    variant: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict:
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    rec_ci = step7.wilson_interval(tp, tp + fn) if (tp + fn) > 0 else [float("nan"), float("nan")]
    fpr_ci = step7.wilson_interval(fp, fp + tn) if (fp + tn) > 0 else [float("nan"), float("nan")]
    has_both = (tp + fn) > 0 and (fp + tn) > 0
    auc = float(roc_auc_score(y_true, probs)) if has_both else float("nan")
    ap = float(average_precision_score(y_true, probs)) if has_both else float("nan")
    return {
        "pipeline": pipeline,
        "condition": condition,
        "seed": str(seed),
        "dataset_type": dataset_type,
        "variant": variant,
        "n_examples": int(len(y_true)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": rec,
        "recall_ci_low": rec_ci[0],
        "recall_ci_high": rec_ci[1],
        "fpr": fpr,
        "fpr_ci_low": fpr_ci[0],
        "fpr_ci_high": fpr_ci[1],
        "roc_auc": auc,
        "average_precision": ap,
        "threshold": float(threshold),
    }


def _paired_bootstrap_vs_step9(
    step9_pred_csv: Path,
    y_true: np.ndarray,
    probs_10: np.ndarray,
    preds_10: np.ndarray,
    obj_ids_10: np.ndarray,
    *,
    id_col: str,
    n_boot: int = 10000,
) -> dict:
    df9 = pd.read_csv(step9_pred_csv).set_index(id_col).loc[obj_ids_10]
    y9 = df9["true_label"].values.astype(int)
    assert np.array_equal(y9, y_true)
    pred9 = df9["predicted_label"].values.astype(int)
    prob9 = df9["predicted_probability"].values.astype(float)

    rng = np.random.default_rng(20261219)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)

    # Stratified paired bootstrap over matched positives and negatives
    b_pos = rng.integers(0, len(pos_idx), size=(n_boot, len(pos_idx)))
    b_neg = rng.integers(0, len(neg_idx), size=(n_boot, len(neg_idx)))

    rec10 = preds_10[pos_idx][b_pos].mean(axis=1)
    rec9 = pred9[pos_idx][b_pos].mean(axis=1)
    d_rec = rec10 - rec9

    fpr10 = preds_10[neg_idx][b_neg].mean(axis=1)
    fpr9 = pred9[neg_idx][b_neg].mean(axis=1)
    d_fpr = fpr10 - fpr9

    auc_diffs = []
    for i in range(1000):
        idx_i = np.concatenate([pos_idx[b_pos[i]], neg_idx[b_neg[i]]])
        auc_diffs.append(roc_auc_score(y_true[idx_i], probs_10[idx_i]) - roc_auc_score(y_true[idx_i], prob9[idx_i]))
    auc_diffs_arr = np.asarray(auc_diffs)

    return {
        "delta_recall_point": float(preds_10[pos_idx].mean() - pred9[pos_idx].mean()),
        "delta_recall_ci_low": float(np.quantile(d_rec, 0.025)),
        "delta_recall_ci_high": float(np.quantile(d_rec, 0.975)),
        "delta_fpr_point": float(preds_10[neg_idx].mean() - pred9[neg_idx].mean()),
        "delta_fpr_ci_low": float(np.quantile(d_fpr, 0.025)),
        "delta_fpr_ci_high": float(np.quantile(d_fpr, 0.975)),
        "delta_auc_point": float(roc_auc_score(y_true, probs_10) - roc_auc_score(y_true, prob9)),
        "delta_auc_ci_low": float(np.quantile(auc_diffs_arr, 0.025)),
        "delta_auc_ci_high": float(np.quantile(auc_diffs_arr, 0.975)),
    }


def _make_diagnostic_figure(
    hsc_images: np.ndarray,
    hsc_labels: np.ndarray,
    summary_df: pd.DataFrame,
    out_figs: Path,
) -> None:
    out_figs.mkdir(parents=True, exist_ok=True)
    # Figure 1: Normalization comparison on 1 Grade A Lens + 1 Batch 2 Negative
    lens_idx = int(np.flatnonzero(hsc_labels == 1)[0])
    neg_idx = int(np.flatnonzero(hsc_labels == 0)[0])
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.5))
    samples = [("Real Grade A Lens", hsc_images[lens_idx, 0]), ("Real Batch 2 Negative", hsc_images[neg_idx, 0])]
    for r_i, (title, raw) in enumerate(samples):
        global_z = (raw - 0.04345) / 0.28409
        asinh_z = normalize_batch_asinh(raw[None, None, :, :])[0, 0]
        im0 = axes[r_i, 0].imshow(global_z, cmap="magma", origin="lower", vmin=-2, vmax=15)
        axes[r_i, 0].set_title(f"{title}\nStep 9 Global Z (max={global_z.max():.1f}σ)", fontsize=10)
        plt.colorbar(im0, ax=axes[r_i, 0], fraction=0.046)
        im1 = axes[r_i, 1].imshow(asinh_z, cmap="magma", origin="lower", vmin=-1.5, vmax=5.0)
        axes[r_i, 1].set_title(f"{title}\nStep 10 Sky-Subtracted asinh (max={asinh_z.max():.1f})", fontsize=10)
        plt.colorbar(im1, ax=axes[r_i, 1], fraction=0.046)
        for c_i in range(2):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
    fig.suptitle("Step 9 Global Scalar Normalization vs. Step 10 Sky-Subtracted asinh", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_figs / "asinh_vs_global_normalization.png", dpi=160)
    plt.close(fig)

    # Figure 2: Step 9 vs Step 10 real-HSC ROC AUC, Recall, and FPR bar chart
    agg = summary_df[
        (summary_df["dataset_type"] == "real_hsc")
        & (summary_df["variant"] == "overall_real_hsc")
        & (summary_df["seed"] == "condition_mean")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    short_map = {
        ("Step 10 (Dev-115)", "dev115_adapted"): "S10 Dev-115",
        ("Step 10 (Zero-Shot)", "fixed"): "S10 Zero-Shot\nFixed",
        ("Step 10 (Zero-Shot)", "full_randomization"): "S10 Zero-Shot\nFull Rand",
        ("Step 9 (Baseline)", "fixed"): "S9 Fixed",
        ("Step 9 (Baseline)", "full_randomization"): "S9 Full Rand",
        ("Step 9 (Baseline)", "without_noise_randomization"): "S9 No-Noise",
    }
    labels = [short_map.get((r["pipeline"], r["condition"]), f"{r['pipeline']}\n{r['condition']}") for _, r in agg.iterrows()]
    x = np.arange(len(labels))
    for ax, metric, title in [
        (axes[0], "roc_auc", "Real-HSC ROC AUC (N=271)"),
        (axes[1], "recall", "Real-HSC Recall (105 Lenses)"),
        (axes[2], "fpr", "Real-HSC FPR (166 Negatives)"),
    ]:
        vals = agg[metric].values
        colors = ["#8b9d96" if l.startswith("S9 ") else "#176b58" for l in labels]
        bars = ax.bar(x, vals, color=colors, width=0.60)
        if metric == "roc_auc":
            ax.axhline(0.5, color="#b91c1c", linestyle="--", linewidth=1, label="Random (0.5)")
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, rotation=24, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("Step 9 Baseline vs. Step 10 Calibrated Models on Locked Real-HSC Test Cutouts", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_figs / "step10_vs_step9_real_hsc.png", dpi=170)
    plt.close(fig)


def main() -> None:
    STEP10_DIR.mkdir(parents=True, exist_ok=True)
    preds_dir = STEP10_DIR / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # Load real HSC test sample & Step 6 / Step 10 controlled test suites
    hsc_imgs, hsc_labels, hsc_ids, hsc_cats, hsc_filts = _load_real_hsc_test()
    step6_variants = {v: _load_step6_variant(v) for v in ("reference", "blur_stress", "noise_stress", "contrast_low", "contrast_high")}
    step10_variants = {}
    for v in ("reference", "noise_stress", "contrast_5x"):
        shards = sorted((ROOT / "datasets" / "step10_calibrated" / "heldout_controlled_test" / v).glob("*.npz"))
        arrs = step7.load_split_arrays(shards)
        step10_variants[f"s10_{v}"] = (arrs["images"], arrs["labels"], arrs["scene_ids"])

    runs = []
    for cond in ("fixed", "full_randomization"):
        for seed in (11, 22, 33):
            runs.append(("Step 10 (Zero-Shot)", cond, seed, STEP10_DIR / "zero_shot" / f"{cond}_seed{seed}"))
    for seed in (11, 22, 33):
        runs.append(("Step 10 (Dev-115)", "dev115_adapted", seed, STEP10_DIR / "dev115_adapted" / f"dev115_adapted_seed{seed}"))

    rows = []
    paired_rows = []

    for pipeline, cond, seed, ckpt_dir in runs:
        meta = json.loads((ckpt_dir / "metrics.json").read_text())
        temp = float(meta["temperature"])
        thresh = float(meta["selected_threshold"])
        model = step7.get_model()
        model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location="cpu"))

        # 1. Step 6 controlled test variants
        for vname, (v_imgs, v_lbls, v_ids) in step6_variants.items():
            probs = _score_arrays(model, v_imgs, temp)
            rows.append(
                _compute_row(
                    pipeline=pipeline, condition=cond, seed=str(seed),
                    dataset_type="step6_controlled", variant=vname,
                    y_true=v_lbls, probs=probs, threshold=thresh,
                )
            )

        # 2. Step 10 calibrated test variants
        for vname, (v_imgs, v_lbls, _) in step10_variants.items():
            probs = _score_arrays(model, v_imgs, temp)
            rows.append(
                _compute_row(
                    pipeline=pipeline, condition=cond, seed=str(seed),
                    dataset_type="step10_calibrated_test", variant=vname,
                    y_true=v_lbls, probs=probs, threshold=thresh,
                )
            )

        # 3. Locked Real HSC (N=271)
        hsc_probs = _score_arrays(model, hsc_imgs, temp)
        hsc_preds = (hsc_probs >= thresh).astype(int)
        pd.DataFrame({
            "object_id": hsc_ids,
            "object_category": hsc_cats,
            "filter": hsc_filts,
            "true_label": hsc_labels,
            "predicted_probability": hsc_probs,
            "threshold": thresh,
            "predicted_label": hsc_preds,
        }).to_csv(preds_dir / f"hsc_real_eval_{cond}_seed{seed}.csv", index=False)

        rows.append(
            _compute_row(
                pipeline=pipeline, condition=cond, seed=str(seed),
                dataset_type="real_hsc", variant="overall_real_hsc",
                y_true=hsc_labels, probs=hsc_probs, threshold=thresh,
            )
        )
        for cat in ("random_galaxy", "ordinary_galaxy", "hard_negative_spiral", "hard_negative_ring", "hard_negative_merger_tidal"):
            m = hsc_cats == cat
            rows.append(
                _compute_row(
                    pipeline=pipeline, condition=cond, seed=str(seed),
                    dataset_type="real_hsc_subtype", variant=cat,
                    y_true=hsc_labels[m], probs=hsc_probs[m], threshold=thresh,
                )
            )

        # Paired bootstrap vs Step 9 full_randomization on real HSC
        s9_csv = STEP9_DIR / "predictions" / f"hsc_real_eval_full_randomization_seed{seed}_predictions.csv"
        if s9_csv.exists():
            boot = _paired_bootstrap_vs_step9(s9_csv, hsc_labels, hsc_probs, hsc_preds, hsc_ids, id_col="object_id")
            paired_rows.append({"pipeline": pipeline, "condition": cond, "seed": seed, "baseline": f"Step9_full_randomization_seed{seed}", **boot})

    df10 = pd.DataFrame(rows)

    # Aggregate condition_mean and condition_sd across seeds
    agg_rows = []
    for (pipe, cond, dtype, var), grp in df10.groupby(["pipeline", "condition", "dataset_type", "variant"]):
        for stat_name, fn in [("condition_mean", "mean"), ("condition_sd", "std")]:
            r = {"pipeline": pipe, "condition": cond, "seed": stat_name, "dataset_type": dtype, "variant": var, "n_examples": int(grp["n_examples"].iloc[0])}
            for col in ("recall", "fpr", "roc_auc", "average_precision", "threshold"):
                r[col] = float(getattr(grp[col], fn)())
            agg_rows.append(r)

    # Add Step 9 baseline condition means for real_hsc and step6_controlled
    df9 = pd.read_csv(STEP9_DIR / "step9_long_metrics.csv")
    df9_keep = df9[
        (df9["condition"].isin(["fixed", "full_randomization", "without_noise_randomization"]))
        & (df9["seed"].isin(["11", "22", "33", "condition_mean", "condition_sd"]))
        & (df9["variant"].isin(["reference", "blur_stress", "noise_stress", "contrast_low", "contrast_high", "overall_real_hsc"]))
    ].copy()
    df9_keep["pipeline"] = "Step 9 (Baseline)"

    combined = pd.concat([df10, pd.DataFrame(agg_rows), df9_keep], ignore_index=True)
    combined.to_csv(STEP10_DIR / "step10_comparison_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(STEP10_DIR / "step10_paired_improvement.csv", index=False)

    _make_diagnostic_figure(hsc_imgs, hsc_labels, combined, STEP10_DIR / "figures")

    # Write concise STEP10_SUMMARY.md
    hsc_means = combined[
        (combined["dataset_type"] == "real_hsc")
        & (combined["variant"] == "overall_real_hsc")
        & (combined["seed"] == "condition_mean")
    ]
    lines = [
        "# Step 10 Summary: Sim-to-Real Normalization, Simulator Calibration, and Domain Adaptation",
        "",
        "## Real-HSC Test Performance (N=271 Locked Cutouts: 105 Grade A Lenses + 166 Batch 2 Negatives)",
        "",
        "| Pipeline | Condition | Recall | FPR | ROC AUC | AP |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in hsc_means.iterrows():
        lines.append(
            f"| {r['pipeline']} | `{r['condition']}` | {r['recall']:.3f} | {r['fpr']:.3f} | **{r['roc_auc']:.3f}** | {r['average_precision']:.3f} |"
        )
    lines.extend(["", "## Step 6 Controlled Stress Regimes (`contrast_high = 2.0x`, `noise_stress`)", "", "| Pipeline | Condition | Variant | Recall | FPR | ROC AUC |", "| :--- | :--- | :--- | :---: | :---: | :---: |"])
    ctrl_means = combined[
        (combined["variant"].isin(["reference", "contrast_high", "noise_stress"]))
        & (combined["seed"] == "condition_mean")
        & (combined["condition"].isin(["fixed", "full_randomization", "dev115_adapted"]))
    ]
    for _, r in ctrl_means.iterrows():
        lines.append(f"| {r['pipeline']} | `{r['condition']}` | `{r['variant']}` | {r['recall']:.3f} | {r['fpr']:.3f} | {r['roc_auc']:.3f} |")

    (STEP10_DIR / "STEP10_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Step 10 benchmark complete -> outputs/step10/STEP10_SUMMARY.md")


if __name__ == "__main__":
    main()
