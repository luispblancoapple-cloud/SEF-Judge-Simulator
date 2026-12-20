"""Step 11 locked benchmark across Step 9 -> Step 10 -> Step 11.

Evaluates on the exact locked N = 271 real-HSC test cutouts (105 Grade A lenses
+ 166 Batch 2 negatives) and controlled stress variants:
  - Step 10 Dev-115 3-Seed Ensemble (existing baseline ensemble)
  - Step 11 Zero-Shot (Scratch & Pretrained 3-seed ensembles, 8x TTA)
  - Step 11 Dev-115 5-Fold TTA Ensemble (primary 2.5% FPR & 5.0% FPR OOF cutoffs)
  - Step 11 Dev-Expanded 5-Fold TTA Ensemble (primary 2.5% FPR & 5.0% FPR OOF cutoffs)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from step10_benchmark import _compute_row, _load_real_hsc_test, _load_step6_variant, _paired_bootstrap_vs_step9
from step10_preprocessing import normalize_batch_asinh
from step10_train_and_eval import probs_from_logits, step7
from step11_features import build_three_channel_batch
from step11_train_and_adapt import get_three_channel_model, predict_tta_logits


ROOT = Path(__file__).resolve().parent
STEP9_DIR = ROOT / "outputs" / "step9"
STEP10_DIR = ROOT / "outputs" / "step10"
STEP11_DIR = ROOT / "outputs" / "step11"


def _score_3ch_ensemble(
    ckpt_paths: list[Path],
    arch: str,
    pretrained_arch_init: bool,
    raw_images: np.ndarray,
    temperature: float,
) -> np.ndarray:
    imgs_3ch = build_three_channel_batch(raw_images)
    logits_sum = np.zeros((len(imgs_3ch), 2), dtype=np.float64)
    for ckpt in ckpt_paths:
        model = get_three_channel_model(arch=arch, pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        logits_sum += predict_tta_logits(model, imgs_3ch, use_tta=True)
    avg_logits = (logits_sum / float(len(ckpt_paths))).astype(np.float32)
    return probs_from_logits(avg_logits, temperature)


def _score_step10_ensemble(raw_images: np.ndarray) -> tuple[np.ndarray, float]:
    norm = normalize_batch_asinh(raw_images)
    t = torch.from_numpy(norm)
    probs_list = []
    thresholds = []
    for seed in (11, 22, 33):
        ckpt_dir = STEP10_DIR / "dev115_adapted" / f"dev115_adapted_seed{seed}"
        meta = json.loads((ckpt_dir / "metrics.json").read_text())
        thresholds.append(float(meta["selected_threshold"]))
        model = step7.get_model()
        model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location="cpu"))
        model.eval()
        with torch.inference_mode():
            out = []
            for s in range(0, len(t), 128):
                out.append(probs_from_logits(model(t[s : s + 128]).numpy(), float(meta["temperature"])))
            probs_list.append(np.concatenate(out))
    return np.mean(probs_list, axis=0), float(np.mean(thresholds))


def _make_step11_figure(
    hsc_imgs: np.ndarray,
    hsc_labels: np.ndarray,
    summary_rows: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lens_idx = int(np.flatnonzero(hsc_labels == 1)[0])
    ch = build_three_channel_batch(hsc_imgs[lens_idx : lens_idx + 1])[0]

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.28)

    titles = [
        "Ch 0: Sector-Clipped asinh(SNR)",
        "Ch 1: Azimuthal Residual (Host Removed)",
        "Ch 2: Center-Weighted DoG Detail",
    ]
    for idx in range(3):
        ax = fig.add_subplot(gs[0, idx])
        vmin, vmax = (-1.5, 4.5) if idx == 0 else (-2.0, 3.0)
        im = ax.imshow(ch[idx], cmap="magma", origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(titles[idx], fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)

    hsc_sub = summary_rows[
        (summary_rows["dataset_type"] == "real_hsc") & (summary_rows["operating_point"].isin(["frozen", "oof_fpr025"]))
    ].copy()
    short_labels = hsc_sub["label"].tolist()
    x = np.arange(len(short_labels))

    for col_idx, (metric, title) in enumerate([
        ("roc_auc", "Real-HSC ROC AUC (N=271)"),
        ("recall", "Real-HSC Recall (105 Grade A)"),
        ("fpr", "Real-HSC FPR (166 Negatives)"),
    ]):
        ax = fig.add_subplot(gs[1, col_idx])
        vals = hsc_sub[metric].values
        colors = ["#8b9d96" if lbl.startswith("S9") else ("#4a7c6f" if lbl.startswith("S10") else "#0f5834") for lbl in short_labels]
        bars = ax.bar(x, vals, color=colors, width=0.62)
        if metric == "roc_auc":
            ax.axhline(0.5, color="#b91c1c", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8, rotation=24, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)

    fig.suptitle("Step 11 Physics Channels & Step 9 -> Step 10 -> Step 11 Progression (Locked Real-HSC N=271)", fontweight="bold")
    fig.savefig(out_dir / "step11_channels_and_progression.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    STEP11_DIR.mkdir(parents=True, exist_ok=True)
    preds_dir = STEP11_DIR / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    hsc_imgs, hsc_labels, hsc_ids, hsc_cats, hsc_filts = _load_real_hsc_test()

    # Load controlled stress sets (Step 6 reference/contrast_high/noise_stress + Step 11 SIE)
    ctrl_sets = {
        "s6_reference": _load_step6_variant("reference")[:2],
        "s6_contrast_high": _load_step6_variant("contrast_high")[:2],
        "s6_noise_stress": _load_step6_variant("noise_stress")[:2],
    }
    for sv in ("sie_reference", "sie_contrast_5x", "sie_noise_stress"):
        shards = sorted((ROOT / "datasets" / "step11_sie" / "heldout_controlled_test" / sv).glob("*.npz"))
        arrs = step7.load_split_arrays(shards)
        ctrl_sets[sv] = (arrs["images"], arrs["labels"])

    all_rows = []
    boot_rows = []

    # 1. Step 9 & Step 10 comparison rows
    s9 = pd.read_csv(STEP9_DIR / "step9_long_metrics.csv")
    for cond, lbl in [("fixed", "S9 Fixed"), ("full_randomization", "S9 Full Rand")]:
        r = s9[(s9["condition"] == cond) & (s9["seed"] == "condition_mean") & (s9["variant"] == "overall_real_hsc")].iloc[0]
        all_rows.append({"label": lbl, "operating_point": "frozen", "dataset_type": "real_hsc", "variant": "overall_real_hsc", "n_examples": 271, "recall": float(r["recall"]), "fpr": float(r["fpr"]), "roc_auc": float(r["roc_auc"]), "average_precision": float(r["average_precision"]), "threshold": float("nan")})

    s10 = pd.read_csv(STEP10_DIR / "step10_comparison_metrics.csv")
    r10 = s10[(s10["pipeline"] == "Step 10 (Dev-115)") & (s10["seed"] == "condition_mean") & (s10["variant"] == "overall_real_hsc")].iloc[0]
    all_rows.append({"label": "S10 Dev-115 (1-Seed Avg)", "operating_point": "frozen", "dataset_type": "real_hsc", "variant": "overall_real_hsc", "n_examples": 271, "recall": float(r10["recall"]), "fpr": float(r10["fpr"]), "roc_auc": float(r10["roc_auc"]), "average_precision": float(r10["average_precision"]), "threshold": float(r10["threshold"])})

    s10_ens_probs, s10_ens_t = _score_step10_ensemble(hsc_imgs)
    r_s10_ens = _compute_row(pipeline="Step 10", condition="dev115_3seed_ens", seed="ensemble", dataset_type="real_hsc", variant="overall_real_hsc", y_true=hsc_labels, probs=s10_ens_probs, threshold=s10_ens_t)
    all_rows.append({"label": "S10 Dev-115 Ens", "operating_point": "frozen", **r_s10_ens})

    # 2. Step 11 Zero-Shot 3-seed ensembles (scratch and pretrained)
    for tag, short_lbl in [("zs_scratch", "S11 ZS Scratch"), ("zs_pretrained", "S11 ZS Pretrained")]:
        ckpts = [STEP11_DIR / tag / f"seed{s}" / "best_model.pt" for s in (11, 22, 33)]
        metas = [json.loads((STEP11_DIR / tag / f"seed{s}" / "metrics.json").read_text()) for s in (11, 22, 33)]
        temp = float(np.mean([m["temperature"] for m in metas]))
        t025 = float(np.mean([m["threshold_fpr025"] for m in metas]))
        arch = metas[0]["arch"]

        probs = _score_3ch_ensemble(ckpts, arch, tag == "zs_pretrained", hsc_imgs, temp)
        preds = (probs >= t025).astype(int)
        pd.DataFrame({"object_id": hsc_ids, "object_category": hsc_cats, "filter": hsc_filts, "true_label": hsc_labels, "predicted_probability": probs, "threshold": t025, "predicted_label": preds}).to_csv(preds_dir / f"hsc_real_eval_{tag}.csv", index=False)

        row_m = _compute_row(pipeline="Step 11", condition=tag, seed="3seed_tta", dataset_type="real_hsc", variant="overall_real_hsc", y_true=hsc_labels, probs=probs, threshold=t025)
        all_rows.append({"label": short_lbl, "operating_point": "oof_fpr025", **row_m})

        for vname, (v_imgs, v_lbls) in ctrl_sets.items():
            vp = _score_3ch_ensemble(ckpts, arch, tag == "zs_pretrained", v_imgs, temp)
            vr = _compute_row(pipeline="Step 11", condition=tag, seed="3seed_tta", dataset_type="controlled", variant=vname, y_true=v_lbls, probs=vp, threshold=t025)
            all_rows.append({"label": short_lbl, "operating_point": "oof_fpr025", **vr})

    # 3. Step 11 5-Fold TTA Ensembles (Dev-115 and Dev-Expanded)
    for arm, short_lbl in [("dev115_5fold_tta", "S11 Dev-115 5F+TTA"), ("dev_expanded_5fold_tta", "S11 Dev-Exp 5F+TTA")]:
        arm_dir = STEP11_DIR / arm
        meta = json.loads((arm_dir / "ensemble_metrics.json").read_text())
        ckpts = [arm_dir / f"fold_{i}" / "best_model.pt" for i in range(1, int(meta["n_folds"]) + 1)]
        temp = float(meta["temperature"])
        arch = meta["arch"]
        probs = _score_3ch_ensemble(ckpts, arch, True, hsc_imgs, temp)

        for op_key, thresh in [("oof_fpr025", float(meta["threshold_fpr025"])), ("oof_fpr050", float(meta["threshold_fpr050"]))]:
            preds = (probs >= thresh).astype(int)
            if op_key == "oof_fpr025":
                pd.DataFrame({"object_id": hsc_ids, "object_category": hsc_cats, "filter": hsc_filts, "true_label": hsc_labels, "predicted_probability": probs, "threshold": thresh, "predicted_label": preds}).to_csv(preds_dir / f"hsc_real_eval_{arm}.csv", index=False)
            row_m = _compute_row(pipeline="Step 11", condition=arm, seed="5fold_tta", dataset_type="real_hsc", variant="overall_real_hsc", y_true=hsc_labels, probs=probs, threshold=thresh)
            all_rows.append({"label": f"{short_lbl}" if op_key == "oof_fpr025" else f"{short_lbl} (@5%)", "operating_point": op_key, **row_m})

            if op_key == "oof_fpr025":
                for cat in ("random_galaxy", "ordinary_galaxy", "hard_negative_spiral", "hard_negative_ring", "hard_negative_merger_tidal"):
                    m = hsc_cats == cat
                    sr = _compute_row(pipeline="Step 11", condition=arm, seed="5fold_tta", dataset_type="real_hsc_subtype", variant=cat, y_true=hsc_labels[m], probs=probs[m], threshold=thresh)
                    all_rows.append({"label": short_lbl, "operating_point": op_key, **sr})

                # Paired bootstrap vs Step 9 full_rand (seed 11) and vs Step 10 Dev-115 (seed 22 best)
                for base_lbl, base_csv in [
                    ("Step9_full_rand_seed11", STEP9_DIR / "predictions" / "hsc_real_eval_full_randomization_seed11_predictions.csv"),
                    ("Step10_dev115_seed22", STEP10_DIR / "predictions" / "hsc_real_eval_dev115_adapted_seed22.csv"),
                ]:
                    if base_csv.exists():
                        b = _paired_bootstrap_vs_step9(base_csv, hsc_labels, probs, preds, hsc_ids, id_col="object_id")
                        boot_rows.append({"arm": arm, "baseline": base_lbl, **b})

        # Controlled sweeps at 2.5% OOF cutoff
        t025 = float(meta["threshold_fpr025"])
        for vname, (v_imgs, v_lbls) in ctrl_sets.items():
            vp = _score_3ch_ensemble(ckpts, arch, True, v_imgs, temp)
            vr = _compute_row(pipeline="Step 11", condition=arm, seed="5fold_tta", dataset_type="controlled", variant=vname, y_true=v_lbls, probs=vp, threshold=t025)
            all_rows.append({"label": short_lbl, "operating_point": "oof_fpr025", **vr})

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(STEP11_DIR / "step11_comparison_metrics.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(STEP11_DIR / "step11_paired_improvement.csv", index=False)

    _make_step11_figure(hsc_imgs, hsc_labels, res_df, STEP11_DIR / "figures")

    # Summary Markdown
    lines = [
        "# Step 11 Summary: Multi-Channel Physics, SIE+Shear Sim & Expanded Real HSC",
        "",
        "## Locked Real-HSC Evaluation (N=271: 105 Grade A Lenses + 166 Batch 2 Negatives)",
        "",
        "| Model | Operating Point | Recall | FPR | ROC AUC | AP |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in res_df[res_df["dataset_type"] == "real_hsc"].iterrows():
        lines.append(
            f"| {r['label']} | `{r['operating_point']}` | **{r['recall']:.3f}** | {r['fpr']:.3f} | **{r['roc_auc']:.3f}** | {r['average_precision']:.3f} |"
        )
    lines.extend(["", "## Controlled Physics & Stress Benchmarks (`oof_fpr025`)", "", "| Model | Variant | Recall | FPR | ROC AUC |", "| :--- | :--- | :---: | :---: | :---: |"])
    for _, r in res_df[res_df["dataset_type"] == "controlled"].iterrows():
        lines.append(f"| {r['label']} | `{r['variant']}` | {r['recall']:.3f} | {r['fpr']:.3f} | {r['roc_auc']:.3f} |")

    (STEP11_DIR / "STEP11_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Step 11 benchmark complete -> outputs/step11/STEP11_SUMMARY.md")


if __name__ == "__main__":
    main()
