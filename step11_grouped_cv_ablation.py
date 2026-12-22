"""Step 11 matched augmentation ablation with spatially grouped 5-fold CV.

Runs the full 5-condition augmentation ablation (`fixed`, `full_randomization`,
`without_blur_randomization`, `without_noise_randomization`,
`without_contrast_randomization`) under Step 11 v3 across three model scales:
  1. `zs_v3` (Zero-Shot, 3 seeds per condition)
  2. `dev115_v3_grouped` (115 curated HSC cutouts, spatially grouped 5-fold CV)
  3. `dev_bal_pureA_v3_grouped` (416 filter-balanced real cutouts, grouped 5-fold CV)

Every condition shares the exact same SIE+Shear scene population, validation
draw, grouped development splits (>= 120" spatial clustering), training budget,
regularization, and grouped OOF threshold calibration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader

from step10_benchmark import _compute_row, _load_real_hsc_test, _load_step6_variant
from step10_preprocessing import load_real_hsc_cutout_96
from step10_train_and_eval import collect_logits, fit_temperature, probs_from_logits, step7
from step11_train_and_adapt import get_three_channel_model
from step11_v2_pipeline import _df_to_markdown, _paired_bootstrap_arms
from step11_v3_features import build_three_channel_v3_batch
from step11_v3_pipeline import (
    Regularized3ChDataset,
    _add_head_dropout,
    _cached_transform_v3_shards,
    _mixup_batch,
    load_filter_balanced_pureA_pool,
    predict_tta_logits_fast,
)
from step6_generate_datasets import TRAIN_CONDITIONS


ROOT = Path(__file__).resolve().parent
DATA_SIE = ROOT / "datasets" / "step11_sie"
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
EXP_MANIFEST = ROOT / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv"
BLIND_MANIFEST = ROOT / "datasets" / "step11_blind_test" / "blind_test_manifest.csv"
OUT_DIR = ROOT / "outputs" / "step11_ablation"


def make_grouped_stratified_folds(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    labels: np.ndarray,
    *,
    n_folds: int = 5,
    group_radius_arcsec: float = 120.0,
    seed: int = 20261221,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Build spatially disjoint stratified K-folds by sky connected components."""
    n = len(labels)
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra_r, rb_r = _find(a), _find(b)
        if ra_r != rb_r:
            parent[rb_r] = ra_r

    cos_dec = np.cos(np.deg2rad(dec))
    for i in range(n):
        dra = (ra[i + 1 :] - ra[i]) * cos_dec[i] * 3600.0
        ddec = (dec[i + 1 :] - dec[i]) * 3600.0
        near = np.flatnonzero(np.hypot(dra, ddec) <= group_radius_arcsec)
        for off in near:
            _union(i, i + 1 + int(off))

    groups_dict: dict[int, list[int]] = {}
    for i in range(n):
        groups_dict.setdefault(_find(i), []).append(i)

    group_ids = np.empty(n, dtype=np.int64)
    clusters = list(groups_dict.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clusters))
    clusters = [clusters[idx] for idx in order]
    # Place largest clusters first for even fold sizes
    clusters.sort(key=len, reverse=True)

    fold_pos = np.zeros(n_folds, dtype=np.int64)
    fold_neg = np.zeros(n_folds, dtype=np.int64)
    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]

    for gid, idxs in enumerate(clusters):
        g_pos = int((y[idxs] == 1).sum())
        g_neg = int((y[idxs] == 0).sum())
        # Minimize worst-case total + class imbalance across folds
        scores = []
        for f in range(n_folds):
            score = (
                (fold_pos[f] + g_pos) ** 2
                + (fold_neg[f] + g_neg) ** 2
                + 0.25 * (len(fold_bins[f]) + len(idxs)) ** 2
            )
            scores.append((score, int(len(fold_bins[f])), f))
        best_f = min(scores)[2]
        fold_bins[best_f].extend(idxs)
        fold_pos[best_f] += g_pos
        fold_neg[best_f] += g_neg
        for idx in idxs:
            group_ids[idx] = gid

    folds = []
    for f in range(n_folds):
        val_idx = np.sort(np.asarray(fold_bins[f], dtype=np.int64))
        trn_idx = np.sort(
            np.concatenate([np.asarray(fold_bins[j], dtype=np.int64) for j in range(n_folds) if j != f])
        )
        folds.append((trn_idx, val_idx))
    return folds, group_ids


def _load_coords_for_ids(object_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    audit = pd.read_csv(AUDIT_CSV).drop_duplicates("object_id")
    exp = pd.read_csv(EXP_MANIFEST)
    merged = pd.concat(
        [audit[["object_id", "ra_deg", "dec_deg"]], exp[["object_id", "ra_deg", "dec_deg"]]],
        ignore_index=True,
    ).drop_duplicates("object_id").set_index("object_id")
    sub = merged.loc[object_ids]
    return sub["ra_deg"].astype(float).values, sub["dec_deg"].astype(float).values


def _train_zs_condition_seed(
    *,
    cond: str,
    syn_train: dict[str, np.ndarray],
    syn_val: dict[str, np.ndarray],
    out_dir: Path,
    seed: int,
    epochs: int = 10,
) -> dict:
    ckpt_path = out_dir / "best_model.pt"
    meta_path = out_dir / "metrics.json"
    if ckpt_path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())

    t0 = time.time()
    step7.set_seed(seed)
    rng = np.random.default_rng(seed + 500)
    train_ds = Regularized3ChDataset(
        syn_train["images"], syn_train["labels"], syn_train["example_ids"],
        augment=True, aug_seed=seed + 100, max_shift=4,
    )
    val_ds = Regularized3ChDataset(syn_val["images"], syn_val["labels"], syn_val["example_ids"], augment=False)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = _add_head_dropout(get_three_channel_model("resnet18", True), p=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss, best_ep, best_state = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for imgs, lbls, _, _ in train_loader:
            optimizer.zero_grad()
            if float(rng.random()) < 0.5:
                mx, y1, y2, lam = _mixup_batch(imgs, lbls, alpha=0.20, rng=rng)
                out = model(mx)
                loss = lam * criterion(out, y1) + (1.0 - lam) * criterion(out, y2)
            else:
                loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
        scheduler.step()
        vl, vy = collect_logits(model, val_loader, torch.device("cpu"))
        v_loss = float(val_criterion(torch.tensor(vl), torch.tensor(vy, dtype=torch.long)).item())
        if v_loss < best_loss:
            best_loss, best_ep = v_loss, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_path)
    val_logits = predict_tta_logits_fast(model, val_ds.images, use_tta=True)
    temp = fit_temperature(val_logits, val_ds.labels)
    val_probs = probs_from_logits(val_logits, temp)
    t025, m025 = step7.choose_threshold_at_fpr(val_probs, val_ds.labels, 0.025)
    curves = step7.score_curves(val_probs, val_ds.labels)
    meta = {
        "condition": cond, "arm": f"zs_{cond}", "seed": seed, "best_epoch": best_ep,
        "temperature": temp, "threshold_fpr025": t025,
        "val_roc_auc": float(curves["roc_auc"]), "val_recall_fpr025": m025["recall"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[ZS {cond} s={seed}] ep={best_ep} valAUC={meta['val_roc_auc']:.4f} T={temp:.2f} t={t025:.4f} ({meta['elapsed_seconds']}s)", flush=True)
    return meta


def _train_grouped_arm(
    *,
    cond: str,
    arm_name: str,
    real_3ch: np.ndarray,
    real_labels: np.ndarray,
    real_ids: np.ndarray,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    is_curated: np.ndarray,
    syn_replay: dict[str, np.ndarray],
    syn_val: dict[str, np.ndarray],
    base_ckpt_path: Path,
    out_dir: Path,
    curated_repeat: int,
    exp_repeat: int,
    epochs: int = 10,
) -> dict:
    meta_path = out_dir / "ensemble_metrics.json"
    if meta_path.exists() and all((out_dir / f"fold_{i}" / "best_model.pt").exists() for i in range(1, 6)):
        return json.loads(meta_path.read_text())

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    folds, group_ids = make_grouped_stratified_folds(ra_deg, dec_deg, real_labels, n_folds=5, group_radius_arcsec=120.0)
    oof_logits = np.zeros((len(real_labels), 2), dtype=np.float32)
    fold_records = []

    for f_idx, (trn_idx, val_idx) in enumerate(folds, start=1):
        seed = 300 + f_idx * 11
        step7.set_seed(seed)
        rng = np.random.default_rng(seed + 77)

        cur_t = trn_idx[is_curated[trn_idx]]
        exp_t = trn_idx[~is_curated[trn_idx]]
        parts = [Regularized3ChDataset(real_3ch[cur_t], real_labels[cur_t], real_ids[cur_t], augment=True, aug_seed=seed, repeat_factor=curated_repeat, max_shift=4)]
        if len(exp_t) > 0:
            parts.append(Regularized3ChDataset(real_3ch[exp_t], real_labels[exp_t], real_ids[exp_t], augment=True, aug_seed=seed + 300, repeat_factor=exp_repeat, max_shift=4))
        parts.append(Regularized3ChDataset(syn_replay["images"], syn_replay["labels"], syn_replay["example_ids"], augment=True, aug_seed=seed + 900, repeat_factor=1, max_shift=4))

        train_loader = DataLoader(ConcatDataset(parts), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
        model = _add_head_dropout(get_three_channel_model("resnet18", True), p=0.25)
        model.load_state_dict(torch.load(base_ckpt_path, map_location="cpu"))

        n_pos = int((real_labels[trn_idx] == 1).sum())
        n_neg = int((real_labels[trn_idx] == 0).sum())
        pos_w = float(np.clip(n_neg / max(n_pos, 1), 0.7, 1.8))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32), label_smoothing=0.05)
        val_criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val, best_ep, best_state = float("inf"), 0, None
        for ep in range(1, epochs + 1):
            model.train()
            for imgs, lbls, _, _ in train_loader:
                optimizer.zero_grad()
                if float(rng.random()) < 0.45:
                    mx, y1, y2, lam = _mixup_batch(imgs, lbls, alpha=0.20, rng=rng)
                    out = model(mx)
                    loss = lam * criterion(out, y1) + (1.0 - lam) * criterion(out, y2)
                else:
                    loss = criterion(model(imgs), lbls)
                loss.backward()
                optimizer.step()
            scheduler.step()

            r_vl = predict_tta_logits_fast(model, real_3ch[val_idx], use_tta=False)
            s_vl = predict_tta_logits_fast(model, syn_val["images"][:200], use_tta=False)
            combo = 0.80 * float(val_criterion(torch.tensor(r_vl), torch.tensor(real_labels[val_idx], dtype=torch.long)).item()) + 0.20 * float(val_criterion(torch.tensor(s_vl), torch.tensor(syn_val["labels"][:200], dtype=torch.long)).item())
            if combo < best_val:
                best_val, best_ep = combo, ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        fdir = out_dir / f"fold_{f_idx}"
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, fdir / "best_model.pt")
        model.load_state_dict(best_state)
        val_tta = predict_tta_logits_fast(model, real_3ch[val_idx], use_tta=True)
        oof_logits[val_idx] = val_tta
        f_auc = float(step7.score_curves(probs_from_logits(val_tta, 1.0), real_labels[val_idx])["roc_auc"])
        fold_records.append({"fold": f_idx, "best_epoch": best_ep, "n_val": int(len(val_idx)), "n_groups_val": int(len(np.unique(group_ids[val_idx]))), "fold_tta_auc": f_auc})

    temp = fit_temperature(oof_logits, real_labels)
    oof_probs = probs_from_logits(oof_logits, temp)
    cur_probs, cur_lbls = oof_probs[is_curated], real_labels[is_curated]
    t025_cur, m025_cur = step7.choose_threshold_at_fpr(cur_probs, cur_lbls, 0.025)
    t_primary = float(max(t025_cur, 0.40))
    meta = {
        "condition": cond, "arm": arm_name, "n_real": int(len(real_labels)), "n_groups": int(len(np.unique(group_ids))),
        "temperature": temp, "threshold_fpr025_curated": t025_cur, "threshold_primary": t_primary,
        "grouped_oof_all_auc": float(step7.score_curves(oof_probs, real_labels)["roc_auc"]),
        "grouped_oof_curated_auc": float(step7.score_curves(cur_probs, cur_lbls)["roc_auc"]),
        "grouped_oof_curated_recall_at_2p5": m025_cur["recall"],
        "grouped_oof_curated_fpr_at_2p5": m025_cur["false_positive_rate"],
        "folds": fold_records, "elapsed_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"==> [{cond} | {arm_name}] Grouped OOF CurAUC={meta['grouped_oof_curated_auc']:.4f} CurRec@2.5%={m025_cur['recall']:.3f} t={t_primary:.4f} ({meta['elapsed_seconds']}s)", flush=True)
    return meta


def _score_models(ckpt_paths: list[Path], feats_3ch: np.ndarray, temperature: float) -> np.ndarray:
    logits_sum = np.zeros((len(feats_3ch), 2), dtype=np.float64)
    for p in ckpt_paths:
        m = _add_head_dropout(get_three_channel_model("resnet18", False), p=0.25)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        logits_sum += predict_tta_logits_fast(m, feats_3ch, use_tta=True)
    return probs_from_logits((logits_sum / float(len(ckpt_paths))).astype(np.float32), temperature)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 11 matched augmentation ablation with grouped CV.")
    parser.add_argument("--conditions", nargs="+", default=list(TRAIN_CONDITIONS))
    parser.add_argument("--score-blind", action="store_true", help="Also evaluate locked models on datasets/step11_blind_test/blind_test_manifest.csv if present.")
    parser.add_argument("--blind-only", action="store_true", help="Score ONLY the blind HSC set and append to existing step11_ablation_metrics.csv.")
    parser.add_argument("--aggregate-only", action="store_true", help="Skip training and only evaluate/aggregate completed conditions.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.blind_only:
        args.aggregate_only = True
        args.score_blind = True

    if not args.aggregate_only:
        bal_3ch, bal_lbls, bal_ids, bal_is_dev, _ = load_filter_balanced_pureA_pool(OUT_DIR / "ablation_balanced_pool.csv")
        bal_ra, bal_dec = _load_coords_for_ids(bal_ids)
        dev_mask = bal_is_dev
        for cond in args.conditions:
            cdir = OUT_DIR / cond
            syn_train = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / cond / "train").glob("*.npz")), f"sie_{cond}_train_v3")
            syn_val = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / cond / "validation").glob("*.npz")), f"sie_{cond}_val_v3")
            syn_r1 = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / cond / "train").glob("*.npz"))[:1], f"sie_{cond}_r1_v3")
            syn_r2 = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / cond / "train").glob("*.npz"))[:2], f"sie_{cond}_r2_v3")

            for s in (11, 22, 33):
                _train_zs_condition_seed(cond=cond, syn_train=syn_train, syn_val=syn_val, out_dir=cdir / "zs_v3" / f"seed{s}", seed=s, epochs=10)

            base_ckpt = cdir / "zs_v3" / "seed11" / "best_model.pt"
            _train_grouped_arm(
                cond=cond, arm_name="dev115_v3_grouped",
                real_3ch=bal_3ch[dev_mask], real_labels=bal_lbls[dev_mask], real_ids=bal_ids[dev_mask],
                ra_deg=bal_ra[dev_mask], dec_deg=bal_dec[dev_mask], is_curated=np.ones(int(dev_mask.sum()), dtype=bool),
                syn_replay=syn_r1, syn_val=syn_val, base_ckpt_path=base_ckpt, out_dir=cdir / "dev115_v3_grouped",
                curated_repeat=6, exp_repeat=1, epochs=10,
            )
            _train_grouped_arm(
                cond=cond, arm_name="dev_bal_pureA_v3_grouped",
                real_3ch=bal_3ch, real_labels=bal_lbls, real_ids=bal_ids,
                ra_deg=bal_ra, dec_deg=bal_dec, is_curated=bal_is_dev,
                syn_replay=syn_r2, syn_val=syn_val, base_ckpt_path=base_ckpt, out_dir=cdir / "dev_bal_pureA_v3_grouped",
                curated_repeat=3, exp_repeat=1, epochs=10,
            )

    if args.blind_only:
        existing_mdf = pd.read_csv(OUT_DIR / "step11_ablation_metrics.csv")
        existing_mdf = existing_mdf[~existing_mdf["dataset_type"].isin(["blind_hsc_confirmed", "blind_hsc_grade_b"])]
        rows = existing_mdf.to_dict("records")
        oof_summary = pd.read_csv(OUT_DIR / "step11_grouped_oof_summary.csv").to_dict("records")
        ctrl_suites = {}
        hsc_v3 = None
    else:
        # Evaluate all completed conditions across SIE + Step 6 stress suites + Real HSC (diagnostic) + optional Blind Test
        hsc_imgs, hsc_labels, hsc_ids, _, _ = _load_real_hsc_test()
        hsc_v3 = build_three_channel_v3_batch(hsc_imgs)

        ctrl_suites = {}
        for sv in ("sie_reference", "sie_blur_stress", "sie_noise_stress", "sie_contrast_5x"):
            sdir = DATA_SIE / "heldout_controlled_test" / sv
            if sdir.exists():
                arrs = _cached_transform_v3_shards(sorted(sdir.glob("*.npz")), f"ctrl_{sv}_v3")
                ctrl_suites[sv] = (arrs["images"], arrs["labels"])
        for sv in ("reference", "blur_stress", "noise_stress", "contrast_high"):
            vi, vl, _ = _load_step6_variant(sv)
            ctrl_suites[f"s6_{sv}"] = (build_three_channel_v3_batch(vi), vl)
        rows = []
        oof_summary = []

    blind_conf_data, blind_gradeb_data = None, None
    blind_meta = None
    if args.score_blind and BLIND_MANIFEST.exists():
        bm = pd.read_csv(BLIND_MANIFEST)
        b_imgs = build_three_channel_v3_batch(np.stack([load_real_hsc_cutout_96(ROOT / p) for p in bm["fits_path"]])[:, None, :, :])
        conf_mask = bm["tier"].isin(["confirmed_external_lenscat", "confirmed_sugohi_spectro_z", "negative_sdss_galaxy", "negative_hsc_offset"]).values
        gb_mask = bm["tier"].isin(["exploratory_multipaper_grade_b", "negative_sdss_galaxy", "negative_hsc_offset"]).values
        blind_conf_data = (b_imgs[conf_mask], bm["label"].values[conf_mask])
        blind_gradeb_data = (b_imgs[gb_mask], bm["label"].values[gb_mask])
        blind_meta = (bm, b_imgs, conf_mask, gb_mask)

    blind_pred_dir = OUT_DIR / "blind_predictions"
    if blind_conf_data is not None:
        blind_pred_dir.mkdir(parents=True, exist_ok=True)

    for cond in TRAIN_CONDITIONS:
        cdir = OUT_DIR / cond
        if not (cdir / "dev_bal_pureA_v3_grouped" / "ensemble_metrics.json").exists():
            continue
        zs_metas = [json.loads((cdir / "zs_v3" / f"seed{s}" / "metrics.json").read_text()) for s in (11, 22, 33)]
        zs_ckpts = [cdir / "zs_v3" / f"seed{s}" / "best_model.pt" for s in (11, 22, 33)]
        zs_temp = float(np.mean([m["temperature"] for m in zs_metas]))
        zs_t = float(np.mean([m["threshold_fpr025"] for m in zs_metas]))

        arms = [("zs_v3", zs_ckpts, zs_temp, zs_t)]
        for arm_name in ("dev115_v3_grouped", "dev_bal_pureA_v3_grouped"):
            am = json.loads((cdir / arm_name / "ensemble_metrics.json").read_text())
            if not args.blind_only:
                oof_summary.append({
                    "condition": cond, "arm": arm_name, "n_groups": am["n_groups"],
                    "grouped_oof_curated_auc": am["grouped_oof_curated_auc"],
                    "grouped_oof_all_auc": am["grouped_oof_all_auc"],
                    "grouped_oof_curated_rec_at_2p5": am["grouped_oof_curated_recall_at_2p5"],
                    "threshold_primary": am["threshold_primary"],
                })
            arms.append((arm_name, [cdir / arm_name / f"fold_{i}" / "best_model.pt" for i in range(1, 6)], float(am["temperature"]), float(am["threshold_primary"])))

        for arm_name, ckpts, temp, thresh in arms:
            if not args.blind_only and hsc_v3 is not None:
                p_hsc = _score_models(ckpts, hsc_v3, temp)
                rows.append(_compute_row(pipeline="Step 11 Ablation", condition=cond, seed=arm_name, dataset_type="real_hsc_diag_271", variant="overall_real_hsc", y_true=hsc_labels, probs=p_hsc, threshold=thresh))
                for sv, (si, sl) in ctrl_suites.items():
                    ps = _score_models(ckpts, si, temp)
                    rows.append(_compute_row(pipeline="Step 11 Ablation", condition=cond, seed=arm_name, dataset_type="controlled", variant=sv, y_true=sl, probs=ps, threshold=thresh))
            if blind_meta is not None:
                bm, b_imgs, conf_mask, gb_mask = blind_meta
                p_all = _score_models(ckpts, b_imgs, temp)
                pd.DataFrame({
                    "object_id": bm["object_id"], "tier": bm["tier"], "true_label": bm["label"],
                    "predicted_probability": p_all, "threshold": thresh, "predicted_label": (p_all >= thresh).astype(int),
                }).to_csv(blind_pred_dir / f"blind_eval_{cond}_{arm_name}.csv", index=False)
                rows.append(_compute_row(pipeline="Step 11 Ablation", condition=cond, seed=arm_name, dataset_type="blind_hsc_confirmed", variant="external_confident_plus_specz", y_true=bm["label"].values[conf_mask], probs=p_all[conf_mask], threshold=thresh))
                rows.append(_compute_row(pipeline="Step 11 Ablation", condition=cond, seed=arm_name, dataset_type="blind_hsc_grade_b", variant="exploratory_multipaper_grade_b", y_true=bm["label"].values[gb_mask], probs=p_all[gb_mask], threshold=thresh))

    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "step11_ablation_metrics.csv", index=False)
    odf = pd.DataFrame(oof_summary)
    odf.to_csv(OUT_DIR / "step11_grouped_oof_summary.csv", index=False)

    # Save concise visualization of ablation & blind confirmation
    if len(mdf):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        cond_order = [c for c in TRAIN_CONDITIONS if c in set(mdf["condition"])]
        x = np.arange(len(cond_order))
        width = 0.25
        for ax, (dtype, var, metric, ttl) in zip(axes, [
            ("controlled", "sie_contrast_5x", "roc_auc", "Controlled 5x Contrast AUC"),
            ("blind_hsc_confirmed" if blind_conf_data is not None else "real_hsc_diag_271", "external_confident_plus_specz" if blind_conf_data is not None else "overall_real_hsc", "roc_auc", "Blind Untouched HSC (N=551) AUC" if blind_conf_data is not None else "Diagnostic HSC AUC"),
            ("blind_hsc_confirmed" if blind_conf_data is not None else "real_hsc_diag_271", "external_confident_plus_specz" if blind_conf_data is not None else "overall_real_hsc", "recall", "Blind Untouched HSC (N=551) Recall" if blind_conf_data is not None else "Diagnostic HSC Recall"),
        ]):
            for idx_a, (arm_k, arm_lbl, col) in enumerate([
                ("zs_v3", "Zero-Shot", "#8b9d96"),
                ("dev115_v3_grouped", "Dev-115", "#2d6a4f"),
                ("dev_bal_pureA_v3_grouped", "Dev-Bal PureA", "#0f3d26"),
            ]):
                vals = [
                    float(mdf[(mdf["condition"] == c) & (mdf["seed"] == arm_k) & (mdf["dataset_type"] == dtype) & (mdf["variant"] == var)][metric].iloc[0])
                    if len(mdf[(mdf["condition"] == c) & (mdf["seed"] == arm_k) & (mdf["dataset_type"] == dtype) & (mdf["variant"] == var)]) else np.nan
                    for c in cond_order
                ]
                ax.bar(x + (idx_a - 1) * width, vals, width=width, label=arm_lbl, color=col)
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_randomization", "").replace("without_", "w/o ") for c in cond_order], rotation=22, ha="right", fontsize=8.5)
            ax.set_ylim(0.3, 1.05)
            ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        axes[0].legend(fontsize=8.5)
        fig.suptitle("Step 11 Matched Augmentation Ablation & Fresh Blind HSC Confirmation", fontweight="bold")
        fig.savefig(OUT_DIR / "step11_ablation_and_blind_confirmation.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    md = [
        "# Step 11 Matched Augmentation Ablation & Grouped Development CV",
        "",
        "## 1. Grouped Development Fold OOF Summary (Curated HSC-Wide 120\" Spatial Clustering)",
        _df_to_markdown(odf) if len(odf) else "_No completed runs yet._",
        "",
        "## 2. Controlled SIE Stress Suites (`sie_reference`, `sie_blur_stress`, `sie_noise_stress`, `sie_contrast_5x`)",
        _df_to_markdown(mdf[(mdf["dataset_type"] == "controlled") & (mdf["variant"].str.startswith("sie_"))][["condition", "seed", "variant", "recall", "fpr", "roc_auc"]]) if len(mdf) else "",
        "",
        "## 3. Diagnostic Real HSC (`N = 271`)",
        _df_to_markdown(mdf[mdf["dataset_type"] == "real_hsc_diag_271"][["condition", "seed", "recall", "fpr", "roc_auc", "threshold"]]) if len(mdf) else "",
    ]
    if blind_conf_data is not None:
        md.extend([
            "",
            "## 4. Untouched Blind HSC Confirmation (`Confirmed External + Spec-Z`)",
            _df_to_markdown(mdf[mdf["dataset_type"] == "blind_hsc_confirmed"][["condition", "seed", "recall", "fpr", "roc_auc", "average_precision"]]),
            "",
            "## 5. Blind Grade B Candidate Agreement (Exploratory Tier)",
            _df_to_markdown(mdf[mdf["dataset_type"] == "blind_hsc_grade_b"][["condition", "seed", "recall", "fpr", "roc_auc", "average_precision"]]),
        ])
    (OUT_DIR / "STEP11_ABLATION_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[Step 11 Ablation] Saved summary -> {OUT_DIR / 'STEP11_ABLATION_SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
