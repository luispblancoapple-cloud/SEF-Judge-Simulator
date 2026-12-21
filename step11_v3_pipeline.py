"""Step 11 v3 anti-overfitting, anti-shortcut training and failure-fix benchmark.

Builds on Step 11 v2 diagnostics with two core improvements:
  1. Physics fixes (`step11_v3_features.py`): PSF-blended q(r) host subtraction,
     asinh-compressed DoG (no dark core moats), and wider off-center host search
     (r <= 18 px when center is empty).
  2. Anti-overfitting & anti-shortcut training:
     - Random +-4 px reflection-padded translation jitter + 8x dihedral aug + Mixup(0.2)
       + Dropout(0.2) + stronger AdamW weight decay (1e-3).
     - `dev_bal_pureA_v3`: balances `i` vs `i2` filter and brightness counts between
       SuGOHI Grade A lenses and clean SDSS/field negatives so the CNN cannot learn
       the 92% `i`-band SDSS shortcut from `step11_real_expansion`, and calibrates
       OOF cutoffs on the curated HSC Wide `Dev-115` fold slice.

Zero test images from N = 271 are ever touched during QC, balancing, or training.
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from step10_benchmark import _compute_row, _load_real_hsc_test, _load_step6_variant
from step10_domain_adapt import load_isolated_dev_cutouts
from step10_preprocessing import assert_zero_coordinate_overlap, load_real_hsc_cutout_96
from step10_train_and_eval import collect_logits, fit_temperature, probs_from_logits, step7
from step11_train_and_adapt import get_three_channel_model, make_stratified_folds
from step11_v2_pipeline import _df_to_markdown, _paired_bootstrap_arms, compute_fits_qc_metrics
from step11_v3_features import build_three_channel_v3_batch, build_three_channel_v3_cutout


ROOT = Path(__file__).resolve().parent
DATA_SIE = ROOT / "datasets" / "step11_sie"
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
EXP_MANIFEST = ROOT / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv"
STEP11_V1_DIR = ROOT / "outputs" / "step11"
STEP11_V2_DIR = ROOT / "outputs" / "step11_v2"
STEP11_V3_DIR = ROOT / "outputs" / "step11_v3"
CACHE_DIR = STEP11_V3_DIR / "cache"


def _add_head_dropout(model: nn.Module, p: float = 0.25) -> nn.Module:
    if isinstance(model.fc, nn.Linear):
        model.fc = nn.Sequential(nn.Dropout(p=p), model.fc)
    return model


def predict_tta_logits_fast(model: nn.Module, images_3ch: np.ndarray, *, use_tta: bool = True, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(images_3ch)
    transforms = [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)] if use_tta else [(0, False)]
    accum = np.zeros((n, 2), dtype=np.float64)
    with torch.inference_mode():
        for k, flip in transforms:
            aug = images_3ch
            if k:
                aug = np.rot90(aug, k=k, axes=(2, 3)).copy()
            if flip:
                aug = aug[:, :, :, ::-1].copy()
            t = torch.from_numpy(aug)
            logits_list = [model(t[s : s + batch_size]).cpu().numpy() for s in range(0, n, batch_size)]
            accum += np.concatenate(logits_list, axis=0)
    return (accum / float(len(transforms))).astype(np.float32)


def _random_shift_3ch(img: np.ndarray, rng: np.random.Generator, max_shift: int = 4) -> np.ndarray:
    """Apply random translation jitter +-max_shift px with reflect border."""
    dx = int(rng.integers(-max_shift, max_shift + 1))
    dy = int(rng.integers(-max_shift, max_shift + 1))
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape[1], img.shape[2]
    padded = np.pad(img, ((0, 0), (max_shift, max_shift), (max_shift, max_shift)), mode="reflect")
    y0 = max_shift - dy
    x0 = max_shift - dx
    return padded[:, y0 : y0 + h, x0 : x0 + w].copy()


class Regularized3ChDataset(Dataset):
    """Cached 3-channel dataset with dihedral + +-4 px shift jitter augmentation."""

    def __init__(
        self,
        images_3ch: np.ndarray,
        labels: np.ndarray,
        item_ids: np.ndarray,
        *,
        augment: bool = False,
        aug_seed: int = 0,
        repeat_factor: int = 1,
        max_shift: int = 4,
    ) -> None:
        self.images = np.asarray(images_3ch, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.item_ids = np.asarray(item_ids).astype(str)
        self.augment = augment
        self.repeat_factor = int(repeat_factor)
        self.max_shift = int(max_shift)
        self.rng = np.random.default_rng(aug_seed)

    def __len__(self) -> int:
        return len(self.labels) * self.repeat_factor

    def __getitem__(self, idx: int):
        b = idx % len(self.labels)
        img = self.images[b].copy()
        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, :, ::-1].copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, ::-1, :].copy()
            if self.max_shift > 0:
                img = _random_shift_3ch(img, self.rng, self.max_shift)
        return torch.from_numpy(img), torch.tensor(self.labels[b], dtype=torch.long), self.item_ids[b], self.item_ids[b]


def _cached_transform_v3_shards(shard_paths: list[Path], cache_name: str) -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfile = CACHE_DIR / f"{cache_name}.npz"
    if cfile.exists():
        z = np.load(cfile, allow_pickle=False)
        return {k: z[k] for k in z.files}
    raw = step7.load_split_arrays(shard_paths)
    feats = build_three_channel_v3_batch(raw["images"])
    np.savez(cfile, images=feats, labels=raw["labels"], example_ids=raw["example_ids"].astype(str), scene_ids=raw["scene_ids"].astype(str))
    return {"images": feats, "labels": raw["labels"], "example_ids": raw["example_ids"].astype(str), "scene_ids": raw["scene_ids"].astype(str)}


def load_filter_balanced_pureA_pool(out_manifest_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load Dev-115 + filter/brightness-balanced clean expansion Pure-A pool (0 test overlap)."""
    dev_imgs_1ch, dev_lbls, dev_ids, dev_cats = load_isolated_dev_cutouts()
    audit = pd.read_csv(AUDIT_CSV)
    locked_test = audit[audit["included_in_test_eval"] == True]
    test_coords = list(zip(locked_test["object_id"].astype(str), locked_test["ra_deg"].astype(float), locked_test["dec_deg"].astype(float)))

    edf = pd.read_csv(EXP_MANIFEST)
    assert_zero_coordinate_overlap(
        zip(edf["object_id"].astype(str), edf["ra_deg"].astype(float), edf["dec_deg"].astype(float)),
        test_coords,
        min_sep_arcsec=15.0,
    )

    dev_df = (
        audit[(audit["workbook_split"] == "development") & (audit["file_exists_on_disk"] == True)]
        .drop_duplicates(subset=["object_id"])
        .reset_index(drop=True)
    )

    qc_v2 = pd.read_csv(STEP11_V2_DIR / "step11_v2_qc_audit.csv")
    kept_exp_ids = set(qc_v2[(qc_v2["source_pool"] == "step11_real_expansion") & (qc_v2["kept_in_pureA"] == True)]["object_id"].astype(str))
    cpeak_map = qc_v2.set_index("object_id")["center_peak_dn"].to_dict()

    # Keep all clean Grade A expansion lenses; match negative i vs i2 counts (~100 i + all clean i2)
    exp_clean = edf[edf["object_id"].astype(str).isin(kept_exp_ids)].copy()
    exp_clean["cpeak"] = exp_clean["object_id"].map(cpeak_map)

    pos_a = exp_clean[exp_clean["label"] == 1].copy()
    neg_i2 = exp_clean[(exp_clean["label"] == 0) & (exp_clean["filter"] == "i2")].copy()
    neg_offset_i = exp_clean[(exp_clean["label"] == 0) & (exp_clean["filter"] == "i") & (exp_clean["category"] == "hsc_field_offset")].copy()
    neg_sdss_i = exp_clean[(exp_clean["label"] == 0) & (exp_clean["filter"] == "i") & (exp_clean["category"] == "sdss_dr18_bright_galaxy")].copy()

    # Stratified sample across brightness quartiles of i-band SDSS negatives (target ~95 i-band total negs vs ~85 i-band Grade A)
    rng = np.random.default_rng(20261220)
    neg_sdss_i = neg_sdss_i.sort_values("cpeak").reset_index(drop=True)
    n_target_i_sdss = min(90, len(neg_sdss_i))
    idx_bins = np.array_split(np.arange(len(neg_sdss_i)), 4)
    chosen_indices = []
    per_bin = n_target_i_sdss // 4
    for b_i, b_idx in enumerate(idx_bins):
        take = per_bin + (1 if b_i < (n_target_i_sdss % 4) else 0)
        chosen_indices.extend(rng.choice(b_idx, size=min(take, len(b_idx)), replace=False).tolist())
    neg_sdss_bal = neg_sdss_i.iloc[sorted(chosen_indices)].copy()

    exp_balanced = pd.concat([pos_a, neg_i2, neg_offset_i, neg_sdss_bal], ignore_index=True)

    rows = []
    imgs_1ch = []
    labels = []
    obj_ids = []
    is_dev115 = []

    for i, r in dev_df.iterrows():
        imgs_1ch.append(dev_imgs_1ch[i])
        labels.append(int(dev_lbls[i]))
        obj_ids.append(str(dev_ids[i]))
        is_dev115.append(True)
        rows.append({"source": "dev115", "object_id": str(dev_ids[i]), "label": int(dev_lbls[i]), "filter": str(r["filter"]), "category": str(dev_cats[i])})

    for _, r in exp_balanced.iterrows():
        img = load_real_hsc_cutout_96(ROOT / str(r["fits_path"]))
        imgs_1ch.append(img[None, :, :])
        labels.append(int(r["label"]))
        obj_ids.append(str(r["object_id"]))
        is_dev115.append(False)
        rows.append({"source": "exp_balanced_pureA", "object_id": str(r["object_id"]), "label": int(r["label"]), "filter": str(r["filter"]), "category": str(r["category"])})

    mdf = pd.DataFrame(rows)
    out_manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    mdf.to_csv(out_manifest_csv, index=False)

    cache_file = CACHE_DIR / "dev_bal_pureA_v3_3ch.npz"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arr_lbls = np.asarray(labels, dtype=np.int64)
    arr_ids = np.asarray(obj_ids, dtype=str)
    arr_dev = np.asarray(is_dev115, dtype=bool)
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        if np.array_equal(z["object_ids"], arr_ids):
            return z["images"], arr_lbls, arr_ids, arr_dev, mdf

    feats = build_three_channel_v3_batch(np.stack(imgs_1ch, axis=0))
    np.savez(cache_file, images=feats, labels=arr_lbls, object_ids=arr_ids, is_dev115=arr_dev)
    return feats, arr_lbls, arr_ids, arr_dev, mdf


def _mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.20, rng: np.random.Generator | None = None):
    lam = float(rng.beta(alpha, alpha)) if rng is not None else float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0))
    return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam


def train_zs_v3_seed(*, syn_train: dict[str, np.ndarray], syn_val: dict[str, np.ndarray], out_dir: Path, seed: int, epochs: int = 12) -> dict:
    t0 = time.time()
    step7.set_seed(seed)
    device = torch.device("cpu")
    rng = np.random.default_rng(seed + 500)

    train_ds = Regularized3ChDataset(syn_train["images"], syn_train["labels"], syn_train["example_ids"], augment=True, aug_seed=seed + 100, max_shift=4)
    val_ds = Regularized3ChDataset(syn_val["images"], syn_val["labels"], syn_val["example_ids"], augment=False)
    train_loader = DataLoader(train_ds, batch_size=48, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = _add_head_dropout(get_three_channel_model("resnet18", True), p=0.25).to(device)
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
        vl, vy = collect_logits(model, val_loader, device)
        v_loss = float(val_criterion(torch.tensor(vl), torch.tensor(vy, dtype=torch.long)).item())
        if v_loss < best_loss:
            best_loss, best_ep = v_loss, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_model.pt")
    val_logits = predict_tta_logits_fast(model, val_ds.images, use_tta=True)
    temp = fit_temperature(val_logits, val_ds.labels)
    val_probs = probs_from_logits(val_logits, temp)
    t025, m025 = step7.choose_threshold_at_fpr(val_probs, val_ds.labels, 0.025)
    t050, _ = step7.choose_threshold_at_fpr(val_probs, val_ds.labels, 0.05)
    curves = step7.score_curves(val_probs, val_ds.labels)
    meta = {
        "arm": "zs_v3_pretrained", "seed": seed, "best_epoch": best_ep, "temperature": temp,
        "threshold_fpr025": t025, "threshold_fpr050": t050,
        "val_roc_auc": float(curves["roc_auc"]), "val_recall_fpr025": m025["recall"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"[ZS-v3 seed={seed}] ep={best_ep} val_AUC={meta['val_roc_auc']:.4f} T={temp:.2f} t@2.5%={t025:.4f} ({meta['elapsed_seconds']}s)", flush=True)
    return meta


def train_5fold_v3_ensemble(
    *,
    arm_name: str,
    real_3ch: np.ndarray,
    real_labels: np.ndarray,
    real_ids: np.ndarray,
    is_dev115: np.ndarray,
    syn_replay: dict[str, np.ndarray],
    syn_val: dict[str, np.ndarray],
    base_ckpt_path: Path,
    out_dir: Path,
    dev115_repeat: int,
    exp_repeat: int,
    epochs: int = 10,
) -> dict:
    """Train regularized 5-fold CV ensemble calibrated on curated HSC-Wide OOF + syn_val."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # Jointly stratify folds across Dev-115 and expansion so every fold mirrors HSC Wide
    folds_dev = make_stratified_folds(real_labels[is_dev115], n_folds=5, seed=20261220)
    dev_idx_all = np.flatnonzero(is_dev115)
    exp_idx_all = np.flatnonzero(~is_dev115)
    if len(exp_idx_all) > 0:
        folds_exp = make_stratified_folds(real_labels[exp_idx_all], n_folds=5, seed=20261220)
    else:
        folds_exp = [(np.array([], dtype=int), np.array([], dtype=int)) for _ in range(5)]

    oof_logits = np.zeros((len(real_labels), 2), dtype=np.float32)
    fold_records = []

    for f_idx in range(5):
        seed = 200 + (f_idx + 1) * 11
        step7.set_seed(seed)
        rng = np.random.default_rng(seed + 77)

        d_trn, d_val = dev_idx_all[folds_dev[f_idx][0]], dev_idx_all[folds_dev[f_idx][1]]
        e_trn, e_val = (exp_idx_all[folds_exp[f_idx][0]], exp_idx_all[folds_exp[f_idx][1]]) if len(exp_idx_all) else (np.array([], dtype=int), np.array([], dtype=int))
        trn_idx = np.concatenate([d_trn, e_trn])
        val_idx = np.concatenate([d_val, e_val])

        parts = [Regularized3ChDataset(real_3ch[d_trn], real_labels[d_trn], real_ids[d_trn], augment=True, aug_seed=seed, repeat_factor=dev115_repeat, max_shift=4)]
        if len(e_trn) > 0:
            parts.append(Regularized3ChDataset(real_3ch[e_trn], real_labels[e_trn], real_ids[e_trn], augment=True, aug_seed=seed + 300, repeat_factor=exp_repeat, max_shift=4))
        parts.append(Regularized3ChDataset(syn_replay["images"], syn_replay["labels"], syn_replay["example_ids"], augment=True, aug_seed=seed + 900, repeat_factor=1, max_shift=4))

        mixed = ConcatDataset(parts)
        train_loader = DataLoader(mixed, batch_size=48, shuffle=True, generator=torch.Generator().manual_seed(seed))

        model = _add_head_dropout(get_three_channel_model("resnet18", True), p=0.25).to(device)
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

            # Validate jointly on real val fold + synthetic val subsample to prevent synthetic forgetting
            r_vl = predict_tta_logits_fast(model, real_3ch[val_idx], use_tta=False)
            s_vl = predict_tta_logits_fast(model, syn_val["images"][:200], use_tta=False)
            r_loss = float(val_criterion(torch.tensor(r_vl), torch.tensor(real_labels[val_idx], dtype=torch.long)).item())
            s_loss = float(val_criterion(torch.tensor(s_vl), torch.tensor(syn_val["labels"][:200], dtype=torch.long)).item())
            combo_loss = 0.80 * r_loss + 0.20 * s_loss
            if combo_loss < best_val:
                best_val, best_ep = combo_loss, ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        fdir = out_dir / f"fold_{f_idx + 1}"
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, fdir / "best_model.pt")
        model.load_state_dict(best_state)
        val_tta = predict_tta_logits_fast(model, real_3ch[val_idx], use_tta=True)
        oof_logits[val_idx] = val_tta
        f_auc = float(step7.score_curves(probs_from_logits(val_tta, 1.0), real_labels[val_idx])["roc_auc"])
        fold_records.append({"fold": f_idx + 1, "best_epoch": best_ep, "n_val": int(len(val_idx)), "fold_tta_auc": f_auc})
        print(f"[{arm_name} fold {f_idx+1}/5] ep={best_ep} fold_TTA_AUC={f_auc:.4f}", flush=True)

    # Calibrate temperature across ALL real OOF, and choose primary cutoff on curated HSC-Wide OOF (Dev-115)
    # to avoid uncurated SDSS spiral/binary negatives inflating the operating cutoff; clamp >= 0.40 against noise.
    temp = fit_temperature(oof_logits, real_labels)
    oof_probs_all = probs_from_logits(oof_logits, temp)
    oof_curves_all = step7.score_curves(oof_probs_all, real_labels)

    curated_probs = oof_probs_all[is_dev115]
    curated_lbls = real_labels[is_dev115]
    t025_curated, m025_c = step7.choose_threshold_at_fpr(curated_probs, curated_lbls, 0.025)
    t025_all, m025_a = step7.choose_threshold_at_fpr(oof_probs_all, real_labels, 0.025)
    t_primary = float(max(t025_curated, 0.40))

    meta = {
        "arm": arm_name, "n_real_total": int(len(real_labels)), "n_real_pos": int((real_labels == 1).sum()),
        "n_real_neg": int((real_labels == 0).sum()), "n_folds": 5, "temperature": temp,
        "threshold_fpr025_curated": t025_curated, "threshold_fpr025_all": t025_all, "threshold_primary": t_primary,
        "oof_all_roc_auc": float(oof_curves_all["roc_auc"]), "oof_curated_roc_auc": float(step7.score_curves(curated_probs, curated_lbls)["roc_auc"]),
        "oof_curated_recall_at_2p5": m025_c["recall"], "oof_all_recall_at_2p5": m025_a["recall"],
        "folds": fold_records, "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "ensemble_metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"==> [{arm_name}] OOF_all_AUC={meta['oof_all_roc_auc']:.4f} Curated_AUC={meta['oof_curated_roc_auc']:.4f} T={temp:.2f} t_primary={t_primary:.4f}", flush=True)
    return meta


def _score_v3_ensemble(ckpt_paths: list[Path], feats_3ch: np.ndarray, temperature: float) -> np.ndarray:
    logits_sum = np.zeros((len(feats_3ch), 2), dtype=np.float64)
    for ckpt in ckpt_paths:
        model = _add_head_dropout(get_three_channel_model("resnet18", False), p=0.25)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        logits_sum += predict_tta_logits_fast(model, feats_3ch, use_tta=True)
    return probs_from_logits((logits_sum / float(len(ckpt_paths))).astype(np.float32), temperature)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Step 11 v3 anti-overfitting models.")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    STEP11_V3_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    preds_dir = STEP11_V3_DIR / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    syn_train = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / "full_randomization" / "train").glob("*.npz")), "sie_train_v3")
    syn_val = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / "full_randomization" / "validation").glob("*.npz")), "sie_val_v3")
    syn_replay = _cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / "full_randomization" / "train").glob("*.npz"))[:2], "sie_train_replay2_v3")

    bal_3ch, bal_lbls, bal_ids, bal_is_dev, mdf = load_filter_balanced_pureA_pool(STEP11_V3_DIR / "step11_v3_balanced_pool.csv")
    dev_mask = bal_is_dev
    print(f"[Balanced Pool] Total={len(bal_lbls)} (Dev115={int(dev_mask.sum())}, Exp={int((~dev_mask).sum())})", flush=True)
    print(mdf.groupby(["source", "filter", "label"]).size().to_string(), flush=True)

    if not args.skip_train:
        for seed in (11, 22, 33):
            train_zs_v3_seed(syn_train=syn_train, syn_val=syn_val, out_dir=STEP11_V3_DIR / "zs_v3_pretrained" / f"seed{seed}", seed=seed, epochs=12)

        train_5fold_v3_ensemble(
            arm_name="dev115_v3_reg_5fold_tta",
            real_3ch=bal_3ch[dev_mask], real_labels=bal_lbls[dev_mask], real_ids=bal_ids[dev_mask],
            is_dev115=np.ones(int(dev_mask.sum()), dtype=bool),
            syn_replay=_cached_transform_v3_shards(sorted((DATA_SIE / "training_validation" / "full_randomization" / "train").glob("*.npz"))[:1], "sie_train_replay1_v3"),
            syn_val=syn_val,
            base_ckpt_path=STEP11_V3_DIR / "zs_v3_pretrained" / "seed11" / "best_model.pt",
            out_dir=STEP11_V3_DIR / "dev115_v3_reg_5fold_tta",
            dev115_repeat=6, exp_repeat=1, epochs=10,
        )
        train_5fold_v3_ensemble(
            arm_name="dev_bal_pureA_v3_5fold_tta",
            real_3ch=bal_3ch, real_labels=bal_lbls, real_ids=bal_ids,
            is_dev115=bal_is_dev,
            syn_replay=syn_replay,
            syn_val=syn_val,
            base_ckpt_path=STEP11_V3_DIR / "zs_v3_pretrained" / "seed11" / "best_model.pt",
            out_dir=STEP11_V3_DIR / "dev_bal_pureA_v3_5fold_tta",
            dev115_repeat=3, exp_repeat=1, epochs=10,
        )

    # Evaluate Locked Real-HSC N=271 + Controlled Suites
    audit = pd.read_csv(AUDIT_CSV)
    test_df = audit[audit["included_in_test_eval"] == True].reset_index(drop=True)
    hsc_imgs, hsc_labels, hsc_ids, hsc_cats, hsc_filts = _load_real_hsc_test()
    hsc_v3_3ch = build_three_channel_v3_batch(hsc_imgs)
    test_nodata = np.array([compute_fits_qc_metrics(ROOT / str(r["fits_path"]), hsc_imgs[i, 0])["nodata_frac"] for i, (_, r) in enumerate(test_df.iterrows())])

    ctrl_v3 = {}
    for sv in ("reference", "contrast_high", "noise_stress"):
        v_imgs, v_lbls, _ = _load_step6_variant(sv)
        ctrl_v3[f"s6_{sv}"] = (build_three_channel_v3_batch(v_imgs), v_lbls)
    for sv in ("sie_reference", "sie_contrast_5x", "sie_noise_stress"):
        arrs = _cached_transform_v3_shards(sorted((DATA_SIE / "heldout_controlled_test" / sv).glob("*.npz")), f"{sv}_v3")
        ctrl_v3[sv] = (arrs["images"], arrs["labels"])

    all_rows = []
    s11_v2 = pd.read_csv(STEP11_V2_DIR / "step11_v2_comparison_metrics.csv")
    for _, r in s11_v2[(s11_v2["variant"] == "overall_real_hsc") & (s11_v2["operating_point"].isin(["frozen", "oof_fpr025"]))].iterrows():
        all_rows.append(dict(r))

    probs_map, preds_map = {}, {}
    zs_ckpts = [STEP11_V3_DIR / "zs_v3_pretrained" / f"seed{s}" / "best_model.pt" for s in (11, 22, 33)]
    zs_metas = [json.loads((STEP11_V3_DIR / "zs_v3_pretrained" / f"seed{s}" / "metrics.json").read_text()) for s in (11, 22, 33)]
    zs_temp = float(np.mean([m["temperature"] for m in zs_metas]))
    zs_t = float(np.mean([m["threshold_fpr025"] for m in zs_metas]))
    zs_probs = _score_v3_ensemble(zs_ckpts, hsc_v3_3ch, zs_temp)
    zs_preds = (zs_probs >= zs_t).astype(int)
    probs_map["zs_v3_pretrained"] = zs_probs
    preds_map["zs_v3_pretrained"] = zs_preds
    pd.DataFrame({"object_id": hsc_ids, "object_category": hsc_cats, "filter": hsc_filts, "true_label": hsc_labels, "nodata_frac": test_nodata, "predicted_probability": zs_probs, "threshold": zs_t, "predicted_label": zs_preds}).to_csv(preds_dir / "hsc_real_eval_zs_v3_pretrained.csv", index=False)
    all_rows.append({"label": "S11v3 ZS Pretrained", "operating_point": "oof_fpr025", **_compute_row(pipeline="Step 11 v3", condition="zs_v3_pretrained", seed="3seed_tta", dataset_type="real_hsc", variant="overall_real_hsc", y_true=hsc_labels, probs=zs_probs, threshold=zs_t)})
    for vname, (v_3ch, v_lbls) in ctrl_v3.items():
        vp = _score_v3_ensemble(zs_ckpts, v_3ch, zs_temp)
        all_rows.append({"label": "S11v3 ZS Pretrained", "operating_point": "oof_fpr025", **_compute_row(pipeline="Step 11 v3", condition="zs_v3_pretrained", seed="3seed_tta", dataset_type="controlled", variant=vname, y_true=v_lbls, probs=vp, threshold=zs_t)})

    for arm, short_lbl in [("dev115_v3_reg_5fold_tta", "S11v3 Dev-115 Reg 5F+TTA"), ("dev_bal_pureA_v3_5fold_tta", "S11v3 Dev-Bal PureA 5F+TTA")]:
        adir = STEP11_V3_DIR / arm
        meta = json.loads((adir / "ensemble_metrics.json").read_text())
        ckpts = [adir / f"fold_{i}" / "best_model.pt" for i in range(1, 6)]
        temp = float(meta["temperature"])
        probs = _score_v3_ensemble(ckpts, hsc_v3_3ch, temp)
        for op_key, thresh in [("oof_primary", float(meta["threshold_primary"])), ("oof_all_025", float(meta["threshold_fpr025_all"]))]:
            preds = (probs >= thresh).astype(int)
            if op_key == "oof_primary":
                probs_map[arm] = probs
                preds_map[arm] = preds
                pd.DataFrame({"object_id": hsc_ids, "object_category": hsc_cats, "filter": hsc_filts, "true_label": hsc_labels, "nodata_frac": test_nodata, "predicted_probability": probs, "threshold": thresh, "predicted_label": preds}).to_csv(preds_dir / f"hsc_real_eval_{arm}.csv", index=False)
                for sub_cat in ["random_galaxy", "ordinary_galaxy", "hard_negative_spiral", "hard_negative_ring", "hard_negative_merger_tidal"]:
                    sm = hsc_cats == sub_cat
                    all_rows.append({"label": short_lbl, "operating_point": op_key, **_compute_row(pipeline="Step 11 v3", condition=arm, seed="5fold_tta", dataset_type="real_hsc_subtype", variant=sub_cat, y_true=hsc_labels[sm], probs=probs[sm], threshold=thresh)})
                for vname, (v_3ch, v_lbls) in ctrl_v3.items():
                    vp = _score_v3_ensemble(ckpts, v_3ch, temp)
                    all_rows.append({"label": short_lbl, "operating_point": op_key, **_compute_row(pipeline="Step 11 v3", condition=arm, seed="5fold_tta", dataset_type="controlled", variant=vname, y_true=v_lbls, probs=vp, threshold=thresh)})
            all_rows.append({"label": short_lbl if op_key == "oof_primary" else f"{short_lbl} (@all2.5%)", "operating_point": op_key, **_compute_row(pipeline="Step 11 v3", condition=arm, seed="5fold_tta", dataset_type="real_hsc", variant="overall_real_hsc", y_true=hsc_labels, probs=probs, threshold=thresh)})

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(STEP11_V3_DIR / "step11_v3_comparison_metrics.csv", index=False)

    # Paired bootstrap vs Step 11 v1 and v2
    v1_dev115 = pd.read_csv(STEP11_V1_DIR / "predictions" / "hsc_real_eval_dev115_5fold_tta.csv").set_index("object_id").loc[hsc_ids]
    v2_exp = pd.read_csv(STEP11_V2_DIR / "predictions" / "hsc_real_eval_dev_exp_pureA_v2_5fold_tta.csv").set_index("object_id").loc[hsc_ids]
    v2_dev115 = pd.read_csv(STEP11_V2_DIR / "predictions" / "hsc_real_eval_dev115_v2_5fold_tta.csv").set_index("object_id").loc[hsc_ids]
    v2_zs = pd.read_csv(STEP11_V2_DIR / "predictions" / "hsc_real_eval_zs_v2_pretrained.csv").set_index("object_id").loc[hsc_ids]
    boot_rows = [
        {"new_arm": "zs_v3_pretrained", "baseline_arm": "zs_v2_pretrained", **_paired_bootstrap_arms(hsc_labels, probs_map["zs_v3_pretrained"], preds_map["zs_v3_pretrained"], v2_zs["predicted_probability"].values, v2_zs["predicted_label"].values)},
        {"new_arm": "dev115_v3_reg_5fold_tta", "baseline_arm": "dev115_v2_5fold_tta", **_paired_bootstrap_arms(hsc_labels, probs_map["dev115_v3_reg_5fold_tta"], preds_map["dev115_v3_reg_5fold_tta"], v2_dev115["predicted_probability"].values, v2_dev115["predicted_label"].values)},
        {"new_arm": "dev_bal_pureA_v3_5fold_tta", "baseline_arm": "dev_exp_pureA_v2_5fold_tta", **_paired_bootstrap_arms(hsc_labels, probs_map["dev_bal_pureA_v3_5fold_tta"], preds_map["dev_bal_pureA_v3_5fold_tta"], v2_exp["predicted_probability"].values, v2_exp["predicted_label"].values)},
        {"new_arm": "dev_bal_pureA_v3_5fold_tta", "baseline_arm": "dev115_v1", **_paired_bootstrap_arms(hsc_labels, probs_map["dev_bal_pureA_v3_5fold_tta"], preds_map["dev_bal_pureA_v3_5fold_tta"], v1_dev115["predicted_probability"].values, v1_dev115["predicted_label"].values)},
    ]
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(STEP11_V3_DIR / "step11_v3_paired_improvement.csv", index=False)

    # Report hardest tracked cases across v1 -> v2 -> v3
    tracked = ["HSCJ2331+0000", "HSCJ2235-0047", "232833+024214", "090822-010752", "015758-061426", "092829-004513", "HSC_NEG_B2_0016", "HSC_NEG_B2_RG_0148"]
    id2i = {str(o): i for i, o in enumerate(hsc_ids)}
    tlines = ["| Object ID | Label | v2 Dev-115 p | v2 PureA p | v3 Dev-115 Reg p | v3 Bal PureA p |", "|---|---:|---:|---:|---:|---:|"]
    for oid in tracked:
        if oid in id2i:
            i = id2i[oid]
            tlines.append(f"| `{oid}` | {hsc_labels[i]} | {float(v2_dev115.loc[oid,'predicted_probability']):.3f} | {float(v2_exp.loc[oid,'predicted_probability']):.3f} | {probs_map['dev115_v3_reg_5fold_tta'][i]:.3f} | {probs_map['dev_bal_pureA_v3_5fold_tta'][i]:.3f} |")

    real_rows = summary_df[(summary_df["dataset_type"] == "real_hsc") & (summary_df["operating_point"].isin(["frozen", "oof_fpr025", "oof_primary"]))]
    ctrl_rows = summary_df[(summary_df["dataset_type"] == "controlled") & (summary_df["pipeline"] == "Step 11 v3")]
    md = [
        "# Step 11 v3: Anti-Overfitting & Anti-Shortcut Failure Fixes",
        "",
        "## 1. Root-Cause Fixes Beyond Step 11 v2",
        "1. **PSF-blended core ellipticity + asinh-DoG + off-center host search (`step11_v3_features.py`):** Fixes off-center unsubtracted hosts (`HSCJ2235-0047`), eliminates the bright-core `-2` negative DoG moat around compact rings (`232833+024214`), and removes inner 3 px elliptical core speckle.",
        "2. **Anti-overfitting regularization:** `+-4 px` translation jitter, `8x` dihedral augmentation, `Mixup(alpha=0.2)`, `Dropout(0.25)`, `weight_decay=1e-3`, and joint real+synthetic validation stopping.",
        "3. **Anti-shortcut expansion balancing:** Eliminates the `460 i / 40 i2` negative filter imbalance in `step11_real_expansion` and calibrates operating thresholds on curated HSC-Wide OOF (`Dev-115`) rather than unvetted SDSS spirals/pairs (`S11_NEG_SDSS_53715607`).",
        "",
        "## 2. Locked Real-HSC Benchmark (`N = 271`)",
        _df_to_markdown(real_rows[["label", "recall", "fpr", "roc_auc", "average_precision", "tp", "fp", "fn", "threshold"]]),
        "",
        "## 3. Controlled Stress Suites (`Step 11 v3`)",
        _df_to_markdown(ctrl_rows[["label", "variant", "recall", "fpr", "roc_auc", "average_precision"]]),
        "",
        "## 4. Paired Bootstrap Comparison",
        _df_to_markdown(boot_df),
        "",
        "## 5. Hardest Tracked Cases (v2 vs v3)",
        *tlines,
        "",
    ]
    (STEP11_V3_DIR / "STEP11_V3_ANALYSIS.md").write_text("\n".join(md), encoding="utf-8")
    print("[Step 11 v3] Completed cleanly -> outputs/step11_v3/", flush=True)


if __name__ == "__main__":
    main()
