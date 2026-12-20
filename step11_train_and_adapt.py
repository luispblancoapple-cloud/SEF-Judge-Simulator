"""Step 11 training, 5-fold Dev OOF calibration, and 8x TTA inference helpers.

Trains and calibrates:
  1. Zero-Shot Step 11 (SIE+Shear 3-channel) - scratch vs ImageNet-pretrained.
  2. Dev-115 5-Fold CV + 8x TTA Ensemble (same 115 real cutouts as Step 10).
  3. Dev-Expanded 5-Fold CV + 8x TTA Ensemble (Dev-115 + disjoint SuGOHI/SDSS HSC).

Zero real-test cutouts from the locked N=271 evaluation set are ever touched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import models

from step10_domain_adapt import load_isolated_dev_cutouts
from step10_preprocessing import assert_zero_coordinate_overlap, load_real_hsc_cutout_96
from step10_train_and_eval import collect_logits, fit_temperature, probs_from_logits, step7
from step11_features import build_three_channel_batch


ROOT = Path(__file__).resolve().parent
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"


def get_three_channel_model(arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Build 3-channel ResNet-18 or ResNet-34 with 2 output logits."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    elif arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


class ThreeChannelDataset(Dataset):
    """Cached 3-channel [3, 96, 96] synthetic shard dataset with dihedral aug."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        augment: bool = False,
        aug_seed: int = 0,
    ) -> None:
        raw = step7.load_split_arrays(shard_paths)
        self.images = build_three_channel_batch(raw["images"])
        self.labels = raw["labels"]
        self.example_ids = raw["example_ids"]
        self.scene_ids = raw["scene_ids"]
        self.augment = augment
        self.rng = np.random.default_rng(aug_seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx].copy()
        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, :, ::-1].copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, ::-1, :].copy()
        return (
            torch.from_numpy(img),
            torch.tensor(self.labels[idx], dtype=torch.long),
            self.example_ids[idx],
            self.scene_ids[idx],
        )


class ThreeChannelRealDataset(Dataset):
    """3-channel real HSC cutout dataset with optional repeat & dihedral aug."""

    def __init__(
        self,
        images_3ch: np.ndarray,
        labels: np.ndarray,
        object_ids: np.ndarray,
        *,
        augment: bool = False,
        aug_seed: int = 0,
        repeat_factor: int = 1,
    ) -> None:
        self.images = np.asarray(images_3ch, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.object_ids = np.asarray(object_ids).astype(str)
        self.augment = augment
        self.repeat_factor = int(repeat_factor)
        self.rng = np.random.default_rng(aug_seed)

    def __len__(self) -> int:
        return len(self.labels) * self.repeat_factor

    def __getitem__(self, idx: int):
        base = idx % len(self.labels)
        img = self.images[base].copy()
        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, :, ::-1].copy()
            if bool(self.rng.integers(0, 2)):
                img = img[:, ::-1, :].copy()
        return (
            torch.from_numpy(img),
            torch.tensor(self.labels[base], dtype=torch.long),
            self.object_ids[base],
            self.object_ids[base],
        )


def predict_tta_logits(
    model: nn.Module,
    images_3ch: np.ndarray,
    *,
    batch_size: int = 64,
    use_tta: bool = True,
) -> np.ndarray:
    """Average logits across all 8 dihedral symmetries (4 rotations x 2 flips)."""
    model.eval()
    arr = np.asarray(images_3ch, dtype=np.float32)
    n = len(arr)
    transforms = (
        [(k, flip) for k in range(4) for flip in (False, True)]
        if use_tta
        else [(0, False)]
    )
    accum = np.zeros((n, 2), dtype=np.float64)
    with torch.inference_mode():
        for k, flip in transforms:
            aug = arr.copy()
            if k:
                aug = np.rot90(aug, k=k, axes=(2, 3)).copy()
            if flip:
                aug = aug[:, :, :, ::-1].copy()
            t = torch.from_numpy(aug)
            logits_list = [model(t[s : s + batch_size]).cpu().numpy() for s in range(0, n, batch_size)]
            accum += np.concatenate(logits_list, axis=0)
    return (accum / float(len(transforms))).astype(np.float32)


def make_stratified_folds(labels: np.ndarray, n_folds: int = 5, seed: int = 20261219) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold indices returning (train_idx, val_idx) tuples."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_bins = np.array_split(pos, n_folds)
    neg_bins = np.array_split(neg, n_folds)
    folds = []
    for f in range(n_folds):
        val_idx = np.concatenate([pos_bins[f], neg_bins[f]])
        trn_idx = np.concatenate([
            np.concatenate([pos_bins[j] for j in range(n_folds) if j != f]),
            np.concatenate([neg_bins[j] for j in range(n_folds) if j != f]),
        ])
        folds.append((trn_idx, val_idx))
    return folds


def train_zero_shot(
    *,
    data_dir: Path,
    out_dir: Path,
    arch: str,
    pretrained: bool,
    seed: int,
    epochs: int = 12,
) -> dict:
    t0 = time.time()
    step7.set_seed(seed)
    device = torch.device("cpu")

    train_shards = sorted((data_dir / "training_validation" / "full_randomization" / "train").glob("*.npz"))
    val_shards = sorted((data_dir / "training_validation" / "full_randomization" / "validation").glob("*.npz"))
    train_ds = ThreeChannelDataset(train_shards, augment=True, aug_seed=seed + 100)
    val_ds = ThreeChannelDataset(val_shards, augment=False)

    train_loader = step7.make_loader(train_ds, batch_size=32, shuffle=True, seed=seed, device=device)
    val_loader = step7.make_loader(val_ds, batch_size=64, shuffle=False, seed=seed, device=device)

    model = get_three_channel_model(arch=arch, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()
    lr = 1.5e-4 if pretrained else 2e-4
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for imgs, lbls, _, _ in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
        scheduler.step()
        vl, vy = collect_logits(model, val_loader, device)
        v_loss = float(val_criterion(torch.tensor(vl), torch.tensor(vy, dtype=torch.long)).item())
        if v_loss < best_loss:
            best_loss = v_loss
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_model.pt")

    val_logits = predict_tta_logits(model, val_ds.images, use_tta=True)
    temp = fit_temperature(val_logits, val_ds.labels)
    val_probs = probs_from_logits(val_logits, temp)
    t_025, m_025 = step7.choose_threshold_at_fpr(val_probs, val_ds.labels, 0.025)
    t_050, _ = step7.choose_threshold_at_fpr(val_probs, val_ds.labels, 0.05)
    curves = step7.score_curves(val_probs, val_ds.labels)

    meta = {
        "arm": "zero_shot",
        "arch": arch,
        "pretrained": pretrained,
        "seed": seed,
        "best_epoch": best_epoch,
        "temperature": temp,
        "threshold_fpr025": t_025,
        "threshold_fpr050": t_050,
        "val_roc_auc": float(curves["roc_auc"]),
        "val_recall_fpr025": m_025["recall"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"[ZS {arch} pre={pretrained} seed={seed}] ep={best_epoch} val_AUC={meta['val_roc_auc']:.4f} T={temp:.2f} t@2.5%={t_025:.4f} ({meta['elapsed_seconds']}s)", flush=True)
    return meta


def load_expanded_real_pool(include_grade_b: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Dev-115 + disjoint expanded real HSC cutouts with strict 0-overlap guard."""
    dev_imgs_1ch, dev_lbls, dev_ids, _ = load_isolated_dev_cutouts()
    exp_manifest = ROOT / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv"
    audit = pd.read_csv(AUDIT_CSV)
    locked_test = audit[audit["included_in_test_eval"] == True]
    test_coords = list(zip(locked_test["object_id"].astype(str), locked_test["ra_deg"].astype(float), locked_test["dec_deg"].astype(float)))

    if not exp_manifest.exists():
        raise FileNotFoundError(f"Expanded manifest missing: {exp_manifest}")
    edf = pd.read_csv(exp_manifest)
    if not include_grade_b:
        edf = edf[(edf["label"] == 0) | (edf["grade"] == "A")].reset_index(drop=True)

    assert_zero_coordinate_overlap(
        zip(edf["object_id"].astype(str), edf["ra_deg"].astype(float), edf["dec_deg"].astype(float)),
        test_coords,
        min_sep_arcsec=15.0,
    )
    exp_imgs = np.stack([load_real_hsc_cutout_96(ROOT / str(r["fits_path"])) for _, r in edf.iterrows()])[:, None, :, :]
    all_1ch = np.concatenate([dev_imgs_1ch, exp_imgs], axis=0)
    all_lbls = np.concatenate([dev_lbls, edf["label"].astype(np.int64).values], axis=0)
    all_ids = np.concatenate([dev_ids, edf["object_id"].astype(str).values], axis=0)
    return build_three_channel_batch(all_1ch), all_lbls, all_ids


def train_5fold_ensemble(
    *,
    arm_name: str,
    real_3ch: np.ndarray,
    real_labels: np.ndarray,
    real_ids: np.ndarray,
    data_dir: Path,
    base_ckpt_path: Path,
    out_dir: Path,
    arch: str = "resnet18",
    pretrained: bool = True,
    n_folds: int = 5,
    epochs: int = 10,
) -> dict:
    """Train 5-fold stratified CV ensemble + synthetic replay and pool OOF logits."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    syn_train_shards = sorted((data_dir / "training_validation" / "full_randomization" / "train").glob("*.npz"))
    syn_val_shards = sorted((data_dir / "training_validation" / "full_randomization" / "validation").glob("*.npz"))
    syn_train_ds = ThreeChannelDataset(syn_train_shards[:1], augment=True, aug_seed=1100)
    syn_val_ds = ThreeChannelDataset(syn_val_shards[:1], augment=False)

    folds = make_stratified_folds(real_labels, n_folds=n_folds, seed=20261219)
    oof_logits = np.zeros((len(real_labels), 2), dtype=np.float32)
    fold_records = []

    # Repeat small Dev-115 real train sets more so real/syn gradient ratio stays balanced
    repeat_factor = 8 if len(real_labels) <= 150 else 2

    for f_idx, (trn_idx, val_idx) in enumerate(folds, start=1):
        seed = 100 + f_idx * 11
        step7.set_seed(seed)
        r_train = ThreeChannelRealDataset(
            real_3ch[trn_idx], real_labels[trn_idx], real_ids[trn_idx],
            augment=True, aug_seed=seed, repeat_factor=repeat_factor,
        )
        mixed_train = ConcatDataset([r_train, syn_train_ds])
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(mixed_train, batch_size=32, shuffle=True, generator=g)

        model = get_three_channel_model(arch=arch, pretrained=pretrained).to(device)
        if base_ckpt_path.exists():
            model.load_state_dict(torch.load(base_ckpt_path, map_location="cpu"))

        # Class-balanced cross-entropy with label smoothing
        n_pos = int((real_labels[trn_idx] == 1).sum())
        n_neg = int((real_labels[trn_idx] == 0).sum())
        pos_w = float(np.clip(n_neg / max(n_pos, 1), 0.7, 2.0))
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, pos_w], dtype=torch.float32),
            label_smoothing=0.05,
        )
        val_criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=7e-5, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val = float("inf")
        best_state = None
        best_ep = 0
        for ep in range(1, epochs + 1):
            model.train()
            for imgs, lbls, _, _ in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(imgs), lbls)
                loss.backward()
                optimizer.step()
            scheduler.step()

            r_val_logits = predict_tta_logits(model, real_3ch[val_idx], use_tta=False)
            r_loss = float(val_criterion(torch.tensor(r_val_logits), torch.tensor(real_labels[val_idx], dtype=torch.long)).item())
            if r_loss < best_val:
                best_val = r_loss
                best_ep = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        fold_dir = out_dir / f"fold_{f_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, fold_dir / "best_model.pt")

        model.load_state_dict(best_state)
        val_tta_logits = predict_tta_logits(model, real_3ch[val_idx], use_tta=True)
        oof_logits[val_idx] = val_tta_logits
        f_probs = probs_from_logits(val_tta_logits, 1.0)
        f_auc = float(step7.score_curves(f_probs, real_labels[val_idx])["roc_auc"])
        fold_records.append({"fold": f_idx, "best_epoch": best_ep, "n_val": int(len(val_idx)), "fold_tta_auc": f_auc})
        print(f"[{arm_name} fold {f_idx}/{n_folds}] ep={best_ep} fold_TTA_AUC={f_auc:.4f}", flush=True)

    # Global OOF temperature and threshold calibration across ALL dev real images
    temp = fit_temperature(oof_logits, real_labels)
    oof_probs = probs_from_logits(oof_logits, temp)
    oof_curves = step7.score_curves(oof_probs, real_labels)
    t_025, m_025 = step7.choose_threshold_at_fpr(oof_probs, real_labels, 0.025)
    t_050, m_050 = step7.choose_threshold_at_fpr(oof_probs, real_labels, 0.05)

    meta = {
        "arm": arm_name,
        "arch": arch,
        "pretrained": pretrained,
        "n_real_total": int(len(real_labels)),
        "n_real_pos": int((real_labels == 1).sum()),
        "n_real_neg": int((real_labels == 0).sum()),
        "n_folds": n_folds,
        "temperature": temp,
        "threshold_fpr025": t_025,
        "threshold_fpr050": t_050,
        "oof_roc_auc": float(oof_curves["roc_auc"]),
        "oof_ap": float(oof_curves["average_precision"]),
        "oof_recall_fpr025": m_025["recall"],
        "oof_fpr_fpr025": m_025["false_positive_rate"],
        "oof_recall_fpr050": m_050["recall"],
        "oof_fpr_fpr050": m_050["false_positive_rate"],
        "folds": fold_records,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "ensemble_metrics.json").write_text(json.dumps(meta, indent=2))
    print(
        f"==> [{arm_name}] OOF_AUC={meta['oof_roc_auc']:.4f} T={temp:.2f} "
        f"@2.5%FPR: Rec={meta['oof_recall_fpr025']:.3f} (t={t_025:.4f}) | "
        f"@5%FPR: Rec={meta['oof_recall_fpr050']:.3f} (t={t_050:.4f})",
        flush=True,
    )
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Train Step 11 Zero-Shot & 5-Fold TTA ensembles.")
    p.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "step11_sie")
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "step11")
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument("--epochs-zs", type=int, default=12)
    p.add_argument("--epochs-cv", type=int, default=10)
    p.add_argument("--stage", default="all", choices=["all", "zs_and_dev115", "dev_expanded"])
    args = p.parse_args()

    if args.stage in ("all", "zs_and_dev115"):
        # 1. Zero-Shot SIE+Shear runs (scratch + pretrained across seeds 11, 22, 33)
        for pre in (False, True):
            tag = "zs_pretrained" if pre else "zs_scratch"
            for seed in (11, 22, 33):
                train_zero_shot(
                    data_dir=args.data_dir,
                    out_dir=args.out_root / tag / f"seed{seed}",
                    arch=args.arch,
                    pretrained=pre,
                    seed=seed,
                    epochs=args.epochs_zs,
                )

        base_ckpt = args.out_root / "zs_pretrained" / "seed11" / "best_model.pt"

        # 2. Dev-115 5-Fold TTA Ensemble (same 115 real cutouts as Step 10)
        d115_1ch, d115_lbls, d115_ids, _ = load_isolated_dev_cutouts()
        train_5fold_ensemble(
            arm_name="dev115_5fold_tta",
            real_3ch=build_three_channel_batch(d115_1ch),
            real_labels=d115_lbls,
            real_ids=d115_ids,
            data_dir=args.data_dir,
            base_ckpt_path=base_ckpt,
            out_dir=args.out_root / "dev115_5fold_tta",
            arch=args.arch,
            pretrained=True,
            epochs=args.epochs_cv,
        )

    if args.stage in ("all", "dev_expanded"):
        base_ckpt = args.out_root / "zs_pretrained" / "seed11" / "best_model.pt"
        # 3. Dev-Expanded 5-Fold TTA Ensemble (Dev-115 + expanded real HSC pool)
        exp_3ch, exp_lbls, exp_ids = load_expanded_real_pool(include_grade_b=True)
        train_5fold_ensemble(
            arm_name="dev_expanded_5fold_tta",
            real_3ch=exp_3ch,
            real_labels=exp_lbls,
            real_ids=exp_ids,
            data_dir=args.data_dir,
            base_ckpt_path=base_ckpt,
            out_dir=args.out_root / "dev_expanded_5fold_tta",
            arch=args.arch,
            pretrained=True,
            epochs=args.epochs_cv,
        )


if __name__ == "__main__":
    main()
