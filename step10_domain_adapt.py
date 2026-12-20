"""Step 10 zero-leakage development-only domain adaptation arm.

Fine-tunes Step 10 zero-shot `full_randomization` checkpoints using ONLY the
115 strictly isolated development cutouts (45 real HSC lenses + 70 real HSC
non-lenses in SEF/05 Data/FITS/development cutouts/) mixed with synthetic
full_randomization replay batches.

Strict verification asserts zero object_id or < 3 arcsec sky overlap against
all 271 real-HSC test evaluation cutouts before loading a single tensor.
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

from step10_preprocessing import (
    assert_zero_coordinate_overlap,
    load_real_hsc_cutout_96,
    normalize_batch_asinh,
)
from step10_train_and_eval import (
    AsinhLensDataset,
    collect_logits,
    fit_temperature,
    probs_from_logits,
    step7,
)


ROOT = Path(__file__).resolve().parent
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"


class RealDevCutoutDataset(Dataset):
    """Normalized real HSC development cutout dataset with optional dihedral aug."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        object_ids: np.ndarray,
        *,
        augment: bool = False,
        aug_seed: int = 0,
        repeat_factor: int = 1,
    ) -> None:
        self.images = normalize_batch_asinh(images)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.object_ids = np.asarray(object_ids).astype(str)
        self.augment = augment
        self.repeat_factor = int(repeat_factor)
        self.rng = np.random.default_rng(aug_seed)

    def __len__(self) -> int:
        return len(self.labels) * self.repeat_factor

    def __getitem__(self, idx: int):
        base_idx = idx % len(self.labels)
        img = self.images[base_idx].copy()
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
            torch.tensor(self.labels[base_idx], dtype=torch.long),
            self.object_ids[base_idx],
            self.object_ids[base_idx],
        )


def load_isolated_dev_cutouts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    audit = pd.read_csv(AUDIT_CSV)
    dev_df = (
        audit[(audit["workbook_split"] == "development") & (audit["file_exists_on_disk"] == True)]
        .drop_duplicates(subset=["object_id"])
        .reset_index(drop=True)
    )
    test_df = audit[audit["included_in_test_eval"] == True]

    assert_zero_coordinate_overlap(
        zip(dev_df["object_id"].astype(str), dev_df["ra_deg"].astype(float), dev_df["dec_deg"].astype(float)),
        zip(test_df["object_id"].astype(str), test_df["ra_deg"].astype(float), test_df["dec_deg"].astype(float)),
    )

    imgs = [load_real_hsc_cutout_96(ROOT / str(r["fits_path"])) for _, r in dev_df.iterrows()]
    labels = (dev_df["object_category"] == "lens").astype(np.int64).values
    obj_ids = dev_df["object_id"].astype(str).values
    cats = dev_df["object_category"].astype(str).values
    return np.stack(imgs)[:, None, :, :], labels, obj_ids, cats


def adapt_seed(
    *,
    base_ckpt_dir: Path,
    data_dir: Path,
    seed: int,
    output_dir: Path,
    dev_images: np.ndarray,
    dev_labels: np.ndarray,
    dev_ids: np.ndarray,
    epochs: int = 12,
    target_fpr: float = 0.03,
) -> dict:
    t0 = time.time()
    step7.set_seed(seed)
    device = torch.device("cpu")

    # Deterministic stratified 80/20 split of the 115 dev cutouts per seed
    rng = np.random.default_rng(seed + 900)
    pos_idx = np.flatnonzero(dev_labels == 1)
    neg_idx = np.flatnonzero(dev_labels == 0)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos_val = max(8, int(round(0.20 * len(pos_idx))))
    n_neg_val = max(12, int(round(0.20 * len(neg_idx))))

    val_idx = np.concatenate([pos_idx[:n_pos_val], neg_idx[:n_neg_val]])
    trn_idx = np.concatenate([pos_idx[n_pos_val:], neg_idx[n_neg_val:]])

    real_train_ds = RealDevCutoutDataset(
        dev_images[trn_idx], dev_labels[trn_idx], dev_ids[trn_idx],
        augment=True, aug_seed=seed + 300, repeat_factor=8,
    )
    real_val_ds = RealDevCutoutDataset(
        dev_images[val_idx], dev_labels[val_idx], dev_ids[val_idx],
        augment=False, repeat_factor=1,
    )

    syn_train_shards = sorted((data_dir / "training_validation" / "full_randomization" / "train").glob("*.npz"))
    syn_val_shards = sorted((data_dir / "training_validation" / "full_randomization" / "validation").glob("*.npz"))
    syn_train_ds = AsinhLensDataset(syn_train_shards[:1], augment=True, aug_seed=seed + 400)
    syn_val_ds = AsinhLensDataset(syn_val_shards[:1], augment=False)

    mixed_train = ConcatDataset([real_train_ds, syn_train_ds])
    mixed_val = ConcatDataset([real_val_ds, syn_val_ds])

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(mixed_train, batch_size=32, shuffle=True, generator=g)
    real_val_loader = DataLoader(real_val_ds, batch_size=32, shuffle=False)
    mixed_val_loader = DataLoader(mixed_val, batch_size=64, shuffle=False)

    model = step7.get_model().to(device)
    model.load_state_dict(torch.load(base_ckpt_dir / "best_model.pt", map_location="cpu"))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=6e-5, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels, _, _ in train_loader:
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Select checkpoint on held-out real dev validation + synthetic validation loss
        r_logits, r_labels = collect_logits(model, real_val_loader, device)
        s_logits, s_labels = collect_logits(model, DataLoader(syn_val_ds, batch_size=64), device)
        r_loss = float(val_criterion(torch.tensor(r_logits), torch.tensor(r_labels, dtype=torch.long)).item())
        s_loss = float(val_criterion(torch.tensor(s_logits), torch.tensor(s_labels, dtype=torch.long)).item())
        combo_loss = 0.7 * r_loss + 0.3 * s_loss
        if combo_loss < best_val_loss:
            best_val_loss = combo_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, output_dir / "best_model.pt")

    m_logits, m_labels = collect_logits(model, mixed_val_loader, device)
    r_logits, r_labels = collect_logits(model, real_val_loader, device)
    temperature = fit_temperature(m_logits, m_labels)
    m_probs = probs_from_logits(m_logits, temperature)
    r_probs = probs_from_logits(r_logits, temperature)

    thresh_cal, cal_metrics = step7.choose_threshold_at_fpr(m_probs, m_labels, target_fpr)
    r_curves = step7.score_curves(r_probs, r_labels)

    meta = {
        "condition": "dev115_adapted",
        "seed": seed,
        "n_dev_train": int(len(trn_idx)),
        "n_dev_val": int(len(val_idx)),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "temperature": temperature,
        "selected_threshold": thresh_cal,
        "target_validation_fpr": target_fpr,
        "dev_val_roc_auc": float(r_curves["roc_auc"]),
        "mixed_val_recall": cal_metrics["recall"],
        "mixed_val_fpr": cal_metrics["false_positive_rate"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (output_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[dev115_adapted seed={seed}] epoch={best_epoch} dev_val_AUC={meta['dev_val_roc_auc']:.4f} "
        f"T={temperature:.2f} thresh={thresh_cal:.4f} ({meta['elapsed_seconds']}s)"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage Dev-115 domain adaptation.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "step10_calibrated")
    parser.add_argument("--zero-shot-root", type=Path, default=ROOT / "outputs" / "step10" / "zero_shot")
    parser.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "step10" / "dev115_adapted")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()

    dev_images, dev_labels, dev_ids, _ = load_isolated_dev_cutouts()
    print(f"Verified 0-leakage dev cutouts: N={len(dev_labels)} ({int(dev_labels.sum())} lenses, {int((dev_labels == 0).sum())} non-lenses)")

    results = []
    for seed in args.seeds:
        results.append(
            adapt_seed(
                base_ckpt_dir=args.zero_shot_root / f"full_randomization_seed{seed}",
                data_dir=args.data_dir,
                seed=seed,
                output_dir=args.out_root / f"dev115_adapted_seed{seed}",
                dev_images=dev_images,
                dev_labels=dev_labels,
                dev_ids=dev_ids,
                epochs=args.epochs,
            )
        )
    (args.out_root / "adaptation_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
