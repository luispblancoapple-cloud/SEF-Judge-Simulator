"""Step 10 training with sky-subtracted asinh preprocessing, label smoothing,
temperature scaling, and calibrated threshold selection on stressed validation.

Reuses ResNet-18 architecture and metric/threshold helpers from Step 7 without
modifying any Step 6-9 checkpoints or datasets.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from step10_preprocessing import normalize_batch_asinh


ROOT = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("step7c", ROOT / "step_7c_training-evaluation.py")
assert _SPEC is not None and _SPEC.loader is not None
step7 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = step7
_SPEC.loader.exec_module(step7)


class AsinhLensDataset(Dataset):
    """Dataset normalized per-cutout via sky-subtracted arcsinh(SNR / 3)."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        augment: bool = False,
        aug_seed: int = 0,
    ) -> None:
        raw = step7.load_split_arrays(shard_paths)
        self.images = normalize_batch_asinh(raw["images"])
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


def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, labels_all = [], []
    with torch.inference_mode():
        for images, labels, _, _ in loader:
            logits = model(images.to(device))
            logits_all.append(logits.cpu().numpy())
            labels_all.append(labels.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(labels_all, axis=0)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize positive scalar temperature T minimizing validation NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = optim.LBFGS([log_temp], lr=0.1, max_iter=60)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.25, max=10.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.clamp(torch.exp(log_temp.detach()), min=0.25, max=10.0).item())


def probs_from_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = torch.tensor(logits / float(temperature), dtype=torch.float32)
    return torch.softmax(scaled, dim=1)[:, 1].numpy()


def train_condition_seed(
    *,
    data_dir: Path,
    condition: str,
    seed: int,
    output_dir: Path,
    epochs: int = 12,
    target_fpr: float = 0.02,
) -> dict:
    t0 = time.time()
    step7.set_seed(seed)
    device = torch.device("cpu")

    train_shards = sorted((data_dir / "training_validation" / condition / "train").glob("*.npz"))
    val_shards = sorted((data_dir / "training_validation" / condition / "validation").glob("*.npz"))
    train_ds = AsinhLensDataset(train_shards, augment=True, aug_seed=seed + 100)
    val_ds = AsinhLensDataset(val_shards, augment=False)

    train_loader = step7.make_loader(train_ds, batch_size=32, shuffle=True, seed=seed, device=device)
    val_loader = step7.make_loader(val_ds, batch_size=64, shuffle=False, seed=seed, device=device)

    model = step7.get_model().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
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

        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_loss = float(
            val_criterion(torch.tensor(val_logits), torch.tensor(val_labels, dtype=torch.long)).item()
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, output_dir / "best_model.pt")

    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    val_probs = probs_from_logits(val_logits, temperature)
    val_curves = step7.score_curves(val_probs, val_labels)
    thresh_02, val_metrics_02 = step7.choose_threshold_at_fpr(val_probs, val_labels, target_fpr)
    thresh_05, _ = step7.choose_threshold_at_fpr(val_probs, val_labels, 0.05)

    meta = {
        "condition": condition,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "temperature": temperature,
        "selected_threshold": thresh_02,
        "selected_threshold_fpr05": thresh_05,
        "target_validation_fpr": target_fpr,
        "validation_roc_auc": float(val_curves["roc_auc"]),
        "validation_recall_at_threshold": val_metrics_02["recall"],
        "validation_fpr_at_threshold": val_metrics_02["false_positive_rate"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (output_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[{condition} seed={seed}] epoch={best_epoch} val_AUC={meta['validation_roc_auc']:.4f} "
        f"T={temperature:.2f} thresh(@2%FPR)={thresh_02:.4f} ({meta['elapsed_seconds']}s)"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Step 10 calibrated zero-shot models.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "step10_calibrated")
    parser.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "step10" / "zero_shot")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--conditions", nargs="+", default=["fixed", "full_randomization"])
    args = parser.parse_args()

    results = []
    for cond in args.conditions:
        for seed in args.seeds:
            results.append(
                train_condition_seed(
                    data_dir=args.data_dir,
                    condition=cond,
                    seed=seed,
                    output_dir=args.out_root / f"{cond}_seed{seed}",
                    epochs=args.epochs,
                )
            )
    (args.out_root / "training_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
