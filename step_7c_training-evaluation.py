"""Step 7 training, validation-threshold selection, and held-out evaluation.

Run from the repository root, for example:

    .venv/bin/python step_7c_training-evaluation.py \
        --condition fixed --seed 11 --output-dir outputs/step7/fixed_seed11

The output directory is created only if it does not already exist. This avoids
silently replacing a previous run. The script uses the train split alone to
estimate image normalization statistics and uses validation data alone to
select the operating threshold. Held-out controlled-test labels do not affect
training, checkpoint selection, or threshold selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sef-matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset


CONDITIONS = (
    "fixed",
    "full_randomization",
    "without_blur_randomization",
    "without_noise_randomization",
    "without_contrast_randomization",
)
TEST_VARIANTS = (
    "reference",
    "blur_stress",
    "noise_stress",
    "contrast_low",
    "contrast_high",
)


@dataclass(frozen=True)
class TrainingConfig:
    architecture: str = "torchvision ResNet-18; one input channel; two logits"
    optimizer: str = "Adam"
    loss_function: str = "CrossEntropyLoss"
    learning_rate: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 10
    weight_decay: float = 1e-4
    checkpoint_selection: str = "minimum validation cross-entropy loss"
    target_validation_fpr: float = 0.05
    dataloader_workers: int = 0


class LensDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str, str]]):
    """Concatenate Step 6 shards and normalize with training-only statistics."""

    REQUIRED_KEYS = ("images", "labels", "example_ids", "scene_ids", "pair_ids")

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        normalization_mean: float,
        normalization_std: float,
    ) -> None:
        if not shard_paths:
            raise FileNotFoundError("No .npz shards were found for this split.")
        arrays: dict[str, list[np.ndarray]] = {key: [] for key in self.REQUIRED_KEYS}
        for path in shard_paths:
            with np.load(path, allow_pickle=False) as shard:
                missing = [key for key in self.REQUIRED_KEYS if key not in shard]
                if missing:
                    raise ValueError(f"{path} is missing required fields: {missing}")
                for key in self.REQUIRED_KEYS:
                    arrays[key].append(shard[key])

        merged = {key: np.concatenate(values, axis=0) for key, values in arrays.items()}
        self.images = np.asarray(merged["images"], dtype=np.float32)
        self.labels = np.asarray(merged["labels"], dtype=np.int64)
        self.example_ids = np.asarray(merged["example_ids"]).astype(str)
        self.scene_ids = np.asarray(merged["scene_ids"]).astype(str)
        self.pair_ids = np.asarray(merged["pair_ids"]).astype(str)
        self.mean = float(normalization_mean)
        self.std = float(normalization_std)

        n = len(self.labels)
        if self.images.ndim != 4 or self.images.shape[1:] != (1, 96, 96):
            raise ValueError(f"Expected [N, 1, 96, 96] images; received {self.images.shape}.")
        if any(len(merged[key]) != n for key in self.REQUIRED_KEYS):
            raise ValueError("Shard fields contain different example counts.")
        if not np.isfinite(self.images).all():
            raise ValueError("Images contain NaN or infinite values.")
        if not np.isin(self.labels, (0, 1)).all():
            raise ValueError("Labels must be binary with 0=non-lens and 1=lens.")
        if len(np.unique(self.example_ids)) != n:
            raise ValueError("Example IDs must be unique within each split.")
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError("Training normalization mean/std are invalid.")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        image = torch.from_numpy(self.images[index])
        image = (image - self.mean) / self.std
        return (
            image,
            torch.tensor(self.labels[index], dtype=torch.long),
            self.example_ids[index],
            self.scene_ids[index],
        )


def load_split_arrays(shard_paths: list[Path]) -> dict[str, np.ndarray]:
    """Read raw arrays once so train-only normalization can be calculated."""
    dataset = LensDataset(shard_paths, normalization_mean=0.0, normalization_std=1.0)
    return {
        "images": dataset.images,
        "labels": dataset.labels,
        "example_ids": dataset.example_ids,
        "scene_ids": dataset.scene_ids,
        "pair_ids": dataset.pair_ids,
    }


def make_dataset(arrays: dict[str, np.ndarray], mean: float, std: float) -> LensDataset:
    """Construct a normalized dataset from the already-validated raw arrays."""
    dataset = object.__new__(LensDataset)
    dataset.images = arrays["images"]
    dataset.labels = arrays["labels"]
    dataset.example_ids = arrays["example_ids"]
    dataset.scene_ids = arrays["scene_ids"]
    dataset.pair_ids = arrays["pair_ids"]
    dataset.mean = float(mean)
    dataset.std = float(std)
    return dataset


def compute_train_normalization(images: np.ndarray) -> tuple[float, float]:
    """Calculate one global pixel mean/std using only training examples."""
    if images.size == 0 or not np.isfinite(images).all():
        raise ValueError("Training images must be nonempty and finite.")
    mean = float(np.mean(images, dtype=np.float64))
    std = float(np.std(images, dtype=np.float64))
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Training images have a zero or invalid standard deviation.")
    return mean, std


def get_model() -> nn.Module:
    """Create the same randomly initialized ResNet-18 architecture each run."""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_loader(
    dataset: LensDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator if shuffle else None,
    )


def evaluate_logits(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    labels_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    ids_all: list[str] = []
    scenes_all: list[str] = []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, labels, example_ids, scene_ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels_device = labels.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            loss_sum += float(criterion(logits, labels_device).item()) * len(labels)
            probs = torch.softmax(logits, dim=1)[:, 1]
            probs_all.append(probs.cpu().numpy())
            labels_all.append(labels.numpy())
            ids_all.extend(example_ids)
            scenes_all.extend(scene_ids)
    labels = np.concatenate(labels_all)
    probs = np.concatenate(probs_all)
    return {
        "labels": labels,
        "probabilities": probs,
        "example_ids": ids_all,
        "scene_ids": scenes_all,
        "cross_entropy": loss_sum / len(labels),
    }


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float] | None:
    """Two-sided Wilson score interval for an observed binomial proportion."""
    if trials <= 0:
        return None
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) / trials) + (z2 / (4.0 * trials**2))) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def binary_metrics(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = probabilities >= threshold
    positive = labels == 1
    negative = labels == 0
    tp = int(np.sum(predictions & positive))
    fn = int(np.sum(~predictions & positive))
    fp = int(np.sum(predictions & negative))
    tn = int(np.sum(~predictions & negative))
    n_positive = tp + fn
    n_negative = fp + tn
    recall = tp / n_positive if n_positive else None
    fpr = fp / n_negative if n_negative else None
    accuracy = (tp + tn) / len(labels) if len(labels) else None
    return {
        "threshold": float(threshold),
        "n_examples": int(len(labels)),
        "n_positive": n_positive,
        "n_negative": n_negative,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": recall,
        "recall_wilson_95": wilson_interval(tp, n_positive),
        "false_positive_rate": fpr,
        "false_positive_rate_wilson_95": wilson_interval(fp, n_negative),
        "accuracy": accuracy,
    }


def score_curves(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray | float]:
    """Return full empirical ROC and precision-recall curves without binning."""
    if len(probabilities) != len(labels) or len(labels) == 0:
        raise ValueError("Curve inputs must be nonempty arrays of equal length.")
    if not np.isfinite(probabilities).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Curve inputs must contain finite scores and binary labels.")
    n_positive = int(np.sum(labels == 1))
    n_negative = int(np.sum(labels == 0))
    if not n_positive or not n_negative:
        raise ValueError("ROC and PR curves require both positive and negative examples.")

    thresholds = np.unique(probabilities)[::-1]
    positive_counts = np.array([np.sum(labels[probabilities == t] == 1) for t in thresholds])
    negative_counts = np.array([np.sum(labels[probabilities == t] == 0) for t in thresholds])
    tp = np.cumsum(positive_counts)
    fp = np.cumsum(negative_counts)
    # Add the all-negative operating point before the first finite threshold.
    thresholds = np.concatenate(([np.nextafter(float(np.max(probabilities)), np.inf)], thresholds))
    tp = np.concatenate(([0], tp))
    fp = np.concatenate(([0], fp))
    recall = tp / n_positive
    fpr = fp / n_negative
    precision = np.divide(tp, tp + fp, out=np.ones_like(tp, dtype=float), where=(tp + fp) > 0)
    roc_auc = float(np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2.0))
    average_precision = float(np.sum(np.diff(recall) * precision[1:]))
    return {
        "thresholds": thresholds,
        "fpr": fpr,
        "tpr": recall,
        "precision": precision,
        "recall": recall,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
    }


def choose_threshold_at_fpr(
    probabilities: np.ndarray,
    labels: np.ndarray,
    target_fpr: float,
) -> tuple[float, dict[str, Any]]:
    """Maximize validation recall subject to empirical validation FPR <= target."""
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1).")
    curves = score_curves(probabilities, labels)
    permitted = np.flatnonzero(curves["fpr"] <= target_fpr + 1e-12)
    if not len(permitted):
        raise RuntimeError("No validation threshold satisfies the requested FPR cap.")
    # First maximize recall, then prefer the stricter threshold for ties.
    best_recall = np.max(curves["tpr"][permitted])
    tied = permitted[np.isclose(curves["tpr"][permitted], best_recall, rtol=0.0, atol=1e-12)]
    index = int(tied[0])  # thresholds are ordered from strict to permissive.
    threshold = float(curves["thresholds"][index])
    return threshold, binary_metrics(probabilities, labels, threshold)


def save_curve_csv(path: Path, curves: dict[str, Any], *, kind: str) -> None:
    if kind == "roc":
        fields = ("threshold", "false_positive_rate", "recall_true_positive_rate")
        rows = zip(curves["thresholds"], curves["fpr"], curves["tpr"])
    else:
        fields = ("threshold", "recall", "precision")
        rows = zip(curves["thresholds"], curves["recall"], curves["precision"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows((float(a), float(b), float(c)) for a, b, c in rows)


def save_predictions(path: Path, evaluated: dict[str, Any], threshold: float) -> None:
    labels = evaluated["labels"]
    probs = evaluated["probabilities"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "example_id", "scene_id", "true_label", "predicted_probability",
                "threshold", "predicted_label",
            ),
        )
        writer.writeheader()
        for example_id, scene_id, label, prob in zip(
            evaluated["example_ids"], evaluated["scene_ids"], labels, probs
        ):
            writer.writerow({
                "example_id": example_id,
                "scene_id": scene_id,
                "true_label": int(label),
                "predicted_probability": float(prob),
                "threshold": float(threshold),
                "predicted_label": int(prob >= threshold),
            })


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_dataset_shards(data_dir: Path) -> dict[str, str]:
    """Hash every compressed image shard used by the Step 6 condition matrix."""
    paths = sorted((data_dir / "training_validation").rglob("*.npz"))
    paths += sorted((data_dir / "heldout_controlled_test").rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No Step 6 dataset shards found under {data_dir}.")
    return {str(path.relative_to(data_dir)): sha256_file(path) for path in paths}


def capture_source_provenance(script_path: Path) -> dict[str, Any]:
    """Capture an immutable script hash and the Git revision/status at run start."""
    result: dict[str, Any] = {
        "training_script_path": str(script_path.resolve()),
        "training_script_sha256_at_run_start": sha256_file(script_path),
        "git_commit": None,
        "git_branch": None,
        "git_worktree_dirty_at_run_start": None,
        "git_status_porcelain_at_run_start": None,
    }
    repository = script_path.resolve().parent
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
        result["git_branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=repository, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=repository,
            text=True,
        ).strip()
        result["git_status_porcelain_at_run_start"] = status
        result["git_worktree_dirty_at_run_start"] = bool(status)
    except Exception as error:
        result["git_provenance_error"] = str(error)
    return result


def runtime_environment(device: torch.device) -> dict[str, Any]:
    try:
        import matplotlib as mpl
        matplotlib_version = mpl.__version__
    except Exception:
        matplotlib_version = "unavailable"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "matplotlib": matplotlib_version,
        "device": str(device),
        "cuda_version": torch.version.cuda,
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def read_dataset_quality(data_dir: Path) -> dict[str, Any]:
    quality_path = data_dir / "quality_checks" / "combined.json"
    if not quality_path.is_file():
        raise FileNotFoundError(f"Missing Step 6 QC report: {quality_path}")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if quality.get("status") != "PASS":
        raise ValueError("Step 6 combined dataset quality checks did not pass.")
    return quality


def load_partition(data_dir: Path, condition: str, split: str) -> dict[str, np.ndarray]:
    paths = sorted((data_dir / "training_validation" / condition / split).glob("*.npz"))
    return load_split_arrays(paths)


def validate_condition_budgets(data_dir: Path) -> dict[str, Any]:
    """Confirm equal train/validation sizes and class counts for all five conditions."""
    signatures: dict[str, dict[str, dict[str, int]]] = {}
    for condition in CONDITIONS:
        signatures[condition] = {}
        for split in ("train", "validation"):
            paths = sorted((data_dir / "training_validation" / condition / split).glob("*.npz"))
            if not paths:
                raise FileNotFoundError(f"Missing {condition}/{split} shards.")
            total = 0
            class_counts = {"label_0": 0, "label_1": 0}
            for path in paths:
                with np.load(path, allow_pickle=False) as shard:
                    if "labels" not in shard:
                        raise ValueError(f"Missing labels in {path}.")
                    labels = shard["labels"]
                    total += len(labels)
                    class_counts["label_0"] += int(np.sum(labels == 0))
                    class_counts["label_1"] += int(np.sum(labels == 1))
            signatures[condition][split] = {"examples": total, **class_counts}

    reference = signatures[CONDITIONS[0]]
    same_budget = all(signatures[condition] == reference for condition in CONDITIONS)
    if not same_budget:
        raise ValueError(f"Training/validation budgets differ across conditions: {signatures}")
    return {
        "all_five_conditions_checked": list(CONDITIONS),
        "same_architecture_and_training_configuration": True,
        "same_training_validation_example_and_class_counts": same_budget,
        "counts_by_condition_and_split": signatures,
    }


def validate_split_independence(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    tests: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    train_pairs = set(train["pair_ids"])
    validation_pairs = set(validation["pair_ids"])
    test_pairs = set(tests["reference"]["pair_ids"])
    if train_pairs & validation_pairs or train_pairs & test_pairs or validation_pairs & test_pairs:
        raise ValueError("Pair IDs overlap across train, validation, and held-out test.")
    reference = tests["reference"]
    for variant in TEST_VARIANTS[1:]:
        candidate = tests[variant]
        for key in ("pair_ids", "scene_ids", "labels"):
            if not np.array_equal(reference[key], candidate[key]):
                raise ValueError(f"Held-out variant {variant} is not aligned on {key}.")
    return {
        "train_pair_count": len(train_pairs),
        "validation_pair_count": len(validation_pairs),
        "heldout_test_pair_count": len(test_pairs),
        "pair_splits_disjoint": True,
        "controlled_test_variants_pair_scene_label_aligned": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/step6_provisional"))
    parser.add_argument("--condition", choices=CONDITIONS, default="fixed")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--target-fpr", type=float, default=TrainingConfig.target_validation_fpr)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    config = TrainingConfig(target_validation_fpr=args.target_fpr)
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {data_dir}")
    output_dir = args.output_dir or Path("outputs/step7") / f"{args.condition}_seed{args.seed:02d}"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty; refusing to overwrite: {output_dir}")
    setup_started = time.perf_counter()
    source_provenance = capture_source_provenance(Path(__file__))
    dataset_shard_hashes = hash_dataset_shards(data_dir)
    dataset_qc = read_dataset_quality(data_dir)
    condition_budget_checks = validate_condition_budgets(data_dir)
    set_seed(args.seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    train_arrays = load_partition(data_dir, args.condition, "train")
    validation_arrays = load_partition(data_dir, args.condition, "validation")
    tests = {
        variant: load_split_arrays(sorted((data_dir / "heldout_controlled_test" / variant).glob("*.npz")))
        for variant in TEST_VARIANTS
    }
    split_checks = validate_split_independence(train_arrays, validation_arrays, tests)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = output_dir / "score_curves"
    predictions_dir = output_dir / "predictions"
    curves_dir.mkdir()
    predictions_dir.mkdir()
    normalization_mean, normalization_std = compute_train_normalization(train_arrays["images"])
    train_dataset = make_dataset(train_arrays, normalization_mean, normalization_std)
    validation_dataset = make_dataset(validation_arrays, normalization_mean, normalization_std)
    test_datasets = {
        variant: make_dataset(arrays, normalization_mean, normalization_std)
        for variant, arrays in tests.items()
    }
    train_loader = make_loader(
        train_dataset, batch_size=config.batch_size, shuffle=True, seed=args.seed, device=device
    )
    validation_loader = make_loader(
        validation_dataset, batch_size=config.batch_size, shuffle=False, seed=args.seed, device=device
    )
    test_loaders = {
        variant: make_loader(
            dataset, batch_size=config.batch_size, shuffle=False, seed=args.seed, device=device
        )
        for variant, dataset in test_datasets.items()
    }
    data_loading_seconds = time.perf_counter() - setup_started

    model = get_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    epoch_rows: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    checkpoint_path = output_dir / "best_model.pt"
    epoch_durations: list[float] = []
    training_started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = 0
        n_seen = 0
        for images, labels, _, _ in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels_device = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels_device)
            loss.backward()
            optimizer.step()
            batch_n = len(labels)
            loss_sum += float(loss.item()) * batch_n
            correct += int((logits.argmax(dim=1) == labels_device).sum().item())
            n_seen += batch_n

        validation_eval = evaluate_logits(model, validation_loader, criterion, device)
        validation_accuracy = float(np.mean(
            (validation_eval["probabilities"] >= 0.5) == validation_eval["labels"]
        ))
        epoch_seconds = time.perf_counter() - epoch_started
        epoch_durations.append(epoch_seconds)
        row = {
            "epoch": epoch,
            "train_cross_entropy": loss_sum / n_seen,
            "train_accuracy_at_0_5": correct / n_seen,
            "validation_cross_entropy": float(validation_eval["cross_entropy"]),
            "validation_accuracy_at_0_5": validation_accuracy,
            "epoch_seconds": epoch_seconds,
        }
        epoch_rows.append(row)
        print(
            f"epoch {epoch:02d}/{config.max_epochs}: "
            f"train_loss={row['train_cross_entropy']:.5f} "
            f"val_loss={row['validation_cross_entropy']:.5f} "
            f"val_accuracy={validation_accuracy:.4f} ({epoch_seconds:.1f}s)",
            flush=True,
        )

        # Strictly lower validation cross-entropy wins; ties keep the earlier epoch.
        if row["validation_cross_entropy"] < best_validation_loss:
            best_validation_loss = float(row["validation_cross_entropy"])
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

    training_seconds = time.perf_counter() - training_started
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(epoch_rows[0]))
        writer.writeheader()
        writer.writerows(epoch_rows)

    epochs = [int(row["epoch"]) for row in epoch_rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [float(row["train_cross_entropy"]) for row in epoch_rows], marker="o", label="train")
    axes[0].plot(epochs, [float(row["validation_cross_entropy"]) for row in epoch_rows], marker="o", label="validation")
    axes[0].axvline(best_epoch, color="black", linestyle="--", linewidth=1, label=f"selected epoch {best_epoch}")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Training and validation loss")
    axes[1].plot(epochs, [float(row["train_accuracy_at_0_5"]) for row in epoch_rows], marker="o", label="train")
    axes[1].plot(epochs, [float(row["validation_accuracy_at_0_5"]) for row in epoch_rows], marker="o", label="validation")
    axes[1].axvline(best_epoch, color="black", linestyle="--", linewidth=1, label=f"selected epoch {best_epoch}")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy at score 0.5", title="Training and validation accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(f"{args.condition}, seed {args.seed}")
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=180)
    plt.close(fig)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    validation_eval = evaluate_logits(model, validation_loader, criterion, device)
    threshold, threshold_validation_metrics = choose_threshold_at_fpr(
        validation_eval["probabilities"], validation_eval["labels"], config.target_validation_fpr
    )
    validation_curves = score_curves(validation_eval["probabilities"], validation_eval["labels"])
    save_predictions(predictions_dir / "validation_predictions.csv", validation_eval, threshold)

    all_metrics: dict[str, Any] = {
        "condition": args.condition,
        "seed": args.seed,
        "checkpoint_epoch": best_epoch,
        "checkpoint_selection_metric": config.checkpoint_selection,
        "target_validation_fpr": config.target_validation_fpr,
        "selected_threshold": threshold,
        "threshold_selection_rule": "maximum validation recall among empirical thresholds with validation FPR <= target",
        "validation_at_selected_threshold": threshold_validation_metrics,
        "datasets": {
            "step6_qc_status": dataset_qc.get("status"),
            "condition_budget_checks": condition_budget_checks,
            "training_examples": int(len(train_dataset)),
            "validation_examples": int(len(validation_dataset)),
            "split_checks": split_checks,
            "normalization": {
                "mean_from_training_pixels_only": normalization_mean,
                "std_from_training_pixels_only": normalization_std,
                "applied_unchanged_to_validation_and_test": True,
            },
        },
        "validation_score_curves": {
            "roc_auc": validation_curves["roc_auc"],
            "average_precision": validation_curves["average_precision"],
        },
        "heldout_test": {},
        "scientific_scope": (
            "Provisional simulated pipeline verification only. These metrics do not establish "
            "real-HSC lens recall or a final calibrated operating point."
        ),
    }
    save_curve_csv(curves_dir / "validation_roc.csv", validation_curves, kind="roc")
    save_curve_csv(curves_dir / "validation_precision_recall.csv", validation_curves, kind="pr")

    curve_sets: list[tuple[str, dict[str, Any]]] = [("validation", validation_curves)]
    for variant, loader in test_loaders.items():
        evaluation = evaluate_logits(model, loader, criterion, device)
        metrics = binary_metrics(evaluation["probabilities"], evaluation["labels"], threshold)
        curves = score_curves(evaluation["probabilities"], evaluation["labels"])
        all_metrics["heldout_test"][variant] = {
            **metrics,
            "roc_auc": curves["roc_auc"],
            "average_precision": curves["average_precision"],
        }
        save_predictions(predictions_dir / f"{variant}_predictions.csv", evaluation, threshold)
        save_curve_csv(curves_dir / f"{variant}_roc.csv", curves, kind="roc")
        save_curve_csv(curves_dir / f"{variant}_precision_recall.csv", curves, kind="pr")
        curve_sets.append((variant, curves))

    write_json(output_dir / "metrics.json", all_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for name, curves in curve_sets:
        label = f"{name} (AUC={curves['roc_auc']:.3f})"
        axes[0].plot(curves["fpr"], curves["tpr"], label=label)
        axes[1].plot(curves["recall"], curves["precision"], label=name)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    axes[0].set(xlabel="False-positive rate", ylabel="Recall", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves")
    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="best")
    fig.suptitle(f"{args.condition}, seed {args.seed}: validation and held-out simulated scenes")
    fig.tight_layout()
    fig.savefig(output_dir / "score_curves.png", dpi=180)
    plt.close(fig)

    measured_run_seconds = data_loading_seconds + training_seconds
    runtime = {
        "run_elapsed_seconds_including_data_load_and_training": measured_run_seconds,
        "data_loading_seconds": data_loading_seconds,
        "training_and_validation_seconds": training_seconds,
        "epoch_seconds": epoch_durations,
        "mean_epoch_seconds": float(np.mean(epoch_durations)),
        "estimated_15_run_serial_seconds": measured_run_seconds * len(CONDITIONS) * 3,
        "estimated_15_run_serial_hours": measured_run_seconds * len(CONDITIONS) * 3 / 3600.0,
        "estimate_note": (
            "Linear projection from this measured condition/seed run. It excludes interruptions, "
            "reruns, and report/analysis time; device contention or parallel runs change wall time."
        ),
        "training_examples_per_epoch": len(train_dataset),
        "steps_per_epoch": math.ceil(len(train_dataset) / config.batch_size),
        "epochs": config.max_epochs,
    }
    write_json(output_dir / "runtime.json", runtime)

    data_config_path = data_dir / "generation_config.json"
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "condition": args.condition,
        "seed": args.seed,
        "config": asdict(config),
        "environment": runtime_environment(device),
        "source_provenance": source_provenance,
        "data_dir": str(data_dir),
        "generation_config_sha256": sha256_file(data_config_path) if data_config_path.exists() else None,
        "sample_manifest_sha256": sha256_file(data_dir / "sample_manifest.csv") if (data_dir / "sample_manifest.csv").exists() else None,
        "dataset_quality_report_sha256": sha256_file(data_dir / "quality_checks" / "combined.json"),
        "dataset_shard_sha256_by_relative_path": dataset_shard_hashes,
        "reproducibility_note": (
            "Random seeds are set for Python, NumPy, and PyTorch. Exact bitwise reproducibility "
            "is not guaranteed across PyTorch versions, hardware, or accelerator backends."
        ),
    }
    write_json(output_dir / "run_metadata.json", metadata)
    print(f"\nRun complete: {output_dir}")
    print(f"Validation-selected threshold: {threshold:.8g} (target validation FPR <= {config.target_validation_fpr:.3%})")
    print(f"Measured data-load + training time: {measured_run_seconds / 60:.2f} minutes")
    print(f"Linear 15-run serial estimate: {runtime['estimated_15_run_serial_hours']:.2f} hours")


if __name__ == "__main__":
    main()
