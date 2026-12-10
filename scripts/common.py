"""Public utilities for the MedMNIST-C robustness course project.

Design goals
------------
1. Reproducible: one seed source, explicit paths, deterministic settings.
2. Safe: checkpoints are plain dicts of tensors/primitives and are loaded with
   ``weights_only=True`` where supported, so ``torch.load`` cannot execute
   arbitrary pickle code.
3. Honest: every metric is computed on the actual outputs of the trained model;
   no hard-coded example numbers are used anywhere.

This module is imported by every other script under ``scripts/``.
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Configuration and paths
# ---------------------------------------------------------------------------
def _scalar(text: str) -> Any:
    """Parse a simple YAML scalar without requiring PyYAML."""
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [_scalar(part) for part in inner.split(",")] if inner else []
    low = value.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal YAML subset parser used only when PyYAML is unavailable.

    Supports nested mappings, inline lists and block lists, which is all that
    ``configs/default.yaml`` needs.
    """
    lines: List[Tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if stripped.strip():
            lines.append((len(stripped) - len(stripped.lstrip()), stripped.strip()))
    if not lines:
        return {}

    def parse_block(index: int, indent: int) -> Tuple[Any, int]:
        if lines[index][1].startswith("- "):
            items: List[Any] = []
            while index < len(lines) and lines[index][0] == indent and lines[index][1].startswith("- "):
                items.append(_scalar(lines[index][1][2:]))
                index += 1
            return items, index

        mapping: Dict[str, Any] = {}
        while index < len(lines) and lines[index][0] >= indent:
            if lines[index][0] > indent:  # tolerate unexpected extra indentation
                index += 1
                continue
            key, _, value = lines[index][1].partition(":")
            key, value = key.strip(), value.strip()
            index += 1
            if value:
                mapping[key] = _scalar(value)
            elif index < len(lines) and lines[index][0] > indent:
                mapping[key], index = parse_block(index, lines[index][0])
            else:
                mapping[key] = None
        return mapping, index

    parsed, _ = parse_block(0, lines[0][0])
    return parsed if isinstance(parsed, dict) else {}


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load a YAML config, resolving relative paths against the project root."""
    cfg_path = resolve_path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        cfg = yaml.safe_load(text) or {}
    except ImportError:
        cfg = _parse_simple_yaml(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Top level of config must be a mapping: {cfg_path}")
    return cfg


def resolve_path(path: str | Path | None) -> Path:
    """Interpret relative paths relative to the project root, not the CWD."""
    if path is None:
        return PROJECT_ROOT
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_device(preference: str = "auto") -> torch.device:
    preference = (preference or "auto").lower()
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(preference)


def set_seed(seed: int) -> None:
    """Seed all RNGs used by this project."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:  # warn_only keeps us portable if an operator has no deterministic impl.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass


# ---------------------------------------------------------------------------
# Data and models
# ---------------------------------------------------------------------------
def get_medmnist_info(dataset_name: str) -> Dict[str, Any]:
    import medmnist

    key = dataset_name.lower()
    if key not in medmnist.INFO:
        raise KeyError(f"Unknown MedMNIST dataset '{dataset_name}'. Available: {sorted(medmnist.INFO)}")
    return medmnist.INFO[key]


def load_medmnist_dataset(
    dataset_name: str,
    split: str,
    size: int = 28,
    root: str | Path = "./data",
    download: bool = True,
    transform: Any = None,
):
    """Load a MedMNIST split and return ``(dataset, info)``."""
    import medmnist

    info = get_medmnist_info(dataset_name)
    dataset_cls = getattr(medmnist, info["python_class"])
    root_path = resolve_path(root)
    # MedMNIST raises RuntimeError if `root` does not already exist.
    root_path.mkdir(parents=True, exist_ok=True)
    dataset = dataset_cls(
        split=split,
        transform=transform,
        download=download,
        size=size,
        root=str(root_path),
    )
    return dataset, info


def build_transform(n_channels: int) -> Any:
    from torchvision import transforms

    mean = (0.5,) * n_channels
    std = (0.5,) * n_channels
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])


class SmallCNN(nn.Module):
    """A small CNN that trains on CPU within a few minutes on 28x28 images."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),
            block(32, 64),
            block(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(
    name: str,
    n_channels: int,
    n_classes: int,
    pretrained: bool = False,
) -> nn.Module:
    """Build a model. Only ``small_cnn`` and ``resnet18`` are supported."""
    name = (name or "small_cnn").lower()
    if name == "small_cnn":
        if pretrained:
            print("[warn] small_cnn has no pretrained weights; training from scratch.")
        return SmallCNN(n_channels, n_classes)
    if name == "resnet18":
        from torchvision import models

        weights = "DEFAULT" if pretrained else None
        model = models.resnet18(weights=weights)
        if n_channels != 3:
            model.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model
    raise ValueError(f"Unsupported model '{name}'. Choose small_cnn or resnet18.")


def save_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Save a checkpoint that can be loaded with ``weights_only=True``.

    Values must be tensors, primitives, or containers of them. Avoid custom
    classes here: pickle-based deserialization is an execution risk.
    """
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), out)
    return out


def load_checkpoint(path: str | Path, device: torch.device) -> Dict[str, Any]:
    """Load a checkpoint without allowing arbitrary pickle code execution."""
    ckpt_path = resolve_path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only argument
        print("[warn] torch.load(weights_only=...) unsupported; loading legacy checkpoint.")
        return torch.load(ckpt_path, map_location=device)


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write a list of dicts to CSV, preserving the first row's key order."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    fieldnames = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return out


def read_csv(path: str | Path) -> List[Dict[str, Any]]:
    src = resolve_path(path)
    if not src.is_file():
        raise FileNotFoundError(f"CSV not found: {src}")
    with src.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """ECE using equal-width confidence bins."""
    y_true = np.asarray(y_true).reshape(-1)
    probs = np.asarray(probs)
    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(confidence, edges[1:-1])
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue
        accuracy = float(np.mean(prediction[mask] == y_true[mask]))
        ece += float(np.mean(mask)) * abs(accuracy - float(np.mean(confidence[mask])))
    return float(ece)


def psi_categorical(p: np.ndarray, q: np.ndarray, eps: float = 1e-6, smoothing: float = 1.0) -> float:
    """Population Stability Index for two categorical distributions.

    A zero-count bin must NOT be clipped to a tiny epsilon: with 400 samples
    that makes log(p/q) explode and PSI can exceed 15, which is meaningless.
    Laplace (add-one) smoothing keeps the statistic in a sane range while
    still flagging a class that disappears after corruption.
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float).reshape(-1)
    p = (p + smoothing) / (p.sum() + smoothing * p.size)
    q = (q + smoothing) / (q.sum() + smoothing * q.size)
    return float(np.sum((p - q) * np.log(p / q)))


def psi_continuous(a: np.ndarray, b: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    """PSI between two samples of a scalar in [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    pa = np.histogram(np.clip(a, 0, 1), bins=edges)[0].astype(float)
    pb = np.histogram(np.clip(b, 0, 1), bins=edges)[0].astype(float)
    return psi_categorical(pa, pb, eps)


def kl_probabilities(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    """Mean KL(p||q) across paired samples."""
    p = np.clip(np.asarray(p, dtype=float), eps, None)
    q = np.clip(np.asarray(q, dtype=float), eps, None)
    p /= p.sum(axis=1, keepdims=True)
    q /= q.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum(p * np.log(p / q), axis=1)))


def drift_statistics(
    clean_probs: np.ndarray,
    corrupt_probs: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    """Compare clean and corrupted prediction distributions.

    The test set is identical, so samples are paired by index; this makes KL
    meaningful here while remaining a *proxy* for real distribution drift.
    """
    clean_pred = clean_probs.argmax(axis=1)
    corrupt_pred = corrupt_probs.argmax(axis=1)
    clean_hist = np.bincount(clean_pred, minlength=n_classes).astype(float)
    corrupt_hist = np.bincount(corrupt_pred, minlength=n_classes).astype(float)
    return {
        "psi_pred": psi_categorical(clean_hist, corrupt_hist),
        "psi_conf": psi_continuous(clean_probs.max(axis=1), corrupt_probs.max(axis=1)),
        "kl_pred": kl_probabilities(clean_probs, corrupt_probs),
        "prediction_change_rate": float(np.mean(clean_pred != corrupt_pred)),
    }


def classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    raw_probs: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute accuracy, balanced accuracy, QWK, ECE and confidence."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(probs).argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "ece": expected_calibration_error(y_true, probs),
        "mean_confidence": float(np.asarray(probs).max(axis=1).mean()),
    }
    if raw_probs is not None:
        metrics["ece_raw"] = expected_calibration_error(y_true, np.asarray(raw_probs))
    return metrics


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, device: torch.device) -> float:
    """Fit a single temperature on validation logits by minimising NLL."""
    logits = logits.to(device)
    labels = labels.long().to(device)
    log_temperature = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp().clamp(min=0.1, max=10.0), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().clamp(min=0.1, max=10.0).item())


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / float(max(temperature, 0.1))


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    device: torch.device,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (raw_logits, calibrated_probs, raw_probs) as numpy arrays."""
    model.eval()
    logits_chunks: List[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].to(device)
        logits_chunks.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(logits_chunks, axis=0)
    calibrated = F.softmax(torch.from_numpy(logits / max(temperature, 0.1)), dim=1).numpy()
    raw = F.softmax(torch.from_numpy(logits), dim=1).numpy()
    return logits, calibrated, raw


def images_to_tensor(images: Iterable[Any], transform: Any) -> torch.Tensor:
    """Stack transformed PIL images into a single float tensor."""
    pieces = [transform(img) for img in images]
    if not pieces:
        raise ValueError("No images to transform")
    return torch.stack(pieces, dim=0)
