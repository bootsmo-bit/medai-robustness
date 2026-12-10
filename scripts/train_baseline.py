"""Train a RetinaMNIST baseline model for the robustness project.

Example
-------
python scripts/train_baseline.py --config configs/default.yaml --seed 42 --ckpt results/baseline.pt

A fraction of the training split is held out to fit temperature scaling, so
calibration is never fitted on the test set used by eval_robustness.py.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from common import (
    build_model,
    build_transform,
    fit_temperature,
    get_device,
    load_config,
    load_medmnist_dataset,
    resolve_path,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MedMNIST baseline classifier.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed")
    parser.add_argument("--ckpt", default=None, help="Override model.ckpt / output path")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override train.learning_rate")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of train split used for calibration")
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N training samples (smoke test)")
    parser.add_argument("--no-tqdm", action="store_true", help="Disable progress bars")
    return parser.parse_args()


def class_counts(dataset, n_classes: int) -> List[int]:
    counts = [0] * n_classes
    for _, target in dataset:
        arr = np.asarray(target).reshape(-1)
        label = int(arr[0])
        # MedMNIST multi-label datasets store a vector; RetinaMNIST is single-label.
        if 0 <= label < n_classes:
            counts[label] += 1
    return counts


def make_loss(name: str, counts: List[int], device: torch.device):
    """Return a loss function. Supported: ce, weighted_ce, ordinal."""
    name = (name or "ce").lower()
    if name == "ce":
        return F.cross_entropy

    if name == "weighted_ce":
        total = sum(counts)
        n_classes = len(counts)
        weights = torch.tensor(
            [total / (n_classes * max(c, 1)) for c in counts],
            dtype=torch.float32,
            device=device,
        )
        print(f"[info] class counts={counts}, weights={[round(w, 3) for w in weights.tolist()]}")

        def weighted_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(logits, labels.long(), weight=weights)

        return weighted_ce

    if name == "ordinal":
        classes = torch.arange(len(counts), dtype=torch.float32, device=device)

        def ordinal_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            expected = (F.softmax(logits, dim=1) * classes).sum(dim=1)
            return F.mse_loss(expected, labels.float().reshape(-1))

        return ordinal_loss

    raise ValueError(f"Unsupported loss '{name}'. Choose ce, weighted_ce or ordinal.")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg.get("train", {}).get("seed", 42))
    set_seed(seed)

    dataset_cfg = cfg.get("dataset", {})
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    output_cfg = cfg.get("output", {})

    name = str(dataset_cfg.get("name", "retinamnist")).lower()
    size = int(dataset_cfg.get("size", 28))
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 30))
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 64))
    lr = float(args.lr if args.lr is not None else train_cfg.get("learning_rate", 1e-3))
    ckpt_path = resolve_path(args.ckpt or model_cfg.get("ckpt") or output_cfg.get("results_dir", "./results") + "/baseline.pt")
    device = get_device(args.device)

    transform = build_transform(3 if name == "retinamnist" else 1)
    dataset, info = load_medmnist_dataset(
        name,
        split="train",
        size=size,
        root=dataset_cfg.get("root", "./data"),
        download=bool(dataset_cfg.get("download", True)),
        transform=transform,
    )
    n_classes = len(info["label"])
    n_channels = int(info.get("n_channels", 3))

    if args.limit and args.limit < len(dataset):
        dataset = torch.utils.data.Subset(dataset, list(range(args.limit)))
        print(f"[info] smoke mode: using {len(dataset)} training samples")

    val_size = max(1, int(len(dataset) * args.val_fraction))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    # Iterate over the Subset itself so class weights use only the training fold.
    counts = class_counts(train_set, n_classes)
    loss_fn = make_loss(str(train_cfg.get("loss", "ce")), counts, device)
    model = build_model(
        str(model_cfg.get("name", "small_cnn")),
        n_channels=n_channels,
        n_classes=n_classes,
        pretrained=bool(model_cfg.get("pretrained", False)),
    ).to(device)

    optimizer_name = str(train_cfg.get("optimizer", "adam")).lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'.")

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None  # type: ignore

    history: List[Dict[str, float]] = []
    best_score = -1.0
    best_state = None
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        iterator = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False) if tqdm and not args.no_tqdm else train_loader
        for images, labels in iterator:
            images = images.to(device)
            labels = labels.long().reshape(-1).to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(images)

        model.eval()
        val_logits: List[torch.Tensor] = []
        val_labels: List[torch.Tensor] = []
        with torch.no_grad():
            for images, labels in val_loader:
                val_logits.append(model(images.to(device)).cpu())
                val_labels.append(labels.reshape(-1).long())
        logits_tensor = torch.cat(val_logits)
        labels_tensor = torch.cat(val_labels)
        val_pred = logits_tensor.argmax(dim=1)
        val_acc = float((val_pred == labels_tensor).float().mean())
        val_loss = float(F.cross_entropy(logits_tensor, labels_tensor))
        history.append({"epoch": epoch, "train_loss": running_loss / max(len(train_set), 1), "val_loss": val_loss, "val_accuracy": val_acc})

        if val_acc > best_score:
            best_score = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[train] epoch {epoch:03d}/{epochs}: loss={running_loss / max(len(train_set), 1):.4f} val_acc={val_acc:.4f} val_ce={val_loss:.4f}")

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint state.")
    model.load_state_dict(best_state)

    # Fit temperature on the held-out validation split with the best model.
    val_logits_list: List[torch.Tensor] = []
    val_labels_list: List[torch.Tensor] = []
    with torch.no_grad():
        for images, labels in val_loader:
            val_logits_list.append(model(images.to(device)).cpu())
            val_labels_list.append(labels.reshape(-1).long())
    temperature = fit_temperature(torch.cat(val_logits_list), torch.cat(val_labels_list), device)

    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": str(model_cfg.get("name", "small_cnn")),
        "dataset_name": name,
        "image_size": size,
        "n_channels": n_channels,
        "n_classes": n_classes,
        "temperature": temperature,
        "seed": seed,
        "class_counts": counts,
        "config": cfg,
    }
    save_checkpoint(ckpt_path, payload)

    summary = {
        "dataset": name,
        "n_train": train_size,
        "n_val": val_size,
        "n_classes": n_classes,
        "class_counts": counts,
        "loss": str(train_cfg.get("loss", "ce")),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "best_val_accuracy": best_score,
        "temperature": temperature,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seed": seed,
        "elapsed_seconds": round(time.time() - started, 2),
        "history": history,
    }
    summary_path = ckpt_path.with_name(ckpt_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] checkpoint: {ckpt_path}")
    print(f"[done] summary:   {summary_path}")
    print(f"[done] temperature={temperature:.4f}, best_val_accuracy={best_score:.4f}")


if __name__ == "__main__":
    main()
