"""Evaluate a trained model under MedMNIST-C style corruptions.

Example
-------
python scripts/eval_robustness.py --ckpt results/baseline.pt --corruptions all \
    --severity 1 2 3 4 5 --out results/metrics.csv

Every output row records which corruption backend produced it, so a fallback
run can never be mistaken for an official medmnistc run in the paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from common import (
    build_model,
    build_transform,
    classification_metrics,
    drift_statistics,
    get_device,
    images_to_tensor,
    load_checkpoint,
    load_config,
    load_medmnist_dataset,
    predict_probs,
    resolve_path,
    set_seed,
    write_csv,
)
from corruptions import build_corruptor, resolve_corruptions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robustness evaluation under image corruptions.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint written by train_baseline.py")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--corruptions", default="all", help="all, a category, or comma-separated names")
    parser.add_argument("--severity", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--out", default="results/metrics.csv")
    parser.add_argument("--source", default="auto", choices=["auto", "medmnistc_api", "cv2_fallback"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N test samples (smoke test)")
    parser.add_argument("--examples", action="store_true", help="Save a grid of corrupted examples")
    return parser.parse_args()


def make_example_grid(images, corruptor, names: List[str], severity: int, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = images[0].convert("RGB")
    cols = len(names) + 1
    fig, axes = plt.subplots(1, cols, figsize=(1.6 * cols, 2.0))
    axes[0].imshow(sample)
    axes[0].set_title("clean")
    for ax, name in zip(axes[1:], names):
        ax.imshow(corruptor.apply(sample, name, severity, index=0).convert(sample.mode), cmap="gray" if sample.mode == "L" else None)
        ax.set_title(name, fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.ckpt, get_device("cpu"))  # read metadata before setting device
    seed = int(ckpt.get("seed", cfg.get("train", {}).get("seed", 42)))
    set_seed(seed)  # also fixes the RNG used by medmnistc corruption objects
    device = get_device(args.device)

    dataset_cfg = cfg.get("dataset", {})
    name = str(ckpt.get("dataset_name", dataset_cfg.get("name", "retinamnist"))).lower()
    size = int(ckpt.get("image_size", dataset_cfg.get("size", 28)))
    n_channels = int(ckpt.get("n_channels", 3))
    n_classes = int(ckpt.get("n_classes", 5))
    temperature = float(ckpt.get("temperature", 1.0))

    dataset, _ = load_medmnist_dataset(
        name,
        split="test",
        size=size,
        root=dataset_cfg.get("root", "./data"),
        download=bool(dataset_cfg.get("download", True)),
        transform=None,  # keep PIL images; corruption backends expect PIL
    )
    image_mode = "RGB" if n_channels == 3 else "L"
    images = [dataset[i][0].convert(image_mode) for i in range(len(dataset))]
    labels = np.asarray([np.asarray(dataset[i][1]).reshape(-1)[0] for i in range(len(dataset))], dtype=int)
    if args.limit and args.limit < len(images):
        images, labels = images[: args.limit], labels[: args.limit]

    transform = build_transform(n_channels)
    model = build_model(
        str(ckpt.get("model_name", "small_cnn")),
        n_channels=n_channels,
        n_classes=n_classes,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    corruptor = build_corruptor(name, args.source)
    selected = resolve_corruptions(args.corruptions, corruptor.available)
    severities = sorted({int(s) for s in args.severity if 1 <= int(s) <= 5})
    if not severities:
        raise ValueError("No valid severity in 1..5 was provided.")

    print(f"[info] dataset={name} test_n={len(images)} model={ckpt.get('model_name')} temperature={temperature:.4f}")
    print(f"[info] corruption source={corruptor.source}; selected={selected}; severities={severities}")

    clean_tensor = images_to_tensor(images, transform)
    _, clean_probs, clean_raw = predict_probs(model, clean_tensor, labels, args.batch_size, device, temperature)
    clean_metrics = classification_metrics(labels, clean_probs, clean_raw)

    common_fields: Dict[str, Any] = {
        "dataset": name,
        "model": str(ckpt.get("model_name", "small_cnn")),
        "seed": seed,
        "n_samples": len(images),
        "temperature": round(temperature, 6),
        "clean_accuracy": round(clean_metrics["accuracy"], 6),
        "clean_balanced_accuracy": round(clean_metrics["balanced_accuracy"], 6),
    }

    def row_for(corruption: str, severity: int, metrics: Dict[str, float], drift: Dict[str, float], source: str) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "corruption": corruption,
            "severity": severity,
            "corruption_source": source,
            **common_fields,
        }
        for key in ("accuracy", "balanced_accuracy", "qwk", "ece", "ece_raw", "mean_confidence"):
            row[key] = round(float(metrics.get(key, float("nan"))), 6)
        for key in ("psi_pred", "psi_conf", "kl_pred", "prediction_change_rate"):
            row[key] = round(float(drift.get(key, 0.0)), 6)
        row["drop_accuracy"] = round(clean_metrics["accuracy"] - float(metrics.get("accuracy", 0.0)), 6)
        row["drop_balanced_accuracy"] = round(clean_metrics["balanced_accuracy"] - float(metrics.get("balanced_accuracy", 0.0)), 6)
        return row

    rows: List[Dict[str, Any]] = [
        row_for("clean", 0, clean_metrics, {}, "none"),
    ]

    for corruption in selected:
        for severity in severities:
            corrupted = [
                corruptor.apply(img, corruption, severity, index=i).convert(image_mode)
                for i, img in enumerate(images)
            ]
            tensor = images_to_tensor(corrupted, transform)
            _, probs, raw = predict_probs(model, tensor, labels, args.batch_size, device, temperature)
            metrics = classification_metrics(labels, probs, raw)
            drift = drift_statistics(clean_probs, probs, n_classes)
            rows.append(row_for(corruption, severity, metrics, drift, corruptor.source))
            print(
                f"[eval] {corruption:18s} sev={severity}: "
                f"acc={metrics['accuracy']:.4f} bacc={metrics['balanced_accuracy']:.4f} "
                f"ece={metrics['ece']:.4f} drop={rows[-1]['drop_balanced_accuracy']:+.4f}"
            )

    out_path = write_csv(rows, args.out)
    print(f"[done] metrics written to {out_path} ({len(rows)} rows)")

    if args.examples:
        example_path = resolve_path(args.out).parent / "figures" / "corruption_examples.png"
        make_example_grid(images, corruptor, selected, max(severities), example_path)
        print(f"[done] examples written to {example_path}")


if __name__ == "__main__":
    main()
