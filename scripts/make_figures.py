"""Generate paper-ready figures from the evaluation CSV files.

Example
-------
python scripts/make_figures.py --results results/ --out results/figures/

Outputs:
  accuracy_vs_severity.png
  fairness_by_corruption.png
  ece_calibration.png
  drift_trend.png
  figures_manifest.json   (input hashes + figure list)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import PROJECT_ROOT, as_float, read_csv, resolve_path


def _rel(path: Path) -> str:
    """Store paths relative to the project root so the manifest is portable."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create figures from evaluation results.")
    parser.add_argument("--results", default="results", help="Directory containing CSV files")
    parser.add_argument("--out", default="results/figures", help="Figure output directory")
    parser.add_argument("--metrics", default=None, help="Override metrics.csv path")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 170,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass


def finite_mean(values: List[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def plot_accuracy_vs_severity(rows: List[Dict[str, Any]], clean: Dict[str, Any] | None, out: Path) -> None:
    series: Dict[str, Dict[int, float]] = defaultdict(dict)
    for row in rows:
        name = str(row.get("corruption", ""))
        if not name or name.lower() == "clean":
            continue
        severity = int(as_float(row.get("severity"), 0))
        value = as_float(row.get("balanced_accuracy"))
        if np.isfinite(value):
            series[name][severity] = value

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, points in sorted(series.items()):
        xs = sorted(points)
        ax.plot(xs, [points[x] for x in xs], marker="o", linewidth=1.8, label=name)
    if clean:
        baseline = as_float(clean.get("balanced_accuracy"))
        if np.isfinite(baseline):
            ax.axhline(baseline, color="black", linestyle="--", linewidth=1.2, label=f"clean={baseline:.3f}")
    ax.set_xlabel("Corruption severity (1-5)")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Robustness: balanced accuracy vs. corruption severity")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_fairness(fairness_rows: List[Dict[str, Any]], out: Path) -> None:
    names = [str(r.get("corruption")) for r in fairness_rows]
    means = [as_float(r.get("mean")) for r in fairness_rows]
    stds = [as_float(r.get("std")) for r in fairness_rows]
    clean = [as_float(r.get("clean_reference"), np.nan) for r in fairness_rows]
    gaps = [as_float(r.get("gap_to_best")) for r in fairness_rows]

    order = np.argsort(means)[::-1]
    names = [names[i] for i in order]
    means = [means[i] for i in order]
    stds = [stds[i] for i in order]
    clean = [clean[i] for i in order]
    gaps = [gaps[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=3, color="#4C78A8", alpha=0.9)
    clean_valid = [v for v in clean if np.isfinite(v)]
    if clean_valid:
        ax.axhline(clean_valid[0], color="#E45756", linestyle="--", linewidth=1.3, label="clean baseline")
    y_min, y_max = ax.get_ylim()
    text_y = y_min + 0.02 * (y_max - y_min)
    for xi, gap in zip(x, gaps):
        ax.text(xi, text_y, f"-{gap:.2f}", ha="center", va="bottom", fontsize=7, rotation=90, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean balanced accuracy")
    ax.set_title("Fairness proxy: performance gap across corruption subgroups")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_ece(rows: List[Dict[str, Any]], clean: Dict[str, Any] | None, out: Path) -> None:
    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"raw": [], "cal": []})
    for row in rows:
        name = str(row.get("corruption", ""))
        if not name or name.lower() == "clean":
            continue
        grouped[name]["raw"].append(as_float(row.get("ece_raw")))
        grouped[name]["cal"].append(as_float(row.get("ece")))

    names = sorted(grouped)
    raw = [finite_mean(grouped[n]["raw"]) for n in names]
    cal = [finite_mean(grouped[n]["cal"]) for n in names]
    x = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - width / 2, raw, width, label="ECE raw", color="#E45756", alpha=0.85)
    ax.bar(x + width / 2, cal, width, label="ECE after temperature scaling", color="#54A24B", alpha=0.85)
    if clean:
        raw_clean = as_float(clean.get("ece_raw"))
        cal_clean = as_float(clean.get("ece"))
        if np.isfinite(raw_clean):
            ax.axhline(raw_clean, color="#E45756", linestyle="--", linewidth=1.0)
        if np.isfinite(cal_clean):
            ax.axhline(cal_clean, color="#54A24B", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Calibration before and after temperature scaling")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_drift(rows: List[Dict[str, Any]], drift_rows: List[Dict[str, Any]], out: Path) -> None:
    by_severity: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: {"psi": [], "kl": [], "drop": []})
    for row in rows:
        if str(row.get("corruption", "")).lower() == "clean":
            continue
        severity = int(as_float(row.get("severity"), 0))
        by_severity[severity]["psi"].append(as_float(row.get("psi_pred")))
        by_severity[severity]["kl"].append(as_float(row.get("kl_pred")))
        by_severity[severity]["drop"].append(as_float(row.get("drop_balanced_accuracy")))

    severities = sorted(by_severity)
    psi_mean = [finite_mean(by_severity[s]["psi"]) for s in severities]
    kl_mean = [finite_mean(by_severity[s]["kl"]) for s in severities]
    drop_mean = [finite_mean(by_severity[s]["drop"]) for s in severities]

    psi_thr = as_float(drift_rows[0].get("psi_threshold"), 0.20) if drift_rows else 0.20
    kl_thr = as_float(drift_rows[0].get("kl_threshold"), 0.10) if drift_rows else 0.10

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(severities, psi_mean, marker="o", color="#4C78A8", label="PSI (predicted class)")
    ax1.axhline(psi_thr, color="#4C78A8", linestyle=":", linewidth=1.2, label=f"PSI threshold={psi_thr}")
    ax1.plot(severities, drop_mean, marker="s", color="#E45756", label="Balanced accuracy drop")
    ax1.set_xlabel("Corruption severity (1-5)")
    ax1.set_ylabel("PSI / accuracy drop")
    ax1.set_xticks([1, 2, 3, 4, 5])

    ax2 = ax1.twinx()
    ax2.plot(severities, kl_mean, marker="^", color="#F58518", label="KL(p_clean || p_corrupt)")
    ax2.axhline(kl_thr, color="#F58518", linestyle=":", linewidth=1.2, label=f"KL threshold={kl_thr}")
    ax2.set_ylabel("KL divergence", color="#F58518")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    ax1.set_title("Drift signals vs. corruption severity")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def build_fairness_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fallback when eval_fairness.py has not been run yet."""
    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        name = str(row.get("corruption", ""))
        if name and name.lower() != "clean":
            grouped[name].append(as_float(row.get("balanced_accuracy")))
    means = {k: finite_mean(v) for k, v in grouped.items()}
    best = max(means.values()) if means else 0.0
    return [
        {"corruption": k, "mean": m, "std": 0.0, "gap_to_best": best - m, "clean_reference": ""}
        for k, m in sorted(means.items(), key=lambda kv: kv[1], reverse=True)
    ]


def main() -> None:
    args = parse_args()
    setup_style()
    results_dir = resolve_path(args.results)
    figures_dir = resolve_path(args.out)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = resolve_path(args.metrics) if args.metrics else results_dir / "metrics.csv"
    rows = read_csv(metrics_path)
    clean = next((r for r in rows if str(r.get("corruption", "")).lower() == "clean"), None)
    corrupted = [r for r in rows if str(r.get("corruption", "")).lower() != "clean"]

    fairness_path = results_dir / "fairness_by_corruption.csv"
    drift_path = results_dir / "drift_report.csv"
    fairness_rows = read_csv(fairness_path) if fairness_path.is_file() else build_fairness_rows(corrupted)
    drift_rows = read_csv(drift_path) if drift_path.is_file() else []

    outputs = {
        "accuracy_vs_severity.png": (plot_accuracy_vs_severity, (rows, clean)),
        "fairness_by_corruption.png": (plot_fairness, (fairness_rows,)),
        "ece_calibration.png": (plot_ece, (rows, clean)),
        "drift_trend.png": (plot_drift, (rows, drift_rows)),
    }
    for filename, (func, params) in outputs.items():
        target = figures_dir / filename
        func(*params, target)
        print(f"[done] {target}")

    manifest = {
        "metrics_csv": _rel(metrics_path),
        "metrics_sha256": sha256(metrics_path),
        "fairness_csv": _rel(fairness_path) if fairness_path.is_file() else None,
        "fairness_sha256": sha256(fairness_path) if fairness_path.is_file() else None,
        "drift_csv": _rel(drift_path) if drift_path.is_file() else None,
        "drift_sha256": sha256(drift_path) if drift_path.is_file() else None,
        "figures": list(outputs.keys()),
    }
    manifest_path = figures_dir / "figures_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {manifest_path}")


if __name__ == "__main__":
    main()
