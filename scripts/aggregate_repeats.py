"""Aggregate repeated evaluation runs into mean +/- std metrics.

Each input CSV is one independent run (different training seed). Rows are
matched by (corruption, severity). For every numeric metric we emit:

* a plain column (e.g. ``balanced_accuracy``) containing the **mean**, so the
  existing fairness/drift/figure scripts work unchanged;
* a ``_std`` column (e.g. ``balanced_accuracy_std``) containing the sample
  standard deviation (ddof=1).

Example
-------
python scripts/aggregate_repeats.py \
    --inputs results/metrics_s42.csv results/metrics_s43.csv results/metrics_s44.csv \
    --out results/metrics.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from common import as_float, read_csv, resolve_path, write_csv

NUMERIC_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "qwk",
    "ece",
    "ece_raw",
    "mean_confidence",
    "psi_pred",
    "psi_conf",
    "kl_pred",
    "prediction_change_rate",
    "drop_accuracy",
    "drop_balanced_accuracy",
    "clean_accuracy",
    "clean_balanced_accuracy",
    "temperature",
]

METADATA_KEYS = ["dataset", "model", "corruption_source", "n_samples"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate repeated robustness runs.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Per-run metrics CSV files (one independent seed each)",
    )
    parser.add_argument("--out", default="results/metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = [resolve_path(p) for p in args.inputs]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input metrics CSV not found: {path}")

    runs: List[List[Dict[str, Any]]] = [read_csv(p) for p in paths]
    seeds = [p.stem.replace("metrics_s", "") if p.stem.startswith("metrics_s") else str(i) for i, p in enumerate(paths, 1)]

    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for run_index, rows in enumerate(runs):
        seen = set()
        for row in rows:
            key = (str(row.get("corruption", "")), int(as_float(row.get("severity"), -1)))
            if key in seen:
                raise ValueError(f"Duplicate condition {key} in run {paths[run_index]}")
            seen.add(key)
            grouped[key].append(row)

    expected_conditions = {key for key, items in grouped.items() if len(items) == len(runs)}
    if len(expected_conditions) != len(grouped):
        missing = [k for k, items in grouped.items() if len(items) != len(runs)]
        raise ValueError(f"Runs do not share the same conditions; mismatches: {missing[:5]}")

    def order_key(key: Tuple[str, int]) -> Tuple[int, str, int]:
        corruption, severity = key
        if corruption.lower() == "clean":
            return (0, corruption, severity)
        return (1, corruption, severity)

    output: List[Dict[str, Any]] = []
    for key in sorted(grouped, key=order_key):
        corruption, severity = key
        items = grouped[key]
        row: Dict[str, Any] = {
            "corruption": corruption,
            "severity": severity,
            "corruption_source": str(items[0].get("corruption_source", "")),
            "dataset": str(items[0].get("dataset", "")),
            "model": str(items[0].get("model", "")),
            "n_samples": int(as_float(items[0].get("n_samples"), 0)),
            "n_repeats": len(items),
            "seeds": "|".join(seeds),
        }
        for metric in NUMERIC_METRICS:
            values = np.asarray([as_float(item.get(metric)) for item in items], dtype=float)
            finite = values[np.isfinite(values)]
            row[metric] = round(float(finite.mean()), 6) if finite.size else ""
            row[metric + "_std"] = round(float(finite.std(ddof=1)), 6) if finite.size > 1 else 0.0
        output.append(row)

    out = write_csv(output, args.out)
    print(f"[done] aggregated {len(runs)} runs x {len(output)} conditions -> {out}")
    clean = next((r for r in output if r["corruption"].lower() == "clean"), None)
    if clean:
        print(
            f"[info] clean: acc={clean['accuracy']:.4f} ± {clean['accuracy_std']:.4f}, "
            f"bacc={clean['balanced_accuracy']:.4f} ± {clean['balanced_accuracy_std']:.4f}, "
            f"qwk={clean['qwk']:.4f} ± {clean['qwk_std']:.4f}, "
            f"ece={clean['ece']:.4f} ± {clean['ece_std']:.4f}"
        )


if __name__ == "__main__":
    main()
