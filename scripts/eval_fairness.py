"""Fairness-proxy analysis: compare performance across corruption subgroups.

MedMNIST does not contain age/sex/ethnicity attributes, so corruption type is
used as a *simulated subgroup*. The resulting gap is a robustness fairness
proxy, NOT a demographic fairness claim.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from common import as_float, read_csv, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute subgroup gaps from metrics.csv.")
    parser.add_argument("--metrics", default="results/metrics.csv")
    parser.add_argument("--out", default="results/fairness_by_corruption.csv")
    parser.add_argument("--metric", default="balanced_accuracy", help="Metric used for the fairness proxy")
    parser.add_argument("--severity", type=int, default=0, help="Only use one severity (0 = all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.metrics)
    if not rows:
        raise ValueError("metrics.csv is empty")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clean_values: List[float] = []
    for row in rows:
        corruption = str(row.get("corruption", ""))
        if not corruption or corruption.lower() == "clean":
            value = as_float(row.get(args.metric))
            if np.isfinite(value):
                clean_values.append(value)
            continue
        if args.severity and int(as_float(row.get("severity"), 0)) != args.severity:
            continue
        value = as_float(row.get(args.metric))
        if np.isfinite(value):
            grouped[corruption].append(row)

    if not grouped:
        raise ValueError(f"No finite '{args.metric}' values found for corrupted conditions.")

    summaries: List[Dict[str, Any]] = []
    for corruption, items in grouped.items():
        values = np.asarray([as_float(r.get(args.metric)) for r in items], dtype=float)
        best_severity_row = max(items, key=lambda r: as_float(r.get(args.metric)))
        worst_severity_row = min(items, key=lambda r: as_float(r.get(args.metric)))
        summaries.append(
            {
                "corruption": corruption,
                "metric": args.metric,
                "n_conditions": len(items),
                "mean": round(float(values.mean()), 6),
                "std": round(float(values.std(ddof=0)), 6),
                "min": round(float(values.min()), 6),
                "max": round(float(values.max()), 6),
                "range_across_severity": round(float(values.max() - values.min()), 6),
                "best_severity": int(as_float(best_severity_row.get("severity"), 0)),
                "worst_severity": int(as_float(worst_severity_row.get("severity"), 0)),
            }
        )

    summaries.sort(key=lambda item: item["mean"], reverse=True)
    best_mean = summaries[0]["mean"]
    worst_mean = summaries[-1]["mean"]
    for rank, item in enumerate(summaries, start=1):
        item["rank"] = rank
        item["gap_to_best"] = round(best_mean - item["mean"], 6)
        item["is_worst_group"] = rank == len(summaries)
        item["max_min_gap"] = round(best_mean - worst_mean, 6)
        item["clean_reference"] = round(float(np.mean(clean_values)), 6) if clean_values else ""

    out = write_csv(summaries, args.out)
    print(f"[done] fairness proxy written to {out}")
    print(f"[info] metric={args.metric}, clean_reference={np.mean(clean_values):.4f}" if clean_values else "[info] no clean reference")
    print(f"[info] best={summaries[0]['corruption']} ({best_mean:.4f}); worst={summaries[-1]['corruption']} ({worst_mean:.4f})")
    print(f"[info] max-min subgroup gap = {best_mean - worst_mean:.4f}")


if __name__ == "__main__":
    main()
