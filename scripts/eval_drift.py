"""Drift detection and alerting from robustness metrics.

A single metric can produce false alarms, so an alert is raised when any of
four signals crosses its threshold. All reasons are recorded in the report so
the paper can discuss which signals are most informative.
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any, Dict, List

from common import as_float, read_csv, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a drift alert report.")
    parser.add_argument("--metrics", default="results/metrics.csv")
    parser.add_argument("--out", default="results/drift_report.csv")
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    parser.add_argument("--kl-threshold", type=float, default=0.10)
    parser.add_argument("--drop-threshold", type=float, default=0.05, help="Balanced accuracy drop")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.metrics)
    if not rows:
        raise ValueError("metrics.csv is empty")

    report: List[Dict[str, Any]] = []
    alerts: Counter = Counter()
    by_corruption: Counter = Counter()
    by_severity: Counter = Counter()

    for row in rows:
        if str(row.get("corruption", "")).lower() == "clean":
            continue
        entry = dict(row)
        reasons: List[str] = []

        psi_pred = as_float(row.get("psi_pred"))
        psi_conf = as_float(row.get("psi_conf"))
        kl_pred = as_float(row.get("kl_pred"))
        bacc_drop = as_float(row.get("drop_balanced_accuracy"))

        if psi_pred > args.psi_threshold:
            reasons.append("psi_pred")
        if psi_conf > args.psi_threshold:
            reasons.append("psi_conf")
        if kl_pred > args.kl_threshold:
            reasons.append("kl_pred")
        if bacc_drop > args.drop_threshold:
            reasons.append("bacc_drop")

        entry["alert"] = bool(reasons)
        entry["alert_reasons"] = "|".join(reasons) if reasons else "none"
        entry["n_alert_signals"] = len(reasons)
        entry["psi_threshold"] = args.psi_threshold
        entry["kl_threshold"] = args.kl_threshold
        entry["drop_threshold"] = args.drop_threshold

        if reasons:
            alerts.update(reasons)
            by_corruption[str(row.get("corruption"))] += 1
            by_severity[int(as_float(row.get("severity"), 0))] += 1

        report.append(entry)

    if not report:
        raise ValueError("No corrupted rows found in metrics.csv")

    out = write_csv(report, args.out)
    total = sum(1 for r in report if r["alert"])
    print(f"[done] drift report written to {out} ({len(report)} rows)")
    print(f"[info] alerts: {total}/{len(report)} conditions; threshold psi={args.psi_threshold}, kl={args.kl_threshold}, drop={args.drop_threshold}")
    print(f"[info] signal counts: {dict(alerts)}")
    print(f"[info] by corruption: {dict(by_corruption)}")
    print(f"[info] by severity: {dict(by_severity)}")


if __name__ == "__main__":
    main()
