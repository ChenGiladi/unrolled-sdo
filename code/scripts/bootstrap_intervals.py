#!/usr/bin/env python3
"""Trace-bootstrap confidence intervals for independent synthetic event F1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_metrics", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--confidence", type=float, default=0.95)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def micro_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denominator = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def main() -> None:
    args = parse_args()
    if args.resamples < 100 or not 0.0 < args.confidence < 1.0:
        raise ValueError("invalid bootstrap settings")
    source = args.trace_metrics.resolve()
    groups: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] == "synthetic" and row["split"] == "test":
                groups[(row["method"], row["regime"])].append(
                    (int(row["tp"]), int(row["fp"]), int(row["fn"]))
                )
    if not groups:
        raise RuntimeError("no independent synthetic test rows found")

    alpha = (1.0 - args.confidence) / 2.0
    rng = np.random.default_rng(args.seed)
    output: list[dict[str, object]] = []
    for method, regime in sorted(groups):
        values = np.asarray(groups[(method, regime)], dtype=np.int64)
        n = values.shape[0]
        indices = rng.integers(0, n, size=(args.resamples, n), endpoint=False)
        sums = values[indices].sum(axis=1)
        samples = micro_f1(sums[:, 0], sums[:, 1], sums[:, 2])
        observed = float(micro_f1(values[:, 0].sum(), values[:, 1].sum(), values[:, 2].sum()))
        low, high = np.quantile(samples, [alpha, 1.0 - alpha])
        output.append(
            {
                "method": method,
                "regime": regime,
                "n_independent_traces": n,
                "resamples": args.resamples,
                "confidence": args.confidence,
                "f1_observed": observed,
                "f1_ci_low": float(low),
                "f1_ci_high": float(high),
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    provenance = {
        "method": "nonparametric trace bootstrap of micro-aggregated F1",
        "statistical_unit": "independently generated synthetic test trace",
        "locked_cs137_excluded": True,
        "percentile_interval": True,
        "seed": args.seed,
        "resamples": args.resamples,
        "confidence": args.confidence,
        "source": str(source),
        "source_sha256": sha256(source),
        "output_csv": str(args.output_csv.resolve()),
    }
    args.output_json.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote {args.output_csv} ({len(output)} groups)")


if __name__ == "__main__":
    main()
