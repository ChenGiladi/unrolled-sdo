#!/usr/bin/env python3
"""Paired, regime-stratified bootstrap comparison of two confirmation runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
METHOD = "full_sdo_unroll"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_trace_metrics", type=Path)
    parser.add_argument("candidate_trace_metrics", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=9_170_090_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def f1(counts: np.ndarray) -> np.ndarray:
    denominator = 2.0 * counts[..., 0] + counts[..., 1] + counts[..., 2]
    return np.divide(
        2.0 * counts[..., 0],
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )


def load(path: Path) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, dict[str, np.ndarray]] = {regime: {} for regime in REGIMES}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (
                row["dataset"] != "synthetic"
                or row["split"] != "test"
                or row["method"] != METHOD
                or row["regime"] not in groups
            ):
                continue
            trace_id = row["trace_id"]
            if trace_id in groups[row["regime"]]:
                raise ValueError(f"duplicate trace row: {row['regime']}/{trace_id}")
            groups[row["regime"]][trace_id] = np.asarray(
                [int(row["tp"]), int(row["fp"]), int(row["fn"])], dtype=np.int64
            )
    if any(not groups[regime] for regime in REGIMES):
        raise RuntimeError(f"missing one or more required test regimes in {path}")
    return groups


def main() -> None:
    args = arguments()
    if args.resamples < 100 or not 0.0 < args.confidence < 1.0:
        raise ValueError("invalid bootstrap settings")
    control_path = args.control_trace_metrics.resolve()
    candidate_path = args.candidate_trace_metrics.resolve()
    control = load(control_path)
    candidate = load(candidate_path)
    rng = np.random.default_rng(args.seed)
    alpha = (1.0 - args.confidence) / 2.0
    rows: list[dict[str, object]] = []
    bootstrap_differences: list[np.ndarray] = []

    for regime in REGIMES:
        control_ids = sorted(control[regime])
        candidate_ids = sorted(candidate[regime])
        if control_ids != candidate_ids:
            raise ValueError(f"control/candidate trace IDs differ for {regime}")
        control_values = np.stack([control[regime][trace_id] for trace_id in control_ids])
        candidate_values = np.stack([candidate[regime][trace_id] for trace_id in control_ids])
        n = len(control_ids)
        indices = rng.integers(0, n, size=(args.resamples, n), endpoint=False)
        control_samples = f1(control_values[indices].sum(axis=1))
        candidate_samples = f1(candidate_values[indices].sum(axis=1))
        differences = candidate_samples - control_samples
        bootstrap_differences.append(differences)
        control_observed = float(f1(control_values.sum(axis=0)))
        candidate_observed = float(f1(candidate_values.sum(axis=0)))
        low, high = np.quantile(differences, [alpha, 1.0 - alpha])
        rows.append(
            {
                "scope": regime,
                "n_paired_traces": n,
                "control_f1": control_observed,
                "candidate_f1": candidate_observed,
                "candidate_minus_control_f1": candidate_observed - control_observed,
                "difference_ci_low": float(low),
                "difference_ci_high": float(high),
            }
        )

    macro_samples = np.mean(np.stack(bootstrap_differences), axis=0)
    control_macro = float(np.mean([float(row["control_f1"]) for row in rows]))
    candidate_macro = float(np.mean([float(row["candidate_f1"]) for row in rows]))
    low, high = np.quantile(macro_samples, [alpha, 1.0 - alpha])
    rows.append(
        {
            "scope": "four_regime_macro",
            "n_paired_traces": sum(int(row["n_paired_traces"]) for row in rows),
            "control_f1": control_macro,
            "candidate_f1": candidate_macro,
            "candidate_minus_control_f1": candidate_macro - control_macro,
            "difference_ci_low": float(low),
            "difference_ci_high": float(high),
        }
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "status": "complete",
        "method": "paired trace bootstrap stratified by regime; macro is mean regime F1",
        "model_method": METHOD,
        "regimes": list(REGIMES),
        "resamples": args.resamples,
        "seed": args.seed,
        "confidence": args.confidence,
        "control_trace_metrics": str(control_path),
        "control_sha256": sha256(control_path),
        "candidate_trace_metrics": str(candidate_path),
        "candidate_sha256": sha256(candidate_path),
        "output_csv": str(args.output_csv.resolve()),
    }
    args.output_json.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
