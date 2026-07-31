#!/usr/bin/env python3
"""Aggregate Unrolled-SDO F1 across completed evaluation seed folders."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_directories", nargs="+", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    values: dict[tuple[str, str], list[tuple[str, float]]] = {}
    sources: list[str] = []
    for directory in args.evaluation_directories:
        summary = (directory / "evaluation_summary.csv").resolve()
        sources.append(str(summary))
        seed = directory.name.removeprefix("seed_")
        with summary.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["method"] != "full_sdo_unroll":
                    continue
                if row["dataset"] == "synthetic" and row["split"] == "test" and row["regime"] != "overall":
                    key = ("synthetic", row["regime"])
                elif row["dataset"] == "cs137_local_surrogate" and row["regime"] == "locked_windows":
                    key = ("cs137_local_surrogate", "locked_windows")
                else:
                    continue
                values.setdefault(key, []).append((seed, float(row["f1"])))
    rows: list[dict[str, object]] = []
    for (dataset, regime), entries in sorted(values.items()):
        entries.sort()
        f1 = np.asarray([value for _, value in entries], dtype=float)
        row: dict[str, object] = {
            "dataset": dataset,
            "regime": regime,
            "n_seeds": f1.size,
            "f1_mean": float(f1.mean()),
            "f1_sample_sd": float(f1.std(ddof=1)) if f1.size > 1 else 0.0,
            "f1_min": float(f1.min()),
            "f1_max": float(f1.max()),
        }
        row.update({f"f1_seed_{seed}": value for seed, value in entries})
        rows.append(row)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    args.output_json.write_text(
        json.dumps(
            {
                "method": "Unrolled-SDO",
                "selection_policy": "primary seed chosen by validation loss before test evaluation",
                "aggregation": "arithmetic mean and sample standard deviation over three trained seeds",
                "sources": sources,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.output_csv}")


if __name__ == "__main__":
    main()
