#!/usr/bin/env python3
"""EXP-22 - sensitivity of test F1 to the threshold-selection rule.

The controlled benchmark selects each method's single detection threshold on NOMINAL validation
signals only (lowest threshold within 0.02 of the maximum micro-F1 with precision >= 0.80). This
analysis re-scores saved benchmark runs, with no new inference:

  rule "nominal"      the benchmark rule as run (must reproduce selected_thresholds.json);
  rule "all_regimes"  the same rule on the four validation regimes pooled.

Both rules use validation data only and are applied identically to every method. Test F1 per
regime is recomputed with the benchmark's own peak extraction and one-to-one matcher.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
def _find_repo_root():
    """The nearest ancestor holding code/sdo_unroll: the paper folder or the repository root."""
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate the root containing code/sdo_unroll")


CODE = _find_repo_root() / "code"
sys.path.insert(0, str(CODE))
from scripts import evaluate  # noqa: E402
from scripts.controlled_benchmark_v4 import select_stable_threshold_from_rows  # noqa: E402

REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")


def load(run: Path, split: str, regime: str, method: str):
    inputs = np.load(run / "inputs" / f"synthetic_{split}_{regime}.npz")
    codes = np.load(run / "raw_predictions" / f"synthetic_{split}_{regime}_{method}.npz")["code"]
    records = [SimpleNamespace(truth_positions=inputs["truth_positions"][i][: inputs["truth_count"][i]]) for i in range(len(codes))]
    outputs = [SimpleNamespace(score=np.asarray(c, dtype=np.float64)) for c in codes]
    return records, outputs


def select(records, outputs, grid, tolerance, minimum_distance):
    _, rows = evaluate.tune_threshold("m", records, outputs, tolerance=tolerance, minimum_distance=minimum_distance,
                                      grid_size=grid, selection_regimes=("pooled",))
    threshold, details = select_stable_threshold_from_rows(rows)
    return threshold, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "RUN_DIR", "METHOD"), required=True)
    parser.add_argument("--output", type=Path, default=HERE / "metrics.json")
    args = parser.parse_args()
    out = {"experiment": "EXP-22", "rules": ["nominal", "all_regimes"], "runs": {}}
    for label, run, method in args.run:
        run = Path(run)
        meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
        tol = int(meta["metrics"]["tolerance_samples"])
        mind = int(meta["metrics"]["minimum_distance_samples"])
        grid = int(meta["effective_settings"]["threshold_grid_size"])
        stored = json.loads((run / "selected_thresholds.json").read_text(encoding="utf-8"))[method]["threshold"]
        val = {reg: load(run, "validation", reg, method) for reg in REGIMES}
        test = {reg: load(run, "test", reg, method) for reg in REGIMES}
        entry = {"run": str(run), "method": method}
        for rule, regs in (("nominal", ("nominal",)), ("all_regimes", REGIMES)):
            records = [r for reg in regs for r in val[reg][0]]
            outputs = [o for reg in regs for o in val[reg][1]]
            threshold, details = select(records, outputs, grid, tol, mind)
            # saved scores are float32; the run selected on float64, so allow float32 rounding here
            if rule == "nominal" and abs(threshold - stored) > 1e-6 * max(1.0, abs(stored)):
                raise SystemExit(f"{label}: nominal rule gives {threshold} but the run stored {stored}")
            scores = {}
            for reg in REGIMES:
                tp, fp, fn, p, r, f = evaluate.micro_event_counts(test[reg][0], test[reg][1], threshold,
                                                                  tolerance=tol, minimum_distance=mind)
                scores[reg] = {"f1": f, "precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn}
            if rule == "nominal":
                summary = {(r["method"], r["regime"], r["split"]): r for r in json.loads((run / "evaluation_summary.json").read_text(encoding="utf-8"))["rows"]}
                for reg in REGIMES:
                    if abs(scores[reg]["f1"] - summary[(method, reg, "test")]["f1"]) > 5e-4:
                        raise SystemExit(f"{label} {reg}: re-scored F1 {scores[reg]['f1']} vs stored {summary[(method, reg, 'test')]['f1']}")
            entry[rule] = {"threshold": threshold, "test": scores,
                           "selected_validation_f1": details.get("selected_validation_f1")}
        out["runs"][label] = entry
        print(f"{label:28s} thr nominal {entry['nominal']['threshold']:.4f} all {entry['all_regimes']['threshold']:.4f} | "
              + " ".join(f"{reg[:4]} {entry['nominal']['test'][reg]['f1']:.3f}->{entry['all_regimes']['test'][reg]['f1']:.3f}" for reg in REGIMES), flush=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
