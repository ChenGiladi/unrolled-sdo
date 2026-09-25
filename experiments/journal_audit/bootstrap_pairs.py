#!/usr/bin/env python3
"""Trace-level paired bootstrap of F1 and detection AP between arms of different benchmark runs.

Generalizes the ICASSP bootstrap (bootstrap_f1_ci.py, one run, two methods) to arms taken from
different controlled-benchmark runs of the SAME seed namespace: the test inputs of every run are
checked to be byte-identical, so the draws are paired trace by trace.

F1: per trace TP (matched predictions), FP (false positives), FN = truth_count - TP from
predicted_events.csv; pooled over the resampled traces.
AP: greedy descending-score matching within +/-5 samples inside each trace (the EXP-19/EXP-21
definition) on the saved raw scores; a trace's hit flags do not depend on other traces, so a
resample reweights the pooled ranked list by trace multiplicity.

Usage:
  bootstrap_pairs.py --arm LABEL RUN_DIR METHOD [--arm ...] --pair A B [--pair ...] --output out.json
Deterministic (fixed seed). Point P/R/F1 are asserted against evaluation_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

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


sys.path.insert(0, str(_find_repo_root() / "code"))
from sdo_unroll.inference import find_events  # noqa: E402

REGIMES = ["nominal", "noise", "shape_mismatch", "pile_up"]
B, SEED, TOL = 2000, 20260925, 5


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def trace_counts(run, method, regime, ids, truth):
    tp, fp = defaultdict(int), defaultdict(int)
    with (run / "predicted_events.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "test" or row["method"] != method or row["regime"] != regime:
                continue
            if row["status"] == "matched":
                tp[row["trace_id"]] += 1
            elif row["status"] == "false_positive":
                fp[row["trace_id"]] += 1
    TP = np.array([tp[t] for t in ids])
    FP = np.array([fp[t] for t in ids])
    return TP, FP, truth - TP


def ap_table(run, method, regime, truths):
    """Per detection: (score, trace index, hit); hits by greedy matching inside each trace."""
    codes = np.load(run / "raw_predictions" / f"synthetic_test_{regime}_{method}.npz")["code"]
    rows = []
    for index, (truth, code) in enumerate(zip(truths, codes)):
        positions, heights = find_events(np.asarray(code, np.float64), np.nextafter(0.0, -1.0), minimum_distance=1)
        order = np.argsort(-heights, kind="stable")
        used = set()
        for j in order:
            distance = np.abs(truth - positions[j])
            free = [k for k in np.argsort(distance, kind="stable") if distance[k] <= TOL and k not in used]
            hit = 0
            if free:
                used.add(int(free[0]))
                hit = 1
            rows.append((float(heights[j]), index, hit))
    rows.sort(key=lambda item: -item[0])
    return np.array([r[1] for r in rows], dtype=np.int64), np.array([r[2] for r in rows], dtype=np.float64)


def weighted_ap(trace_of, hits, weights, n_true):
    w = weights[trace_of]
    ctp = np.cumsum(w * hits)
    cnt = np.cumsum(w)
    precision = np.where(cnt > 0, ctp / np.maximum(cnt, 1e-12), 0.0)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(envelope * w * hits) / max(n_true, 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=3, action="append", metavar=("LABEL", "RUN_DIR", "METHOD"), required=True)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = {label: (Path(run), method) for label, run, method in args.arm}
    out = {"resamples": B, "seed": SEED, "arms": {k: [str(v[0]), v[1]] for k, v in arms.items()},
           "cells": {}, "paired_delta": {}}
    rng = np.random.default_rng(SEED)
    for regime in REGIMES:
        reference = None
        for label, (run, method) in arms.items():
            z = np.load(run / "inputs" / f"synthetic_test_{regime}.npz")
            if reference is None:
                reference = z
            elif not (np.array_equal(z["signal"], reference["signal"]) and np.array_equal(z["trace_ids"], reference["trace_ids"])):
                raise SystemExit(f"{label}: test inputs of {regime} differ from the first arm; not a paired comparison")
        ids = [str(t) for t in reference["trace_ids"]]
        truth = reference["truth_count"].astype(int)
        truths = [reference["truth_positions"][i][: truth[i]] for i in range(len(ids))]
        n = len(ids)
        idx = rng.integers(0, n, size=(B, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
        f1_boot, ap_boot = {}, {}
        for label, (run, method) in arms.items():
            TP, FP, FN = trace_counts(run, method, regime, ids, truth)
            summary = {(r["method"], r["regime"], r["split"]): r for r in json.loads((run / "evaluation_summary.json").read_text())["rows"]}
            F, P, R = f1(TP.sum(), FP.sum(), FN.sum())
            s = summary[(method, regime, "test")]
            for a, b, name in ((F, s["f1"], "f1"), (P, s["precision"], "precision"), (R, s["recall"], "recall")):
                if abs(a - b) > 5e-5:
                    raise SystemExit(f"{label} {regime} {name}: recomputed {a} vs summary {b}")
            f1_boot[label] = np.array([f1((w * TP).sum(), (w * FP).sum(), (w * FN).sum())[0] for w in weights])
            trace_of, hits = ap_table(run, method, regime, truths)
            ap_point = weighted_ap(trace_of, hits, np.ones(n), float(truth.sum()))
            ap_boot[label] = np.array([weighted_ap(trace_of, hits, w, float((w * truth).sum())) for w in weights])
            lo, hi = np.percentile(f1_boot[label], [2.5, 97.5])
            alo, ahi = np.percentile(ap_boot[label], [2.5, 97.5])
            out["cells"][f"{label}|{regime}"] = {
                "f1_point": F, "f1_ci95": [float(lo), float(hi)], "precision": P, "recall": R,
                "ap_point": ap_point, "ap_ci95": [float(alo), float(ahi)], "n_traces": n}
        for a, b in args.pair:
            key = f"{a} - {b}|{regime}"
            df = f1_boot[a] - f1_boot[b]
            da = ap_boot[a] - ap_boot[b]
            out["paired_delta"][key] = {
                "f1_delta": out["cells"][f"{a}|{regime}"]["f1_point"] - out["cells"][f"{b}|{regime}"]["f1_point"],
                "f1_ci95": [float(v) for v in np.percentile(df, [2.5, 97.5])],
                "ap_delta": out["cells"][f"{a}|{regime}"]["ap_point"] - out["cells"][f"{b}|{regime}"]["ap_point"],
                "ap_ci95": [float(v) for v in np.percentile(da, [2.5, 97.5])],
            }
    out["max_f1_half_width"] = max((c["f1_ci95"][1] - c["f1_ci95"][0]) / 2 for c in out["cells"].values())
    out["max_ap_half_width"] = max((c["ap_ci95"][1] - c["ap_ci95"][0]) / 2 for c in out["cells"].values())
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for key, d in out["paired_delta"].items():
        print(f"{key:48s} dF1 {d['f1_delta']:+.3f} [{d['f1_ci95'][0]:+.3f}, {d['f1_ci95'][1]:+.3f}]   dAP {d['ap_delta']:+.3f} [{d['ap_ci95'][0]:+.3f}, {d['ap_ci95'][1]:+.3f}]")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
