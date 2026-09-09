#!/usr/bin/env python3
"""Trace-level paired bootstrap for the Table I F1 cells (audited v4 corpus, test split).

Inputs (read-only, audited): predicted_events.csv (per-prediction rows with match status)
and the test-split npz files (truth_count per trace). Per trace and method: TP = matched
predictions, FP = false positives, FN = truth_count - TP. Traces are resampled with
replacement (paired: the same trace draw for both methods), F1 recomputed per draw.
Writes f1_bootstrap.json to the reproduction output directory (ICASSP / EUSIPCO 2027 Table I). Deterministic (fixed seed).
Also asserts that the point P/R/F1 recomputed from the rows equal evaluation_summary.json.
"""
from __future__ import annotations
import csv, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repository root (experiments/conference_audit/<script>)
OUT = Path(os.environ.get("SDO_OUTPUT_DIR", ROOT / "reproduction_runs/conference"))
OUT.mkdir(parents=True, exist_ok=True)
V4 = ROOT / "code" / "results" / "controlled_benchmark_v4" / "confirmation_seed_9780000000"
REGIMES = ["nominal", "noise", "shape_mismatch", "pile_up"]
METHODS = ["classical_sdo", "full_sdo_unroll"]
B, SEED = 2000, 20260904

summary = {(r["method"], r["regime"]): r for r in json.loads((V4 / "evaluation_summary.json").read_text())["rows"] if r["split"] == "test"}
tp = defaultdict(int); fp = defaultdict(int)
for r in csv.DictReader(open(V4 / "predicted_events.csv", newline="")):
    if r["split"] != "test": continue
    key = (r["method"], r["regime"], r["trace_id"])
    if r["status"] == "matched": tp[key] += 1
    elif r["status"] == "false_positive": fp[key] += 1
    else: raise SystemExit(f"unexpected status {r['status']!r}")

def f1(TP, FP, FN):
    p = TP / (TP + FP) if TP + FP else 0.0; q = TP / (TP + FN) if TP + FN else 0.0
    return (2 * p * q / (p + q) if p + q else 0.0), p, q

out = {"resamples": B, "seed": SEED, "cells": {}, "paired_delta": {}}
rng = np.random.default_rng(SEED)
for reg in REGIMES:
    z = np.load(V4 / "inputs" / f"synthetic_test_{reg}.npz", allow_pickle=True)
    ids = list(z["trace_ids"]); truth = z["truth_count"].astype(int)
    n = len(ids)
    counts = {}
    for m in METHODS:
        TP = np.array([tp[(m, reg, t)] for t in ids]); FP = np.array([fp[(m, reg, t)] for t in ids]); FN = truth - TP
        assert (FN >= 0).all(), (m, reg)
        counts[m] = (TP, FP, FN)
        F, P, R = f1(TP.sum(), FP.sum(), FN.sum()); s = summary[(m, reg)]
        for a, b, nm in ((F, s["f1"], "f1"), (P, s["precision"], "precision"), (R, s["recall"], "recall")):
            assert abs(a - b) < 5e-5, (m, reg, nm, a, b)
    idx = rng.integers(0, n, size=(B, n))
    boot = {}
    for m in METHODS:
        TP, FP, FN = counts[m]
        boot[m] = np.array([f1(TP[i].sum(), FP[i].sum(), FN[i].sum())[0] for i in idx])
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        out["cells"][f"{m}|{reg}"] = {"f1_point": f1(TP.sum(), FP.sum(), FN.sum())[0], "ci95_lo": float(lo), "ci95_hi": float(hi),
                                      "half_width": float((hi - lo) / 2), "n_traces": int(n)}
    d = boot["full_sdo_unroll"] - boot["classical_sdo"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    out["paired_delta"][reg] = {"delta_point": out["cells"][f"full_sdo_unroll|{reg}"]["f1_point"] - out["cells"][f"classical_sdo|{reg}"]["f1_point"],
                                "ci95_lo": float(lo), "ci95_hi": float(hi), "contains_zero": bool(lo < 0 < hi)}
out["max_half_width"] = max(c["half_width"] for c in out["cells"].values())
(OUT / "f1_bootstrap.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("point values match evaluation_summary.json to 4 d.p.; max CI half-width", round(out["max_half_width"], 4))
for reg in REGIMES: print(f"  {reg:15s} dF1 {out['paired_delta'][reg]['delta_point']:+.4f}  95% CI [{out['paired_delta'][reg]['ci95_lo']:+.4f}, {out['paired_delta'][reg]['ci95_hi']:+.4f}]  zero inside: {out['paired_delta'][reg]['contains_zero']}")
