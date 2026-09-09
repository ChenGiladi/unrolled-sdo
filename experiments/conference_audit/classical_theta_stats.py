#!/usr/bin/env python3
"""Per-regime statistics of the classical solver's per-trace refined response on the
audited v4 corpus (test split). trace_metrics.csv holds, for method classical_sdo, the
per-trace (kappa, beta) reported by the solver: the mean over the trace's active atoms
after the bounded refinement, or the prior mean (3.2, 0.12) when the trace has no active
atom. Writes classical_theta.json to the reproduction output directory (ICASSP / EUSIPCO 2027). Read-only on inputs; deterministic.
"""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repository root (experiments/conference_audit/<script>)
OUT = Path(os.environ.get("SDO_OUTPUT_DIR", ROOT / "reproduction_runs/conference"))
OUT.mkdir(parents=True, exist_ok=True)
V4 = ROOT / "code" / "results" / "controlled_benchmark_v4" / "confirmation_seed_9780000000"
vals = {}
for r in csv.DictReader(open(V4 / "trace_metrics.csv", newline="")):
    if r["split"] != "test" or r["method"] != "classical_sdo": continue
    vals.setdefault(r["regime"], []).append((float(r["inference_kappa"]), float(r["inference_beta"])))
out = {}
for reg, v in sorted(vals.items()):
    a = np.array(v)
    out[reg] = {"n_traces": int(len(a)), "kappa_mean": float(a[:, 0].mean()), "kappa_median": float(np.median(a[:, 0])),
                "beta_mean": float(a[:, 1].mean()), "beta_median": float(np.median(a[:, 1])),
                "kappa_min": float(a[:, 0].min()), "kappa_max": float(a[:, 0].max()),
                "beta_min": float(a[:, 1].min()), "beta_max": float(a[:, 1].max())}
(OUT / "classical_theta.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
for reg, o in out.items(): print(f"{reg:15s} n={o['n_traces']} kappa mean {o['kappa_mean']:.3f} median {o['kappa_median']:.3f} [{o['kappa_min']:.2f},{o['kappa_max']:.2f}] | beta mean {o['beta_mean']:.4f} median {o['beta_median']:.4f} [{o['beta_min']:.3f},{o['beta_max']:.3f}]")
