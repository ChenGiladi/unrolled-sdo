#!/usr/bin/env python3
"""EXP-06: protocol-matched latency for every arm, one process, one population.

Pre-registered in not_for_submission/internal_audit/exp06_preregistration.md before
execution.

The manuscript's 1.339 ms/trace for Unrolled-SDO was produced with runtime_repeats=1
and warmup="none" on an unpinned 16-CPU host. The EXP-05 ISTA timings used a different
estimator entirely (median over 3 repeats of the mean across 64 traces). Neither
supports an ordering between them. This run puts every arm through the repository's
OWN timing function -- scripts.evaluate.timed_inference, the one that produced the
manuscript number -- on identical traces, with warm-up and single-thread execution, so
the result is comparable to the paper's own claim.

Timing only. No threshold is selected, no accuracy is recomputed, no manuscript value
is edited. Validation traces only, so the quarantined test set is untouched.
"""
# Thread pinning MUST precede the NumPy import.
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(ROOT, "code", "sdo_unroll")):  # the paper folder or the repository root
    if os.path.dirname(ROOT) == ROOT:
        raise RuntimeError("could not locate the root containing code/sdo_unroll")
    ROOT = os.path.dirname(ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.join(ROOT, "code"))
from scripts.evaluate import timed_inference  # noqa: E402

BENCH = os.path.join(
    ROOT, "code/results/controlled_benchmark_v4/confirmation_seed_9780000000"
)
MODEL_JSON = os.path.join(
    ROOT, "code/results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json"
)

WARMUP_TRACES = 8
REPEATS = 5

# (label, method, ista_iterations); ista_* is inert for non-ISTA branches.
ARMS = [
    ("full_sdo_unroll", "full_sdo_unroll", 80),
    ("ista_7", "nonnegative_ista", 7),
    ("ista_15", "nonnegative_ista", 15),
    ("ista_30", "nonnegative_ista", 30),
    ("ista_80", "nonnegative_ista", 80),
    ("matched_filter", "matched_filter", 80),
]


def load(split, regime):
    """Frozen revision-4 traces; identical arrays for every arm."""
    inp = np.load(f"{BENCH}/inputs/synthetic_{split}_{regime}.npz", allow_pickle=True)
    pred = np.load(
        f"{BENCH}/raw_predictions/synthetic_{split}_{regime}_classical_sdo.npz",
        allow_pickle=True,
    )
    return (np.asarray(inp["signal"], dtype=np.float64),
            np.asarray(pred["kernel"], dtype=np.float64))


def time_arm(method, iters, signals, kernels, parameters):
    """Median and MAD of per-trace latency, after a discarded warm-up."""
    n = signals.shape[0]
    for i in range(min(WARMUP_TRACES, n)):
        timed_inference(method, signals[i], parameters, kernels[i], repeats=1,
                        ista_iterations=iters, ista_lambda_factor=1.0,
                        ista_step_safety=0.98, full_sdo_score="code")
    per_trace = []
    for i in range(n):
        rec = timed_inference(method, signals[i], parameters, kernels[i],
                              repeats=REPEATS, ista_iterations=iters,
                              ista_lambda_factor=1.0, ista_step_safety=0.98,
                              full_sdo_score="code")
        per_trace.append(float(rec.runtime_seconds))
    a = np.asarray(per_trace, dtype=np.float64)
    med = float(np.median(a))
    return med, float(np.median(np.abs(a - med))), int(a.size)


def main():
    with open(MODEL_JSON) as f:
        parameters = json.load(f)

    signals, kernels = load("validation", "nominal")
    print(f"population: validation/nominal, {signals.shape[0]} traces, "
          f"length {signals.shape[1]}", flush=True)
    print(f"warm-up {WARMUP_TRACES} traces/arm, repeats={REPEATS}, "
          f"threads pinned to 1\n", flush=True)

    results = {}
    for label, method, iters in ARMS:
        med, mad, n = time_arm(method, iters, signals, kernels, parameters)
        results[label] = dict(arm=label, method=method, iterations=iters,
                              median_ms=med * 1e3, mad_ms=mad * 1e3,
                              n_traces=n, repeats=REPEATS,
                              warmup_traces=WARMUP_TRACES, threads=1)
        print(f"  {label:18s} {med*1e3:8.3f} ms  (MAD {mad*1e3:6.3f})", flush=True)

    # Pre-registered decision rule.
    u, i30 = results["full_sdo_unroll"], results["ista_30"]
    d = i30["median_ms"] - u["median_ms"]
    s = max(u["mad_ms"], i30["mad_ms"])
    print("\n=== pre-registered decision rule ===", flush=True)
    print(f"  unrolled  = {u['median_ms']:.3f} ms (MAD {u['mad_ms']:.3f})", flush=True)
    print(f"  ISTA-30   = {i30['median_ms']:.3f} ms (MAD {i30['mad_ms']:.3f})", flush=True)
    print(f"  d = {d:+.3f} ms,  s = {s:.3f} ms", flush=True)
    if d < -s:
        verdict = ("DOMINATION CONFIRMED - ISTA-30 faster AND more accurate")
    elif abs(d) <= s:
        verdict = ("EQUAL LATENCY within spread - higher accuracy at equal cost; "
                   "speed claim unsupported against this baseline")
    else:
        verdict = ("TRADE-OFF - ISTA-30 genuinely slower; Unrolled-SDO holds a "
                   "defensible operating point")
    print(f"  VERDICT: {verdict}", flush=True)

    results["_verdict"] = dict(d_ms=d, s_ms=s, verdict=verdict,
                               manuscript_unrolled_ms=1.339,
                               exp05_ista30_ms=1.258)
    out = os.path.join(HERE, "metrics.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwritten: {out}", flush=True)


if __name__ == "__main__":
    main()
