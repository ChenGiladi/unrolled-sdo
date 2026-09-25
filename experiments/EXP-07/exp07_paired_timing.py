#!/usr/bin/env python3
"""EXP-07: interleaved, paired per-trace latency.

Pre-registered in not_for_submission/internal_audit/exp07_preregistration.md before
execution.

EXP-06 timed each arm as a block, which confounds the arm with drift over the run. Two
identical repetitions returned different verdicts. Here every arm is timed back to back
on the SAME trace before moving on, so drift applies equally to all arms and cancels in
the per-trace difference.

Timing only. No accuracy is recomputed and no manuscript value is edited. Validation
traces only; the quarantined test split is untouched.
"""
# Thread pinning MUST precede the NumPy import.
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "code", "sdo_unroll")):  # the paper folder or the repository root
    parent = os.path.dirname(ROOT)
    if parent == ROOT:
        raise RuntimeError("could not locate the root containing code/sdo_unroll")
    ROOT = parent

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
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20260813
ALPHA = 0.025  # Bonferroni over the two pre-registered comparisons

ARMS = [
    ("full_sdo_unroll", "full_sdo_unroll", 80),
    ("ista_15", "nonnegative_ista", 15),
    ("ista_30", "nonnegative_ista", 30),
]


def load(split, regime):
    inp = np.load(f"{BENCH}/inputs/synthetic_{split}_{regime}.npz", allow_pickle=True)
    pred = np.load(
        f"{BENCH}/raw_predictions/synthetic_{split}_{regime}_classical_sdo.npz",
        allow_pickle=True,
    )
    return (np.asarray(inp["signal"], dtype=np.float64),
            np.asarray(pred["kernel"], dtype=np.float64))


def one(method, iters, signal, kernel, parameters, repeats):
    rec = timed_inference(method, signal, parameters, kernel, repeats=repeats,
                          ista_iterations=iters, ista_lambda_factor=1.0,
                          ista_step_safety=0.98, full_sdo_score="code")
    return float(rec.runtime_seconds)


def boot_ci(diff, rng):
    idx = rng.integers(0, diff.size, size=(BOOTSTRAP, diff.size))
    meds = np.median(diff[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    with open(MODEL_JSON) as f:
        parameters = json.load(f)
    signals, kernels = load("validation", "nominal")
    n = signals.shape[0]
    print(f"population: validation/nominal, {n} traces, length {signals.shape[1]}",
          flush=True)
    print(f"INTERLEAVED; warm-up {WARMUP_TRACES}, repeats={REPEATS}, threads=1\n",
          flush=True)

    for label, method, iters in ARMS:
        for i in range(min(WARMUP_TRACES, n)):
            one(method, iters, signals[i], kernels[i], parameters, 1)

    per_trace = {label: np.empty(n) for label, _, _ in ARMS}
    for i in range(n):
        for label, method, iters in ARMS:          # all arms on THIS trace, back to back
            per_trace[label][i] = one(method, iters, signals[i], kernels[i],
                                      parameters, REPEATS)

    results = {"n_traces": n, "repeats": REPEATS, "interleaved": True, "arms": {}}
    print(f"{'arm':<18}{'median ms':>11}{'MAD':>9}")
    for label, _, _ in ARMS:
        a = per_trace[label] * 1e3
        med = float(np.median(a))
        results["arms"][label] = dict(
            median_ms=med, mad_ms=float(np.median(np.abs(a - med))),
            mean_ms=float(np.mean(a)), per_trace_ms=a.tolist())
        print(f"{label:<18}{med:>11.3f}{results['arms'][label]['mad_ms']:>9.3f}",
              flush=True)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base = per_trace["full_sdo_unroll"] * 1e3
    results["comparisons"] = {}
    print("\n=== paired per-trace differences (arm - unrolled), ms ===", flush=True)
    for label in ("ista_15", "ista_30"):
        d = per_trace[label] * 1e3 - base
        med = float(np.median(d))
        lo, hi = boot_ci(d, rng)
        stat, p = wilcoxon(d)
        if lo > 0:
            verdict = f"{label} genuinely SLOWER than Unrolled-SDO"
        elif hi < 0:
            verdict = f"{label} genuinely FASTER than Unrolled-SDO"
        else:
            verdict = f"{label} NOT DISTINGUISHABLE from Unrolled-SDO"
        results["comparisons"][label] = dict(
            median_paired_diff_ms=med, ci_lo=lo, ci_hi=hi,
            wilcoxon_stat=float(stat), wilcoxon_p=float(p),
            alpha_bonferroni=ALPHA, verdict=verdict)
        print(f"  {label:<9} median {med:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"Wilcoxon p={p:.3g}", flush=True)
        print(f"            -> {verdict}", flush=True)

    out = os.path.join(HERE, "metrics.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwritten: {out}", flush=True)


if __name__ == "__main__":
    main()
