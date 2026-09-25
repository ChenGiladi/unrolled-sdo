#!/usr/bin/env python3
"""EXP-08: the energy axis -- does joint estimation buy anything ISTA cannot?

Pre-registered in not_for_submission/internal_audit/exp08_preregistration.md before
execution.

Detection is the axis Unrolled-SDO loses. Energy is where "double optimization" would
pay, because the keV conversion uses each arm's OWN recovered kernel:

    energy_keV = coefficient * signal_scale_adc * energy_keV_per_adc * kernel.sum()

Plain ISTA is handed a kernel; the unrolled model estimates its own. truth_energies_kev
is in the frozen corpus and has never been used in any arm comparison.

Read-out only: frozen test corpus, frozen per-arm thresholds selected earlier on nominal
validation, repository's own matching and conversion. No threshold selected, no model
tuned, no manuscript value edited.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(ROOT, "code", "sdo_unroll")):  # the paper folder or the repository root
    if os.path.dirname(ROOT) == ROOT:
        raise RuntimeError("could not locate the root containing code/sdo_unroll")
    ROOT = os.path.dirname(ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "code"))

from sdo_unroll.baselines import (  # noqa: E402
    connected_component_amplitudes, matched_filter, nonnegative_ista,
)
from sdo_unroll.inference import find_events  # noqa: E402
from sdo_unroll.metrics import match_events  # noqa: E402

BENCH = os.path.join(ROOT,
                     "code/results/controlled_benchmark_v4/confirmation_seed_9780000000")
REGIMES = ["nominal", "noise", "shape_mismatch", "pile_up"]
TOL = 5
MIN_DIST = 1
SIGNAL_SCALE_ADC = 200.0
ENERGY_KEV_PER_ADC = 0.089
BOOTSTRAP = 10_000
SEED = 20260813
ALPHA = 0.0125  # Bonferroni over 4 comparisons

# label -> (kind, iterations, frozen threshold selected on nominal validation)
ARMS = {
    "unrolled":       ("frozen", None, 0.2924028595753187),
    "ista_15":        ("ista",   15,   0.13489975270298046),
    "ista_30":        ("ista",   30,   0.14567203056144085),
    "ista_80":        ("ista",   80,   0.1460988195983132),
    "matched_filter": ("mf",     None, 0.1460988195983132),
}


def load(regime):
    inp = np.load(f"{BENCH}/inputs/synthetic_test_{regime}.npz", allow_pickle=True)
    cls = np.load(f"{BENCH}/raw_predictions/synthetic_test_{regime}_classical_sdo.npz",
                  allow_pickle=True)
    unr = np.load(f"{BENCH}/raw_predictions/synthetic_test_{regime}_full_sdo_unroll.npz",
                  allow_pickle=True)
    return (np.asarray(inp["signal"], dtype=np.float64),
            np.asarray(inp["truth_positions"]),
            np.asarray(inp["truth_energies_kev"], dtype=np.float64),
            np.asarray(cls["kernel"], dtype=np.float64),
            np.asarray(unr["code"], dtype=np.float64),
            np.asarray(unr["kernel"], dtype=np.float64))


def energies_for(code, kernel, threshold):
    """Repository's own read-out: peaks -> component amplitudes -> keV."""
    positions, _ = find_events(code, threshold, minimum_distance=MIN_DIST)
    if positions.size == 0:
        return positions, np.empty(0)
    coeffs = connected_component_amplitudes(code, positions,
                                            maximum_radius=kernel.size)
    conversion = SIGNAL_SCALE_ADC * ENERGY_KEV_PER_ADC * float(kernel.sum())
    return positions, coeffs * conversion


def main():
    # key: (regime, trace index, truth index) -> {arm: abs pct error}
    per_event = {}
    per_arm_all = {a: [] for a in ARMS}

    for regime in REGIMES:
        sig, tpos, tener, ckern, ucode, ukern = load(regime)
        n = sig.shape[0]
        for i in range(n):
            truth_p = np.asarray(tpos[i], dtype=int).reshape(-1)
            keep = truth_p >= 0
            truth_p, truth_e = truth_p[keep], np.asarray(tener[i]).reshape(-1)[keep]
            if truth_p.size == 0:
                continue
            for label, (kind, iters, thr) in ARMS.items():
                if kind == "frozen":
                    code, kern = ucode[i], ukern[i]
                elif kind == "ista":
                    r = nonnegative_ista(sig[i], ckern[i], n_iterations=iters)
                    code = np.asarray(r["code"], dtype=np.float64).reshape(-1)
                    kern = np.asarray(r["kernel"], dtype=np.float64).reshape(-1)
                else:
                    r = matched_filter(sig[i], ckern[i], peak_radius=3)
                    code = np.asarray(r["code"], dtype=np.float64).reshape(-1)
                    kern = np.asarray(r["kernel"], dtype=np.float64).reshape(-1)

                pos, est = energies_for(code, kern, thr)
                if pos.size == 0:
                    continue
                pairs, _, _ = match_events(truth_p, pos, TOL)
                for ti, pi in pairs:
                    denom = max(abs(float(truth_e[ti])), np.finfo(float).eps)
                    pct = 100.0 * abs(float(est[pi]) - float(truth_e[ti])) / denom
                    per_arm_all[label].append(pct)
                    per_event.setdefault((regime, i, int(ti)), {})[label] = pct
        print(f"  {regime:16s} done", flush=True)

    results = {"per_arm": {}, "constants": dict(
        signal_scale_adc=SIGNAL_SCALE_ADC, energy_kev_per_adc=ENERGY_KEV_PER_ADC,
        tolerance=TOL)}
    print(f"\n{'arm':<16}{'pairs':>8}{'median |%err|':>15}")
    for label in ARMS:
        a = np.asarray(per_arm_all[label], dtype=np.float64)
        med = float(np.median(a)) if a.size else float("nan")
        results["per_arm"][label] = dict(n_pairs=int(a.size), median_abs_pct_err=med)
        print(f"{label:<16}{a.size:>8}{med:>15.3f}")

    common = [k for k, v in per_event.items() if len(v) == len(ARMS)]
    print(f"\ncommon subset matched by ALL arms: {len(common)} events", flush=True)
    results["common_subset"] = {"n_events": len(common), "arms": {}}
    if not common:
        print("  EMPTY -- no paired comparison possible")
        json.dump(results, open(os.path.join(HERE, "metrics.json"), "w"), indent=2)
        return

    mat = {a: np.asarray([per_event[k][a] for k in common], dtype=np.float64)
           for a in ARMS}
    print(f"\n{'arm':<16}{'median |%err| (common)':>26}")
    for label in ARMS:
        med = float(np.median(mat[label]))
        results["common_subset"]["arms"][label] = dict(median_abs_pct_err=med)
        print(f"{label:<16}{med:>26.3f}")

    rng = np.random.default_rng(SEED)
    base = mat["unrolled"]
    results["comparisons"] = {}
    print("\n=== paired differences on the common subset (arm - unrolled), %pts ===")
    for label in ARMS:
        if label == "unrolled":
            continue
        d = mat[label] - base
        med = float(np.median(d))
        idx = rng.integers(0, d.size, size=(BOOTSTRAP, d.size))
        meds = np.median(d[idx], axis=1)
        lo, hi = float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))
        try:
            stat, p = wilcoxon(d)
        except ValueError:
            stat, p = float("nan"), float("nan")
        if lo > 0:
            v = "unrolled BETTER (arm has larger error)"
        elif hi < 0:
            v = "unrolled WORSE (arm has smaller error)"
        else:
            v = "not distinguishable"
        results["comparisons"][label] = dict(
            median_paired_diff_pct_points=med, ci_lo=lo, ci_hi=hi,
            wilcoxon_p=float(p), alpha_bonferroni=ALPHA, verdict=v)
        print(f"  {label:<16} median {med:+8.3f}  95% CI [{lo:+7.3f}, {hi:+7.3f}]  "
              f"p={p:.3g}  -> {v}")

    # Pre-registered decision rule.
    u = results["common_subset"]["arms"]["unrolled"]["median_abs_pct_err"]
    best = min(results["common_subset"]["arms"][a]["median_abs_pct_err"]
               for a in ARMS if a != "unrolled")
    r = (best - u) / best if best else float("nan")
    if r >= 0.20:
        verdict = "ENERGY ADVANTAGE - joint estimation pays; ISTA is a detection reference"
    elif r <= -0.20:
        verdict = "ISTA BETTER ON ENERGY TOO - decisive for the baseline-specification framing"
    else:
        verdict = "NO MEANINGFUL ENERGY ADVANTAGE - baseline-specification framing is the honest home"
    results["decision"] = dict(unrolled_median_pct=u, best_other_median_pct=best,
                               relative_improvement=r, verdict=verdict)
    print(f"\n=== decision rule ===\n  unrolled {u:.3f}%  vs best other {best:.3f}%  "
          f"r={r:+.3f}\n  VERDICT: {verdict}")

    out = os.path.join(HERE, "metrics.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
