#!/usr/bin/env python3
"""EXP-21 - why the one-shape unrolled estimator loses under severe pile-up.

Part A reads saved controlled-benchmark runs (no inference): threshold-free detection AP per
regime, code sparsity (non-zero coefficients per trace), and recall of severe-pile-up events
binned by the distance to the nearest other true event.

Part B runs what-if probes on the VALIDATION split of the v4 namespace only (the test split is
never touched): the deployed one-shape checkpoint with oracle per-atom shapes, an oracle shape
shared by the trace, and an untrained deconvolution whose regularization is estimated from each
trace, all scored by the same AP.

AP: greedy descending-score matching inside +/-5 samples, local maxima with minimum distance 1,
interpolated precision summed over true positives (the EXP-19 definition).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

HERE = Path(__file__).resolve().parent
def _find_repo_root():
    """The nearest ancestor holding code/sdo_unroll: the paper folder or the repository root."""
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate the root containing code/sdo_unroll")


ROOT = _find_repo_root()
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
from sdo_unroll.baselines import robust_noise_sigma  # noqa: E402
from sdo_unroll.data import SyntheticConfig, simulate_example  # noqa: E402
from sdo_unroll.inference import (  # noqa: E402
    _gamma_kernel_derivatives_numpy,
    _lambda_and_penalty_numpy,
    _maximum_adjoint_kernel_bank,
    find_events,
)

REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
V4 = CODE / "results" / "controlled_benchmark_v4" / "confirmation_seed_9780000000"
MODEL = CODE / "results" / "controlled_benchmark_v2" / "model" / "unrolled_sdo_v2_parameters.json"
BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10**6))
TOL = 5


def greedy_ap(truths, codes, minimum_distance=1, tol=TOL):
    detections, n_true = [], sum(len(t) for t in truths)
    for index, (truth, code) in enumerate(zip(truths, codes)):
        positions, heights = find_events(code, np.nextafter(0.0, -1.0), minimum_distance=minimum_distance)
        detections += [(float(h), index, int(p)) for p, h in zip(positions, heights)]
    detections.sort(key=lambda item: -item[0])
    used = [set() for _ in truths]
    hits = []
    for _, index, position in detections:
        distance = np.abs(np.asarray(truths[index]) - position)
        free = [j for j in np.argsort(distance, kind="stable") if distance[j] <= tol and j not in used[index]]
        if free:
            used[index].add(int(free[0]))
            hits.append(1)
        else:
            hits.append(0)
    if not hits or n_true == 0:
        return 0.0
    hits = np.asarray(hits)
    precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(envelope[hits == 1]) / n_true)


# ------------------------------- part A -------------------------------
def part_a(runs):
    out = {}
    for label, run_dir, method in runs:
        run_dir = Path(run_dir)
        entry = {"run": str(run_dir), "method": method, "ap": {}, "nonzeros_per_trace": {}}
        for regime in REGIMES:
            data = np.load(run_dir / "inputs" / f"synthetic_test_{regime}.npz")
            truths = [data["truth_positions"][i][: data["truth_count"][i]] for i in range(len(data["signal"]))]
            pred = np.load(run_dir / "raw_predictions" / f"synthetic_test_{regime}_{method}.npz")
            codes = [np.asarray(c, dtype=np.float64) for c in pred["code"]]
            entry["ap"][regime] = greedy_ap(truths, codes)
            entry["nonzeros_per_trace"][regime] = float(np.mean([np.count_nonzero(c > 1e-9) for c in codes]))
        counts = Counter()
        by_trace = defaultdict(list)
        with (run_dir / "truth_events.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["split"] == "test" and row["regime"] == "pile_up" and row["method"] == method:
                    by_trace[row["trace_id"]].append(row)
        for rows in by_trace.values():
            positions = np.asarray([int(r["truth_position"]) for r in rows])
            for i, row in enumerate(rows):
                gaps = np.abs(positions - positions[i])
                gaps[i] = 10**9
                nearest = int(gaps.min()) if positions.size > 1 else 10**9
                for low, high in BINS:
                    if low <= nearest <= high:
                        counts[((low, high), row["status"])] += 1
                        break
        entry["pile_up_recall_by_separation"] = {
            f"{low}-{high if high < 10**6 else 'inf'}": {
                "recall": counts[((low, high), "matched")] / max(1, counts[((low, high), "matched")] + counts[((low, high), "missed")]),
                "n": counts[((low, high), "matched")] + counts[((low, high), "missed")],
            }
            for low, high in BINS
        }
        out[label] = entry
    return out


# ------------------------------- part B -------------------------------
def regenerate(regime, meta):
    config = SyntheticConfig(**{f.name: meta["regime_configs"][regime][f.name] for f in fields(SyntheticConfig)})
    rng = np.random.default_rng(meta["validation_seeds"][regime])
    traces = [simulate_example(rng, config) for _ in range(256)]
    saved = np.load(V4 / "inputs" / f"synthetic_validation_{regime}.npz")["signal"]
    if not np.array_equal(np.stack([t[0] for t in traces]), saved):
        raise RuntimeError(f"validation regeneration mismatch for {regime}")
    return traces


def kernel(length, kappa, beta):
    return _gamma_kernel_derivatives_numpy(length, kappa, beta)[0]


def synth(code, rows):
    samples, length = code.size, rows.shape[1]
    out = np.zeros(samples)
    for lag in range(length):
        out[lag:] += code[: samples - lag] * rows[: samples - lag, lag]
    return out


def analysis(residual, rows):
    samples, length = residual.size, rows.shape[1]
    padded = np.concatenate([residual, np.zeros(length)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, length)[:samples]
    return np.sum(windows * rows, axis=1)


def one_shape_with_dictionary(y, params, rows_fn):
    """Deployed one-shape recurrence with a supplied per-atom dictionary (shape updates off)."""
    y = np.asarray(y, dtype=np.float64)
    bank = np.asarray(params["initialization_bank"], dtype=np.float64)
    bank = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    correlation = _maximum_adjoint_kernel_bank(y, bank)
    pooled = maximum_filter1d(correlation, size=7, mode="constant", cval=-np.inf)
    level = float(np.ravel(params["detection_level"])[0])
    temperature = float(np.ravel(params["temperature"])[0])
    alpha = (1 / (1 + np.exp(-np.clip((correlation - level) / temperature, -50, 50)))) * (correlation >= pooled - 1e-7)
    energy = np.maximum(correlation, 0.0)
    rows = rows_fn()
    for sa, se, rho in zip(params["steps_alpha"], params["steps_energy"], params["sparsity_scales"]):
        gradient = analysis(synth(alpha * energy, rows) - y, rows)
        _, penalty = _lambda_and_penalty_numpy(alpha)
        alpha = np.clip(alpha - sa * energy * gradient - sa * rho * penalty, 0, 1)
        gradient = analysis(synth(alpha * energy, rows) - y, rows)
        energy = np.maximum(energy - se * alpha * gradient, 0)
    return alpha * energy


def adaptive_deconvolution(y, length, scale=2.0, floor=0.02):
    y = np.asarray(y, dtype=np.float64)
    h = kernel(length, 3.2, 0.12)
    nfft = 1 << (y.size + length - 2).bit_length()
    transfer = np.fft.rfft(h, nfft)
    sigma2 = robust_noise_sigma(y) ** 2
    eps = scale * sigma2 / max(float(np.mean(y * y)) - sigma2, floor * sigma2 + 1e-12)
    return np.maximum(np.fft.irfft(np.conj(transfer) * np.fft.rfft(y, nfft) / (np.abs(transfer) ** 2 + eps), nfft)[: y.size], 0.0), eps


def part_b():
    meta = json.loads((V4 / "run_metadata.json").read_text(encoding="utf-8"))
    params = json.loads(MODEL.read_text(encoding="utf-8"))
    length = int(params["kernel_length"])
    kappa0, beta0 = float(params["kappa"]), float(params["beta"])
    results = {}
    for regime in REGIMES:
        traces = regenerate(regime, meta)
        truths = [md["positions"] for _, _, md in traces]
        shared_rows = np.tile(kernel(length, kappa0, beta0), (256, 1))

        def oracle_atoms(md):
            rows = shared_rows.copy()
            for position, k, b in zip(md["positions"], md["kappas"], md["betas"]):
                row = kernel(length, float(np.clip(k, 1.5, 5.5)), float(np.clip(b, 0.06, 0.22)))
                for m in range(max(0, position - TOL), min(256, position + TOL + 1)):
                    rows[m] = row
            return rows

        def oracle_shared(md):
            if not len(md["kappas"]):
                return shared_rows
            return np.tile(kernel(length, float(np.clip(np.mean(md["kappas"]), 1.5, 5.5)),
                                  float(np.clip(np.mean(md["betas"]), 0.06, 0.22))), (256, 1))

        codes = {
            "one_shape_fixed_dictionary": [one_shape_with_dictionary(y, params, lambda: shared_rows) for y, _, _ in traces],
            "one_shape_oracle_shared_shape": [one_shape_with_dictionary(y, params, lambda md=md: oracle_shared(md)) for y, _, md in traces],
            "one_shape_oracle_per_atom_shapes": [one_shape_with_dictionary(y, params, lambda md=md: oracle_atoms(md)) for y, _, md in traces],
        }
        deconvolved = [adaptive_deconvolution(y, length) for y, _, _ in traces]
        codes["untrained_adaptive_deconvolution"] = [d[0] for d in deconvolved]
        correlation_codes = [np.maximum(analysis(np.asarray(y, np.float64), shared_rows), 0.0) for y, _, _ in traces]
        codes["untrained_matched_filter"] = correlation_codes
        results[regime] = {
            name: {"ap": greedy_ap(truths, value), "nonzeros_per_trace": float(np.mean([np.count_nonzero(c > 1e-9) for c in value]))}
            for name, value in codes.items()
        }
        results[regime]["median_estimated_eps"] = float(np.median([d[1] for d in deconvolved]))
        print(regime, {k: round(v["ap"], 3) for k, v in results[regime].items() if isinstance(v, dict)}, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "RUN_DIR", "METHOD"), default=[],
                        help="a saved controlled-benchmark run to analyse (part A)")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "metrics.json")
    args = parser.parse_args()
    started = time.time()
    out = {
        "experiment": "EXP-21",
        "status": "diagnostic; part A reads saved test predictions, part B uses validation traces only",
        "ap_definition": "greedy descending-score matching within +/-5 samples; minimum peak distance 1",
        "part_a": part_a(args.run),
    }
    if not args.skip_probes:
        out["part_b_validation_probes"] = part_b()
    out["wallclock_seconds"] = time.time() - started
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
