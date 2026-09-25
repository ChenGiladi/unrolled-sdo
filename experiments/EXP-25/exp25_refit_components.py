#!/usr/bin/env python3
"""EXP-25: components between the per-atom estimator and the one-pass Wiener deconvolution with refit.

The one-pass Wiener deconvolution with refit (baselines.adaptive_deconvolution, refit=True) differs
from the per-atom estimator in more than its missing layers: it keeps every positive local maximum
of the deconvolved signal (the network keeps radius-3 maxima and then the atoms with alpha > 0.5),
and it refits every kept atom with the one nominal response (the per-atom estimator refits each atom
with its own shape). This experiment separates those components on the paired test signals of the
benchmark (9780000000) and fresh (9720000000) namespaces, with the prespecified threshold rule
(lowest nominal-validation threshold within 0.02 of the maximum F1 with precision >= 0.80) and the
project's detection AP (greedy +/-5-sample matching inside each trace, interpolated precision).

Variants
  A  per-atom estimator as reported (seven layers, own-shape refit)            [reproduction check]
  B  per-atom network without its layers: its own initialization (learned constants, radius-3
     maxima, best-of-nine bank shapes) followed by its own-shape refit of the atoms with alpha > 0.5
  C  Wiener deconvolution (nominal response, 2*eps_hat), radius-3 maxima, bank-shape refit
  D  as C with every positive local maximum (radius 1)
  E  as C with the nominal response in the refit
  F  one-pass Wiener deconvolution with refit as reported (radius 1, nominal refit) [reproduction]
  G  per-atom network (seven layers), support alpha > 0.5, refit with the nominal response   [post hoc]
  H  per-atom network (seven layers), support alpha > 0.5, refit with the signal's energy-weighted
     mean shape theta_bar                                                                 [post hoc]
G and H were defined after the test results of A and F had been seen; they are diagnostics.
Deterministic: no random draw anywhere. Writes metrics.json next to this script.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import nnls
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent


def _find_repo_root() -> Path:
    p = HERE
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate the root containing code/sdo_unroll")


ROOT = _find_repo_root()
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.dont_write_bytecode = True
from sdo_unroll.baselines import adaptive_deconvolution, robust_noise_sigma  # noqa: E402
from sdo_unroll.inference import (  # noqa: E402
    _adjoint_kernel_bank, _gamma_kernel_derivatives_numpy, _per_atom_kernels_numpy, find_events, infer_per_atom_numpy)
import evaluate as evaluation  # noqa: E402

_spec = importlib.util.spec_from_file_location("cb4", ROOT / "code" / "scripts" / "controlled_benchmark_v4.py")
cb4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb4)

V4 = ROOT / "code" / "results" / "controlled_benchmark_v4"
MODEL = ROOT / "code" / "results" / "development_v2" / "peratom_wiener_mixed_l7_seed_20260725" / "unrolled_sdo_peratom_refit_parameters.json"
NAMESPACES = {"benchmark": ("peratom_moderate_refit_seed_9780000000", "untrained_deconvolution_refit_seed_9780000000"),
              "fresh": ("fresh_peratom_moderate_refit_seed_9720000000", "fresh_untrained_deconvolution_refit_seed_9720000000")}
REGIMES = ["nominal", "noise", "shape_mismatch", "pile_up"]
TOL, MIN_DIST, GRID, L = 5, 1, 96, 96
NOMINAL = _gamma_kernel_derivatives_numpy(L, 3.2, 0.12)[0]
PARAMS = json.loads(MODEL.read_text())
BANK = np.asarray(PARAMS["initialization_bank"], dtype=np.float64)
BANK_THETA = np.asarray(PARAMS["bank_theta"], dtype=np.float64)
SHARED = _gamma_kernel_derivatives_numpy(L, float(PARAMS["kappa"]), float(PARAMS["beta"]))[0]


def _wiener(y: np.ndarray) -> np.ndarray:
    """W_{2 eps_hat} y with the nominal response, as in baselines.adaptive_deconvolution."""
    n = 1 << (y.size + L - 2).bit_length()
    H = np.fft.rfft(NOMINAL, n)
    s2 = robust_noise_sigma(y) ** 2
    eps = 2.0 * s2 / max(float(np.mean(y * y)) - s2, 0.02 * s2)
    return np.fft.irfft(np.conj(H) * np.fft.rfft(y, n) / (np.abs(H) ** 2 + eps), n)[: y.size]


def refit(y: np.ndarray, support: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    code = np.zeros(y.size)
    if support.size:
        design = np.zeros((y.size, support.size))
        for column, position in enumerate(support):
            stop = min(y.size, int(position) + L)
            design[position:stop, column] = kernels[column, : stop - position]
        code[support] = nnls(design, y)[0]
    return code


def support_of(d: np.ndarray, radius: int) -> np.ndarray:
    if radius == 1:
        return find_peaks(np.maximum(d, 0.0), height=np.nextafter(0.0, 1.0))[0]
    pooled = maximum_filter1d(d, size=2 * radius + 1, mode="constant", cval=-np.inf)
    return np.flatnonzero((d >= pooled - 1e-7) & (d > 0))


def area_code(code: np.ndarray, kernels_sum: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Common area convention of the evaluator: amplitude times own kernel area over the shared kernel area."""
    out = code.copy()
    if support.size:
        out[support] = code[support] * kernels_sum / float(SHARED.sum())
    return out


def wiener_variant(y: np.ndarray, radius: int, dictionary: str) -> np.ndarray:
    d = _wiener(y)
    sup = support_of(d, radius)
    if dictionary == "bank":
        best = np.argmax(_adjoint_kernel_bank(y, BANK), axis=0)
        ks = _per_atom_kernels_numpy(L, BANK_THETA[best[sup], 0], BANK_THETA[best[sup], 1])[0]
    else:
        ks = np.tile(NOMINAL, (sup.size, 1))
    return area_code(refit(y, sup, ks), ks.sum(axis=1), sup)


def no_layer_parameters() -> dict:
    p0 = dict(PARAMS)
    for key in ("steps_alpha", "steps_energy", "sparsity_scales", "steps_theta", "shrinkage"):
        p0[key] = []
    p0["eps_scales"] = [PARAMS["eps_scales"][0]]
    return p0


P0 = no_layer_parameters()


def network_variants(y: np.ndarray) -> dict[str, np.ndarray]:
    out = infer_per_atom_numpy(y, PARAMS)
    alpha = np.asarray(out["alpha"]); net = np.asarray(out["network_code_l2"])
    kap, bet = np.asarray(out["atom_kappa"]), np.asarray(out["atom_beta"])
    support = np.flatnonzero(alpha > float(PARAMS["final_refit"].get("occurrence_threshold", 0.5)))
    weights = net[support]
    if support.size and weights.sum() > 0:
        k_bar = float(np.sum(weights * kap[support]) / weights.sum()); b_bar = float(np.sum(weights * bet[support]) / weights.sum())
    else:
        k_bar, b_bar = float(PARAMS["kappa"]), float(PARAMS["beta"])
    h_bar = _gamma_kernel_derivatives_numpy(L, k_bar, b_bar)[0]
    nominal_ks = np.tile(NOMINAL, (support.size, 1)); bar_ks = np.tile(h_bar, (support.size, 1))
    return {"A": np.asarray(out["code"]),
            "B": np.asarray(infer_per_atom_numpy(y, P0)["code"]),
            "G": area_code(refit(y, support, nominal_ks), nominal_ks.sum(axis=1), support),
            "H": area_code(refit(y, support, bar_ks), bar_ks.sum(axis=1), support)}


def all_variants(y: np.ndarray) -> dict[str, np.ndarray]:
    v = network_variants(y)
    v["C"] = wiener_variant(y, 3, "bank")
    v["D"] = wiener_variant(y, 1, "bank")
    v["E"] = wiener_variant(y, 3, "nominal")
    v["F"] = np.asarray(adaptive_deconvolution(y, NOMINAL, refit=True)["code"], dtype=np.float64)
    return v


def detection_ap(truths: list[np.ndarray], codes: list[np.ndarray]) -> float:
    """bootstrap_pairs.ap_table + weighted_ap with unit weights (the project's AP definition)."""
    rows = []
    for index, (truth, code) in enumerate(zip(truths, codes)):
        positions, heights = find_events(np.asarray(code, np.float64), np.nextafter(0.0, -1.0), minimum_distance=1)
        used = set()
        for j in np.argsort(-heights, kind="stable"):
            distance = np.abs(truth - positions[j])
            free = [k for k in np.argsort(distance, kind="stable") if distance[k] <= TOL and k not in used]
            hit = 0
            if free:
                used.add(int(free[0])); hit = 1
            rows.append((float(heights[j]), hit))
    rows.sort(key=lambda item: -item[0])
    hits = np.array([r[1] for r in rows], dtype=np.float64)
    precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(envelope * hits) / max(sum(len(t) for t in truths), 1))


def load(run: str, split: str, regime: str):
    z = np.load(V4 / run / "inputs" / f"synthetic_{split}_{regime}.npz")
    signals = [np.asarray(z["signal"][i], dtype=np.float64) for i in range(len(z["signal"]))]
    truths = [np.asarray(z["truth_positions"][i][: int(z["truth_count"][i])], dtype=np.int64) for i in range(len(z["signal"]))]
    return signals, truths


def main() -> None:
    t0 = time.time()
    result = {"experiment": "EXP-25 components between the per-atom estimator and the one-pass Wiener deconvolution with refit",
              "model": str(MODEL.relative_to(ROOT)), "threshold_rule": "controlled_benchmark_v4.select_stable_threshold_from_rows on nominal validation",
              "ap_definition": "greedy descending-score matching within +/-5 samples inside each trace, interpolated precision",
              "post_hoc_variants": ["G", "H"], "namespaces": {}}
    for ns, (pa_run, dec_run) in NAMESPACES.items():
        a, b = (np.load(V4 / r / "inputs" / "synthetic_test_pile_up.npz")["signal"] for r in (pa_run, dec_run))
        if not np.array_equal(a, b):
            raise SystemExit(f"{ns}: test inputs of the two runs differ")
        val_y, val_t = load(pa_run, "validation", "nominal")
        val_codes = [all_variants(y) for y in val_y]
        test = {}
        for regime in REGIMES:
            ty, tt = load(pa_run, "test", regime)
            test[regime] = (tt, [all_variants(y) for y in ty])
        ns_out = {}
        for key in "ABCDEFGH":
            records = [SimpleNamespace(truth_positions=t) for t in val_t]
            outputs = [SimpleNamespace(score=c[key]) for c in val_codes]
            _, rows = evaluation.tune_threshold(key, records, outputs, tolerance=TOL, minimum_distance=MIN_DIST,
                                                grid_size=GRID, selection_regimes=("nominal",))
            threshold, _ = cb4.select_stable_threshold_from_rows(rows)
            per = {}
            for regime in REGIMES:
                tt, codes = test[regime]
                tp, fp, fn, p, r, f = evaluation.micro_event_counts([SimpleNamespace(truth_positions=t) for t in tt],
                                                                   [SimpleNamespace(score=c[key]) for c in codes],
                                                                   threshold, tolerance=TOL, minimum_distance=MIN_DIST)
                per[regime] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f,
                               "ap": detection_ap(tt, [c[key] for c in codes])}
            ns_out[key] = {"threshold": threshold, "test": per}
            print(ns, key, f"thr {threshold:.4f}", " ".join(f"{reg[:3]} F1 {per[reg]['f1']:.3f} AP {per[reg]['ap']:.3f}" for reg in REGIMES), flush=True)
        # reproduction checks against the reported runs
        for key, run, method in (("A", pa_run, "full_sdo_unroll"), ("F", dec_run, "untrained_deconvolution_refit")):
            summary = {(x["method"], x["regime"], x["split"]): x for x in json.loads((V4 / run / "evaluation_summary.json").read_text())["rows"]}
            for regime in REGIMES:
                reported = summary[(method, regime, "test")]["f1"]
                if abs(reported - ns_out[key]["test"][regime]["f1"]) > 1e-9:
                    raise SystemExit(f"{ns} {key} {regime}: F1 {ns_out[key]['test'][regime]['f1']} does not reproduce {reported}")
        result["namespaces"][ns] = ns_out
    result["runtime_seconds"] = time.time() - t0
    (HERE / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("wrote", HERE / "metrics.json", f"{result['runtime_seconds']:.0f} s")


if __name__ == "__main__":
    main()
