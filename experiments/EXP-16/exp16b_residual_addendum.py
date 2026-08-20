#!/usr/bin/env python3
"""EXP-16b - residual trajectory under both conventions, so EXP-11 and EXP-16 are comparable.

EXP-11 evaluated every intermediate code against the FINAL kernel (``out["kernel"]``, i.e. after all
shape updates) and reported the median absolute residual. EXP-16's main script evaluated each
iterate against the kernel actually in force AT THAT LAYER, normalised by ||y||^2, and reported the
mean. Those are different quantities, so a disagreement between them is not evidence that either is
wrong. This script computes both, with both statistics, on the same traces.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("e16", HERE / "exp16_depth_replication.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

N_TRACES = 256


def trajectories(y: np.ndarray, p: dict):
    """Return (evolving-kernel, fixed-final-kernel) squared residuals per layer, plus ||y||^2."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    kappa, beta = float(p["kappa"]), float(p["beta"])
    b = p["kernel_bounds"]
    klen = int(p["kernel"].size)
    h, dh_k, dh_b = E.gamma_kernel_and_derivs(klen, kappa, beta)

    bank = p["initialization_bank"]
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), E.EPS)
    corr = E.bank_correlation(y, bank)
    pooled = E.sliding_max(corr, E.NMS_RADIUS)
    peak_mask = corr >= pooled - 1e-7
    temp = max(float(p["temperature"]), 1e-6)
    logits = np.clip((corr - float(p["detection_level"])) / temp, -50.0, 50.0)
    alpha = (1.0 / (1.0 + np.exp(-logits))) * peak_mask
    energy = np.maximum(corr, 0.0)

    codes, kernels = [alpha * energy], [h.copy()]
    for j in range(7):
        sa = float(p["steps_alpha"][j])
        se = float(p["steps_energy"][j])
        rho = float(p["sparsity_scales"][j])
        st = float(p["steps_theta"][j])
        upd = bool(p["shape_update_mask"][j])

        code = alpha * energy
        grad = E.adjoint(E.causal(code, h) - y, h)
        pen = E.lambda_penalty(alpha)
        alpha = np.clip(alpha - sa * energy * grad - sa * rho * pen, 0.0, 1.0)

        code = alpha * energy
        grad = E.adjoint(E.causal(code, h) - y, h)
        energy = np.maximum(energy - se * alpha * grad, 0.0)

        if upd:
            code = alpha * energy
            r = E.causal(code, h) - y
            gk = float(np.mean(r * E.causal(code, dh_k)))
            gb = float(np.mean(r * E.causal(code, dh_b)))
            kappa = float(np.clip(kappa - st * gk, b["kappa_min"], b["kappa_max"]))
            beta = float(np.clip(beta - st * gb, b["beta_min"], b["beta_max"]))
            h, dh_k, dh_b = E.gamma_kernel_and_derivs(klen, kappa, beta)

        codes.append(alpha * energy)
        kernels.append(h.copy())

    final_h = kernels[-1]
    evolving = [float(np.sum((E.causal(c, kernels[i]) - y) ** 2)) for i, c in enumerate(codes)]
    fixed = [float(np.sum((E.causal(c, final_h) - y) ** 2)) for c in codes]
    return evolving, fixed, float(np.sum(y * y))


def main():
    p = E.load_params()
    sig, _ = E.load_split(E.CORPUS, "test", "nominal")
    n = min(N_TRACES, sig.shape[0])
    ev, fx, yn = [], [], []
    for i in range(n):
        a, b, c = trajectories(sig[i], p)
        ev.append(a)
        fx.append(b)
        yn.append(c)
    ev = np.asarray(ev)
    fx = np.asarray(fx)
    yn = np.asarray(yn)[:, None]

    def summarise(arr, label, rel):
        a = arr / yn if rel else arr
        med = np.median(a, axis=0).tolist()
        mean = a.mean(axis=0).tolist()
        inc_med = [j for j in range(1, 8) if med[j] > med[j - 1] + 1e-15]
        inc_mean = [j for j in range(1, 8) if mean[j] > mean[j - 1] + 1e-15]
        worse = [float(np.mean(a[:, j] > a[:, j - 1]) * 100.0) for j in range(1, 8)]
        return {
            "convention": label,
            "relative": rel,
            "median": med,
            "mean": mean,
            "median_monotone_decreasing": inc_med == [],
            "mean_monotone_decreasing": inc_mean == [],
            "median_increases_at": inc_med,
            "mean_increases_at": inc_mean,
            "pct_traces_worse_than_previous": worse,
        }

    out = {
        "traces": n,
        "note": (
            "EXP-11 used the fixed-final-kernel absolute residual with the median statistic; that "
            "combination is reproduced exactly here. The evolving-kernel residual is the fidelity "
            "each iterate is actually being fitted against at that layer."
        ),
        "fixed_final_kernel_absolute": summarise(fx, "fixed final kernel (EXP-11)", False),
        "fixed_final_kernel_relative": summarise(fx, "fixed final kernel (EXP-11)", True),
        "evolving_kernel_absolute": summarise(ev, "evolving kernel (EXP-16)", False),
        "evolving_kernel_relative": summarise(ev, "evolving kernel (EXP-16)", True),
        "shape_update_layers_zero_indexed": [
            j for j, v in enumerate(p["shape_update_mask"]) if bool(v)
        ],
    }
    (HERE / "residual_addendum.json").write_text(json.dumps(out, indent=2))

    for key in ("fixed_final_kernel_absolute", "evolving_kernel_relative"):
        d = out[key]
        print(f"\n{d['convention']}  relative={d['relative']}")
        print("  median :", [round(v, 5) for v in d["median"]])
        print(
            "  monotone(median):",
            d["median_monotone_decreasing"],
            "increases at",
            d["median_increases_at"],
        )
    print("\nshape-update layers (0-indexed):", out["shape_update_layers_zero_indexed"])
    print("WROTE", HERE / "residual_addendum.json")


if __name__ == "__main__":
    main()
