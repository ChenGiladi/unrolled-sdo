#!/usr/bin/env python3
"""EXP-20 - dictionary-mismatch robustness of the untrained comparators.

Protocol frozen in `exp20_preregistration.md` before this file was written.

Question (raised by the author): every untrained baseline in this study is handed a template bank
built from the true Gamma family. Unrolled-SDO instead refines (kappa, beta) per trace. If the true
response moves away from the bank, does the untrained solver degrade while the learned one holds?

Development data only. Exploratory. No confirmation namespace is generated or consumed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
def _find_repo_root():
    """The nearest ancestor holding code/sdo_unroll: the paper folder or the repository root."""
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate the root containing code/sdo_unroll")


ROOT = _find_repo_root()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E16 = _load("e16", EXPS / "EXP-16" / "exp16_depth_replication.py")
sys.path.insert(0, str(EXPS / "EXP-14"))
E14 = _load("e14", EXPS / "EXP-14" / "exp14_independent_replication.py")
E17 = _load("e17", EXPS / "EXP-17" / "exp17_all_arms_ctp1.py")
E19 = _load("e19", EXPS / "EXP-19" / "exp19_terminal_confirmation.py")

sys.path.insert(0, str(ROOT / "code"))
from sdo_unroll.baselines import adaptive_deconvolution, robust_noise_sigma  # noqa: E402
from sdo_unroll.classical_sdo import run_classical_sdo, solver_seed_for_trace  # noqa: E402
from sdo_unroll.data import SyntheticConfig, simulate_example  # noqa: E402
from sdo_unroll.inference import infer_numpy  # noqa: E402
from scripts.controlled_benchmark_v4 import (  # noqa: E402
    SigmaAdaptiveClassicalSDOConfig,
    sigma_adaptive_sparsity_scale,
)

# ---------------------------- frozen constants ----------------------------
LEVELS = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
KAPPA0, BETA0 = 3.2, 0.12
DKAPPA, DBETA = 1.2, 0.04
DEV_SEEDS = (7_950_000_000, 7_960_000_000, 7_970_000_000)
N_VAL, N_TEST = 32, 96
SAMPLE_RATE_HZ = 1_000_000.0
TIMING_TRACES, TIMING_REPEATS, TIMING_WARMUP = 48, 5, 10

ARMS = ("unrolled_k1", "unrolled_k7", "untrained_s3_fixed",
        "untrained_s15_fixed", "untrained_s3_oracle", "classical_adaptive")
# opt-in arms (requested with --arms; not part of the frozen protocol): the untrained regularized
# deconvolution of the per-atom network with the nominal response and eps = 2 * eps_hat (EXP-21 probe),
# without and with a nonnegative least-squares refit of its local maxima
OPTIONAL_ARMS = ("untrained_deconvolution", "untrained_deconvolution_refit")


# Sweep direction in the (kappa, beta) plane through the nominal point. "line" is the frozen
# protocol (both parameters move, peak time kappa/beta almost constant); "kappa" and "beta" move one
# parameter at a time and change the pulse's time scale. Set from the command line in main().
DIRECTION = "line"
# Optional per-atom estimator (exported PerAtomSDOUnroll JSON); set from --per-atom-params.
PER_ATOM_PARAMS = None


def per_atom_forward(y):
    """Per-atom estimator: code in the common convention and the code-weighted mean shape."""
    out = infer_numpy(np.asarray(y, dtype=np.float64), PER_ATOM_PARAMS)
    weights = out["code_l2"]
    total = max(float(weights.sum()), 1e-12)
    return (out["code"],
            float(np.sum(weights * out["atom_kappa"]) / total),
            float(np.sum(weights * out["atom_beta"]) / total))


def kappa_beta(t):
    if DIRECTION == "kappa":
        return KAPPA0 + DKAPPA * t, BETA0
    if DIRECTION == "beta":
        return KAPPA0, BETA0 + DBETA * t
    return KAPPA0 + DKAPPA * t, BETA0 + DBETA * t


def dictionary_correlation(klen, kappa, beta):
    """Normalized correlation between the true pulse and (a) the fixed proximal kernel and
    (b) the closest template of the nine-template analytic bank: a direction-free mismatch scalar."""
    true = E14.gamma_kernel(klen, kappa, beta)
    true = true / np.linalg.norm(true)
    fixed = E14.gamma_kernel(klen, E14.KAPPA_FIXED, E14.BETA_FIXED)
    fixed = fixed / np.linalg.norm(fixed)
    best = 0.0
    for k in E14.BANK_KAPPAS:
        for b in E14.BANK_BETAS:
            atom = E14.gamma_kernel(klen, k, b)
            best = max(best, float(np.dot(true, atom / np.linalg.norm(atom))))
    return float(np.dot(true, fixed)), best


# ------------- forward pass that also returns the recovered (kappa, beta) -------------
def forward_theta(y, p, n_layers):
    """Exact copy of E16.forward that additionally returns the final (kappa, beta).

    Verified against E16.forward on every run (assert in main): the returned code must match to
    0.0, so this is an instrumented copy rather than a second unverified implementation.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    kappa = float(p["kappa"]); beta = float(p["beta"])
    b = p["kernel_bounds"]; klen = int(p["kernel"].size)
    h, dh_k, dh_b = E16.gamma_kernel_and_derivs(klen, kappa, beta)

    bank = p["initialization_bank"]
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), E16.EPS)
    corr = E16.bank_correlation(y, bank)
    pooled = E16.sliding_max(corr, E16.NMS_RADIUS)
    peak_mask = corr >= pooled - 1e-7
    temp = max(float(p["temperature"]), 1e-6)
    logits = np.clip((corr - float(p["detection_level"])) / temp, -50.0, 50.0)
    alpha = (1.0 / (1.0 + np.exp(-logits))) * peak_mask
    energy = np.maximum(corr, 0.0)

    for j in range(n_layers):
        sa = float(p["steps_alpha"][j]); se = float(p["steps_energy"][j])
        rho = float(p["sparsity_scales"][j]); st = float(p["steps_theta"][j])
        upd = bool(p["shape_update_mask"][j])

        code = alpha * energy
        grad = E16.adjoint(E16.causal(code, h) - y, h)
        pen = E16.lambda_penalty(alpha)
        alpha = np.clip(alpha - sa * energy * grad - sa * rho * pen, 0.0, 1.0)

        code = alpha * energy
        grad = E16.adjoint(E16.causal(code, h) - y, h)
        energy = np.maximum(energy - se * alpha * grad, 0.0)

        if upd:
            code = alpha * energy
            r = E16.causal(code, h) - y
            gk = float(np.mean(r * E16.causal(code, dh_k)))
            gb = float(np.mean(r * E16.causal(code, dh_b)))
            kappa = float(np.clip(kappa - st * gk, b["kappa_min"], b["kappa_max"]))
            beta = float(np.clip(beta - st * gb, b["beta_min"], b["beta_max"]))
            h, dh_k, dh_b = E16.gamma_kernel_and_derivs(klen, kappa, beta)

    return alpha * energy, kappa, beta


# ---------------------------------- data ----------------------------------
def level_config(base_cfg, t):
    """Nominal configuration with only the response shape moved along the sweep direction."""
    k, bt = kappa_beta(t)
    d = dict(base_cfg)
    d["kappa_mean"] = float(k)
    d["beta_mean"] = float(bt)
    d["kappa_std"] = float(base_cfg["kappa_std"] * k / KAPPA0)
    d["beta_std"] = float(base_cfg["beta_std"] * bt / BETA0)
    return d


def make_split(cfg_dict, seed, n, tag):
    fields = set(SyntheticConfig.__dataclass_fields__)
    cfg = SyntheticConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    rng = np.random.default_rng(seed)
    sig, truths, ids = [], [], []
    for i in range(n):
        s, _c, md = simulate_example(rng, cfg)
        sig.append(np.asarray(s, dtype=np.float64))
        truths.append(np.asarray(md["positions"], dtype=np.int64))
        ids.append(f"{tag}_{i:05d}")
    return np.asarray(sig), truths, ids, cfg


def classical_codes(sig, ids, kernel, cfg, seed_base):
    base = SigmaAdaptiveClassicalSDOConfig()
    out = np.zeros_like(sig)
    for i in range(sig.shape[0]):
        raw = sig[i] * float(cfg.signal_scale_adc)
        sh = max(robust_noise_sigma(raw), float(base.sigma_floor_raw_adc))
        tc = replace(base, sparsity_scale=sigma_adaptive_sparsity_scale(sh))
        tc.validate()
        r = run_classical_sdo(sig[i], kernel, sample_rate_hz=SAMPLE_RATE_HZ,
                              signal_scale_adc=float(cfg.signal_scale_adc),
                              energy_kev_per_adc=float(cfg.energy_keV_per_adc),
                              solver_seed=solver_seed_for_trace(ids[i], seed_base), config=tc)
        out[i] = np.asarray(r.code, dtype=np.float64)
    return out


# ---------------------------------- arms ----------------------------------
def untrained_fn(klen, kappa, beta, steps, bank_kappas, bank_betas):
    bank = np.stack([E14.gamma_kernel(klen, k, b) for k in bank_kappas for b in bank_betas])
    kern = E14.gamma_kernel(klen, kappa, beta)
    invL = 1.0 / float((np.abs(np.fft.rfft(kern, n=256)) ** 2).max())

    def f(y):
        c = E14.nms_scores(y, bank)
        for _ in range(steps):
            c = E14.proximal_step(y, c, kern, invL)
        return c
    return f


def build_level_arms(params, t):
    """Arm callables for one mismatch level. Only the oracle arm depends on t."""
    klen = int(params["kernel"].size)
    k_true, b_true = kappa_beta(t)
    kr = tuple(k / KAPPA0 for k in E14.BANK_KAPPAS)      # (0.875, 1.0, 1.125)
    br = tuple(b / BETA0 for b in E14.BANK_BETAS)        # (0.75, 1.0, 1.25)
    arms = {
        "unrolled_k1": lambda y: forward_theta(y, params, 1),
        "unrolled_k7": lambda y: forward_theta(y, params, 7),
        "untrained_s3_fixed": untrained_fn(klen, E14.KAPPA_FIXED, E14.BETA_FIXED, 3,
                                           E14.BANK_KAPPAS, E14.BANK_BETAS),
        "untrained_s15_fixed": untrained_fn(klen, E14.KAPPA_FIXED, E14.BETA_FIXED, 15,
                                            E14.BANK_KAPPAS, E14.BANK_BETAS),
        "untrained_s3_oracle": untrained_fn(klen, k_true, b_true, 3,
                                            tuple(k_true * r for r in kr),
                                            tuple(b_true * r for r in br)),
    }
    if PER_ATOM_PARAMS is not None:
        arms["per_atom"] = per_atom_forward
    nominal_kernel = E14.gamma_kernel(klen, KAPPA0, BETA0)
    arms["untrained_deconvolution"] = lambda y: adaptive_deconvolution(y, nominal_kernel)["code"]
    arms["untrained_deconvolution_refit"] = lambda y: adaptive_deconvolution(y, nominal_kernel, refit=True)["code"]
    return {name: fn for name, fn in arms.items() if name in ARMS}


# ---------------------------------- driver ----------------------------------
def main():
    global DIRECTION
    import argparse
    ap_ = argparse.ArgumentParser(description=__doc__)
    ap_.add_argument("--direction", choices=("line", "kappa", "beta"), default="line",
                     help="sweep direction; 'line' reproduces the frozen protocol and metrics.json")
    ap_.add_argument("--params", type=Path, default=None,
                     help="alternative exported checkpoint (deployment JSON) for the two unrolled arms; default: the deployed model")
    ap_.add_argument("--tag", default="",
                     help="suffix for the output file when --params is used, e.g. 'extreme' -> metrics_<direction>_extreme.json")
    ap_.add_argument("--per-atom-params", type=Path, default=None,
                     help="exported PerAtomSDOUnroll JSON; adds the arm 'per_atom'")
    ap_.add_argument("--arms", nargs="+", default=None,
                     help="run only these arms (same seeded draws, so results pair with a full run)")
    _args = ap_.parse_args()
    global ARMS, PER_ATOM_PARAMS
    DIRECTION = _args.direction
    if _args.per_atom_params is not None:
        PER_ATOM_PARAMS = json.loads(_args.per_atom_params.read_text(encoding="utf-8"))
        ARMS = ARMS + ("per_atom",)
    if _args.arms is not None:
        ARMS = ARMS + tuple(a for a in OPTIONAL_ARMS if a in _args.arms)
        unknown = set(_args.arms) - set(ARMS)
        if unknown:
            raise SystemExit(f"unknown arms: {sorted(unknown)}")
        ARMS = tuple(a for a in ARMS if a in _args.arms)
    if _args.params is not None:
        E16.PARAMS_JSON = _args.params.resolve()
    sys.setrecursionlimit(10000)
    t0 = time.time()
    meta = json.loads((E16.CORPUS / "run_metadata.json").read_text())
    base_cfg = meta["regime_configs"]["nominal"]
    params = E16.load_params()
    kern_shipped = np.asarray(params["kernel"], dtype=np.float64)

    chk_sig, _ct, _ci, _cc = make_split(base_cfg, 999_000_111, 4, "chk")
    dev = max(float(np.max(np.abs(forward_theta(chk_sig[i], params, 7)[0]
                                  - E16.forward(chk_sig[i], params, 7)[0])))
              for i in range(4))
    print(f"forward_theta vs E16.forward max|dev| = {dev:.3e}", flush=True)
    assert dev == 0.0, "instrumented forward is not identical to the verified one"

    results, theta_rec = {}, {}
    for li, t in enumerate(LEVELS):
        cfgd = level_config(base_cfg, t)
        fns = build_level_arms(params, t)
        for seed in DEV_SEEDS:
            splits = {}
            for split, off, n in (("val", 30_000, N_VAL), ("test", 70_000, N_TEST)):
                sd = seed + off + 1_009 * li
                splits[split] = (*make_split(cfgd, sd, n, f"t{li}_{split}"), sd)
            for arm in ARMS:
                tabs, thetas = {}, []
                for split in ("val", "test"):
                    sig, truths, ids, cfg, sd = splits[split]
                    tl = []
                    if arm == "classical_adaptive":
                        codes = classical_codes(sig, ids, kern_shipped, cfg, sd)
                        for i in range(sig.shape[0]):
                            tl.append(E16.trace_table(codes[i], truths[i]))
                    else:
                        for i in range(sig.shape[0]):
                            out = fns[arm](sig[i])
                            if arm.startswith("unrolled") or arm == "per_atom":
                                c, kk, bb = out
                                if split == "test":
                                    thetas.append((kk, bb))
                            else:
                                c = out
                            tl.append(E16.trace_table(c, truths[i]))
                    tabs[split] = tl
                sel = E17.select_threshold_a(tabs["val"], sentinel=True)
                tau = sel["threshold"]
                tp, fp, fn = E16.pooled_at(tabs["test"], tau)
                p, r, f = E16.prf(tp, fp, fn)
                flags = [E19.ap_flags(x) for x in tabs["test"]]
                ap = E19.ap_pool(np.concatenate([x["hts"] for x in tabs["test"]]),
                                 np.concatenate(flags),
                                 sum(x["n_truth"] for x in tabs["test"]))
                results[(arm, t, seed)] = {
                    "average_precision": ap, "f1": f, "precision": p, "recall": r,
                    "tp": int(tp), "fp": int(fp), "fn": int(fn),
                    "threshold": tau, "fallback": bool(sel["fallback"]),
                }
                if thetas:
                    theta_rec[(arm, t, seed)] = [float(np.mean([x[0] for x in thetas])),
                                                 float(np.mean([x[1] for x in thetas]))]
            print(f"  t={t:+.1f} seed={seed} done ({time.time()-t0:6.1f}s)", flush=True)

    # ---------------------- why do some arms tie exactly? ----------------------
    # AP depends only on the ranked peak list. If two arms emit the same peak positions in the
    # same order, their AP is identical by construction. Measure that directly instead of
    # inferring it from coincident numbers.
    rank_diag = {}
    for t in LEVELS:
        cfgd = level_config(base_cfg, t)
        fns = build_level_arms(params, t)
        sig, truths, ids, cfg, _sd = (*make_split(cfgd, DEV_SEEDS[0] + 70_000
                                                  + 1_009 * LEVELS.index(t), 32, "diag"), 0)
        order = {}
        for a in [x for x in ("unrolled_k1", "unrolled_k7", "untrained_s3_fixed",
                              "untrained_s15_fixed", "untrained_s3_oracle", "per_atom")
                  if x in fns]:
            seqs = []
            for i in range(sig.shape[0]):
                o = fns[a](sig[i])
                c = o[0] if (a.startswith("unrolled") or a == "per_atom") else o
                seqs.append(E16.trace_table(c, truths[i])["pos"])
            order[a] = seqs
        pairs = {}
        for a in order:
            for b in order:
                if a < b:
                    same = sum(int(np.array_equal(x, y)) for x, y in zip(order[a], order[b]))
                    pairs[f"{a}|{b}"] = same / len(order[a])
        rank_diag[f"{t:+.1f}"] = pairs

    # ------------------------------- latency -------------------------------
    tim_sig, _tt, _ti, _tc = make_split(base_cfg, 7_950_000_000 + 900_000, TIMING_TRACES, "tim")
    fns0 = build_level_arms(params, 0.0)
    lat = {a: [] for a in fns0}
    for a in fns0:
        for _ in range(TIMING_WARMUP):
            fns0[a](tim_sig[0])
    for _r in range(TIMING_REPEATS):
        for i in range(TIMING_TRACES):
            for a in fns0:
                s = time.perf_counter(); fns0[a](tim_sig[i])
                lat[a].append((time.perf_counter() - s) * 1000.0)
    latency = {a: {"median_ms": float(np.median(v)), "mean_ms": float(np.mean(v)),
                   "n": len(v)} for a, v in lat.items()}

    # ------------------------------- summary -------------------------------
    def agg(arm, t, key):
        return float(np.mean([results[(arm, t, s)][key] for s in DEV_SEEDS]))

    curves = {}
    for arm in ARMS:
        base_ap = agg(arm, 0.0, "average_precision")
        curves[arm] = {
            "average_precision": {f"{t:+.1f}": agg(arm, t, "average_precision") for t in LEVELS},
            "f1": {f"{t:+.1f}": agg(arm, t, "f1") for t in LEVELS},
            "ap_drop_from_nominal": {f"{t:+.1f}": agg(arm, t, "average_precision") - base_ap
                                     for t in LEVELS},
            "fallback_cells": int(sum(results[(arm, t, s)]["fallback"]
                                      for t in LEVELS for s in DEV_SEEDS)),
        }

    contrast = {}
    for arm in ARMS if "unrolled_k7" in ARMS else ():
        if arm == "unrolled_k7":
            continue
        contrast[f"unrolled_k7_minus_{arm}"] = {
            f"{t:+.1f}": {
                "delta_ap": agg("unrolled_k7", t, "average_precision")
                            - agg(arm, t, "average_precision"),
                "delta_f1": agg("unrolled_k7", t, "f1") - agg(arm, t, "f1"),
                "seeds_k7_better_ap": int(sum(
                    results[("unrolled_k7", t, s)]["average_precision"]
                    > results[(arm, t, s)]["average_precision"] for s in DEV_SEEDS)),
            } for t in LEVELS}

    recovered = {}
    for arm in [a for a in ("unrolled_k1", "unrolled_k7", "per_atom") if a in ARMS]:
        recovered[arm] = {}
        for t in LEVELS:
            v = [theta_rec[(arm, t, s)] for s in DEV_SEEDS if (arm, t, s) in theta_rec]
            k_true, b_true = kappa_beta(t)
            recovered[arm][f"{t:+.1f}"] = {
                "true_kappa": k_true, "true_beta": b_true,
                "recovered_kappa": float(np.mean([x[0] for x in v])),
                "recovered_beta": float(np.mean([x[1] for x in v])),
            }

    out = {
        "experiment": "EXP-20",
        "status": "development-only, exploratory",
        "preregistration": "not_for_submission/internal_audit/exp20_preregistration.md",
        "direction": DIRECTION,
        "levels": {f"{t:+.1f}": {"kappa": kappa_beta(t)[0], "beta": kappa_beta(t)[1],
                                 "corr_fixed_kernel": dictionary_correlation(kern_shipped.size, *kappa_beta(t))[0],
                                 "corr_bank_best": dictionary_correlation(kern_shipped.size, *kappa_beta(t))[1]}
                   for t in LEVELS},
        "theta_box": {"kappa": [1.5, 5.5], "beta": [0.06, 0.22]},
        "bank_kappas": list(E14.BANK_KAPPAS), "bank_betas": list(E14.BANK_BETAS),
        "proximal_kernel_fixed": [E14.KAPPA_FIXED, E14.BETA_FIXED],
        "dev_seeds": list(DEV_SEEDS), "n_val": N_VAL, "n_test": N_TEST,
        "arms": list(ARMS),
        "curves": curves,
        "contrasts_vs_unrolled_k7": contrast,
        "recovered_shape": recovered,
        "identical_peak_ordering_fraction": rank_diag,
        "latency": latency,
        "per_cell": {f"{a}|{t:+.1f}|{s}": v for (a, t, s), v in results.items()},
        "instrumented_forward_max_abs_deviation": dev,
        "wallclock_seconds": time.time() - t0,
    }
    out_name = "metrics.json" if DIRECTION == "line" else f"metrics_{DIRECTION}.json"
    if _args.tag:   # tagged runs are always named by direction: metrics_<direction>_<tag>.json
        out_name = f"metrics_{DIRECTION}_{_args.tag}.json"
        out["checkpoint"] = str(E16.PARAMS_JSON)
        if _args.per_atom_params is not None:
            out["per_atom_checkpoint"] = str(_args.per_atom_params.resolve())
    (HERE / out_name).write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 78)
    hdr = "arm".ljust(21) + "".join(f"{t:>+8.1f}" for t in LEVELS)
    print("AP by mismatch level"); print(hdr)
    for arm in ARMS:
        print(arm.ljust(21) + "".join(f"{curves[arm]['average_precision'][f'{t:+.1f}']:8.4f}"
                                      for t in LEVELS))
    print("\nunrolled_k7 minus arm, AP"); print(hdr)
    for arm in ARMS if "unrolled_k7" in ARMS else ():
        if arm == "unrolled_k7":
            continue
        c = contrast[f"unrolled_k7_minus_{arm}"]
        print(arm.ljust(21) + "".join(f"{c[f'{t:+.1f}']['delta_ap']:+8.4f}" for t in LEVELS))
    print("\nrecovered shape vs true  (kill condition: kappa must move toward the truth)")
    print("true kappa".ljust(21) + "".join(f"{kappa_beta(t)[0]:8.2f}" for t in LEVELS))
    for a in recovered:
        print(f"{a} kappa".ljust(21) + "".join(
            f"{recovered[a][f'{t:+.1f}']['recovered_kappa']:8.2f}" for t in LEVELS))
    print("true beta".ljust(21) + "".join(f"{kappa_beta(t)[1]:8.3f}" for t in LEVELS))
    for a in recovered:
        print(f"{a} beta".ljust(21) + "".join(
            f"{recovered[a][f'{t:+.1f}']['recovered_beta']:8.3f}" for t in LEVELS))

    print("\nfraction of traces with IDENTICAL peak ordering (explains exact AP ties)")
    keys = sorted(rank_diag[f"{LEVELS[0]:+.1f}"]) if rank_diag else []
    for k in keys:
        print("  " + k.ljust(46) + "".join(f"{rank_diag[f'{t:+.1f}'][k]:8.2f}" for t in LEVELS))
    print("\nlatency ms:", {a: round(v["median_ms"], 4) for a, v in latency.items()})
    print("WROTE", HERE / out_name)


if __name__ == "__main__":
    main()
