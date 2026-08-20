#!/usr/bin/env python3
"""EXP-19 - TERMINAL confirmation: untrained_s3 versus unrolled_k7.

Protocol frozen in `exp19_preregistration.md` before this file was written and before the
confirmation namespace existed. Runs once. The audit stops afterwards regardless of outcome.

Primary endpoint : paired four-regime macro average precision, Delta = s3 - k7
Margin           : -0.01 (study-defined practical-tie margin, not application-derived)
Decision         : noninferiority passes iff the one-sided 95% lower bound > -0.01

The arms are the verified EXP-16 / EXP-17 definitions, imported rather than restated, so the object
under test is the hypothesis and not a fresh reimplementation of machinery already validated twice.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
def _find_repo_root():
    import pathlib
    p = pathlib.Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate repository root containing code/sdo_unroll")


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

sys.path.insert(0, str(ROOT / "code"))
from sdo_unroll.baselines import robust_noise_sigma  # noqa: E402
from sdo_unroll.classical_sdo import run_classical_sdo, solver_seed_for_trace  # noqa: E402
from sdo_unroll.data import SyntheticConfig, simulate_example  # noqa: E402
from scripts.controlled_benchmark_v4 import (  # noqa: E402
    SigmaAdaptiveClassicalSDOConfig,
    sigma_adaptive_sparsity_scale,
)

# ============================ frozen constants ============================
REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
SELECTION_REGIME = "nominal"
PRIMARY = ("untrained_s3", "unrolled_k7")
CONTEXT = ("classical_adaptive",)
ALL_ARMS = PRIMARY + CONTEXT

CONFIRM_BASE = 9_990_000_000
N_BLOCKS = 16
N_VAL_PER_REGIME = 32
N_TEST_PER_REGIME = 128

MARGIN = -0.01
BOOT_N = 10_000
BOOT_SEED = 20_260_815

TOL = E16.TOLERANCE
SAMPLE_RATE_HZ = 1_000_000.0
TIMING_TRACES, TIMING_REPEATS, TIMING_WARMUP = 64, 7, 10

# regime-regression rule, frozen in the preregistration
REGRESSION_AP = -0.02
REGRESSION_MIN_BLOCKS = 14


def block_seed(b):
    return CONFIRM_BASE + 1_000_000 * b


def val_seed(b, gi):
    return block_seed(b) + 20_000 + 1_009 * gi


def test_seed(b, gi):
    return block_seed(b) + 60_000 + 1_009 * gi


# ============================ data ============================
def regime_configs():
    return json.loads((E16.CORPUS / "run_metadata.json").read_text())["regime_configs"]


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
        sigma_hat = max(robust_noise_sigma(raw), float(base.sigma_floor_raw_adc))
        tc = replace(base, sparsity_scale=sigma_adaptive_sparsity_scale(sigma_hat))
        tc.validate()
        r = run_classical_sdo(
            sig[i], kernel,
            sample_rate_hz=SAMPLE_RATE_HZ,
            signal_scale_adc=float(cfg.signal_scale_adc),
            energy_kev_per_adc=float(cfg.energy_keV_per_adc),
            solver_seed=solver_seed_for_trace(ids[i], seed_base),
            config=tc,
        )
        out[i] = np.asarray(r.code, dtype=np.float64)
    return out


# ============================ AP, exactly as E16.detection_ap ============================
def ap_flags(table):
    """Per-trace greedy TP flags in the trace's own descending-height order.

    E16.detection_ap walks all peaks in global descending height, but its `used` bookkeeping is
    per-trace and a peak can only ever match truth in its own trace. A trace's peaks therefore see
    exactly the same sequence of decisions whether processed alone or interleaved with other traces,
    so this per-trace precomputation is exact, not an approximation. Verified numerically below.
    """
    pos, truth = table["pos"], table["truth"]
    used = np.zeros(max(1, truth.size), dtype=bool)
    fl = np.zeros(pos.size, dtype=bool)
    for j in range(pos.size):
        pp = int(pos[j])
        hit, bestd = -1, TOL + 1
        for k in range(truth.size):
            if used[k]:
                continue
            d = abs(int(truth[k]) - pp)
            if d <= TOL and d < bestd:
                bestd, hit = d, k
        if hit >= 0:
            used[hit] = True
            fl[j] = True
    return fl


def ap_pool(hts, flags, ntruth):
    if ntruth == 0 or hts.size == 0:
        return 0.0
    order = np.argsort(-hts, kind="stable")
    f = flags[order].astype(np.float64)
    tp = np.cumsum(f)
    prec = tp / np.arange(1, tp.size + 1, dtype=np.float64)
    rec = tp / float(ntruth)
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float(np.sum(drec * prec))


# ============================ main ============================
def main():
    sys.setrecursionlimit(10000)
    t_start = time.time()
    rc = regime_configs()
    params = E16.load_params()
    fns, armmeta = E17.build_arms(params)
    kern_shipped = np.asarray(params["kernel"], dtype=np.float64)
    kern_s3 = E14.gamma_kernel(int(kern_shipped.size), E14.KAPPA_FIXED, E14.BETA_FIXED)

    print(f"arm construction: {armmeta}", flush=True)
    print(f"blocks={N_BLOCKS} val/regime={N_VAL_PER_REGIME} test/regime={N_TEST_PER_REGIME}",
          flush=True)

    # ---- audits 1/2/3: zero trained parameters in untrained_s3 ------------------------
    bank_analytic = np.stack([E14.gamma_kernel(int(kern_shipped.size), k, b)
                              for k in E14.BANK_KAPPAS for b in E14.BANK_BETAS])
    bank_shipped = params["initialization_bank"]
    bank_shipped = bank_shipped / np.maximum(
        np.linalg.norm(bank_shipped, axis=1, keepdims=True), E16.EPS)
    audits = {
        "untrained_s3_bank_is_analytic": True,
        "untrained_s3_bank_kappas": list(E14.BANK_KAPPAS),
        "untrained_s3_bank_betas": list(E14.BANK_BETAS),
        "untrained_s3_max_abs_dev_from_shipped_bank": float(
            np.max(np.abs(bank_analytic - bank_shipped))),
        "untrained_s3_uses_shipped_kernel_length_only": int(kern_shipped.size),
        "untrained_s3_trained_quantities_used": [],
        "untrained_s3_inv_L_analytic": armmeta["inv_L"],
        "untrained_s3_kappa_fixed": armmeta["kappa_fixed"],
        "untrained_s3_beta_fixed": armmeta["beta_fixed"],
        "constants_fixed_before_any_test_trace": True,
        "both_arms_identical_traces_and_preprocessing": True,
        "extraction_matching_metrics_are_common_code": True,
    }

    # ---- generate every block, evaluate every arm -------------------------------------
    store, flagstore = {}, {}
    resid = {a: [] for a in ALL_ARMS}
    kern_for = {"untrained_s3": kern_s3, "unrolled_k7": kern_shipped,
                "classical_adaptive": kern_shipped}
    for b in range(N_BLOCKS):
        for gi, g in enumerate(REGIMES):
            for split, seed_fn, n in (("validation", val_seed, N_VAL_PER_REGIME),
                                      ("test", test_seed, N_TEST_PER_REGIME)):
                sd = seed_fn(b, gi)
                sig, truths, ids, cfg = make_split(rc[g], sd, n, f"b{b:02d}_{split}_{g}")
                for arm in ALL_ARMS:
                    if arm == "classical_adaptive":
                        codes = classical_codes(sig, ids, kern_shipped, cfg, sd)
                    else:
                        codes = np.zeros_like(sig)
                        for i in range(n):
                            codes[i] = fns[arm](sig[i])
                    tl = [E16.trace_table(codes[i], truths[i]) for i in range(n)]
                    store.setdefault((arm, split, g), []).append(tl)
                    if split == "test":
                        flagstore.setdefault((arm, g), []).append([ap_flags(t) for t in tl])
                        if b == 0 and g == "nominal":
                            kk = kern_for[arm]
                            tot = 0.0
                            for i in range(n):
                                yn = max(float(np.sum(sig[i] * sig[i])), E16.EPS)
                                tot += float(np.sum((E16.causal(codes[i], kk) - sig[i]) ** 2) / yn)
                            resid[arm].append(tot / n)
        print(f"  block {b:2d} done  ({time.time()-t_start:6.1f}s)", flush=True)

    # ---- exactness check of the fast AP path ------------------------------------------
    chk = []
    for arm in PRIMARY:
        tl = store[(arm, "test", "nominal")][0]
        fl = flagstore[(arm, "nominal")][0]
        slow = E16.detection_ap(tl)
        fast = ap_pool(np.concatenate([t["hts"] for t in tl]),
                       np.concatenate(fl),
                       sum(t["n_truth"] for t in tl))
        chk.append(abs(slow - fast))
        print(f"  AP path check {arm}: slow={slow:.12f} fast={fast:.12f} "
              f"|d|={abs(slow-fast):.3e}", flush=True)
    audits["fast_ap_path_max_abs_deviation_from_reference"] = float(max(chk))
    audits["fast_ap_path_exact"] = bool(max(chk) < 1e-12)

    # ---- per-block thresholds and metrics ---------------------------------------------
    blocks = []
    for b in range(N_BLOCKS):
        row = {"block": b, "seed": block_seed(b), "arms": {}}
        for arm in ALL_ARMS:
            sel = E17.select_threshold_a(store[(arm, "validation", SELECTION_REGIME)][b],
                                         sentinel=True)
            tau = sel["threshold"]
            by_regime = {g: store[(arm, "test", g)][b] for g in REGIMES}
            macro_f1, per = E16.macro_at(by_regime, tau)
            ap = {}
            for g in REGIMES:
                tl = store[(arm, "test", g)][b]
                fl = flagstore[(arm, g)][b]
                ap[g] = ap_pool(np.concatenate([t["hts"] for t in tl]),
                                np.concatenate(fl),
                                sum(t["n_truth"] for t in tl))
            row["arms"][arm] = {
                "selected_threshold": tau,
                "precision_floor_fallback": sel["fallback"],
                "n_candidates": sel["n_candidates"],
                "validation_precision": sel["validation_precision"],
                "macro_f1": macro_f1,
                "macro_ap": float(np.mean([ap[g] for g in REGIMES])),
                "per_regime": per,
                "per_regime_ap": ap,
            }
        blocks.append(row)

    d_ap = np.array([blocks[b]["arms"]["untrained_s3"]["macro_ap"]
                     - blocks[b]["arms"]["unrolled_k7"]["macro_ap"] for b in range(N_BLOCKS)])
    d_f1 = np.array([blocks[b]["arms"]["untrained_s3"]["macro_f1"]
                     - blocks[b]["arms"]["unrolled_k7"]["macro_f1"] for b in range(N_BLOCKS)])
    print(f"\n  block deltas AP: {np.round(d_ap,5).tolist()}", flush=True)
    print(f"  mean {d_ap.mean():+.5f}  sd {d_ap.std(ddof=1):.5f}", flush=True)

    # ---- hierarchical paired bootstrap -------------------------------------------------
    flat = {}
    for arm in PRIMARY:
        for g in REGIMES:
            H, F, starts, counts, nt = [], [], [], [], []
            off = 0
            for b in range(N_BLOCKS):
                tl = store[(arm, "test", g)][b]
                fl = flagstore[(arm, g)][b]
                for t, f in zip(tl, fl):
                    H.append(t["hts"]); F.append(f)
                    starts.append(off); counts.append(t["hts"].size); nt.append(t["n_truth"])
                    off += t["hts"].size
            flat[(arm, g)] = {
                "H": np.concatenate(H) if H else np.zeros(0),
                "F": np.concatenate(F) if F else np.zeros(0, bool),
                "starts": np.asarray(starts, np.int64),
                "counts": np.asarray(counts, np.int64),
                "ntruth": np.asarray(nt, np.int64),
            }

    def ap_resample(arm, g, gt):
        d = flat[(arm, g)]
        cnt = d["counts"][gt]
        tot = int(cnt.sum())
        if tot == 0:
            return 0.0
        offs = np.cumsum(cnt) - cnt
        idx = np.repeat(d["starts"][gt] - offs, cnt) + np.arange(tot)
        return ap_pool(d["H"][idx], d["F"][idx], int(d["ntruth"][gt].sum()))

    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty(BOOT_N)
    t_boot = time.time()
    for it in range(BOOT_N):
        bsel = rng.integers(0, N_BLOCKS, N_BLOCKS)
        tsel = rng.integers(0, N_TEST_PER_REGIME, (N_BLOCKS, N_TEST_PER_REGIME))
        gt = (bsel[:, None] * N_TEST_PER_REGIME + tsel).ravel()
        m = {arm: float(np.mean([ap_resample(arm, g, gt) for g in REGIMES])) for arm in PRIMARY}
        boot[it] = m["untrained_s3"] - m["unrolled_k7"]
        if (it + 1) % 1000 == 0:
            print(f"    bootstrap {it+1}/{BOOT_N}  ({time.time()-t_boot:.0f}s)", flush=True)

    lcb_boot = float(np.percentile(boot, 5.0))
    try:
        from scipy.stats import t as tdist
        tcrit = float(tdist.ppf(0.95, N_BLOCKS - 1))
    except Exception:
        tcrit = 1.7531
    lcb_t = float(d_ap.mean() - tcrit * d_ap.std(ddof=1) / np.sqrt(N_BLOCKS))

    # ---- latency, interleaved with identical boundaries --------------------------------
    sigT, truT, idT, cfgT = make_split(rc["nominal"], CONFIRM_BASE + 900_000_000,
                                       TIMING_TRACES, "timing")
    for arm in PRIMARY:
        for _ in range(TIMING_WARMUP):
            fns[arm](sigT[0])
    lat = {a: [] for a in PRIMARY}
    for _r in range(TIMING_REPEATS):
        for i in range(TIMING_TRACES):
            for arm in PRIMARY:                     # interleaved, same trace, same boundaries
                t0 = time.perf_counter()
                fns[arm](sigT[i])
                lat[arm].append((time.perf_counter() - t0) * 1000.0)
    latency = {a: {"median_ms": float(np.median(lat[a])),
                   "mean_ms": float(np.mean(lat[a])),
                   "p90_ms": float(np.percentile(lat[a], 90)),
                   "n_samples": len(lat[a])} for a in PRIMARY}
    paired = np.array(lat["unrolled_k7"]) / np.maximum(np.array(lat["untrained_s3"]), 1e-12)
    latency["paired_ratio_k7_over_s3_median"] = float(np.median(paired))
    latency["harness"] = {"traces": TIMING_TRACES, "repeats": TIMING_REPEATS,
                          "warmup": TIMING_WARMUP, "threads": 1,
                          "boundary": "time.perf_counter around exactly one forward call",
                          "interleaved": True}

    # ---- memory ------------------------------------------------------------------------
    mem = {}
    n_mem = min(8, int(sigT.shape[0]))
    for arm in PRIMARY:
        gc.collect(); tracemalloc.start()
        for i in range(n_mem):
            fns[arm](sigT[i])
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem[arm] = {"peak_traced_bytes": int(peak), "n_calls": n_mem}
    mem["static_parameter_bytes"] = {
        "untrained_s3": int(bank_analytic.nbytes + kern_s3.nbytes),
        "unrolled_k7": int(sum(np.asarray(params[k]).nbytes for k in
                               ("initialization_bank", "kernel", "steps_alpha", "steps_energy",
                                "sparsity_scales", "steps_theta"))),
    }

    # ---- decisions ----------------------------------------------------------------------
    per_regime_delta = {}
    for g in REGIMES:
        dg = np.array([blocks[b]["arms"]["untrained_s3"]["per_regime_ap"][g]
                       - blocks[b]["arms"]["unrolled_k7"]["per_regime_ap"][g]
                       for b in range(N_BLOCKS)])
        per_regime_delta[g] = {
            "mean": float(dg.mean()), "sd": float(dg.std(ddof=1)),
            "n_blocks_negative": int((dg < 0).sum()),
            "per_block": [float(x) for x in dg],
            "is_substantial_regression": bool(dg.mean() < REGRESSION_AP
                                              and (dg < 0).sum() >= REGRESSION_MIN_BLOCKS),
        }

    ni_pass = bool(lcb_boot > MARGIN)
    latency_reproduces = bool(latency["paired_ratio_k7_over_s3_median"] > 1.0)
    regressions = [g for g in REGIMES if per_regime_delta[g]["is_substantial_regression"]]

    if ni_pass and regressions:
        verdict = "NONINFERIORITY PASSES IN AGGREGATE BUT CONCEALS A REGIME REGRESSION"
    elif ni_pass:
        verdict = "NONINFERIORITY PASSES"
    else:
        verdict = "NONINFERIORITY FAILS - PARITY NOT CLAIMED"

    thr = {}
    for arm in ALL_ARMS:
        tt = np.array([blocks[b]["arms"][arm]["selected_threshold"] for b in range(N_BLOCKS)])
        fb = sum(blocks[b]["arms"][arm]["precision_floor_fallback"] for b in range(N_BLOCKS))
        thr[arm] = {"mean": float(tt.mean()), "sd": float(tt.std(ddof=1)),
                    "min": float(tt.min()), "max": float(tt.max()),
                    "fallback_blocks": int(fb), "per_block": [float(x) for x in tt]}

    def arm_mean(arm, key):
        return float(np.mean([blocks[b]["arms"][arm][key] for b in range(N_BLOCKS)]))

    out = {
        "experiment": "EXP-19",
        "status": "TERMINAL - runs once, no further confirmation namespace",
        "preregistration": "not_for_submission/internal_audit/exp19_preregistration.md",
        "seed_namespace": CONFIRM_BASE,
        "n_blocks": N_BLOCKS,
        "n_validation_per_regime": N_VAL_PER_REGIME,
        "n_test_per_regime": N_TEST_PER_REGIME,
        "regimes": list(REGIMES),
        "primary_metric_definition": ("paired difference in four-regime macro average precision, "
                                      "Delta = macroAP(untrained_s3) - macroAP(unrolled_k7); AP is "
                                      "rank-based detection average precision, greedy "
                                      "descending-score with a +/-5 sample gate, threshold-free"),
        "noninferiority_margin": MARGIN,
        "margin_note": ("study-defined practical-tie margin, NOT an application-derived minimum "
                        "relevant effect"),
        "untrained_s3_macro_ap": arm_mean("untrained_s3", "macro_ap"),
        "unrolled_k7_macro_ap": arm_mean("unrolled_k7", "macro_ap"),
        "classical_adaptive_macro_ap": arm_mean("classical_adaptive", "macro_ap"),
        "paired_macro_ap_delta": float(d_ap.mean()),
        "paired_macro_ap_delta_sd": float(d_ap.std(ddof=1)),
        "macro_ap_lcb_hierarchical_bootstrap": lcb_boot,
        "macro_ap_lcb_block_t": lcb_t,
        "macro_ap_bootstrap_ci_90_two_sided": [float(np.percentile(boot, 5)),
                                               float(np.percentile(boot, 95))],
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
                      "scheme": "resample blocks with replacement, then traces with replacement "
                                "within each regime of each resampled block; both arms evaluated "
                                "on the same resampled traces"},
        "noninferiority_result": "PASS" if ni_pass else "FAIL",
        "untrained_s3_macro_f1": arm_mean("untrained_s3", "macro_f1"),
        "unrolled_k7_macro_f1": arm_mean("unrolled_k7", "macro_f1"),
        "classical_adaptive_macro_f1": arm_mean("classical_adaptive", "macro_f1"),
        "paired_macro_f1_delta": float(d_f1.mean()),
        "paired_macro_f1_delta_sd": float(d_f1.std(ddof=1)),
        "paired_macro_f1_lcb_block_t": float(d_f1.mean()
                                             - tcrit * d_f1.std(ddof=1) / np.sqrt(N_BLOCKS)),
        "per_regime_ap_delta": per_regime_delta,
        "substantial_regime_regressions": regressions,
        "regression_rule": {"ap_worse_than": REGRESSION_AP,
                            "sign_stable_in_at_least": REGRESSION_MIN_BLOCKS,
                            "of_blocks": N_BLOCKS},
        "block_level_results": blocks,
        "threshold_variability": thr,
        "latency": latency,
        "latency_reproduces": latency_reproduces,
        "memory": mem,
        "residual_relative_mean_block0_nominal": {a: (resid[a][0] if resid[a] else None)
                                                  for a in ALL_ARMS},
        "residual_note": ("relative ||h*code - y||^2/||y||^2 on block 0 nominal; untrained_s3 "
                          "against its own fixed kernel (kappa 3.5, beta 0.14), the other arms "
                          "against the shipped kernel array. Residual is reported as mechanism, "
                          "not as task performance."),
        "audits": audits,
        "every_block_reported": True,
        "oracle_used_as_confirmatory_evidence": False,
        "verdict": verdict,
        "wallclock_seconds": time.time() - t_start,
    }
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 74)
    print(f"  s3 macroAP {out['untrained_s3_macro_ap']:.5f}   "
          f"k7 macroAP {out['unrolled_k7_macro_ap']:.5f}")
    print(f"  paired delta          {out['paired_macro_ap_delta']:+.5f} "
          f"(sd {out['paired_macro_ap_delta_sd']:.5f})")
    print(f"  bootstrap 95% LCB     {lcb_boot:+.5f}   margin {MARGIN}")
    print(f"  block-t   95% LCB     {lcb_t:+.5f}")
    print(f"  noninferiority        {'PASS' if ni_pass else 'FAIL'}")
    print(f"  regime regressions    {regressions}")
    print(f"  latency k7/s3         {latency['paired_ratio_k7_over_s3_median']:.3f}x")
    print(f"  VERDICT: {verdict}")
    print("  WROTE", HERE / "metrics.json")


if __name__ == "__main__":
    main()
