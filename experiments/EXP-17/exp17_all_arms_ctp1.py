#!/usr/bin/env python3
"""EXP-17 - CTP-1a applied to every arm of the paper's comparison, on the frozen v4 corpus.

Central question: does the published +0.0181 learned-versus-classical macro-F1 difference survive
once arbitrary threshold-grid resolution is removed?

Deliberately NOT a fresh reimplementation. The object under test is the threshold protocol, so the
arms are the verified EXP-14 definitions (decision-identical to the shipped inference) and the
CTP-1 machinery is the verified EXP-16 implementation (validated against the shipped artifact and
against a second internal evaluation path). Re-deriving either would add risk without adding
evidence.

Protocol frozen in exp17_preregistration.md, including the CTP-1a sentinel amendment.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E16 = _load("e16", EXPS / "EXP-16" / "exp16_depth_replication.py")
sys.path.insert(0, str(EXPS / "EXP-14"))
E14 = _load("e14", EXPS / "EXP-14" / "exp14_independent_replication.py")

REGIMES = E16.REGIMES
CORPUS = E16.CORPUS
PUBLISHED_EFFECT = 0.0181

ARMS = (
    "unrolled_k1", "unrolled_k3", "unrolled_k5", "unrolled_k7",
    "untrained_s1", "untrained_s2", "untrained_s3",
    "init_only", "classical_adaptive",
)
PRIMARY = ("unrolled_k7", "classical_adaptive")


# ------------------------------------------------------------------ CTP-1a
def select_threshold_a(tables: list, *, sentinel: bool):
    """Frozen revision-4 rule over CTP-1 (sentinel=False) or CTP-1a (sentinel=True)."""
    tau, p, r, f = E16.curve(tables)
    if tau.size == 0:
        return {"threshold": float("inf"), "fallback": True, "n_candidates": 0}
    if sentinel:
        s = E16.step_fn(tables)
        hb = s["hb"]
        delta = max(1e-12, 1e-6 * float(hb[0] - hb[-1])) if hb.size > 1 else 1e-12
        # tau descends, so the empty-decision-set sentinel is the new first entry
        tau = np.concatenate([[float(hb[0]) + delta], tau])
        p = np.concatenate([[0.0], p])
        r = np.concatenate([[0.0], r])
        f = np.concatenate([[0.0], f])
    best = float(f.max())
    band = f >= best - E16.F1_SLACK
    ok = band & (p >= E16.MIN_PRECISION)
    fallback = not bool(ok.any())
    elig = band if fallback else ok
    idx = int(np.nonzero(elig)[0][-1])
    return {
        "threshold": float(tau[idx]),
        "fallback": bool(fallback),
        "n_candidates": int(tau.size),
        "eligible_candidate_count": int(elig.sum()),
        "max_validation_f1": best,
        "validation_f1": float(f[idx]),
        "validation_precision": float(p[idx]),
        "validation_recall": float(r[idx]),
        "sentinel_selected": bool(sentinel and idx == 0),
    }


# ------------------------------------------------------------------ arms
def build_arms(params):
    bank14 = np.stack([
        E14.gamma_kernel(int(params["kernel"].size), k, b)
        for k in E14.BANK_KAPPAS for b in E14.BANK_BETAS
    ])
    kern_fixed = E14.gamma_kernel(int(params["kernel"].size), E14.KAPPA_FIXED, E14.BETA_FIXED)
    L = float((np.abs(np.fft.rfft(kern_fixed, n=256)) ** 2).max())
    invL = 1.0 / L

    def unrolled(k):
        return lambda y: E16.forward(y, params, k)[0]

    def untrained(s):
        def f(y):
            c = E14.nms_scores(y, bank14)
            for _ in range(s):
                c = E14.proximal_step(y, c, kern_fixed, invL)
            return c
        return f

    fns = {f"unrolled_k{k}": unrolled(k) for k in (1, 3, 5, 7)}
    fns.update({f"untrained_s{s}": untrained(s) for s in (1, 2, 3)})
    fns["init_only"] = lambda y: E14.nms_scores(y, bank14)

    bank_json = params["initialization_bank"]
    bank_json = bank_json / np.maximum(np.linalg.norm(bank_json, axis=1, keepdims=True), E16.EPS)
    meta = {
        "lipschitz_L": L,
        "inv_L": invL,
        "kappa_fixed": E14.KAPPA_FIXED,
        "beta_fixed": E14.BETA_FIXED,
        "bank_max_abs_deviation_analytic_vs_json": float(np.max(np.abs(bank14 - bank_json))),
    }
    return fns, meta


def classical_codes(split: str, regime: str, trace_ids: np.ndarray):
    f = CORPUS / "raw_predictions" / f"synthetic_{split}_{regime}_classical_sdo.npz"
    d = np.load(f, allow_pickle=True)
    if not bool(d["score_equals_code"]):
        raise SystemExit(f"{f}: score is not the code")
    ids = np.asarray(d["trace_ids"])
    if not np.array_equal(ids, trace_ids):
        raise SystemExit(f"{f}: trace-id order does not match the inputs")
    return np.asarray(d["code"], dtype=np.float64)


def trace_ids_of(split: str, regime: str):
    d = np.load(CORPUS / "inputs" / f"synthetic_{split}_{regime}.npz", allow_pickle=True)
    return np.asarray(d["trace_ids"])


# ------------------------------------------------------------------ driver
def main():
    sys.setrecursionlimit(10000)
    params = E16.load_params()
    fns, meta = build_arms(params)
    print("bank deviation analytic vs json:",
          f"{meta['bank_max_abs_deviation_analytic_vs_json']:.3e}",
          f" L={meta['lipschitz_L']:.6f} 1/L={meta['inv_L']:.6f}", flush=True)

    data = {}
    for split in ("validation", "test"):
        for regime in REGIMES:
            sig, truths = E16.load_split(CORPUS, split, regime)
            data[(split, regime)] = (sig, truths, trace_ids_of(split, regime))

    report = {
        "experiment": "EXP-17",
        "protocol": "CTP-1a exact per-arm score-derived candidate set (with empty-set sentinel)",
        "preregistration": "not_for_submission/internal_audit/exp17_preregistration.md",
        "corpus": "controlled_benchmark_v4/confirmation_seed_9780000000",
        "constants": meta,
        "arms": {},
    }

    published = {}
    rows = json.loads((CORPUS / "evaluation_summary.json").read_text())["rows"]
    for r in rows:
        if r["split"] == "test" and r["regime"] in REGIMES:
            published.setdefault(r["method"], {})[r["regime"]] = float(r["f1"])
    report["published_96_quantile"] = {
        m: {"per_regime": v, "macro_f1": float(np.mean([v[g] for g in REGIMES]))}
        for m, v in published.items()
    }
    report["published_effect"] = PUBLISHED_EFFECT

    for arm in ARMS:
        print(f"\n[{arm}]", flush=True)
        tabs = {}
        for split in ("validation", "test"):
            for regime in REGIMES:
                sig, truths, ids = data[(split, regime)]
                codes = classical_codes(split, regime, ids) if arm == "classical_adaptive" else None
                tl = []
                for i in range(sig.shape[0]):
                    c = codes[i] if codes is not None else fns[arm](sig[i])
                    tl.append(E16.trace_table(c, truths[i]))
                tabs[(split, regime)] = tl
            print(f"    {split} done", flush=True)

        vtabs = tabs[("validation", "nominal")]
        sel_c = select_threshold_a(vtabs, sentinel=False)
        sel_a = select_threshold_a(vtabs, sentinel=True)
        tau = sel_a["threshold"]

        by_regime = {g: tabs[("test", g)] for g in REGIMES}
        macro, per = E16.macro_at(by_regime, tau)
        ap = {g: E16.detection_ap(tabs[("test", g)]) for g in REGIMES}
        steps = {g: E16.step_fn(tabs[("test", g)]) for g in REGIMES}
        oracle = E16.oracle_macro(steps)

        report["arms"][arm] = {
            "candidate_count_ctp1": sel_c["n_candidates"],
            "candidate_count_ctp1a": sel_a["n_candidates"],
            "selected_threshold": tau,
            "selected_threshold_without_sentinel": sel_c["threshold"],
            "sentinel_changed_selection": bool(
                abs(sel_c["threshold"] - sel_a["threshold"]) > 1e-15
            ),
            "sentinel_selected": sel_a["sentinel_selected"],
            "precision_floor_fallback": sel_a["fallback"],
            "eligible_candidate_count": sel_a["eligible_candidate_count"],
            "validation_precision": sel_a["validation_precision"],
            "validation_recall": sel_a["validation_recall"],
            "validation_f1": sel_a["validation_f1"],
            "max_validation_f1": sel_a["max_validation_f1"],
            "per_regime": per,
            "average_precision": ap,
            "macro_f1": macro,
            "macro_average_precision": float(np.mean([ap[g] for g in REGIMES])),
            "oracle_macro_f1": oracle,
            "regret_vs_oracle": float(oracle - macro),
        }
        print(f"    tau={tau:.6g} ncand={sel_a['n_candidates']} fallback={sel_a['fallback']}"
              f" macroF1={macro:.4f} mAP={report['arms'][arm]['macro_average_precision']:.4f}"
              f" oracle={oracle:.4f} regret={oracle - macro:.4f}", flush=True)

    k7 = report["arms"]["unrolled_k7"]
    for arm, d in report["arms"].items():
        d["delta_macro_f1_vs_k7"] = float(d["macro_f1"] - k7["macro_f1"])
        d["delta_map_vs_k7"] = float(
            d["macro_average_precision"] - k7["macro_average_precision"]
        )

    cls = report["arms"]["classical_adaptive"]
    effect = float(k7["macro_f1"] - cls["macro_f1"])
    report["primary"] = {
        "pair": list(PRIMARY),
        "ctp1a_macro_unrolled_k7": k7["macro_f1"],
        "ctp1a_macro_classical": cls["macro_f1"],
        "ctp1a_effect": effect,
        "published_effect": PUBLISHED_EFFECT,
        "change_vs_published": float(effect - PUBLISHED_EFFECT),
        "sign_preserved": bool(effect > 0),
        "within_0_005_of_published": bool(abs(effect - PUBLISHED_EFFECT) <= 0.005),
        "threshold_independent_effect_map": float(
            k7["macro_average_precision"] - cls["macro_average_precision"]
        ),
    }

    report["kill_condition"] = {
        "requirement": "unrolled_k7 must reproduce EXP-16: macro 0.7353 at tau 0.293107",
        "observed_macro": k7["macro_f1"],
        "observed_tau": k7["selected_threshold"],
        "passed": bool(
            abs(k7["macro_f1"] - 0.7353) < 5e-4
            and abs(k7["selected_threshold"] - 0.293107) < 1e-5
        ),
    }
    report["sentinel_changed_any_selection"] = bool(
        any(d["sentinel_changed_selection"] for d in report["arms"].values())
    )

    (HERE / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\n=== PRIMARY ===")
    print(json.dumps(report["primary"], indent=1))
    print("kill condition:", report["kill_condition"])
    print("sentinel changed any selection:", report["sentinel_changed_any_selection"])
    print("WROTE", HERE / "metrics.json")


if __name__ == "__main__":
    main()
