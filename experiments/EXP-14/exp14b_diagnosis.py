#!/usr/bin/env python3
"""EXP-14b: resolve the two EXP-14 tolerance failures and diagnose the one real one.

EXP-14 reproduced every headline number of EXP-12 exactly, but two of its seven
checks failed and one robustness probe produced a new result. This script settles
all three:

  (i)   bank check. EXP-14 compared the JSON bank against an analytic rebuild at 1e-12
        and saw 8.3e-09. Hypothesis: the JSON stores float32-rounded values. Tested by
        rounding the analytic bank to float32 and re-comparing.

  (ii)  forward-pass check. EXP-14 saw a 2.6e-07 max relative deviation between the
        independent and shipped forward passes (median 9.4e-11). Numerical noise in a
        seven-layer recursion containing clip() and maximum() is expected to amplify at
        boundaries. What matters is whether any DECISION changes, so the extracted
        event sets are compared directly across every validation and test trace.

  (iii) grid resolution. EXP-14 found the level-7 advantage falls from +0.0220 at a
        60-point threshold grid to +0.0008 at 200 points, and that a dense oracle
        reverses the ordering. This sweeps grid size densely and measures the shape of
        each method's F1-threshold curve to identify the mechanism.

Development data is used for every curve; the frozen test corpus is read only for the
diagnostic macro-F1 already reported in EXP-09/10/12/14. No new confirmatory set.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from exp14_independent_replication import (  # noqa: E402
    BANK_BETAS, BANK_KAPPAS, BETA_FIXED, F1_SLACK, KAPPA_FIXED, MODEL,
    MIN_PRECISION, REGIMES, ROOT, build_grid, forward_unrolled, gamma_kernel,
    load, local_maxima, micro_f1, nms_scores, peak_table, proximal_step,
    select_threshold,
)


def main():
    out = {}
    with open(MODEL) as f:
        P = json.load(f)
    klen = int(P["kernel_length"])
    bank = np.stack([gamma_kernel(klen, k, b)
                     for k in BANK_KAPPAS for b in BANK_BETAS])

    print("=" * 78)
    print("EXP-14b  RESOLVING THE THREE OPEN ITEMS")
    print("=" * 78)

    # ---- (i) is the bank stored at float32 precision? -------------------
    print("\n[i] bank: is the 8.3e-09 residual float32 storage rounding?")
    bj = np.asarray(P["initialization_bank"], dtype=np.float64)
    bj = bj / np.maximum(np.linalg.norm(bj, axis=1, keepdims=True),
                         np.finfo(float).eps)
    raw64 = float(np.max(np.abs(bj - bank)))
    b32 = (bank.astype(np.float32)).astype(np.float64)
    b32 = b32 / np.maximum(np.linalg.norm(b32, axis=1, keepdims=True),
                           np.finfo(float).eps)
    raw32 = float(np.max(np.abs(bj - b32)))
    scale = float(np.max(np.abs(bank)))
    print(f"    max|JSON - analytic(float64)| = {raw64:.3e}")
    print(f"    max|JSON - analytic(float32)| = {raw32:.3e}")
    print(f"    float32 eps at bank scale     = {np.spacing(np.float32(scale)):.3e}")
    verdict_bank = raw32 < 1e-12
    print(f"    -> {'ANALYTIC, stored float32 (no training)' if verdict_bank else '*** UNEXPLAINED ***'}")
    out["bank"] = dict(residual_vs_float64=raw64, residual_vs_float32=raw32,
                       explained_by_float32_storage=bool(verdict_bank))

    # ---- (ii) does the forward-pass deviation change any decision? ------
    print("\n[ii] forward pass: does the 2.6e-07 deviation change any event?")
    sys.path.insert(0, os.path.join(ROOT, "code"))
    from sdo_unroll.inference import infer_full_numpy  # noqa: E402

    THR = 0.3062585320812625            # level-1 operating point, both experiments
    total = diff_traces = diff_events = 0
    max_rel = 0.0
    for split, regimes in (("validation", ["nominal"]), ("test", REGIMES)):
        for r in regimes:
            sig, _ = load(split, r)
            for i in range(sig.shape[0]):
                mine = forward_unrolled(sig[i], P, 7, bank=bank)
                theirs = infer_full_numpy(sig[i], P)["code"]
                den = max(float(np.max(np.abs(theirs))), 1e-12)
                max_rel = max(max_rel, float(np.max(np.abs(mine - theirs))) / den)
                pa, ha = local_maxima(mine)
                pb, hb = local_maxima(theirs)
                sa = set(pa[ha >= THR].tolist())
                sb = set(pb[hb >= THR].tolist())
                total += 1
                if sa != sb:
                    diff_traces += 1
                    diff_events += len(sa ^ sb)
    print(f"    traces compared            {total}")
    print(f"    max relative deviation     {max_rel:.3e}")
    print(f"    traces with a differing event set  {diff_traces}")
    print(f"    differing events in total          {diff_events}")
    ok_dec = diff_events == 0
    print(f"    -> {'DECISION-IDENTICAL' if ok_dec else 'decisions differ'}")
    out["forward_pass"] = dict(traces=total, max_rel_dev=max_rel,
                               differing_traces=diff_traces,
                               differing_events=diff_events,
                               decision_identical=bool(ok_dec))

    # ---- (iii) the grid-resolution mechanism ----------------------------
    print("\n[iii] threshold-grid resolution: how does the advantage depend on it?")
    vs, vt = load("validation", "nominal")
    test = {r: load("test", r) for r in REGIMES}
    kern_fixed = gamma_kernel(klen, KAPPA_FIXED, BETA_FIXED)
    invL = 1.0 / float((np.abs(np.fft.rfft(kern_fixed, n=vs.shape[1])) ** 2).max())

    fns = {1: lambda y: forward_unrolled(y, P, 7, bank=bank),
           7: lambda y: proximal_step(y, nms_scores(y, bank), kern_fixed, invL)}
    vcodes = {k: [f(vs[i]) for i in range(vs.shape[0])] for k, f in fns.items()}
    vtab = {k: peak_table(v) for k, v in vcodes.items()}
    tcodes = {k: {r: [f(test[r][0][i]) for i in range(test[r][0].shape[0])]
                  for r in REGIMES} for k, f in fns.items()}
    ttab = {k: {r: peak_table(tcodes[k][r]) for r in REGIMES} for k in fns}

    def macro_at(k, thr):
        return float(np.mean([micro_f1(ttab[k][r], test[r][1], thr)["f1"]
                              for r in REGIMES]))

    rows = []
    print(f"    {'grid':>5} {'thr1':>8} {'thr7':>8} {'macro1':>8} {'macro7':>8} "
          f"{'delta':>8}")
    for n in (20, 30, 40, 60, 80, 100, 150, 200, 300, 400):
        rec = {"grid_n": n}
        for k in (1, 7):
            g = build_grid(vcodes[k], n)
            thr = select_threshold(vtab[k], vt, g)
            rec[f"thr{k}"] = thr
            rec[f"macro{k}"] = macro_at(k, thr)
        rec["delta"] = rec["macro7"] - rec["macro1"]
        rows.append(rec)
        print(f"    {n:>5} {rec['thr1']:>8.4f} {rec['thr7']:>8.4f} "
              f"{rec['macro1']:>8.4f} {rec['macro7']:>8.4f} {rec['delta']:>+8.4f}")
    out["grid_sweep"] = rows
    deltas = [r["delta"] for r in rows]
    print(f"    delta range over grid sizes: [{min(deltas):+.4f}, {max(deltas):+.4f}]")
    out["delta_range"] = [min(deltas), max(deltas)]
    out["delta_always_nonnegative"] = bool(min(deltas) >= -1e-9)

    # curve shape on development data: how sharp is each optimum?
    print("\n    validation F1-threshold curve shape (development data only)")
    shape = {}
    for k in (1, 7):
        g = build_grid(vcodes[k], 400)
        f1s = np.asarray([micro_f1(vtab[k], vt, float(t))["f1"] for t in g])
        pr = np.asarray([micro_f1(vtab[k], vt, float(t))["precision"] for t in g])
        best = float(f1s.max())
        inband = (f1s >= best - F1_SLACK) & (pr >= MIN_PRECISION)
        span = (float(g[inband].max() - g[inband].min()) if inband.any() else 0.0)
        rng = float(g.max() - g.min())
        shape[k] = dict(best_f1=best, argmax=float(g[int(np.argmax(f1s))]),
                        band_span=span, grid_span=rng,
                        band_fraction=span / rng if rng else 0.0,
                        n_in_band=int(inband.sum()), n_grid=int(g.size))
        print(f"      level {k}: best {best:.4f} at {shape[k]['argmax']:.4f}; "
              f"slack band spans {span:.4f} of {rng:.4f} "
              f"({100*shape[k]['band_fraction']:.1f}% of range, "
              f"{shape[k]['n_in_band']}/{shape[k]['n_grid']} points)")
    out["curve_shape"] = {str(k): v for k, v in shape.items()}

    # what the rule costs each method relative to its own best test threshold
    print("\n    cost of the frozen rule, per method (test-informed reference)")
    for k in (1, 7):
        g = build_grid([c for r in REGIMES for c in tcodes[k][r]], 400)
        curve = [macro_at(k, float(t)) for t in g]
        j = int(np.argmax(curve))
        sel = select_threshold(vtab[k], vt, build_grid(vcodes[k], 60))
        regret = float(curve[j]) - macro_at(k, sel)
        out.setdefault("rule_regret", {})[str(k)] = dict(
            oracle=float(curve[j]), oracle_thr=float(g[j]),
            rule_thr=sel, rule_macro=macro_at(k, sel), regret=regret)
        print(f"      level {k}: oracle {curve[j]:.4f} @ {g[j]:.4f}; "
              f"rule {macro_at(k, sel):.4f} @ {sel:.4f}; regret {regret:.4f}")

    path = os.path.join(HERE, "diagnosis.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
