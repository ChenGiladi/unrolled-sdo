#!/usr/bin/env python3
"""EXP-19c - which functional does the EXP-19 bootstrap interval belong to?

Disclosure of an implementation imprecision found after the terminal run. EXP-19 reports the point
estimate as the mean over blocks of each block's macro-AP (BLOCK-AVERAGED), but its bootstrap
statistic pools all resampled traces before computing macro-AP (POOLED). These are different
functionals of the same data. With only ~0.0008 of margin headroom the difference is worth
measuring rather than assuming negligible.

This recomputes BOTH functionals - point estimate and hierarchical bootstrap lower bound - on the
SAME frozen confirmation blocks. It is not new data and not a second experiment.
"""

from __future__ import annotations
import importlib.util, json, os, sys, time
from pathlib import Path
for _v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e19", HERE / "exp19_terminal_confirmation.py")
E19 = importlib.util.module_from_spec(spec); sys.modules["e19"] = E19; spec.loader.exec_module(E19)
E16, E17 = E19.E16, E19.E17
REGIMES, NB, NT, PRIMARY = E19.REGIMES, E19.N_BLOCKS, E19.N_TEST_PER_REGIME, E19.PRIMARY
SEEDS = [E19.BOOT_SEED, 11, 202, 3_003]

def main():
    t0 = time.time()
    rc = E19.regime_configs(); params = E16.load_params(); fns, _ = E17.build_arms(params)
    # per (arm, regime, block): flat records
    D = {}
    for b in range(NB):
        for gi, g in enumerate(REGIMES):
            sig, truths, ids, cfg = E19.make_split(rc[g], E19.test_seed(b, gi), NT,
                                                   f"b{b:02d}_test_{g}")
            for arm in PRIMARY:
                H, F, st, ct, nt = [], [], [], [], []
                off = 0
                for i in range(NT):
                    t = E16.trace_table(fns[arm](sig[i]), truths[i]); f = E19.ap_flags(t)
                    H.append(t["hts"]); F.append(f); st.append(off); ct.append(t["hts"].size)
                    nt.append(t["n_truth"]); off += t["hts"].size
                D[(arm, g, b)] = {"H": np.concatenate(H), "F": np.concatenate(F),
                                  "starts": np.asarray(st, np.int64),
                                  "counts": np.asarray(ct, np.int64),
                                  "ntruth": np.asarray(nt, np.int64)}
        print(f"  block {b:2d} ({time.time()-t0:5.1f}s)", flush=True)

    def ap_of(arm, g, b, sel):
        d = D[(arm, g, b)]
        cnt = d["counts"][sel]; tot = int(cnt.sum())
        if tot == 0: return 0.0, 0
        offs = np.cumsum(cnt) - cnt
        idx = np.repeat(d["starts"][sel] - offs, cnt) + np.arange(tot)
        return (d["H"][idx], d["F"][idx], int(d["ntruth"][sel].sum()))

    def macro_block_avg(arm, bsel, tsel):
        vals = []
        for r, b in enumerate(bsel):
            per = [E19.ap_pool(*ap_of(arm, g, b, tsel[r])) for g in REGIMES]
            vals.append(np.mean(per))
        return float(np.mean(vals))

    def macro_pooled(arm, bsel, tsel):
        per = []
        for g in REGIMES:
            H, F, nt = [], [], 0
            for r, b in enumerate(bsel):
                h, f, n = ap_of(arm, g, b, tsel[r]); H.append(h); F.append(f); nt += n
            per.append(E19.ap_pool(np.concatenate(H), np.concatenate(F), nt))
        return float(np.mean(per))

    full_b = np.arange(NB); full_t = np.tile(np.arange(NT), (NB, 1))
    pt = {}
    for name, fn in (("block_averaged", macro_block_avg), ("pooled", macro_pooled)):
        v = {a: fn(a, full_b, full_t) for a in PRIMARY}
        pt[name] = {"untrained_s3": v["untrained_s3"], "unrolled_k7": v["unrolled_k7"],
                    "delta": v["untrained_s3"] - v["unrolled_k7"]}
        print(f"  point estimate [{name:14s}] delta = {pt[name]['delta']:+.6f}", flush=True)

    res = {}
    for name, fn in (("block_averaged", macro_block_avg), ("pooled", macro_pooled)):
        lcbs = []
        for s in SEEDS:
            rng = np.random.default_rng(s); boot = np.empty(E19.BOOT_N)
            for it in range(E19.BOOT_N):
                bsel = rng.integers(0, NB, NB)
                tsel = rng.integers(0, NT, (NB, NT))
                boot[it] = fn("untrained_s3", bsel, tsel) - fn("unrolled_k7", bsel, tsel)
            lcbs.append(float(np.percentile(boot, 5.0)))
            print(f"  [{name:14s}] seed {s:>9} LCB {lcbs[-1]:+.6f}", flush=True)
        a = np.asarray(lcbs)
        res[name] = {"lcb_per_seed": [float(x) for x in a], "lcb_mean": float(a.mean()),
                     "lcb_sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                     "all_clear_margin": bool((a > E19.MARGIN).all())}

    out = {"experiment": "EXP-19c",
           "purpose": "block-averaged vs pooled macro-AP functional; disclosure of an "
                      "implementation imprecision in EXP-19",
           "margin": E19.MARGIN, "point_estimates": pt, "bootstrap_lcb": res,
           "reported_point_estimate_functional": "block_averaged",
           "reported_bootstrap_functional_in_exp19": "pooled",
           "verdict_agrees_across_functionals": bool(
               res["block_averaged"]["all_clear_margin"] == res["pooled"]["all_clear_margin"])}
    (HERE / "functional_check.json").write_text(json.dumps(out, indent=2))
    print("\n  block-averaged LCB mean", round(res["block_averaged"]["lcb_mean"], 6),
          " pooled LCB mean", round(res["pooled"]["lcb_mean"], 6))
    print("  verdict agrees across functionals:", out["verdict_agrees_across_functionals"])
    print("  WROTE", HERE / "functional_check.json")

if __name__ == "__main__":
    main()
