#!/usr/bin/env python3
"""EXP-19b - numerical stability of the EXP-19 bootstrap lower bound.

NOT a second experiment and NOT new data. It regenerates the SAME confirmation blocks from the SAME
frozen seeds (deterministic reproduction) for the two primary arms only, then re-runs the identical
hierarchical bootstrap under several RNG seeds to measure the Monte Carlo scatter of the 5th
percentile. The decision remains the frozen-seed value from `metrics.json`; this only answers
"is that number stable to the resampling RNG?", which matters because the margin headroom is
under 0.001.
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

REGIMES, N_BLOCKS = E19.REGIMES, E19.N_BLOCKS
NTEST, PRIMARY = E19.N_TEST_PER_REGIME, E19.PRIMARY
SEEDS = [E19.BOOT_SEED, 11, 202, 3_003, 40_004, 500_005, 6_000_006, 70_000_007]

def main():
    t0 = time.time()
    rc = E19.regime_configs()
    params = E16.load_params()
    fns, _ = E17.build_arms(params)

    flat = {}
    for arm in PRIMARY:
        for g in REGIMES:
            flat[(arm, g)] = {"H": [], "F": [], "starts": [], "counts": [], "ntruth": []}
    off = {k: 0 for k in flat}
    for b in range(N_BLOCKS):
        for gi, g in enumerate(REGIMES):
            sd = E19.test_seed(b, gi)
            sig, truths, ids, cfg = E19.make_split(rc[g], sd, NTEST, f"b{b:02d}_test_{g}")
            for arm in PRIMARY:
                d = flat[(arm, g)]
                for i in range(NTEST):
                    t = E16.trace_table(fns[arm](sig[i]), truths[i])
                    f = E19.ap_flags(t)
                    d["H"].append(t["hts"]); d["F"].append(f)
                    d["starts"].append(off[(arm, g)]); d["counts"].append(t["hts"].size)
                    d["ntruth"].append(t["n_truth"]); off[(arm, g)] += t["hts"].size
        print(f"  block {b:2d} regenerated ({time.time()-t0:5.1f}s)", flush=True)
    for k, d in flat.items():
        d["H"] = np.concatenate(d["H"]); d["F"] = np.concatenate(d["F"])
        for f in ("starts", "counts", "ntruth"):
            d[f] = np.asarray(d[f], np.int64)

    def ap_res(arm, g, gt):
        d = flat[(arm, g)]
        cnt = d["counts"][gt]; tot = int(cnt.sum())
        if tot == 0: return 0.0
        offs = np.cumsum(cnt) - cnt
        idx = np.repeat(d["starts"][gt] - offs, cnt) + np.arange(tot)
        return E19.ap_pool(d["H"][idx], d["F"][idx], int(d["ntruth"][gt].sum()))

    # reproduction check against the frozen run
    frozen = json.loads((HERE / "metrics.json").read_text())
    full = np.arange(N_BLOCKS * NTEST)
    repro = {a: float(np.mean([ap_res(a, g, full) for g in REGIMES])) for a in PRIMARY}
    dev = {a: abs(repro[a] - frozen[f"{a}_macro_ap"]) for a in PRIMARY}
    print(f"\n  reproduction of frozen macroAP: {repro}  max|dev|={max(dev.values()):.3e}", flush=True)

    lcbs = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        boot = np.empty(E19.BOOT_N)
        for it in range(E19.BOOT_N):
            bsel = rng.integers(0, N_BLOCKS, N_BLOCKS)
            tsel = rng.integers(0, NTEST, (N_BLOCKS, NTEST))
            gt = (bsel[:, None] * NTEST + tsel).ravel()
            m = {a: float(np.mean([ap_res(a, g, gt) for g in REGIMES])) for a in PRIMARY}
            boot[it] = m["untrained_s3"] - m["unrolled_k7"]
        lcb = float(np.percentile(boot, 5.0))
        lcbs.append(lcb)
        print(f"  seed {s:>10}  LCB {lcb:+.6f}  {'>' if lcb > E19.MARGIN else '<='} margin",
              flush=True)

    arr = np.asarray(lcbs)
    out = {
        "experiment": "EXP-19b",
        "purpose": "Monte Carlo stability of the EXP-19 bootstrap 5th percentile; NOT new data",
        "frozen_seed": E19.BOOT_SEED,
        "frozen_lcb": frozen["macro_ap_lcb_hierarchical_bootstrap"],
        "margin": E19.MARGIN,
        "reproduction_macro_ap": repro,
        "reproduction_max_abs_deviation": float(max(dev.values())),
        "seeds_tried": SEEDS,
        "lcb_per_seed": [float(x) for x in arr],
        "lcb_mean": float(arr.mean()), "lcb_sd": float(arr.std(ddof=1)),
        "lcb_min": float(arr.min()), "lcb_max": float(arr.max()),
        "all_seeds_clear_margin": bool((arr > E19.MARGIN).all()),
        "n_seeds_clearing_margin": int((arr > E19.MARGIN).sum()),
        "headroom_of_frozen_lcb": float(frozen["macro_ap_lcb_hierarchical_bootstrap"] - E19.MARGIN),
    }
    (HERE / "bootstrap_stability.json").write_text(json.dumps(out, indent=2))
    print(f"\n  LCB over {len(SEEDS)} seeds: mean {arr.mean():+.6f} sd {arr.std(ddof=1):.6f} "
          f"range [{arr.min():+.6f}, {arr.max():+.6f}]")
    print(f"  seeds clearing the {E19.MARGIN} margin: {int((arr>E19.MARGIN).sum())}/{len(SEEDS)}")
    print("  WROTE", HERE / "bootstrap_stability.json")

if __name__ == "__main__":
    main()
