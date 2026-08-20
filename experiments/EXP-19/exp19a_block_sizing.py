#!/usr/bin/env python3
"""EXP-19a - DEVELOPMENT-ONLY determination of the block count for the terminal confirmation.

The author requires: "Determine the number of blocks from development-only variability before
generating any confirmation data, freeze all seeds simultaneously, and run the experiment once."

This script does exactly that and nothing else. It estimates the block-to-block standard deviation
of the paired four-regime macro-AP difference

    Delta_b = macroAP(untrained_s3, block b) - macroAP(unrolled_k7, block b)

on independent DEVELOPMENT draws, then solves for the smallest block count B whose one-sided 95%
lower confidence bound has enough resolution to decide the -0.01 noninferiority margin.

It writes NO confirmation data, touches NO frozen corpus split, and its Delta estimates are a design
input only - they are not evidence about the hypothesis and are not reported as such.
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
from sdo_unroll.data import SyntheticConfig, simulate_example  # noqa: E402

REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
ARMS = ("untrained_s3", "unrolled_k7")

# ---- development-only sizing constants (NOT the confirmation seeds) ----------
DEV_BASE = 7_910_000_000          # development namespace, distinct from every prior seed
N_DEV_BLOCKS = 12
N_VAL_PER_REGIME = 32
N_TEST_PER_REGIME = 128
MARGIN = -0.01                     # the study's declared practical-tie margin
TARGET_HALFWIDTH = 0.006           # leave headroom below |MARGIN| so a true tie can pass


def regime_configs():
    return json.loads((E16.CORPUS / "run_metadata.json").read_text())["regime_configs"]


def make_split(cfg_dict, seed, n):
    fields = set(SyntheticConfig.__dataclass_fields__)
    cfg = SyntheticConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    rng = np.random.default_rng(seed)
    sig, truths = [], []
    for _ in range(n):
        s, _c, md = simulate_example(rng, cfg)
        sig.append(np.asarray(s, dtype=np.float64))
        truths.append(np.asarray(md["positions"], dtype=np.int64))
    return np.asarray(sig), truths


def block_delta(fns, rc, block_seed):
    """Four-regime macro-AP for each arm on one development block."""
    ap = {a: [] for a in ARMS}
    for gi, g in enumerate(REGIMES):
        sig, truths = make_split(rc[g], block_seed + 50_000 + 1_009 * gi, N_TEST_PER_REGIME)
        for a in ARMS:
            tabs = [E16.trace_table(fns[a](sig[i]), truths[i]) for i in range(sig.shape[0])]
            ap[a].append(E16.detection_ap(tabs))
    macro = {a: float(np.mean(ap[a])) for a in ARMS}
    return macro, {a: [float(x) for x in ap[a]] for a in ARMS}


def required_blocks(sd, target):
    """Smallest B with t_{0.95,B-1} * sd / sqrt(B) <= target."""
    try:
        from scipy.stats import t as tdist
        crit = lambda df: float(tdist.ppf(0.95, df))
    except Exception:                                   # normal fallback
        crit = lambda df: 1.6449
    for B in range(3, 400):
        if crit(B - 1) * sd / np.sqrt(B) <= target:
            return B, float(crit(B - 1))
    return 400, float(crit(399))


def main():
    rc = regime_configs()
    params = E16.load_params()
    fns, armmeta = E17.build_arms(params)
    print(f"arm construction: {armmeta}", flush=True)

    deltas, rows = [], []
    for b in range(N_DEV_BLOCKS):
        seed = DEV_BASE + 1_000_000 * b
        macro, per = block_delta(fns, rc, seed)
        d = macro["untrained_s3"] - macro["unrolled_k7"]
        deltas.append(d)
        rows.append({"block": b, "seed": seed, "macro_ap": macro,
                     "per_regime_ap": per, "delta": float(d)})
        print(f"  block {b:2d} seed {seed}  s3={macro['untrained_s3']:.5f} "
              f"k7={macro['unrolled_k7']:.5f}  delta={d:+.5f}", flush=True)

    d = np.asarray(deltas)
    sd = float(d.std(ddof=1))
    B, tcrit = required_blocks(sd, TARGET_HALFWIDTH)
    B_margin, _ = required_blocks(sd, abs(MARGIN))

    out = {
        "experiment": "EXP-19a",
        "purpose": "development-only determination of the confirmation block count",
        "data_policy": ("development draws only; no confirmation namespace generated; frozen corpus "
                        "splits not read; delta values below are a DESIGN INPUT, not evidence"),
        "dev_namespace_base": DEV_BASE,
        "n_dev_blocks": N_DEV_BLOCKS,
        "n_test_per_regime": N_TEST_PER_REGIME,
        "n_validation_per_regime": N_VAL_PER_REGIME,
        "regimes": list(REGIMES),
        "blocks": rows,
        "delta_mean": float(d.mean()),
        "delta_sd_between_blocks": sd,
        "delta_min": float(d.min()),
        "delta_max": float(d.max()),
        "margin": MARGIN,
        "target_halfwidth": TARGET_HALFWIDTH,
        "t_crit_one_sided_95": tcrit,
        "required_blocks_for_target_halfwidth": B,
        "required_blocks_to_merely_resolve_margin": B_margin,
        "chosen_blocks": int(B),
    }
    (HERE / "block_sizing.json").write_text(json.dumps(out, indent=2))

    print(f"\n  between-block SD of paired macro-AP delta = {sd:.6f}")
    print(f"  mean delta (design input only)             = {d.mean():+.6f}")
    print(f"  range                                      = [{d.min():+.5f}, {d.max():+.5f}]")
    print(f"  B for half-width <= {TARGET_HALFWIDTH}                  = {B}")
    print(f"  B to merely resolve the {MARGIN} margin      = {B_margin}")
    print(f"\n  CHOSEN NUMBER OF BLOCKS = {B}")
    print("  WROTE", HERE / "block_sizing.json")


if __name__ == "__main__":
    main()
