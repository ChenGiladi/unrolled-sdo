#!/usr/bin/env python3
"""EXP-16 - canonical scale-invariant depth replication: unrolled_k1 versus unrolled_k7.

Third independent implementation. Imports nothing from ``sdo_unroll`` for analysis, and nothing at
all from the EXP-12/EXP-14/EXP-15 modules. Three narrow exceptions, all disclosed:

  * ``scipy.signal.find_peaks``  - cross-check only; asserted equal to this file's own
    plateau-aware local-maxima finder, never used to produce a reported number;
  * ``scipy.optimize.linear_sum_assignment`` - one of three matchers in the independence check;
  * ``sdo_unroll.data.simulate_example`` - data generation only, for the fresh seed namespace.
    The benchmark distribution must not be reimplemented or the fresh corpus would not be
    comparable.

The primary matcher is this file's own Kuhn augmenting-path maximum-cardinality matcher.

Protocol frozen in ``exp16_preregistration.md`` before any number here was computed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# thread pinning must happen before numpy imports its BLAS
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

def _find_repo_root():
    import pathlib
    p = pathlib.Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate repository root containing code/sdo_unroll")


ROOT = _find_repo_root()
CORPUS = ROOT / "code/results/controlled_benchmark_v4/confirmation_seed_9780000000"
PARAMS_JSON = ROOT / "code/results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json"
OUT = Path(__file__).resolve().parent

REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
SELECTION_REGIME = "nominal"
TOLERANCE = 5
NMS_RADIUS = 3
F1_SLACK = 0.02
MIN_PRECISION = 0.80
BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 16_000_016
TIMING_TRACES = 64
TIMING_REPEATS = 7
TIMING_WARMUP = 10
FRESH_SEED = 9_880_000_000
FRESH_VAL_PER_REGIME = 256
FRESH_TEST_PER_REGIME = 512

EPS = float(np.finfo(float).eps)


# --------------------------------------------------------------------------------------
# independent numerical primitives
# --------------------------------------------------------------------------------------
def gamma_kernel_and_derivs(length: int, kappa: float, beta: float):
    """l2-normalised gamma kernel and its analytic kappa/beta derivatives."""
    t = np.arange(length, dtype=np.float64)
    log_t = np.log(np.maximum(t, 1.0))
    raw = np.exp(kappa * log_t - beta * t)
    raw[0] = 0.0
    norm = max(float(np.linalg.norm(raw)), EPS)
    h = raw / norm
    draw_k = raw * log_t
    draw_b = -raw * t
    dh_k = (draw_k - h * float(np.sum(h * draw_k))) / norm
    dh_b = (draw_b - h * float(np.sum(h * draw_b))) / norm
    return h, dh_k, dh_b


def _linconv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution via explicit zero-padded real FFT."""
    n = a.size + b.size - 1
    nfft = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(a, nfft) * np.fft.rfft(b, nfft), nfft)[:n]


def causal(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return _linconv(x, h)[: x.size]


def adjoint(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    full = _linconv(y, h[::-1])
    start = h.size - 1
    return full[start : start + y.size]


def bank_correlation(y: np.ndarray, bank: np.ndarray) -> np.ndarray:
    out = adjoint(y, bank[0])
    for k in bank[1:]:
        np.maximum(out, adjoint(y, k), out=out)
    return out


def sliding_max(x: np.ndarray, radius: int) -> np.ndarray:
    """Sliding maximum of width 2*radius+1, padded with -inf (constant mode)."""
    pad = np.full(x.size + 2 * radius, -np.inf)
    pad[radius : radius + x.size] = x
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * radius + 1)
    return win.max(axis=1)


def lambda_penalty(alpha: np.ndarray) -> float:
    occ = float(np.clip(np.mean(alpha), 1e-7, 1.0 - 1e-5))
    lam = float(-np.log1p(-occ))
    return float(np.clip(-np.log(max(np.expm1(lam), 1e-7)), 0.0, 12.0))


def local_maxima(x: np.ndarray) -> np.ndarray:
    """Plateau-aware strict local maxima; a plateau is reported at its midpoint (floor).

    Re-derived here; asserted equal to scipy.signal.find_peaks in cross_checks().
    """
    n = x.size
    out = []
    i = 1
    while i < n - 1:
        if x[i] > x[i - 1]:
            j = i
            while j < n - 1 and x[j + 1] == x[i]:
                j += 1
            if j < n - 1 and x[j + 1] < x[i]:
                out.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    return np.asarray(out, dtype=np.int64)


# --------------------------------------------------------------------------------------
# forward pass (truncatable)
# --------------------------------------------------------------------------------------
def load_params() -> dict:
    p = json.loads(PARAMS_JSON.read_text())
    p["initialization_bank"] = np.asarray(p["initialization_bank"], dtype=np.float64)
    for k in ("steps_alpha", "steps_energy", "sparsity_scales", "steps_theta"):
        p[k] = np.asarray(p[k], dtype=np.float64)
    p["shape_update_mask"] = np.asarray(p["shape_update_mask"], dtype=bool)
    p["kernel"] = np.asarray(p["kernel"], dtype=np.float64)
    return p


def forward(y: np.ndarray, p: dict, n_layers: int, *, want_residual: bool = False):
    """Unrolled SDO forward pass truncated after ``n_layers`` layers."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    kappa = float(p["kappa"])
    beta = float(p["beta"])
    b = p["kernel_bounds"]
    klen = int(p["kernel"].size)
    h, dh_k, dh_b = gamma_kernel_and_derivs(klen, kappa, beta)

    bank = p["initialization_bank"]
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), EPS)

    corr = bank_correlation(y, bank)
    pooled = sliding_max(corr, NMS_RADIUS)
    peak_mask = corr >= pooled - 1e-7
    temp = max(float(p["temperature"]), 1e-6)
    logits = np.clip((corr - float(p["detection_level"])) / temp, -50.0, 50.0)
    alpha = (1.0 / (1.0 + np.exp(-logits))) * peak_mask
    energy = np.maximum(corr, 0.0)

    ynorm = max(float(np.sum(y * y)), EPS)
    residuals = []
    if want_residual:
        c0 = alpha * energy
        residuals.append(float(np.sum((causal(c0, h) - y) ** 2) / ynorm))

    for j in range(n_layers):
        sa = float(p["steps_alpha"][j])
        se = float(p["steps_energy"][j])
        rho = float(p["sparsity_scales"][j])
        st = float(p["steps_theta"][j])
        upd = bool(p["shape_update_mask"][j])

        code = alpha * energy
        grad = adjoint(causal(code, h) - y, h)
        pen = lambda_penalty(alpha)
        alpha = np.clip(alpha - sa * energy * grad - sa * rho * pen, 0.0, 1.0)

        code = alpha * energy
        grad = adjoint(causal(code, h) - y, h)
        energy = np.maximum(energy - se * alpha * grad, 0.0)

        if upd:
            code = alpha * energy
            r = causal(code, h) - y
            gk = float(np.mean(r * causal(code, dh_k)))
            gb = float(np.mean(r * causal(code, dh_b)))
            kappa = float(np.clip(kappa - st * gk, b["kappa_min"], b["kappa_max"]))
            beta = float(np.clip(beta - st * gb, b["beta_min"], b["beta_max"]))
            h, dh_k, dh_b = gamma_kernel_and_derivs(klen, kappa, beta)

        if want_residual:
            c = alpha * energy
            residuals.append(float(np.sum((causal(c, h) - y) ** 2) / ynorm))

    code = alpha * energy
    return code, residuals


# --------------------------------------------------------------------------------------
# matching - three independent implementations
# --------------------------------------------------------------------------------------
def _augment(u: int, adj, seen, match_t) -> bool:
    for v in adj[u]:
        if seen[v]:
            continue
        seen[v] = True
        if match_t[v] == -1 or _augment(match_t[v], adj, seen, match_t):
            match_t[v] = u
            return True
    return False


def match_kuhn(truth: np.ndarray, pred: np.ndarray, tol: int) -> int:
    """Maximum-cardinality bipartite matching, own Kuhn augmenting path. PRIMARY.

    Only the cardinality of the maximum matching determines TP; the shipped implementation adds a
    minimum-distance tie-break, which selects among maximum matchings and cannot change TP.
    """
    if truth.size == 0 or pred.size == 0:
        return 0
    adj = [np.nonzero(np.abs(truth - int(pp)) <= tol)[0] for pp in pred]
    match_t = np.full(truth.size, -1, dtype=np.int64)
    total = 0
    for u in range(pred.size):
        seen = np.zeros(truth.size, dtype=bool)
        if _augment(u, adj, seen, match_t):
            total += 1
    return total


def match_greedy_distance(truth: np.ndarray, pred: np.ndarray, tol: int) -> int:
    """Greedy over all (truth, pred) pairs in ascending distance."""
    if truth.size == 0 or pred.size == 0:
        return 0
    d = np.abs(truth[:, None] - pred[None, :])
    order = np.argsort(d, axis=None, kind="stable")
    ut = np.zeros(truth.size, dtype=bool)
    up = np.zeros(pred.size, dtype=bool)
    tp = 0
    for flat in order:
        i, j = divmod(int(flat), pred.size)
        if d[i, j] > tol:
            break
        if not ut[i] and not up[j]:
            ut[i] = up[j] = True
            tp += 1
    return tp


def match_hungarian(truth: np.ndarray, pred: np.ndarray, tol: int) -> int:
    """Cross-check only: the shipped convention, via scipy."""
    from scipy.optimize import linear_sum_assignment

    if truth.size == 0 or pred.size == 0:
        return 0
    d = np.abs(truth[:, None] - pred[None, :]).astype(np.float64)
    penalty = float(max(tol + 1, d.max(initial=0) + 1))
    cost = np.where(d <= tol, d, penalty * 1000.0)
    r, c = linear_sum_assignment(cost)
    return int(np.sum(d[r, c] <= tol))


# --------------------------------------------------------------------------------------
# per-trace threshold-independent tables
# --------------------------------------------------------------------------------------
def trace_table(code: np.ndarray, truth: np.ndarray, matcher=match_kuhn) -> dict:
    """Peak heights sorted descending, plus TP for every top-k prefix.

    Event extraction uses minimum_distance=1, so the candidate peak set is exactly the set of local
    maxima and is entirely threshold-independent: a threshold only filters it by height. The
    attainable decision sets are therefore precisely the top-k prefixes, which makes evaluation at
    any threshold an O(1) lookup with no re-matching and no approximation whatsoever.
    """
    pos = local_maxima(code)
    if pos.size:
        hts = code[pos]
        order = np.argsort(-hts, kind="stable")
        pos = pos[order]
        hts = hts[order]
    else:
        hts = np.zeros(0, dtype=np.float64)
    m = pos.size
    tp_by_k = np.zeros(m + 1, dtype=np.int64)
    for k in range(1, m + 1):
        tp_by_k[k] = matcher(truth, pos[:k], TOLERANCE)
    return {"pos": pos, "hts": hts, "tp_by_k": tp_by_k, "n_truth": int(truth.size), "truth": truth}


def pooled_at(tables: list, tau: float):
    tp = npred = ntruth = 0
    for t in tables:
        k = int(np.count_nonzero(t["hts"] >= tau))
        tp += int(t["tp_by_k"][k])
        npred += k
        ntruth += t["n_truth"]
    return tp, npred - tp, ntruth - tp  # tp, fp, fn


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def step_fn(tables: list):
    """Pooled (tp, npred) as an exact step function of the threshold.

    Walks the pooled peak list in descending height; each step admits exactly one more peak, so
    prefix sums give the entire curve with no grid at all. ``hb`` holds the distinct heights in
    descending order (tied heights collapsed, since only the last of a tied run is a real decision
    boundary) and ``tau`` the corresponding CTP-1 midpoints.
    """
    hs, dl = [], []
    ntruth = 0
    for t in tables:
        ntruth += t["n_truth"]
        if t["hts"].size:
            hs.append(t["hts"])
            dl.append(np.diff(t["tp_by_k"]))
    if not hs or ntruth == 0:
        z = np.zeros(0)
        return {"hb": z, "tau": z, "tp": z, "npred": z, "ntruth": ntruth}
    hs = np.concatenate(hs)
    dl = np.concatenate(dl).astype(np.int64)
    order = np.argsort(-hs, kind="stable")
    hs = hs[order]
    dl = dl[order]

    tp = np.cumsum(dl)
    npred = np.arange(1, hs.size + 1, dtype=np.int64)

    keep = np.ones(hs.size, dtype=bool)
    keep[:-1] = hs[1:] != hs[:-1]

    uniq = np.unique(hs)
    delta = max(1e-12, 1e-6 * float(uniq[-1] - uniq[0])) if uniq.size > 1 else 1e-12
    nxt = np.empty(hs.size, dtype=np.float64)
    nxt[:-1] = hs[1:]
    nxt[-1] = hs[-1] - 2.0 * delta
    tau = 0.5 * (hs + nxt)

    return {
        "hb": hs[keep],
        "tau": tau[keep],
        "tp": tp[keep].astype(np.int64),
        "npred": npred[keep].astype(np.int64),
        "ntruth": int(ntruth),
    }


def pooled_from_step(step: dict, taus: np.ndarray):
    """Vectorised pooled (tp, npred) at arbitrary thresholds. Exact, no interpolation."""
    taus = np.atleast_1d(np.asarray(taus, dtype=np.float64))
    hb = step["hb"]
    if hb.size == 0:
        z = np.zeros(taus.size, dtype=np.int64)
        return z, z
    idx = np.searchsorted(-hb, -taus, side="right") - 1
    tp = np.where(idx >= 0, step["tp"][np.maximum(idx, 0)], 0)
    npred = np.where(idx >= 0, step["npred"][np.maximum(idx, 0)], 0)
    return tp.astype(np.int64), npred.astype(np.int64)


def prf_vec(tp, npred, ntruth):
    tp = np.asarray(tp, dtype=np.float64)
    npred = np.asarray(npred, dtype=np.float64)
    p = np.where(npred > 0, tp / np.maximum(npred, 1.0), 0.0)
    r = tp / ntruth if ntruth else np.ones_like(tp)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-15), 0.0)
    return p, r, f


def curve(tables: list):
    """Exact pooled precision/recall/F1 at every attainable decision set (CTP-1)."""
    s = step_fn(tables)
    if s["tau"].size == 0:
        z = np.zeros(0)
        return z, z, z, z
    p, r, f = prf_vec(s["tp"], s["npred"], s["ntruth"])
    return s["tau"], p, r, f


def select_threshold(tables: list) -> dict:
    """Frozen revision-4 rule applied verbatim to the exact CTP-1 candidate set."""
    tau, p, r, f = curve(tables)
    if tau.size == 0:
        return {"threshold": float("inf"), "fallback": True, "n_candidates": 0}
    best = float(f.max())
    band = f >= best - F1_SLACK
    ok = band & (p >= MIN_PRECISION)
    fallback = not bool(ok.any())
    elig = band if fallback else ok
    idx = int(np.nonzero(elig)[0][-1])  # tau descends, so the last eligible index is the lowest tau
    return {
        "threshold": float(tau[idx]),
        "fallback": bool(fallback),
        "n_candidates": int(tau.size),
        "eligible_candidate_count": int(elig.sum()),
        "max_validation_f1": best,
        "selected_validation_f1": float(f[idx]),
        "selected_validation_precision": float(p[idx]),
        "selected_validation_recall": float(r[idx]),
    }


def detection_ap(tables: list) -> float:
    """Rank-based detection average precision. Threshold-free; invariant to monotone rescaling."""
    recs = []
    ntruth = 0
    for ti, t in enumerate(tables):
        ntruth += t["n_truth"]
        for j in range(t["pos"].size):
            recs.append((float(t["hts"][j]), ti, int(t["pos"][j])))
    if ntruth == 0 or not recs:
        return 0.0
    recs.sort(key=lambda z: -z[0])
    used = {i: np.zeros(max(1, t["n_truth"]), dtype=bool) for i, t in enumerate(tables)}
    tp = 0
    prec = np.empty(len(recs))
    rec = np.empty(len(recs))
    for i, (_, ti, pp) in enumerate(recs):
        tr = tables[ti]["truth"]
        hit, bestd = -1, TOLERANCE + 1
        for k in range(tr.size):
            if used[ti][k]:
                continue
            d = abs(int(tr[k]) - pp)
            if d <= TOLERANCE and d < bestd:
                bestd, hit = d, k
        if hit >= 0:
            used[ti][hit] = True
            tp += 1
        prec[i] = tp / (i + 1)
        rec[i] = tp / ntruth
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


# --------------------------------------------------------------------------------------
# data loading and generation
# --------------------------------------------------------------------------------------
def load_split(base: Path, split: str, regime: str):
    d = np.load(base / "inputs" / f"synthetic_{split}_{regime}.npz", allow_pickle=True)
    sig = np.asarray(d["signal"], dtype=np.float64)
    cnt = np.asarray(d["truth_count"], dtype=np.int64)
    pos = np.asarray(d["truth_positions"], dtype=np.int64)
    truths = [pos[i, : cnt[i]].copy() for i in range(sig.shape[0])]
    return sig, truths


def generate_fresh(seed: int, out: Path) -> dict:
    """Generate a never-inspected seed namespace using the project's own frozen generator."""
    sys.path.insert(0, str(ROOT / "code"))
    from sdo_unroll.data import SyntheticConfig, simulate_example  # data generation only

    meta = json.loads((CORPUS / "run_metadata.json").read_text())
    rc = meta["regime_configs"]
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    fields = set(SyntheticConfig.__dataclass_fields__)
    seeds = {}
    for split, off, n in (
        ("validation", 10_000, FRESH_VAL_PER_REGIME),
        ("test", 20_000, FRESH_TEST_PER_REGIME),
    ):
        for i, regime in enumerate(REGIMES):
            rs = int(seed + off + 1_009 * i)
            seeds[f"{split}_{regime}"] = rs
            cfg = SyntheticConfig(**{k: v for k, v in rc[regime].items() if k in fields})
            rng = np.random.default_rng(rs)
            sigs, poss, cnts = [], [], []
            for _ in range(n):
                s, _c, md = simulate_example(rng, cfg)
                p = np.asarray(md["positions"], dtype=np.int64)
                sigs.append(s)
                poss.append(p)
                cnts.append(int(p.size))
            w = max(1, max(cnts))
            P = np.zeros((n, w), dtype=np.int64)
            for r, p in enumerate(poss):
                P[r, : p.size] = p
            np.savez_compressed(
                out / "inputs" / f"synthetic_{split}_{regime}.npz",
                trace_ids=np.asarray([f"synthetic_{split}_{regime}_{k:05d}" for k in range(n)]),
                signal=np.asarray(sigs, dtype=np.float32),
                truth_positions=P,
                truth_count=np.asarray(cnts, dtype=np.int64),
            )
    return seeds


# --------------------------------------------------------------------------------------
# evaluation driver
# --------------------------------------------------------------------------------------
def build_tables(base: Path, params: dict, depths=(1, 7), verbose=True):
    out = {}
    for split in ("validation", "test"):
        for regime in REGIMES:
            sig, truths = load_split(base, split, regime)
            for k in depths:
                tabs = []
                for i in range(sig.shape[0]):
                    code, _ = forward(sig[i], params, k)
                    tabs.append(trace_table(code, truths[i]))
                out[(split, regime, k)] = tabs
            if verbose:
                print(f"    {split}/{regime}: {sig.shape[0]} traces", flush=True)
    return out


def macro_at(by_regime: dict, tau: float):
    per = {}
    for regime in REGIMES:
        tp, fp, fn = pooled_at(by_regime[regime], tau)
        p, r, f = prf(tp, fp, fn)
        per[regime] = {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}
    return float(np.mean([per[g]["f1"] for g in REGIMES])), per


def test_steps(tabs: dict, depth: int) -> dict:
    return {g: step_fn(tabs[("test", g, depth)]) for g in REGIMES}


def macro_vec(steps: dict, taus: np.ndarray) -> np.ndarray:
    """Macro-F1 at many thresholds at once, using the exact step functions."""
    acc = None
    for g in REGIMES:
        s = steps[g]
        tp, npred = pooled_from_step(s, taus)
        _, _, f = prf_vec(tp, npred, s["ntruth"])
        acc = f if acc is None else acc + f
    return acc / len(REGIMES)


def oracle_macro(steps: dict) -> float:
    """Dense max macro-F1 over the exact test-derived candidate set. DIAGNOSTIC ONLY."""
    cands = [steps[g]["tau"] for g in REGIMES if steps[g]["tau"].size]
    if not cands:
        return 0.0
    allc = np.unique(np.concatenate(cands))
    return float(np.max(macro_vec(steps, allc)))


def run_corpus(base: Path, params: dict, label: str, do_bootstrap: bool):
    print(f"  [{label}] forward passes ...", flush=True)
    tabs = build_tables(base, params)
    res = {"label": label, "methods": {}}

    for depth, key in ((1, "unrolled_k1"), (7, "unrolled_k7")):
        sel = select_threshold(tabs[("validation", SELECTION_REGIME, depth)])
        by_regime = {g: tabs[("test", g, depth)] for g in REGIMES}
        macro, per = macro_at(by_regime, sel["threshold"])
        ap = {g: detection_ap(tabs[("test", g, depth)]) for g in REGIMES}
        steps = test_steps(tabs, depth)
        # independent second evaluation path: per-trace loop vs vectorised step function
        macro_step = float(macro_vec(steps, np.asarray([sel["threshold"]]))[0])
        res["methods"][key] = {
            "depth": depth,
            "selection": sel,
            "macro_f1": macro,
            "macro_f1_second_path": macro_step,
            "two_paths_agree": bool(abs(macro - macro_step) < 1e-12),
            "per_regime": per,
            "average_precision": ap,
            "macro_average_precision": float(np.mean([ap[g] for g in REGIMES])),
            "oracle_macro_f1": oracle_macro(steps),
        }
        print(
            f"  [{label}] {key}: tau={sel['threshold']:.6g} macroF1={macro:.4f} "
            f"mAP={res['methods'][key]['macro_average_precision']:.4f}",
            flush=True,
        )

    a, b = res["methods"]["unrolled_k1"], res["methods"]["unrolled_k7"]
    res["delta_macro_f1_k1_minus_k7"] = a["macro_f1"] - b["macro_f1"]
    res["delta_map_k1_minus_k7"] = a["macro_average_precision"] - b["macro_average_precision"]
    res["delta_oracle_k1_minus_k7"] = a["oracle_macro_f1"] - b["oracle_macro_f1"]
    res["per_regime_delta_k1_minus_k7"] = {
        g: a["per_regime"][g]["f1"] - b["per_regime"][g]["f1"] for g in REGIMES
    }
    if do_bootstrap:
        res["bootstrap"] = bootstrap_dev(tabs)
    return res, tabs


def bootstrap_dev(tabs: dict) -> dict:
    """Resample the nominal validation traces only; the test corpus stays fixed."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    v1 = tabs[("validation", SELECTION_REGIME, 1)]
    v7 = tabs[("validation", SELECTION_REGIME, 7)]
    n = len(v1)

    S1, S7 = test_steps(tabs, 1), test_steps(tabs, 7)

    d, m1, m7 = [], [], []
    for b in range(BOOTSTRAP_B):
        idx = rng.integers(0, n, size=n)
        s1 = select_threshold([v1[i] for i in idx])["threshold"]
        s7 = select_threshold([v7[i] for i in idx])["threshold"]
        a = float(macro_vec(S1, np.asarray([s1]))[0])
        c = float(macro_vec(S7, np.asarray([s7]))[0])
        m1.append(a)
        m7.append(c)
        d.append(a - c)
        if (b + 1) % 250 == 0:
            print(f"    bootstrap {b + 1}/{BOOTSTRAP_B}", flush=True)
    d = np.asarray(d)
    return {
        "B": BOOTSTRAP_B,
        "resampled": "nominal validation traces only; test corpus fixed and unresampled",
        "delta_mean": float(d.mean()),
        "delta_median": float(np.median(d)),
        "delta_sd": float(d.std(ddof=1)),
        "delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "delta_min": float(d.min()),
        "delta_max": float(d.max()),
        "fraction_k1_ge_k7": float(np.mean(d >= 0.0)),
        "fraction_k1_gt_k7": float(np.mean(d > 0.0)),
        "fraction_tied_1e4": float(np.mean(np.abs(d) < 1e-4)),
        "k1_macro_mean": float(np.mean(m1)),
        "k7_macro_mean": float(np.mean(m7)),
    }


# --------------------------------------------------------------------------------------
# checks, residual, timing
# --------------------------------------------------------------------------------------
def cross_checks(params: dict) -> dict:
    """Validate this fresh implementation against the shipped frozen artifact."""
    from scipy.signal import find_peaks

    d = np.load(
        CORPUS / "raw_predictions" / "synthetic_test_nominal_full_sdo_unroll.npz", allow_pickle=True
    )
    ship_code = np.asarray(d["code"], dtype=np.float64)
    ship_thr = float(d["threshold"])
    sig, _ = load_split(CORPUS, "test", "nominal")

    n = min(128, sig.shape[0])
    worst = 0.0
    peak_mismatch = 0
    decision_diff = 0
    for i in range(n):
        code, _ = forward(sig[i], params, 7)
        worst = max(worst, float(np.max(np.abs(code - ship_code[i]))))
        mine = local_maxima(code)
        mine_thr = np.sort(mine[code[mine] >= ship_thr])
        sp, _ = find_peaks(code, height=ship_thr, distance=1)
        if not np.array_equal(mine_thr, np.sort(sp)):
            peak_mismatch += 1
        ship_pk, _ = find_peaks(ship_code[i], height=ship_thr, distance=1)
        if not np.array_equal(mine_thr, np.sort(ship_pk)):
            decision_diff += 1
    return {
        "traces_checked": n,
        "forward_max_abs_deviation_vs_shipped_code": worst,
        "own_localmaxima_vs_scipy_findpeaks_mismatches": peak_mismatch,
        "decision_set_differences_vs_shipped_predictions": decision_diff,
        "shipped_threshold": ship_thr,
    }


def matcher_independence(tabs: dict) -> dict:
    """Recompute TP with three independent matchers at the CTP-1-selected thresholds."""
    out = {}
    for depth, key in ((1, "unrolled_k1"), (7, "unrolled_k7")):
        tau = select_threshold(tabs[("validation", SELECTION_REGIME, depth)])["threshold"]
        agg = {"kuhn": 0, "greedy_distance": 0, "hungarian": 0}
        for g in REGIMES:
            for t in tabs[("test", g, depth)]:
                k = int(np.count_nonzero(t["hts"] >= tau))
                pred = t["pos"][:k]
                agg["kuhn"] += match_kuhn(t["truth"], pred, TOLERANCE)
                agg["greedy_distance"] += match_greedy_distance(t["truth"], pred, TOLERANCE)
                agg["hungarian"] += match_hungarian(t["truth"], pred, TOLERANCE)
        out[key] = {**agg, "all_agree": len(set(agg.values())) == 1}
    return out


def residual_trajectory(params: dict) -> dict:
    sig, _ = load_split(CORPUS, "test", "nominal")
    n = min(256, sig.shape[0])
    acc = None
    for i in range(n):
        _, res = forward(sig[i], params, 7, want_residual=True)
        r = np.asarray(res)
        acc = r if acc is None else acc + r
    mean = (acc / n).tolist()
    return {
        "layers": list(range(len(mean))),
        "mean_relative_residual": mean,
        "monotone_decreasing": bool(
            all(mean[i + 1] <= mean[i] + 1e-12 for i in range(len(mean) - 1))
        ),
        "traces": n,
        "residual_at_layer_1": mean[1],
        "residual_at_layer_7": mean[7],
        "reduction_layers_2_to_7": mean[1] - mean[7],
    }


def timing(params: dict) -> dict:
    sig, _ = load_split(CORPUS, "test", "nominal")
    traces = [np.ascontiguousarray(sig[i]) for i in range(TIMING_TRACES)]
    for _ in range(TIMING_WARMUP):
        forward(traces[0], params, 1)
        forward(traces[0], params, 7)
    t1 = np.zeros((TIMING_REPEATS, TIMING_TRACES))
    t7 = np.zeros((TIMING_REPEATS, TIMING_TRACES))
    for rep in range(TIMING_REPEATS):
        for i, y in enumerate(traces):
            a = time.perf_counter()
            forward(y, params, 1)
            b = time.perf_counter()
            forward(y, params, 7)
            c = time.perf_counter()
            t1[rep, i] = b - a
            t7[rep, i] = c - b
    m1 = np.median(t1, axis=0)
    m7 = np.median(t7, axis=0)
    ratio = m7 / m1
    return {
        "interleaved": True,
        "threads": 1,
        "warmup": TIMING_WARMUP,
        "repeats": TIMING_REPEATS,
        "traces": TIMING_TRACES,
        "timer_boundary": "forward pass only; excludes peak extraction, matching and IO",
        "k1_median_ms": float(np.median(m1) * 1e3),
        "k1_p10_ms": float(np.percentile(m1, 10) * 1e3),
        "k1_p90_ms": float(np.percentile(m1, 90) * 1e3),
        "k7_median_ms": float(np.median(m7) * 1e3),
        "k7_p10_ms": float(np.percentile(m7, 10) * 1e3),
        "k7_p90_ms": float(np.percentile(m7, 90) * 1e3),
        "paired_ratio_median_k7_over_k1": float(np.median(ratio)),
        "paired_ratio_p10": float(np.percentile(ratio, 10)),
        "paired_ratio_p90": float(np.percentile(ratio, 90)),
    }


def main():
    sys.setrecursionlimit(10000)
    params = load_params()
    report = {
        "experiment": "EXP-16",
        "protocol": "CTP-1 exact per-method score-derived candidate set",
        "preregistration": "not_for_submission/internal_audit/exp16_preregistration.md",
    }

    print("[1/6] cross-checks against shipped artifact", flush=True)
    report["cross_checks"] = cross_checks(params)
    print("   ", report["cross_checks"], flush=True)

    print("[2/6] frozen v4 corpus", flush=True)
    frozen, tabs = run_corpus(CORPUS, params, "frozen_v4", do_bootstrap=True)
    report["frozen_corpus"] = frozen

    print("[3/6] matcher independence", flush=True)
    report["matcher_independence"] = matcher_independence(tabs)
    print("   ", report["matcher_independence"], flush=True)

    print("[4/6] residual trajectory", flush=True)
    report["residual"] = residual_trajectory(params)
    print("   ", report["residual"]["mean_relative_residual"], flush=True)

    print("[5/6] interleaved timing", flush=True)
    report["timing"] = timing(params)
    print("   ", report["timing"], flush=True)

    print("[6/6] fresh confirmation namespace", flush=True)
    fresh_dir = OUT / f"fresh_seed_{FRESH_SEED}"
    if not (fresh_dir / "inputs" / "synthetic_test_pile_up.npz").exists():
        report["fresh_seeds"] = generate_fresh(FRESH_SEED, fresh_dir)
    fresh, _ = run_corpus(fresh_dir, params, "fresh_9880000000", do_bootstrap=False)
    report["fresh_corpus"] = fresh

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\nWROTE", OUT / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
