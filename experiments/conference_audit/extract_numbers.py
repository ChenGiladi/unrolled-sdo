#!/usr/bin/env python3
"""Extract every empirical number used by the ICASSP 2027 conference paper.

Scores (P, R, F1, AP and their differences) are rendered with three decimals: the
trace-level paired-bootstrap intervals are about +/-0.03 wide, so a fourth decimal
would be noise.

Reads only audited result artifacts of the journal project (no recomputation of
science, no new data):

  V4  code/results/controlled_benchmark_v4/confirmation_seed_9780000000/
        evaluation_summary.json   (per-regime P/R/F1, test split)
        run_metadata.json         (regime configs and protocol constants)
  E19 experiments/EXP-19/metrics.reference.json
  E20 experiments/EXP-20/metrics.reference.json
  MD5 code/results/controlled_benchmark_v4/mindist5_seed_9780000000/
        evaluation_summary.json   (peak-extraction control: --minimum-distance 5 for every arm)

Writes:
  <output directory>/numbers.tex                      LaTeX macros (the ONLY
                                                       source of empirical
                                                       numbers in the paper)
  <output directory>/numbers_provenance.json           macro -> source mapping

Deterministic: same inputs -> byte-identical outputs. Re-running and comparing
macro definitions is the verification step (see reproduce.py).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
JP = ROOT
V4_DIR = Path(os.environ.get("SDO_V4_DIR", ROOT / "code/results/controlled_benchmark_v4/confirmation_seed_9780000000"))
V4_SUMMARY = V4_DIR / "evaluation_summary.json"
V4_META = V4_DIR / "run_metadata.json"
E19 = Path(os.environ.get("SDO_E19", ROOT / "experiments/EXP-19/metrics.reference.json"))
E20 = Path(os.environ.get("SDO_E20", ROOT / "experiments/EXP-20/metrics.reference.json"))
AUDIT_DIR = HERE
OUT = Path(os.environ.get("SDO_OUTPUT_DIR", ROOT / "reproduction_runs/conference"))
OUT.mkdir(parents=True, exist_ok=True)
OUT_TEX = Path(os.environ.get("SDO_NUMBERS_OUT", OUT / "numbers.tex"))
OUT_PROV = Path(os.environ.get("SDO_PROV_OUT", OUT / "numbers_provenance.json"))

REGIMES = ["nominal", "noise", "shape_mismatch", "pile_up"]
REG_TAG = {"nominal": "Nom", "noise": "Noi", "shape_mismatch": "Shp", "pile_up": "Pu"}
METHOD_TAG = {"classical_sdo": "Cls", "full_sdo_unroll": "Unr"}

macros: list[tuple[str, str]] = []
prov: dict[str, dict] = {}


def add(name: str, value: str, source: str, path: str, raw) -> None:
    macros.append((name, value))
    prov[name] = {"rendered": value, "source": source, "json_path": path, "raw": raw}


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def signed3(x: float) -> str:
    return f"\\ensuremath{{{x:+.3f}}}"


# ----------------------------------------------------------------- V4 table
summary = json.loads(V4_SUMMARY.read_text())
rows = {(r["method"], r["regime"], r["split"]): r for r in summary["rows"]}

macro_f1 = {}
for method, mtag in METHOD_TAG.items():
    f1s = []
    for reg in REGIMES:
        r = rows[(method, reg, "test")]
        rtag = REG_TAG[reg]
        add(f"\\{mtag}{rtag}P", f3(r["precision"]), "V4 evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].precision", r["precision"])
        add(f"\\{mtag}{rtag}R", f3(r["recall"]), "V4 evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].recall", r["recall"])
        add(f"\\{mtag}{rtag}F", f3(r["f1"]), "V4 evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].f1", r["f1"])
        f1s.append(r["f1"])
    macro_f1[method] = sum(f1s) / len(f1s)
    add(f"\\{mtag}MacroF", f3(macro_f1[method]), "V4 evaluation_summary.json",
        f"mean of four test-regime f1 values for {method}", macro_f1[method])

d_macro = macro_f1["full_sdo_unroll"] - macro_f1["classical_sdo"]
add("\\DMacroF", signed3(d_macro), "V4 evaluation_summary.json",
    "macro_f1(full_sdo_unroll) - macro_f1(classical_sdo), test", d_macro)
for reg in REGIMES:
    rtag = REG_TAG[reg]
    d = rows[("full_sdo_unroll", reg, "test")]["f1"] - rows[("classical_sdo", reg, "test")]["f1"]
    add(f"\\D{rtag}F", signed3(d), "V4 evaluation_summary.json",
        f"unrolled f1 - classical f1, regime={reg}, test", d)

meta = json.loads(V4_META.read_text())
eff = meta["effective_settings"]
add("\\VtestPerRegime", str(eff["test_per_regime"]), "V4 run_metadata.json",
    "effective_settings.test_per_regime", eff["test_per_regime"])
add("\\VvalPerRegime", str(eff["validation_per_regime"]), "V4 run_metadata.json",
    "effective_settings.validation_per_regime", eff["validation_per_regime"])
tol = rows[("classical_sdo", "nominal", "test")]["matching_tolerance_samples"]
add("\\MatchTol", str(int(tol)), "V4 evaluation_summary.json",
    "rows[...].matching_tolerance_samples", tol)
rc = meta["regime_configs"]
add("\\TraceLen", str(rc["nominal"]["length"]), "V4 run_metadata.json",
    "regime_configs.nominal.length", rc["nominal"]["length"])
add("\\KernelLen", str(rc["nominal"]["kernel_length"]), "V4 run_metadata.json",
    "regime_configs.nominal.kernel_length", rc["nominal"]["kernel_length"])
add("\\NomSigma", f2(rc["nominal"]["noise_sigma_scaled"]), "V4 run_metadata.json",
    "regime_configs.nominal.noise_sigma_scaled", rc["nominal"]["noise_sigma_scaled"])
add("\\NoiSigma", f2(rc["noise"]["noise_sigma_scaled"]), "V4 run_metadata.json",
    "regime_configs.noise.noise_sigma_scaled", rc["noise"]["noise_sigma_scaled"])
add("\\ShpKappa", f"{rc['shape_mismatch']['kappa_mean']:.1f}", "V4 run_metadata.json",
    "regime_configs.shape_mismatch.kappa_mean", rc["shape_mismatch"]["kappa_mean"])
add("\\ShpBeta", f"{rc['shape_mismatch']['beta_mean']:.2f}", "V4 run_metadata.json",
    "regime_configs.shape_mismatch.beta_mean", rc["shape_mismatch"]["beta_mean"])
add("\\NomKappa", f"{rc['nominal']['kappa_mean']:.1f}", "V4 run_metadata.json",
    "regime_configs.nominal.kappa_mean", rc["nominal"]["kappa_mean"])
add("\\NomBeta", f"{rc['nominal']['beta_mean']:.2f}", "V4 run_metadata.json",
    "regime_configs.nominal.beta_mean", rc["nominal"]["beta_mean"])
add("\\PuMeanEvents", f"{rc['pile_up']['mean_events']:.0f}", "V4 run_metadata.json",
    "regime_configs.pile_up.mean_events", rc["pile_up"]["mean_events"])
add("\\PuMaxEvents", str(rc["pile_up"]["max_events"]), "V4 run_metadata.json",
    "regime_configs.pile_up.max_events", rc["pile_up"]["max_events"])
add("\\PuSpacing", str(rc["pile_up"]["minimum_spacing"]), "V4 run_metadata.json",
    "regime_configs.pile_up.minimum_spacing", rc["pile_up"]["minimum_spacing"])
add("\\NomSpacing", str(rc["nominal"]["minimum_spacing"]), "V4 run_metadata.json",
    "regime_configs.nominal.minimum_spacing", rc["nominal"]["minimum_spacing"])

# Classical method-core time per trace on the v4 test corpus (nominal regime, median over
# 512 traces), printed to two significant figures because a regeneration run gave 168.5 ms
# against the audited 170.4 ms; the unrolled arm's v4 timer is NOT run-stable (2.31 vs 1.16 ms)
# and is therefore not used -- the paper cites the interleaved forward-pass harness for it.
r = rows[("classical_sdo", "nominal", "test")]
cls_core_2sf = float(f"{r['inference_milliseconds_median']:.2g}")
add("\\ClsInfMs", f"{cls_core_2sf:.0f}", "V4 evaluation_summary.json",
    "rows[method=classical_sdo,regime=nominal,split=test].inference_milliseconds_median (2 s.f.)", r["inference_milliseconds_median"])

# ----------------------------------------------------------------- EXP-19
e19 = json.loads(E19.read_text())
add("\\EAsAP", f3(e19["untrained_s3_macro_ap"]), "EXP-19 metrics.json",
    "untrained_s3_macro_ap", e19["untrained_s3_macro_ap"])
add("\\EAkAP", f3(e19["unrolled_k7_macro_ap"]), "EXP-19 metrics.json",
    "unrolled_k7_macro_ap", e19["unrolled_k7_macro_ap"])
add("\\EAcAP", f3(e19["classical_adaptive_macro_ap"]), "EXP-19 metrics.json",
    "classical_adaptive_macro_ap", e19["classical_adaptive_macro_ap"])
add("\\EAdAP", signed3(e19["paired_macro_ap_delta"]), "EXP-19 metrics.json",
    "paired_macro_ap_delta", e19["paired_macro_ap_delta"])
add("\\EAsFone", f3(e19["untrained_s3_macro_f1"]), "EXP-19 metrics.json",
    "untrained_s3_macro_f1", e19["untrained_s3_macro_f1"])
add("\\EAkFone", f3(e19["unrolled_k7_macro_f1"]), "EXP-19 metrics.json",
    "unrolled_k7_macro_f1", e19["unrolled_k7_macro_f1"])
add("\\EAnBlocks", str(e19["n_blocks"]), "EXP-19 metrics.json", "n_blocks", e19["n_blocks"])
lat19 = e19["latency"]
add("\\EAsLat", f2(lat19["untrained_s3"]["median_ms"]), "EXP-19 metrics.json",
    "latency.untrained_s3.median_ms", lat19["untrained_s3"]["median_ms"])
add("\\EAkLat", f2(lat19["unrolled_k7"]["median_ms"]), "EXP-19 metrics.json",
    "latency.unrolled_k7.median_ms", lat19["unrolled_k7"]["median_ms"])
ratio = lat19["unrolled_k7"]["median_ms"] / lat19["untrained_s3"]["median_ms"]
add("\\EAlatRatio", f2(ratio), "EXP-19 metrics.json",
    "latency.unrolled_k7.median_ms / latency.untrained_s3.median_ms", ratio)

# ----------------------------------------------------------------- EXP-20
e20 = json.loads(E20.read_text())
LV0, LV25 = "+0.0", "+2.5"
ARMS = {
    "untrained_s3_oracle": "Or",
    "untrained_s3_fixed": "Fx",
    "untrained_s15_fixed": "Fs",
    "unrolled_k7": "Ks",
    "unrolled_k1": "Ko",
    "classical_adaptive": "Ca",
}
ap = {a: e20["curves"][a]["average_precision"] for a in ARMS}
for arm, tag in ARMS.items():
    add(f"\\E{tag}apZero", f3(ap[arm][LV0]), "EXP-20 metrics.json",
        f"curves.{arm}.average_precision['+0.0']", ap[arm][LV0])
    add(f"\\E{tag}apTop", f3(ap[arm][LV25]), "EXP-20 metrics.json",
        f"curves.{arm}.average_precision['+2.5']", ap[arm][LV25])
    drop = ap[arm][LV0] - ap[arm][LV25]
    add(f"\\E{tag}drop", f3(drop), "EXP-20 metrics.json",
        f"curves.{arm}.average_precision: ['+0.0'] - ['+2.5']", drop)
oracle_worth = ap["untrained_s3_oracle"][LV25] - ap["untrained_s3_fixed"][LV25]
add("\\EOracleWorth", f3(oracle_worth), "EXP-20 metrics.json",
    "oracle minus fixed s3 average precision at '+2.5'", oracle_worth)
edges = {lv: ap["unrolled_k7"][lv] - ap["untrained_s3_fixed"][lv]
         for lv in e20["levels"]}
peak_lv = max(edges, key=lambda lv: edges[lv])
add("\\EKsEdgePeak", signed3(edges[peak_lv]), "EXP-20 metrics.json",
    f"max over levels of k7 minus s3_fixed average precision (at level {peak_lv})",
    edges[peak_lv])
add("\\EKsEdgePeakLv", peak_lv.replace("+", ""), "EXP-20 metrics.json",
    "argmax level of k7 minus s3_fixed average precision", peak_lv)
add("\\EKsEdgeTop", signed3(edges[LV25]), "EXP-20 metrics.json",
    "k7 minus s3_fixed average precision at '+2.5'", edges[LV25])

# --- in-Theta vs beyond-Theta margins (unrolled_k7 minus untrained_s3_fixed) and recovered shape
rk2 = e20["recovered_shape"]["unrolled_k7"]
kappa_hi = e20["theta_box"]["kappa"][1]
in_theta = [lv for lv in e20["levels"] if rk2[lv]["true_kappa"] <= kappa_hi]
last_in = in_theta[-1]
flat_band = math.ceil(max(abs(edges[lv]) for lv in in_theta[:-1]) * 100) / 100
add("\\EKsInThetaPeak", signed3(edges[last_in]), "EXP-20 metrics.json",
    f"curves.unrolled_k7.average_precision[{last_in}] - curves.untrained_s3_fixed.average_precision[{last_in}] (last level with true_kappa <= theta_box.kappa[1])", edges[last_in])
add("\\EKsInThetaPeakLv", last_in.replace("+", ""), "EXP-20 metrics.json", "levels (last level inside Theta)", last_in)
add("\\EKsFlatBand", f"{flat_band:.2f}", "EXP-20 metrics.json",
    "max |curves.unrolled_k7.AP - curves.untrained_s3_fixed.AP| over in-Theta levels before the last, rounded up to 2 d.p.", flat_band)
seed_edges = [e20["per_cell"][f"unrolled_k7|{peak_lv}|{s}"]["average_precision"]
              - e20["per_cell"][f"untrained_s3_fixed|{peak_lv}|{s}"]["average_precision"] for s in e20["dev_seeds"]]
add("\\EKsEdgeSeedMin", signed3(min(seed_edges)), "EXP-20 metrics.json",
    f"min over dev_seeds of per_cell[unrolled_k7|{peak_lv}|seed].AP - per_cell[untrained_s3_fixed|{peak_lv}|seed].AP", min(seed_edges))
add("\\EKsEdgeSeedMax", signed3(max(seed_edges)), "EXP-20 metrics.json",
    f"max over dev_seeds of per_cell[unrolled_k7|{peak_lv}|seed].AP - per_cell[untrained_s3_fixed|{peak_lv}|seed].AP", max(seed_edges))
rec_k = [rk2[lv]["recovered_kappa"] for lv in e20["levels"]]
rec_b = [rk2[lv]["recovered_beta"] for lv in e20["levels"]]
tru_k = [rk2[lv]["true_kappa"] for lv in e20["levels"]]
tru_b = [rk2[lv]["true_beta"] for lv in e20["levels"]]
add("\\ERecKappaLo", f3(min(rec_k)), "EXP-20 metrics.json", "min over levels of recovered_shape.unrolled_k7[level].recovered_kappa", min(rec_k))
add("\\ERecKappaHi", f3(max(rec_k)), "EXP-20 metrics.json", "max over levels of recovered_shape.unrolled_k7[level].recovered_kappa", max(rec_k))
add("\\ERecKappaApprox", f2(sum(rec_k) / len(rec_k)), "EXP-20 metrics.json", "mean over levels of recovered_shape.unrolled_k7[level].recovered_kappa (2 d.p.)", sum(rec_k) / len(rec_k))
add("\\ERecBetaLo", f3(min(rec_b)), "EXP-20 metrics.json", "min over levels of recovered_shape.unrolled_k7[level].recovered_beta", min(rec_b))
add("\\ERecBetaHi", f3(max(rec_b)), "EXP-20 metrics.json", "max over levels of recovered_shape.unrolled_k7[level].recovered_beta", max(rec_b))
add("\\TrueKappaLo", f"{min(tru_k):.1f}", "EXP-20 metrics.json", "min over levels of recovered_shape.unrolled_k7[level].true_kappa", min(tru_k))
add("\\TrueKappaHi", f"{max(tru_k):.1f}", "EXP-20 metrics.json", "max over levels of recovered_shape.unrolled_k7[level].true_kappa", max(tru_k))
add("\\TrueBetaLo", f2(min(tru_b)), "EXP-20 metrics.json", "min over levels of recovered_shape.unrolled_k7[level].true_beta", min(tru_b))
add("\\TrueBetaHi", f2(max(tru_b)), "EXP-20 metrics.json", "max over levels of recovered_shape.unrolled_k7[level].true_beta", max(tru_b))

rk = e20["recovered_shape"]["unrolled_k7"]
prov["_recovered_shape_raw"] = {"rendered": "(figure data)", "source": "EXP-20 metrics.json",
                                "json_path": "recovered_shape.unrolled_k7", "raw": rk}
lat20 = e20["latency"]
add("\\ELatSthree", f2(lat20["untrained_s3_fixed"]["median_ms"]), "EXP-20 metrics.json",
    "latency.untrained_s3_fixed.median_ms", lat20["untrained_s3_fixed"]["median_ms"])
add("\\ELatSfifteen", f2(lat20["untrained_s15_fixed"]["median_ms"]), "EXP-20 metrics.json",
    "latency.untrained_s15_fixed.median_ms", lat20["untrained_s15_fixed"]["median_ms"])
add("\\ELatKseven", f2(lat20["unrolled_k7"]["median_ms"]), "EXP-20 metrics.json",
    "latency.unrolled_k7.median_ms", lat20["unrolled_k7"]["median_ms"])
add("\\EnValLevel", str(e20["n_val"]), "EXP-20 metrics.json", "n_val", e20["n_val"])
add("\\EnTestLevel", str(e20["n_test"]), "EXP-20 metrics.json", "n_test", e20["n_test"])
add("\\EnSeeds", str(len(e20["dev_seeds"])), "EXP-20 metrics.json",
    "len(dev_seeds)", len(e20["dev_seeds"]))
tb = e20["theta_box"]
add("\\ThetaKappaLo", f"{tb['kappa'][0]:.1f}", "EXP-20 metrics.json", "theta_box.kappa[0]", tb["kappa"][0])
add("\\ThetaKappaHi", f"{tb['kappa'][1]:.1f}", "EXP-20 metrics.json", "theta_box.kappa[1]", tb["kappa"][1])
add("\\ThetaBetaLo", f"{tb['beta'][0]:.2f}", "EXP-20 metrics.json", "theta_box.beta[0]", tb["beta"][0])
add("\\ThetaBetaHi", f"{tb['beta'][1]:.2f}", "EXP-20 metrics.json", "theta_box.beta[1]", tb["beta"][1])


# --- second v4 run (regeneration of 2026-09-04, filed under internal_audit/regeneration) for the
#     cross-timer range of the unrolled arm; both runs are audited artifacts of this project
V4_RUN2 = Path(os.environ.get("SDO_V4_RUN2", HERE / "v4_run2_evaluation_summary.reference.json"))
run2 = {(r["method"], r["regime"], r["split"]): r for r in json.loads(V4_RUN2.read_text())["rows"]}
unr_a = rows[("full_sdo_unroll", "nominal", "test")]["inference_milliseconds_median"]
unr_b = run2[("full_sdo_unroll", "nominal", "test")]["inference_milliseconds_median"]
cls_a = rows[("classical_sdo", "nominal", "test")]["inference_milliseconds_median"]
lo_ms, hi_ms = sorted([unr_a, unr_b])
add("\\UnrInfMsRunA", f"{float(f'{hi_ms:.2g}'):.1f}", "V4 evaluation_summary.json (run 1) / regeneration run 2",
    "max of rows[method=full_sdo_unroll,regime=nominal,split=test].inference_milliseconds_median over the two runs (2 s.f.)", hi_ms)
add("\\UnrInfMsRunB", f"{float(f'{lo_ms:.2g}'):.1f}", "V4 evaluation_summary.json (run 1) / regeneration run 2",
    "min of rows[method=full_sdo_unroll,regime=nominal,split=test].inference_milliseconds_median over the two runs (2 s.f.)", lo_ms)
add("\\InfRatioLo", f"{float(f'{cls_a / hi_ms:.2g}'):.0f}", "V4 evaluation_summary.json (run 1) / regeneration run 2",
    "classical nominal inference_milliseconds_median (run 1) / max unrolled median over the two runs (2 s.f.)", cls_a / hi_ms)
add("\\InfRatioHi", f"{float(f'{cls_a / lo_ms:.2g}'):.0f}", "V4 evaluation_summary.json (run 1) / regeneration run 2",
    "classical nominal inference_milliseconds_median (run 1) / min unrolled median over the two runs (2 s.f.)", cls_a / lo_ms)
# --- energy accuracy on matched events (mean absolute error, keV, 0 d.p.)
for method, mtag in METHOD_TAG.items():
    for reg in REGIMES:
        r = rows[(method, reg, "test")]
        add(f"\\{mtag}{REG_TAG[reg]}Emae", f"{r['energy_mae_kev']:.0f}", "V4 evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].energy_mae_kev", r["energy_mae_kev"])
# --- depth: one-layer variant against the seven-layer curve and against the three-step fixed ISTA
k1_k7 = max(abs(ap["unrolled_k1"][lv] - ap["unrolled_k7"][lv]) for lv in e20["levels"])
k1_s3 = max(abs(ap["unrolled_k1"][lv] - ap["untrained_s3_fixed"][lv]) for lv in e20["levels"])
add("\\EKoneMaxGap", f3(k1_k7), "EXP-20 metrics.json", "max over levels of |curves.unrolled_k1.AP - curves.unrolled_k7.AP|", k1_k7)
add("\\EKoneIstaGap", f3(k1_s3), "EXP-20 metrics.json", "max over levels of |curves.unrolled_k1.AP - curves.untrained_s3_fixed.AP|", k1_s3)
# --- trace-level paired bootstrap of Table I (bootstrap_f1_ci.py -> f1_bootstrap.json)
BOOT = Path(os.environ.get("SDO_F1_BOOT", AUDIT_DIR / "f1_bootstrap.json"))
boot = json.loads(BOOT.read_text())
add("\\FoneCIrep", f"{boot['resamples']:,}".replace(",", "\\,"), "f1_bootstrap.json", "resamples", boot["resamples"])
add("\\FoneCIhalfMax", f"{math.ceil(boot['max_half_width'] * 1000) / 1000:.3f}", "f1_bootstrap.json", "max_half_width (largest 95% CI half-width over the eight F1 cells), rounded UP to 3 d.p. so that 'at most' holds", boot["max_half_width"])
add("\\DShpCIlo", signed3(boot["paired_delta"]["shape_mismatch"]["ci95_lo"]), "f1_bootstrap.json", "paired_delta.shape_mismatch.ci95_lo", boot["paired_delta"]["shape_mismatch"]["ci95_lo"])
add("\\DShpCIhi", signed3(boot["paired_delta"]["shape_mismatch"]["ci95_hi"]), "f1_bootstrap.json", "paired_delta.shape_mismatch.ci95_hi", boot["paired_delta"]["shape_mismatch"]["ci95_hi"])
for reg in REGIMES:
    d = boot["paired_delta"][reg]
    add(f"\\D{REG_TAG[reg]}CIhalf", f3((d["ci95_hi"] - d["ci95_lo"]) / 2), "f1_bootstrap.json", f"paired_delta.{reg} 95% CI half-width", (d["ci95_hi"] - d["ci95_lo"]) / 2)


# --- generator constants of the nominal regime (V4 run_metadata.json regime_configs)
gen = meta["regime_configs"]["nominal"]
add("\\GenEmptyProb", f"{gen['empty_probability']:.2f}", "V4 run_metadata.json", "regime_configs.nominal.empty_probability", gen["empty_probability"])
add("\\GenMeanEvents", f"{gen['mean_events']:.1f}", "V4 run_metadata.json", "regime_configs.nominal.mean_events", gen["mean_events"])
add("\\GenMaxEvents", str(int(gen["max_events"])), "V4 run_metadata.json", "regime_configs.nominal.max_events", gen["max_events"])
add("\\GenKappaStd", f2(gen["kappa_std"]), "V4 run_metadata.json", "regime_configs.nominal.kappa_std (per-event jitter of kappa)", gen["kappa_std"])
add("\\GenBetaStd", f2(gen["beta_std"]), "V4 run_metadata.json", "regime_configs.nominal.beta_std (per-event jitter of beta)", gen["beta_std"])
# --- training regimes of the released checkpoint (training_run_metadata.json next to the exported model)
TRAIN_META = Path(os.environ.get("SDO_TRAIN_META", JP / "code" / "results" / "controlled_benchmark_v2" / "model" / "training_run_metadata.json"))
tr = json.loads(TRAIN_META.read_text())["training_regimes"]
add("\\TrNoiseAdc", f"{tr['moderate_noise']['noise_sigma_scaled'] * tr['moderate_noise']['signal_scale_adc']:.1f}", "training_run_metadata.json",
    "training_regimes.moderate_noise.noise_sigma_scaled * signal_scale_adc", tr["moderate_noise"]["noise_sigma_scaled"] * tr["moderate_noise"]["signal_scale_adc"])
add("\\TrShpKappa", f"{tr['moderate_shape_shift']['kappa_mean']:.2f}", "training_run_metadata.json", "training_regimes.moderate_shape_shift.kappa_mean", tr["moderate_shape_shift"]["kappa_mean"])
add("\\TrShpBeta", f"{tr['moderate_shape_shift']['beta_mean']:.3f}", "training_run_metadata.json", "training_regimes.moderate_shape_shift.beta_mean", tr["moderate_shape_shift"]["beta_mean"])
add("\\TrPuMean", f"{tr['moderate_pile_up']['mean_events']:.0f}", "training_run_metadata.json", "training_regimes.moderate_pile_up.mean_events", tr["moderate_pile_up"]["mean_events"])
add("\\TrPuMax", str(int(tr["moderate_pile_up"]["max_events"])), "training_run_metadata.json", "training_regimes.moderate_pile_up.max_events", tr["moderate_pile_up"]["max_events"])
add("\\TrPuSpacing", str(int(tr["moderate_pile_up"]["minimum_spacing"])), "training_run_metadata.json", "training_regimes.moderate_pile_up.minimum_spacing", tr["moderate_pile_up"]["minimum_spacing"])
# --- learned scalars of the deployed model (exported parameter file)
MODEL_PARAMS = Path(os.environ.get("SDO_MODEL_PARAMS", JP / "code" / "results" / "controlled_benchmark_v2" / "model" / "unrolled_sdo_v2_parameters.json"))
mp = json.loads(MODEL_PARAMS.read_text())
active = [i for i, m in enumerate(mp["shape_update_mask"]) if m]
for i, nm in zip(active, ("One", "Three", "Seven")):
    add(f"\\ShapeStep{nm}", f3(mp["steps_theta"][i]), "unrolled_sdo_v2_parameters.json", f"steps_theta[{i}] (shape_update_mask true)", mp["steps_theta"][i])
add("\\KappaInit", f2(mp["kappa"]), "unrolled_sdo_v2_parameters.json", "kappa (learned initial response)", mp["kappa"])
add("\\BetaInit", f3(mp["beta"]), "unrolled_sdo_v2_parameters.json", "beta (learned initial response)", mp["beta"])
# --- threshold selection outcome (selected_thresholds.json of the v4 run; the audited file is used when a
#     regenerated run does not ship it)
SEL = V4_DIR / "selected_thresholds.json"
if not SEL.exists():
    SEL = JP / "code" / "results" / "controlled_benchmark_v4" / "confirmation_seed_9780000000" / "selected_thresholds.json"
sel = json.loads(SEL.read_text())
add("\\ClsSelValP", f3(sel["classical_sdo"]["selection_details"]["selected_validation_precision"]), "V4 selected_thresholds.json",
    "classical_sdo.selection_details.selected_validation_precision", sel["classical_sdo"]["selection_details"]["selected_validation_precision"])
add("\\UnrSelValP", f3(sel["full_sdo_unroll"]["selection_details"]["selected_validation_precision"]), "V4 selected_thresholds.json",
    "full_sdo_unroll.selection_details.selected_validation_precision", sel["full_sdo_unroll"]["selection_details"]["selected_validation_precision"])
# --- classical solver's per-trace refined response on the four-regime corpus (classical_theta_stats.py)
CLS_THETA = Path(os.environ.get("SDO_CLS_THETA", AUDIT_DIR / "classical_theta.json"))
ct = json.loads(CLS_THETA.read_text())
for reg, tag in (("nominal", "Nom"), ("shape_mismatch", "Shp")):
    add(f"\\Cls{tag}KappaHat", f2(ct[reg]["kappa_mean"]), "classical_theta.json", f"{reg}.kappa_mean (mean over test traces of the per-trace refined kappa)", ct[reg]["kappa_mean"])
    add(f"\\Cls{tag}BetaHat", f3(ct[reg]["beta_mean"]), "classical_theta.json", f"{reg}.beta_mean (mean over test traces of the per-trace refined beta)", ct[reg]["beta_mean"])


# --- noise levels in raw ADC counts (scaled sigma x signal_scale_adc), from the regime configs
for reg, tag in (("nominal", "Nom"), ("noise", "Noi")):
    cfg = meta["regime_configs"][reg]
    add(f"\\{tag}SigmaAdc", f"{cfg['noise_sigma_scaled'] * cfg['signal_scale_adc']:.0f}", "V4 run_metadata.json",
        f"regime_configs.{reg}.noise_sigma_scaled * signal_scale_adc", cfg["noise_sigma_scaled"] * cfg["signal_scale_adc"])

# --- additional macros for the ICASSP version (review round of 2026-09-05) ------------------
import csv
import re as _re

import numpy as np

# paired-bootstrap half-width bound for the Delta F1 column (largest of the four paired 95% CIs)
dh = max((boot["paired_delta"][reg]["ci95_hi"] - boot["paired_delta"][reg]["ci95_lo"]) / 2 for reg in REGIMES)
add("\\DFoneCIhalfMax", f"{math.ceil(dh * 1000) / 1000:.3f}", "f1_bootstrap.json",
    "max over regimes of the paired_delta.<regime> 95% CI half-width, rounded UP to 3 d.p. so that 'at most' holds", dh)
# EXP-19 protocol and the two-sided 90% bootstrap interval of the paired macro-AP difference
add("\\EAnTestPerRegime", str(e19["n_test_per_regime"]), "EXP-19 metrics.json", "n_test_per_regime", e19["n_test_per_regime"])
add("\\EAnValPerRegime", str(e19["n_validation_per_regime"]), "EXP-19 metrics.json", "n_validation_per_regime", e19["n_validation_per_regime"])
ci90 = e19["macro_ap_bootstrap_ci_90_two_sided"]
add("\\EAdAPciLo", signed3(ci90[0]), "EXP-19 metrics.json", "macro_ap_bootstrap_ci_90_two_sided[0]", ci90[0])
add("\\EAdAPciHi", signed3(ci90[1]), "EXP-19 metrics.json", "macro_ap_bootstrap_ci_90_two_sided[1]", ci90[1])
# latency sample size of the interleaved harness and the digitizer rate of the benchmark
add("\\ELatN", str(lat20["unrolled_k7"]["n"]), "EXP-20 metrics.json", "latency.unrolled_k7.n (timed calls per arm)", lat20["unrolled_k7"]["n"])
sr_hz = int(_re.search(r"--sample-rate-hz\W+(\d+)", json.dumps(meta)).group(1))
add("\\SampleRateMHz", f"{sr_hz / 1e6:g}", "V4 run_metadata.json", "command: --sample-rate-hz, divided by 1e6", sr_hz)
# classical refined beta under shape mismatch: the median sits at the box floor while the mean is pulled up by a few traces
add("\\ClsShpBetaMed", f2(ct["shape_mismatch"]["beta_median"]), "classical_theta.json", "shape_mismatch.beta_median", ct["shape_mismatch"]["beta_median"])
# event-weighted (pooled) F1 over the four regimes and the share of test events that lie in the pile-up regime
for method, mtag in METHOD_TAG.items():
    r = rows[(method, "overall", "test")]
    add(f"\\{mtag}AllF", f3(r["f1"]), "V4 evaluation_summary.json", f"rows[method={method},regime=overall,split=test].f1 (event-weighted over the four regimes)", r["f1"])
n_all = rows[("classical_sdo", "overall", "test")]["true_events"]
n_pu = rows[("classical_sdo", "pile_up", "test")]["true_events"]
add("\\AllEvents", f"{n_all:,}".replace(",", "\\,"), "V4 evaluation_summary.json", "rows[regime=overall,split=test].true_events", n_all)
add("\\PuEventShare", f"{100 * n_pu / n_all:.0f}", "V4 evaluation_summary.json", "100 * true_events(pile_up, test) / true_events(overall, test)", n_pu / n_all)
# signed energy bias on matched events (keV, 0 d.p.), reported next to the MAE
for method, mtag in METHOD_TAG.items():
    for reg in REGIMES:
        r = rows[(method, reg, "test")]
        add(f"\\{mtag}{REG_TAG[reg]}Ebias", f"\\ensuremath{{{r['energy_bias_kev']:+.0f}}}", "V4 evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].energy_bias_kev", r["energy_bias_kev"])
# share of test false positives that lie within twice the matching tolerance of a true event (duplicate or
# displaced peaks), from the per-prediction file and the frozen test inputs of the v4 run; a regenerated run
# that ships only the summary falls back to the audited files
PRED = V4_DIR / "predicted_events.csv"
INP = V4_DIR / "inputs"
if not (PRED.exists() and INP.exists()):
    PRED = JP / "code" / "results" / "controlled_benchmark_v4" / "confirmation_seed_9780000000" / "predicted_events.csv"
    INP = PRED.parent / "inputs"
truth_pos: dict[str, np.ndarray] = {}
for reg in REGIMES:
    z = np.load(INP / f"synthetic_test_{reg}.npz", allow_pickle=True)
    for tid, pos, n in zip(z["trace_ids"], z["truth_positions"], z["truth_count"]):
        truth_pos[str(tid)] = np.asarray(pos[: int(n)], dtype=float)
near: dict[tuple[str, str], int] = {}
tot: dict[tuple[str, str], int] = {}
with PRED.open(newline="") as fh:
    for row in csv.DictReader(fh):
        if row["split"] != "test" or row["status"] != "false_positive":
            continue
        k = (row["method"], row["regime"])
        tot[k] = tot.get(k, 0) + 1
        tp = truth_pos[str(row["trace_id"])]
        if tp.size and float(np.min(np.abs(tp - float(row["predicted_position"])))) <= 2 * tol:
            near[k] = near.get(k, 0) + 1
add("\\FPnearWindow", str(int(2 * tol)), "V4 evaluation_summary.json", "2 * matching_tolerance_samples", 2 * tol)
for method, mtag in METHOD_TAG.items():
    for reg in REGIMES:
        k = (method, reg)
        add(f"\\{mtag}{REG_TAG[reg]}FPnear", f"{100 * near.get(k, 0) / tot[k]:.0f}", "V4 predicted_events.csv + inputs/synthetic_test_<regime>.npz",
            f"100 * (#test false positives of {method} in {reg} within {int(2 * tol)} samples of a true event) / (#test false positives)", near.get(k, 0) / tot[k])

# --- peak-extraction control: the same benchmark re-run with a 5-sample minimum peak separation for EVERY arm
#     (controlled_benchmark_v4.py --minimum-distance 5, seed 9780000000, thresholds re-selected under the same rule);
#     an audited artifact of this paper (run of 2026-09-05), regenerable like the main run
V4_MD5_DIR = Path(os.environ.get("SDO_V4_MD5_DIR", JP / "code" / "results" / "controlled_benchmark_v4" / "mindist5_seed_9780000000"))
md5 = json.loads((V4_MD5_DIR / "evaluation_summary.json").read_text())
md5_rows = {(r["method"], r["regime"], r["split"]): r for r in md5["rows"]}
add("\\MdMinDist", str(int(md5_rows[("classical_sdo", "nominal", "test")]["minimum_detection_distance_samples"])), "V4 control run (min-distance 5) evaluation_summary.json",
    "rows[...].minimum_detection_distance_samples", md5_rows[("classical_sdo", "nominal", "test")]["minimum_detection_distance_samples"])
md5_macro = {}
for method, mtag in METHOD_TAG.items():
    f1s = []
    for reg in REGIMES:
        r = md5_rows[(method, reg, "test")]
        add(f"\\Md{mtag}{REG_TAG[reg]}F", f3(r["f1"]), "V4 control run (min-distance 5) evaluation_summary.json",
            f"rows[method={method},regime={reg},split=test].f1", r["f1"])
        f1s.append(r["f1"])
    md5_macro[method] = sum(f1s) / len(f1s)
for reg in REGIMES:
    d = md5_rows[("full_sdo_unroll", reg, "test")]["f1"] - md5_rows[("classical_sdo", reg, "test")]["f1"]
    add(f"\\MdD{REG_TAG[reg]}F", signed3(d), "V4 control run (min-distance 5) evaluation_summary.json", f"unrolled f1 - classical f1, regime={reg}, test", d)
d = md5_macro["full_sdo_unroll"] - md5_macro["classical_sdo"]
add("\\MdDMacroF", signed3(d), "V4 control run (min-distance 5) evaluation_summary.json", "macro_f1(full_sdo_unroll) - macro_f1(classical_sdo), test", d)
r = md5_rows[("classical_sdo", "nominal", "test")]
add("\\MdClsNomEbias", f"\\ensuremath{{{r['energy_bias_kev']:+.0f}}}", "V4 control run (min-distance 5) evaluation_summary.json",
    "rows[method=classical_sdo,regime=nominal,split=test].energy_bias_kev", r["energy_bias_kev"])

# --- unsigned magnitudes for "improves/rises/leads by" phrasings (the signed forms stay in the tables)
add("\\DNomFmag", f3(abs(rows[("full_sdo_unroll", "nominal", "test")]["f1"] - rows[("classical_sdo", "nominal", "test")]["f1"])), "V4 evaluation_summary.json", "|unrolled f1 - classical f1|, regime=nominal, test", abs(rows[("full_sdo_unroll", "nominal", "test")]["f1"] - rows[("classical_sdo", "nominal", "test")]["f1"]))
add("\\DNoiFmag", f3(abs(rows[("full_sdo_unroll", "noise", "test")]["f1"] - rows[("classical_sdo", "noise", "test")]["f1"])), "V4 evaluation_summary.json", "|unrolled f1 - classical f1|, regime=noise, test", abs(rows[("full_sdo_unroll", "noise", "test")]["f1"] - rows[("classical_sdo", "noise", "test")]["f1"]))
add("\\EKsInThetaPeakMag", f3(abs(edges[last_in])), "EXP-20 metrics.json", f"|curves.unrolled_k7.AP[{last_in}] - curves.untrained_s3_fixed.AP[{last_in}]|", abs(edges[last_in]))
# --- EXP-19 paired macro-AP difference in the paper's convention (unrolled minus ISTA); the metrics file defines
#     Delta = macroAP(untrained_s3) - macroAP(unrolled_k7), so the sign is flipped here, and the two-sided 90% interval
#     (equivalent to the preregistered one-sided 95% bound) is flipped and reordered accordingly
add("\\EAdAPuni", signed3(-e19["paired_macro_ap_delta"]), "EXP-19 metrics.json", "-(paired_macro_ap_delta)  [primary_metric_definition: Delta = macroAP(untrained_s3) - macroAP(unrolled_k7)]", -e19["paired_macro_ap_delta"])
add("\\EAdAPuniLo", signed3(-ci90[1]), "EXP-19 metrics.json", "-(macro_ap_bootstrap_ci_90_two_sided[1])", -ci90[1])
add("\\EAdAPuniHi", signed3(-ci90[0]), "EXP-19 metrics.json", "-(macro_ap_bootstrap_ci_90_two_sided[0])", -ci90[0])
add("\\EAnonInfMargin", f"{abs(e19['noninferiority_margin']):.2f}", "EXP-19 metrics.json", "|noninferiority_margin| (study-defined practical-tie margin)", e19["noninferiority_margin"])
add("\\EAdAPuniMag", f3(abs(e19["paired_macro_ap_delta"])), "EXP-19 metrics.json", "|paired_macro_ap_delta|", abs(e19["paired_macro_ap_delta"]))

# ------------------------------------------------------------------ output
header = (
    "%% AUTO-GENERATED by experiments/conference_audit/extract_numbers.py\n"
    "%% Do not edit by hand. Every macro is mapped to its source in\n"
    "%% numbers_provenance.json in this output directory\n"
)
body = "".join(f"\\newcommand{{{n}}}{{{v}}}\n" for n, v in macros)
OUT_TEX.write_text(header + body)
OUT_PROV.write_text(
    json.dumps(prov, indent=2, sort_keys=True) + "\n")
print(f"wrote {len(macros)} macros -> numbers.tex; provenance entries: {len(prov)}")
