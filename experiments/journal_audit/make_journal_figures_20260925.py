#!/usr/bin/env python3
"""Figures of the 2026-09-25 revision: pile-up diagnosis and response-mismatch sweeps.

Reads only audited artifacts (EXP-21 metrics.json, EXP-20 metrics*.json, v4 benchmark inputs and raw
predictions, selected thresholds). Writes figures/pileup_diagnosis.pdf and figures/mismatch_sweeps.pdf
plus PNG previews and a provenance JSON next to this script. No figure carries a title.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
JP = HERE
while not (JP / "code" / "sdo_unroll").is_dir():  # the paper folder or the repository root
    JP = JP.parent
sys.path.insert(0, str(JP / "code"))
from sdo_unroll.inference import find_events  # noqa: E402

FIG = JP / "figures"
FIG.mkdir(exist_ok=True)
EXP = JP / "not_for_submission" / "internal_audit" / "experiments"
if not EXP.is_dir():  # repository layout: experiments/ with *.reference.json outputs
    EXP = JP / "experiments"
V4 = JP / "code" / "results" / "controlled_benchmark_v4"


def jpath(path):
    """metrics*.json in the paper folder, metrics*.reference.json in the repository."""
    path = Path(path)
    return path if path.exists() else path.with_name(path.name.replace(".json", ".reference.json"))
C = {"cls": "#000000", "unr": "#E69F00", "net": "#56B4E9", "pa": "#0072B2", "fix": "#999999", "orc": "#009E73", "udr": "#CC79A7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel_label(ax, text):
    # a fixed offset in points above the top-left corner, so labels align across panels of any height
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                fontweight="bold", fontsize=9, ha="left", va="bottom")


# ------------------------------------------------------------------ pile-up diagnosis
e21 = json.loads(jpath(EXP / "EXP-21" / "metrics.json").read_text())
bins = ["1-2", "3-5", "6-10", "11-20", "21-40", "41-inf"]
ticks = ["1–2", "3–5", "6–10", "11–20", "21–40", ">40"]
series = [("Cls", "Alternating solver", C["cls"], "o", "-"), ("Unr", "One-shape network", C["unr"], "s", "-"),
          ("Nam", "Per-atom network, no refit", C["net"], "^", "-"), ("Pam", "Per-atom estimator", C["pa"], "D", "-"),
          ("DecR", "Wiener deconv. + refit", C["udr"], "v", "-.")]
fig = plt.figure(figsize=(7.0, 3.15))
gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.35], hspace=0.12, wspace=0.28, left=0.07, right=0.975, top=0.94, bottom=0.27)
ax = fig.add_subplot(gs[:, 0])
# small horizontal offsets keep coinciding markers visible
for (key, label, color, marker, ls), dx in zip(series, (-0.08, -0.04, 0.0, 0.04, 0.08)):
    ys = [e21["part_a"][key]["pile_up_recall_by_separation"][b]["recall"] for b in bins]
    ax.plot([i + dx for i in range(len(bins))], ys, color=color, marker=marker, ms=4, lw=1.2, ls=ls, label=label)
ax.set_xticks(range(len(bins)), ticks)
ax.set_xlabel("Distance to nearest other event (samples)")
ax.set_ylabel("Recall under severe pile-up")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", lw=0.4, alpha=0.5)
# one legend row under both panels, so it covers no data
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=3)
panel_label(ax, "(a)")

# example signal: first pile-up test signal (in trace order) with exactly five events whose
# minimum pairwise separation lies between 6 and 20 samples (deterministic, descriptive)
inp = np.load(V4 / "confirmation_seed_9780000000" / "inputs" / "synthetic_test_pile_up.npz")
pick = None
for i in range(len(inp["signal"])):
    n = int(inp["truth_count"][i]); pos = np.sort(inp["truth_positions"][i][:n])
    if n == 5 and 6 <= int(np.min(np.diff(pos))) <= 20:
        pick = i; break
pos = np.sort(inp["truth_positions"][pick][: int(inp["truth_count"][pick])])
sig = inp["signal"][pick].astype(float)
runs = [("confirmation_seed_9780000000", "classical_sdo", "Alternating solver", C["cls"]),
        ("confirmation_seed_9780000000", "full_sdo_unroll", "One-shape network", C["unr"]),
        ("peratom_moderate_refit_seed_9780000000", "full_sdo_unroll", "Per-atom estimator", C["pa"])]
axs = [fig.add_subplot(gs[r, 1]) for r in range(4)]
t = np.arange(sig.size)
axs[0].plot(t, sig, color="#333333", lw=0.9)
axs[0].set_ylabel("Signal", rotation=0, ha="right", va="center")
for r, (run, method, label, color) in enumerate(runs, start=1):
    code = np.load(V4 / run / "raw_predictions" / f"synthetic_test_pile_up_{method}.npz")["code"][pick].astype(float)
    thr = json.loads((V4 / run / "selected_thresholds.json").read_text())[method]["threshold"]
    peaks, _ = find_events(code, thr, minimum_distance=1)
    scale = code.max() if code.max() > 0 else 1.0
    axs[r].plot(t, code / scale, color=color, lw=1.0)
    axs[r].plot(peaks, code[peaks] / scale + 0.12, "v", color=color, ms=3.5)
    axs[r].set_ylim(-0.05, 1.35)
    axs[r].set_ylabel(label.replace(" ", "\n", 1), rotation=0, ha="right", va="center", fontsize=7)
for a in axs:
    for p in pos:
        a.axvline(p, color="#888888", lw=0.6, ls="--", zorder=0)
    a.set_xlim(0, sig.size - 1); a.set_yticks([])
    for side in ("top", "right"): a.spines[side].set_visible(False)
for a in axs[:-1]:
    a.set_xticklabels([])
axs[-1].set_xlabel("Sample")
panel_label(axs[0], "(b)")
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"pileup_diagnosis.{ext}" if ext == "pdf" else HERE / "pileup_diagnosis_preview.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ mismatch sweeps
E20 = EXP / "EXP-20"
levels = ["-0.5", "+0.0", "+0.5", "+1.0", "+1.5", "+2.0", "+2.5"]
tv = [float(x) for x in levels]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), sharey=True)
fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.3, wspace=0.08)
for ax, (label, base) in zip(axes, [("(a)", "metrics.json"), ("(b)", "metrics_kappa.json"), ("(c)", "metrics_beta.json")]):
    b = json.loads(jpath(E20 / base).read_text())
    direction = b.get("direction", "line")
    pa = json.loads(jpath(E20 / f"metrics_{direction}_peratom_refit_mixed.json").read_text())
    ud = json.loads(jpath(E20 / f"metrics_{direction}_untrained_deconvolution.json").read_text())
    lines = [(b["curves"]["classical_adaptive"]["average_precision"], "Alternating solver", C["cls"], "o", "-", 0.0, 3.5),
             (b["curves"]["unrolled_k7"]["average_precision"], "One-shape network", C["unr"], "s", "-", 0.0, 3.5),
             (pa["curves"]["per_atom"]["average_precision"], "Per-atom estimator", C["pa"], "D", "-", 0.0, 3.5),
             (ud["curves"]["untrained_deconvolution_refit"]["average_precision"], "Wiener deconv. + refit", C["udr"], "v", "-.", 0.0, 3.5),
             (b["curves"]["untrained_s3_fixed"]["average_precision"], "ISTA, fixed dictionary", C["fix"], "x", "--", 0.03, 3.5),
             (b["curves"]["untrained_s3_oracle"]["average_precision"], "ISTA, oracle dictionary", C["orc"], "P", ":", -0.03, 4.0)]
    for ap, name, color, marker, ls, dx, ms in lines:
        ax.plot([v + dx for v in tv], [ap[l] for l in levels], color=color, marker=marker, ms=ms, lw=1.1, ls=ls, label=name)
    if direction in ("line", "kappa"):
        # the true kappa leaves the admissible box C (kappa <= 5.5) beyond this level
        ax.axvline((5.5 - 3.2) / 1.2, color="#777777", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel({"line": r"$\xi$ ($\kappa$ and $\beta$)", "kappa": r"$\xi$ ($\kappa$ only)", "beta": r"$\xi$ ($\beta$ only)"}[direction])
    ax.set_ylim(-0.03, 1.03); ax.grid(axis="y", lw=0.4, alpha=0.5)
    panel_label(ax, label)
axes[0].set_ylabel("Detection AP")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.53, 0.0))
fig.savefig(FIG / "mismatch_sweeps.pdf"); fig.savefig(HERE / "mismatch_sweeps_preview.png", dpi=220)
plt.close(fig)

prov = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "inputs": {str(jpath(p)): sha(jpath(p)) for p in [EXP / "EXP-21" / "metrics.json", E20 / "metrics.json", E20 / "metrics_kappa.json", E20 / "metrics_beta.json",
                                              E20 / "metrics_line_peratom_refit_mixed.json", E20 / "metrics_kappa_peratom_refit_mixed.json", E20 / "metrics_beta_peratom_refit_mixed.json",
                                              E20 / "metrics_line_untrained_deconvolution.json", E20 / "metrics_kappa_untrained_deconvolution.json", E20 / "metrics_beta_untrained_deconvolution.json",
                                              V4 / "confirmation_seed_9780000000" / "inputs" / "synthetic_test_pile_up.npz"]},
        "example_signal_index": int(pick), "example_rule": "first pile-up test signal with exactly five events and minimum separation 6-20 samples",
        "outputs": {str(FIG / "pileup_diagnosis.pdf"): sha(FIG / "pileup_diagnosis.pdf"), str(FIG / "mismatch_sweeps.pdf"): sha(FIG / "mismatch_sweeps.pdf")}}
(HERE / "journal_figures_20260925_provenance.json").write_text(json.dumps(prov, indent=2))
print("example signal", pick, "positions", pos.tolist()); print("wrote figures")
