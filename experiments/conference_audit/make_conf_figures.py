#!/usr/bin/env python3
"""Generate the conference figure(s) from EXP-20 metrics.json.

Outputs (vector PDF, ICASSP single-column width 86 mm (3.386 in)):
  figures/fig_mismatch_sweep.pdf    detection AP vs response-mismatch level,
                                    six arms, min-max band over the three
                                    development seeds
  figures/fig_recovered_shape.pdf   recovered (kappa, beta) of the unrolled
                                    estimator vs the true values, two panels
                                    (only with --with-recovered-shape; the
                                    ICASSP paper reports these values in text)

Also writes the plotted values to
  not_for_submission/figure_provenance/simulated/{sweep_ap.csv,recovered_shape.csv}

No embedded figure titles: captions live in the manuscript.
Deterministic; re-run at any time.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
E20 = Path(os.environ.get("SDO_E20", ROOT / "experiments/EXP-20/metrics.reference.json"))
OUT = Path(os.environ.get("SDO_OUTPUT_DIR", ROOT / "reproduction_runs/conference"))
FIGS = OUT / "figures"
PROV = OUT / "plotted_data"
FIGS.mkdir(parents=True, exist_ok=True)
PROV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.2,
    "pdf.fonttype": 42,
})

d = json.loads(E20.read_text())
levels = d["levels"]  # ['-0.5', ..., '+2.5']
t = [float(lv) for lv in levels]
seeds = d["dev_seeds"]

# Okabe-Ito palette with redundant line styles and markers (grayscale-safe).
# Legend order groups the arm families (oracle, classical, the two fixed ISTAs,
# the two unrolled depths). Only the three arms the text argues from carry seed
# bands. In the four-arm bundle the marked levels are disjoint in pairs and each
# pair is dodged by +/-0.035 so that no two markers share a centre; explicit
# z-order draws the solid seven-layer line beneath the patterned arms.
ARMS = [
    ("untrained_s3_oracle",  "Oracle ISTA (3 steps)",   "#000000", "-",  "o",  True,  None),
    ("classical_adaptive",   "Classical SDO",           "#009E73", "--", "x",  True,  None),
    ("untrained_s15_fixed",  "Fixed ISTA (15 steps)",   "#D55E00", (0, (3, 1, 1, 1)), "^",  False, [0, 2, 4, 6]),
    ("untrained_s3_fixed",   "Fixed ISTA (3 steps)",    "#E69F00", (0, (5, 1, 1, 1)), "s", False, [1, 3, 5]),
    ("unrolled_k1",          "Unrolled SDO (1 layer)",  "#CC79A7", (0, (1.3, 1.3)), "D", False, [1, 3, 5]),
    ("unrolled_k7",          "Unrolled SDO (7 layers)", "#0072B2", "-",  "v",  True,  [0, 2, 4, 6]),
]

ap_mean = {a: [d["curves"][a]["average_precision"][lv] for lv in levels]
           for a, *_ in ARMS}
OFFSET = {"untrained_s15_fixed": -0.035, "unrolled_k7": 0.035,
          "unrolled_k1": -0.035, "untrained_s3_fixed": 0.035}
ZORDER = {"unrolled_k7": 2.0, "untrained_s15_fixed": 2.2, "untrained_s3_fixed": 2.4,
          "unrolled_k1": 2.6, "untrained_s3_oracle": 3.0, "classical_adaptive": 3.0}
ap_seed = {}
for a, *_ in ARMS:
    per = []
    for lv in levels:
        vals = [d["per_cell"][f"{a}|{lv}|{s}"]["average_precision"] for s in seeds]
        per.append(vals)
    ap_seed[a] = per

# ------------------------------------------------------- figure 1: sweep
fig, ax = plt.subplots(figsize=(3.386, 2.25))
handles = []
for a, label, color, ls, mk, band, every in ARMS:
    lw = 1.4 if a == "unrolled_k1" else 1.1
    mfc = "none" if mk in ("s", "D", "^") else color
    ax.plot(t, ap_mean[a], linestyle=ls, color=color, linewidth=lw, marker="",
            zorder=ZORDER[a])
    idx = range(len(t)) if every is None else every
    xo = OFFSET.get(a, 0.0)
    ax.plot([t[i] + xo for i in idx], [ap_mean[a][i] for i in idx], linestyle="none",
            marker=mk, color=color, markerfacecolor=mfc,
            markeredgewidth=(1.0 if mfc == "none" else 0.8),
            zorder=(2.9 if a == "untrained_s3_oracle" else ZORDER[a] + 1))
    handles.append(Line2D([], [], linestyle=ls, color=color, linewidth=lw, marker=mk,
                          markerfacecolor=mfc, markeredgewidth=(1.0 if mfc == "none" else 0.8),
                          label=label))
    if band:
        lo = [min(v) for v in ap_seed[a]]
        hi = [max(v) for v in ap_seed[a]]
        ax.fill_between(t, lo, hi, color=color, alpha=0.14, linewidth=0)

t_exit = (d["theta_box"]["kappa"][1] - 3.2) / 1.2  # kappa leaves Theta
ax.axvline(t_exit, color="0.45", linewidth=0.7, linestyle=(0, (2, 2)))
ax.text(t_exit, 1.035, "$\\kappa$ leaves $\\Theta$", ha="center", va="bottom",
        fontsize=8, color="0.30", clip_on=False)
ax.set_xlabel("Mismatch level $t$")
ax.set_ylabel("Detection average precision")
ax.set_xlim(min(t) - 0.11, max(t) + 0.11)
ax.set_ylim(-0.19, 1.02)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(handles=handles, frameon=False, loc="lower left", handlelength=3.0,
          borderaxespad=0.1, labelspacing=0.12, handletextpad=0.5)
fig.tight_layout(pad=0.35)
fig.savefig(FIGS / "fig_mismatch_sweep.pdf")
plt.close(fig)

with open(PROV / "sweep_ap.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["arm", "level_t", "mean_ap"] + [f"ap_seed_{s}" for s in seeds])
    for a, *_ in ARMS:
        for i, lv in enumerate(levels):
            w.writerow([a, lv, f"{ap_mean[a][i]:.6f}"]
                       + [f"{v:.6f}" for v in ap_seed[a][i]])

# --------------------------------------------- figure 2: recovered shape
rs = d["recovered_shape"]["unrolled_k7"]
true_k = [rs[lv]["true_kappa"] for lv in levels]
rec_k = [rs[lv]["recovered_kappa"] for lv in levels]
true_b = [rs[lv]["true_beta"] for lv in levels]
rec_b = [rs[lv]["recovered_beta"] for lv in levels]

WITH_SHAPE_FIGURE = "--with-recovered-shape" in sys.argv
fig, axes = plt.subplots(1, 2, figsize=(3.386, 1.75))
panels = [
    (axes[0], true_k, rec_k, "$\\kappa$", d["theta_box"]["kappa"][1], "(a)", (2.4, 6.6)),
    (axes[1], true_b, rec_b, "$\\beta$", d["theta_box"]["beta"][1], "(b)", (0.095, 0.24)),
]
handles = None
for ax, tv, rv, sym, theta_hi, tag, ylim in panels:
    h_true, = ax.plot(t, tv, "-", color="0.35", marker="", label="true value")
    h_rec, = ax.plot(t, rv, "-", color="#0072B2", marker="v",
                     label="recovered (Unrolled SDO, 7 layers)")
    h_box = ax.axhline(theta_hi, color="0.55", linewidth=0.7,
                       linestyle=(0, (2, 2)), label="edge of $\\Theta$")
    ax.axvline(t_exit, color="0.45", linewidth=0.7, linestyle=(0, (2, 2)))
    ax.set_ylim(*ylim)
    ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="right")
    ax.set_xlabel("Mismatch level $t$")
    ax.set_ylabel(sym)
    ax.set_xticks([-0.5, 0.5, 1.5, 2.5])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [h_true, h_rec, h_box]
fig.legend(handles, [h.get_label() for h in handles], loc="upper center",
           ncol=3, fontsize=7, frameon=False, handlelength=1.5,
           columnspacing=0.8, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.35, w_pad=1.0, rect=(0, 0, 1, 0.9))
if WITH_SHAPE_FIGURE:
    fig.savefig(FIGS / "fig_recovered_shape.pdf")
plt.close(fig)

with open(PROV / "recovered_shape.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["level_t", "true_kappa", "recovered_kappa",
                "true_beta", "recovered_beta"])
    for i, lv in enumerate(levels):
        w.writerow([lv, f"{true_k[i]:.6f}", f"{rec_k[i]:.6f}",
                    f"{true_b[i]:.6f}", f"{rec_b[i]:.6f}"])

print("wrote fig_mismatch_sweep.pdf" + (", fig_recovered_shape.pdf" if WITH_SHAPE_FIGURE else "") + " and 2 CSVs")
