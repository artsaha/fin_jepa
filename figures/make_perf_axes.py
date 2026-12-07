"""Thesis version of the defense deck's "information and delivery" scatter (slides/make_slide_figs.py,
scatter()), extended by the third evaluation axis, structure.

Left:  information (correlation with the realized series) against delivery (volatility ratio).
Right: structure (autocorrelation at lag P = 16, the patch length) against delivery; the
       realized series' own value is the dashed reference line.
All 18 models, scored on the 3-seed mean forecast of the 60 genuinely-new AAPL days. corr and
volatility ratio are the 'ensemble' rows of predictions/metrics_agg.csv; the lag-P
autocorrelation is computed from predictions/predictions.csv with the same ACF estimator as
Table heads-3seed (it reproduces that table's values exactly).

Run:  python figures/make_perf_axes.py
Writes figures/perf_three_axes.pdf (+ .png).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = 16

# family colours and markers follow the slides
ORANGE, PURPLE, TEAL, DARK, INK, MUTED, GRID = ("#E0702F", "#8E5CC4", "#2A9D8F", "#3D424A",
                                                "#2B2F36", "#6B7280", "#D9DBDF")
FAM = {"MV-LeJEPA": (ORANGE, "o", "MV-JEPA heads"), "MV-flatten": (PURPLE, "D", "MV-flatten heads"),
       "UV-LeJEPA": (TEAL, "^", "UV-JEPA heads")}
BASE = ["VAR(1) (end-to-end)", "RNN (end-to-end)", "LSTM (end-to-end)"]
XP = "MV-LeJEPA . cnn-xpatch head (per-patch)"
LIN = "MV-LeJEPA . linear head (per-patch)"


def acf(x, k=P):
    x = np.asarray(x) - np.mean(x)
    return float(np.sum(x[:-k] * x[k:]) / np.sum(x * x))


pred = pd.read_csv(ROOT / "predictions" / "predictions.csv")
agg = pd.read_csv(ROOT / "predictions" / "metrics_agg.csv")
e = agg[agg.aggregation == "ensemble"].set_index("model")
e = e[e.index.isin(pred.columns)]          # drops the naive reference row
e["ac"] = [acf(pred[m]) for m in e.index]
realized_ac = acf(pred["actual"])

mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": "#888888", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.9))
for ax, col in ((a1, "corr"), (a2, "ac")):
    for k, (c, m, lab) in FAM.items():
        r = e[e.index.str.startswith(k)]
        ax.scatter(r.vol_ratio, r[col], s=26, color=c, marker=m, label=lab,
                   edgecolor="white", linewidth=0.6, zorder=3)
    b = e.loc[BASE]
    ax.scatter(b.vol_ratio, b[col], s=26, color=DARK, marker="s", label="end-to-end baselines",
               edgecolor="white", linewidth=0.6, zorder=3)
    x = e.loc[XP]
    ax.scatter([x.vol_ratio], [x[col]], s=150, facecolor="none", edgecolor=ORANGE, lw=1.3, zorder=4)
    for name, lab, dx, dy, ha in (("VAR(1) (end-to-end)", "VAR(1)", 0.025 if col == "corr" else 0.0, 0.0 if col == "corr" else 0.08, "left" if col == "corr" else "center"),
                                  ("RNN (end-to-end)", "RNN", 0.0 if col == "corr" else 0.025, 0.04 if col == "corr" else 0.07, "center" if col == "corr" else "left"),
                                  ("LSTM (end-to-end)", "LSTM", 0.025, 0.0, "left"),
                                  (LIN, "+ linear", -0.025, 0.0, "right")):
        ax.text(e.loc[name, "vol_ratio"] + dx, e.loc[name, col] + dy, lab, fontsize=8,
                ha=ha, va="center", color=INK)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel(r"delivery: volatility ratio $v$ \ (0 = flat line)")

a1.axhline(0, color=MUTED, lw=0.7)
a1.annotate(r"\textbf{+ cnn-xpatch}", (e.loc[XP, "vol_ratio"], e.loc[XP, "corr"]), xytext=(0.66, 0.30),
            fontsize=8.5, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
a1.annotate("", xy=(0.97, 0.13), xytext=(0.82, 0.02), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
a1.text(0.89, 0.035, "better", fontsize=8, color=MUTED, ha="left", va="top")
a1.set_ylim(-0.2, 0.36)
a1.set_ylabel(r"information: corr $\rho$")
a1.set_title("(a)", fontsize=9.5, loc="left")

a2.axhline(realized_ac, color=INK, lw=0.9, ls="--")
a2.text(0.98, realized_ac - 0.04, rf"realized series (${realized_ac:+.2f}$)", fontsize=8, ha="right",
        va="top", color=INK)
a2.annotate(r"\textbf{+ cnn-xpatch}", (e.loc[XP, "vol_ratio"], e.loc[XP, "ac"]), xytext=(0.66, 0.47),
            fontsize=8.5, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
a2.annotate("", xy=(0.97, 0.06), xytext=(0.82, 0.24), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
a2.text(0.90, 0.22, "better", fontsize=8, color=MUTED, ha="left", va="bottom")
a2.set_ylim(-0.25, 1.0)
a2.set_ylabel(rf"structure: autocorr at lag $P = {P}$")
a2.set_title("(b)", fontsize=9.5, loc="left")

h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2,
           columnspacing=1.2)
fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.3, wspace=0.32)
fig.savefig(HERE / "perf_three_axes.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / "perf_three_axes.png", bbox_inches="tight", pad_inches=0.02, dpi=160)
print(e[["corr", "vol_ratio", "ac"]].round(3).to_string())
