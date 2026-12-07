"""Thesis versions of the result figures, redrawn from the saved data at the final print size.

The original figures (run_final_predictions.py, run_synthetic_sine.py, time_warp_diagnostic.py,
generate_wavelet_plots.py) carried their titles and metrics inside the image, in small sans-serif
type. Here every figure is drawn at the text width (5.8 in, the LaTeX \textwidth) so that font sizes are the printed
sizes, in the thesis serif, with no figure titles: what a title used to say is in the LaTeX
caption. Only identifiers that a caption cannot carry are kept (column/row headers, legends).

Run:  python figures/make_result_figures.py
Writes <name>.pdf (used by the thesis) and <name>.png (docx export) into figures/:
  overview, overview_sine          18-model forecast grids (Figs. fc-overview, sine-overview)
  mv_lejepa_cnn_xpatch             MV-JEPA + cnn-xpatch forecast (Fig. fc-xpatch)
  LSTM_end-to-end, RNN_end-to-end, VAR1_end-to-end   baseline forecasts
  time_warp_stability              deformation response (Fig. warp)
  wavelet_db4, wavelet_db8         Daubechies scaling/wavelet functions (Appendix)
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
W = 5.8                                   # LaTeX \textwidth (14.75 cm) in inches

BLUE, ORANGE, GREY, INK, GRID = "#2F76D2", "#E0702F", "#6B7280", "#2B2F36", "#DDDDDD"
mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 9.5, "axes.labelsize": 9.5,
    "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
    "legend.frameon": False, "lines.linewidth": 1.0,
})

TRUNKS = [("UV-LeJEPA", "UV-JEPA"), ("MV-LeJEPA", "MV-JEPA"), ("MV-flatten", "MV-flatten")]
HEADS = ["linear", "mlp", "cnn", "lstm", "cnn-xpatch"]
BASES = [("VAR(1) (end-to-end)", "VAR(1)"), ("RNN (end-to-end)", "RNN"),
         ("LSTM (end-to-end)", "LSTM")]


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def head_col(trunk, head):
    return f"{trunk} . {head} head (per-patch)"


def draw(ax, df, col, lw=0.9):
    d = df["day"].values
    ax.plot(d, df["naive"].values, color=GREY, ls="--", lw=0.7)
    ax.plot(d, df["actual"].values, color=BLUE, lw=lw)
    ax.plot(d, df[col].values, color=ORANGE, lw=lw)


def grid(csv, name, ylabel):
    """Rows: the five decoding heads, then the end-to-end baselines; columns: the three trunks."""
    df = pd.read_csv(csv)
    fig, axes = plt.subplots(6, 3, figsize=(W, 5.75), sharex=True, sharey=True)
    for j, (tag, lab) in enumerate(TRUNKS):
        for i, h in enumerate(HEADS):
            draw(axes[i, j], df, head_col(tag, h))
        axes[0, j].set_title(lab, fontsize=10, pad=4)
    for j, (col, lab) in enumerate(BASES):
        draw(axes[5, j], df, col)
        axes[5, j].set_title(lab, fontsize=10, pad=3)
    for i, h in enumerate(HEADS):
        axes[i, 0].set_ylabel(r"\texttt{" + h + "}" if h == "cnn-xpatch" else h, fontsize=10)
    axes[5, 0].set_ylabel("baseline", fontsize=10)
    for ax in axes.flat:
        ax.tick_params(length=2, pad=1.5)
        ax.margins(x=0.01)
    lo, hi = np.nanmin(df.drop(columns="day").values), np.nanmax(df.drop(columns="day").values)
    pad = 0.06 * (hi - lo)
    axes[0, 0].set_ylim(lo - pad, hi + pad)
    fig.supxlabel("day of the 60-day evaluation horizon", fontsize=9.5, y=0.04)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.3, label=f"realized {ylabel}"),
                        Line2D([], [], color=ORANGE, lw=1.3, label="forecast"),
                        Line2D([], [], color=GREY, lw=0.9, ls="--", label="naive (last value)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.8)
    fig.subplots_adjust(left=0.11, right=0.995, top=0.965, bottom=0.105, wspace=0.07, hspace=0.4)
    save(fig, name)


def single(col, name):
    df = pd.read_csv(ROOT / "predictions" / "predictions.csv")
    fig, ax = plt.subplots(figsize=(W, 2.5))
    d = df["day"].values
    ax.plot(d, df["actual"].values, color=BLUE, lw=1.3, label="realized")
    ax.plot(d, df[col].values, color=ORANGE, lw=1.3, label="forecast")
    ax.plot(d, df["naive"].values, color=GREY, ls="--", lw=0.9, label="naive (last value)")
    ax.set_xlabel("day of the 60-day evaluation horizon")
    ax.set_ylabel("AAPL log return")
    ax.margins(x=0.01)
    ax.legend(loc="lower left", ncol=3, handlelength=1.8, borderaxespad=0.1)
    save(fig, name)


def warp():
    df = pd.read_csv(ROOT / "predictions" / "time_warp_metrics.csv")
    df = df[df.warp_type == "pinned"]
    heads = {"tok": "tokenizer output", "ctx": r"context encoding $Z_{\mathrm{ctx}}$",
             "pred": r"predictor output $\hat Z$"}
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.6), sharex=True)
    for i, mode in enumerate(("adaptive", "frozen")):
        for j, dep in enumerate(heads):
            ax = axes[i, j]
            for tag, lab, c in (("MV-DWT", "MV-JEPA (db4)", "#2b6cb0"),
                                ("MV-flatten", "MV-flatten", "#c05621")):
                s = df[(df.trunk == tag) & (df.revin == mode) & (df.depth == dep)].sort_values("param")
                se = s.ratio_sd / np.sqrt(s.n_windows)
                ax.plot(s.param, s.ratio, "o-", color=c, ms=3, lw=1.1, label=lab)
                ax.fill_between(s.param, s.ratio - se, s.ratio + se, color=c, alpha=0.2, lw=0)
            ax.axhline(1.0, color="0.35", ls="--", lw=0.8)
            ax.tick_params(length=2, pad=1.5)
            if i == 0:
                ax.set_title(heads[dep], fontsize=10)
        axes[i, 0].set_ylabel(f"RevIN {mode}\ndrift ratio", fontsize=9.5)
    for ax in axes[1]:
        ax.set_xlabel(r"pinned warp exponent $\gamma$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.93, bottom=0.17, wspace=0.3, hspace=0.18)
    save(fig, "time_warp_stability")


def wavelet(name):
    phi, psi, x = pywt.Wavelet(name).wavefun(level=8)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1))
    for ax, y, c, lab in ((axes[0], phi, "#2F76D2", r"$\phi(t)$"), (axes[1], psi, "#C0392B", r"$\psi(t)$")):
        ax.axhline(0, color="0.6", lw=0.6)
        ax.plot(x, y, color=c, lw=1.3)
        ax.set_ylabel(lab, fontsize=10)
        ax.set_xlabel("$t$")
        ax.grid(False)
    fig.subplots_adjust(wspace=0.25)
    save(fig, f"wavelet_{name}")


if __name__ == "__main__":
    grid(ROOT / "predictions" / "predictions.csv", "overview", "AAPL log return")
    grid(ROOT / "predictions_synthetic" / "predictions.csv", "overview_sine", "sine target")
    single(head_col("MV-LeJEPA", "cnn-xpatch"), "mv_lejepa_cnn_xpatch")
    for col, name in (("LSTM (end-to-end)", "LSTM_end-to-end"), ("RNN (end-to-end)", "RNN_end-to-end"),
                      ("VAR(1) (end-to-end)", "VAR1_end-to-end")):
        single(col, name)
    warp()
    wavelet("db4")
    wavelet("db8")
