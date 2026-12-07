"""t-SNE view of the learned representation space, for the thesis (Results, "The Representation
Space").

For each frozen trunk (UV-LeJEPA, MV-LeJEPA, MV-flatten) every eligible training window is
encoded exactly as in run_final_predictions.representation_metrics(): context encoder output
Z_ctx and predictor output Z_hat, each mean-pooled over its tokens -> one point per window. The
genuinely held-out context (the last N_CTX*P days, from which the evaluated forecast is made) is
added as one extra point. Both spaces are embedded with t-SNE and laid out like Murphy (2012),
Fig. 18.10: one column per trunk, Z_ctx on top, Z_hat = g_phi(Z_ctx) below.

Run:  python make_tsne_figure.py
Writes figures/tsne_representations.pdf (+ .png) and caches the embeddings in
predictions/tsne_embeddings.npz.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from compare_forecast_metrics import load_module, DEVICE
from run_final_predictions import TRUNKS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "tsne_representations"
CACHE = ROOT / "predictions" / "tsne_embeddings.npz"
LABELS = {"UV-LeJEPA": "UV-JEPA", "MV-LeJEPA": "MV-JEPA", "MV-flatten": "MV-flatten"}


def encode(to, chunk=128):
    """Mean-pooled Z_ctx and Z_hat for every eligible training window + the held-out context."""
    st = torch.load(to.CKPT_PATH, map_location=DEVICE)
    online = to.Encoder(st["num_features"]).to(DEVICE)
    predictor = to.Predictor().to(DEVICE)
    online.load_state_dict(st["encoder"]); predictor.load_state_dict(st["predictor"])
    online.eval(); predictor.eval()

    max_start = to.T_TOTAL - to.TEST_DAYS - to.L
    windows = [to.RETURNS[s:s + to.L] for s in range(max_start + 1)]
    # held-out context: last N_CTX*P days; the encoder and instance_norm only read the context
    # slice, so the target part of the window is a zero placeholder
    held = torch.cat([to.RETURNS[-to.N_CTX * to.P:],
                      torch.zeros(to.L - to.N_CTX * to.P, to.RETURNS.size(1))])
    windows.append(held)
    zc, zp = [], []
    with torch.no_grad():
        for lo in range(0, len(windows), chunk):
            x = torch.stack(windows[lo:lo + chunk]).to(DEVICE)
            xn, _, _ = to.instance_norm(x)
            z = online(xn, to.CTX_IDX)
            zc.append(z.mean(1).cpu())
            zp.append(predictor(z, to.TGT_IDX).mean(1).cpu())
    return torch.cat(zc).numpy(), torch.cat(zp).numpy(), max_start


def build_cache():
    df = pd.read_csv(ROOT / "returns_1260x180.csv", index_col="Date", parse_dates=True)
    out = {}
    for tag, rel in TRUNKS.items():
        to = load_module(f"tsne_{tag}", rel)
        zc, zp, max_start = encode(to)
        n_ctx = to.N_CTX * to.P
        for space, Z in (("ctx", zc), ("pred", zp)):
            out[f"{tag}|{space}"] = TSNE(n_components=2, perplexity=30, init="pca",
                                         random_state=0).fit_transform(Z)
            print(f"{tag} {space}: {Z.shape}")
    # colour: date of each window's last context day; the held-out context ends on the last day
    ends = [df.index[s + n_ctx - 1] for s in range(max_start + 1)] + [df.index[-1]]
    out["year"] = np.array([d.year + (d.dayofyear - 1) / 365.25 for d in ends])
    # alternative colour: cross-sectional mean of each ticker's context volatility
    r = df.values
    vol = [r[s:s + n_ctx].std(0).mean() for s in range(max_start + 1)] + [r[-n_ctx:].std(0).mean()]
    out["vol"] = np.array(vol)
    np.savez(CACHE, **out)


def plot(color_by):
    d = np.load(CACHE)
    c = d[color_by]
    mpl.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9.5,
                         "axes.titlesize": 10, "axes.edgecolor": "#888888"})
    fig, axes = plt.subplots(2, 3, figsize=(5.8, 4.4))
    cmap = "viridis"
    for j, tag in enumerate(TRUNKS):
        for i, space in enumerate(("ctx", "pred")):
            ax = axes[i, j]
            Y = d[f"{tag}|{space}"]
            sc = ax.scatter(Y[:-1, 0], Y[:-1, 1], c=c[:-1], cmap=cmap, s=5, lw=0)
            ax.scatter(Y[-1, 0], Y[-1, 1], marker="*", s=140, c="#D62728", edgecolor="white",
                       lw=0.6, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(LABELS[tag])
    axes[0, 0].set_ylabel(r"context encoder $Z_{\mathrm{ctx}}$")
    axes[1, 0].set_ylabel(r"predictor output $\hat Z$")
    for j in range(3):
        fig.text((j + 0.5) / 3 * 0.86 + 0.035, 0.497, r"$\downarrow\ \hat Z = g_\phi(Z_{\mathrm{ctx}})$",
                 ha="center", va="center", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.05, right=0.88, top=0.94, bottom=0.02, wspace=0.06, hspace=0.16)
    cax = fig.add_axes([0.9, 0.1, 0.018, 0.78])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("end of context window (year)" if color_by == "year" else "mean context volatility")
    cb.outline.set_visible(False)
    suffix = "" if color_by == "year" else "_vol"
    fig.savefig(f"{OUT}{suffix}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}{suffix}.png", bbox_inches="tight", pad_inches=0.02, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--color-by", choices=("year", "vol"), default="year")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    if a.recompute or not CACHE.exists():
        build_cache()
    plot(a.color_by)
