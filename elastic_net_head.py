"""
Elastic-net regularization of the downstream forecasting head.

CONTEXT. Several results in this project point at overfitting in the downstream stage: larger
heads generalize worse than small ones, per-patch weights lose to shared ones, fine-tuning the
trunk hurts, and validation loss peaks after roughly fifty steps. Elastic net -- an L1 penalty
for sparsity plus an L2 penalty for shrinkage -- is the textbook response.

TWO CAVEATS, stated up front because they shape what the experiment can show.

First, L2 is already present: every optimizer in this project is AdamW with its default
weight_decay of 0.01, so the heads have always been L2-regularized. To keep the comparison
interpretable this script sets weight_decay=0 and applies both penalties explicitly, so the
l2=0 row really is unregularized rather than secretly decayed.

Second, and more important: shrinking a head's weights toward zero shrinks its OUTPUT toward
zero, which on this data means toward the flat forecast. Squared error rewards exactly that,
so elastic net can be expected to "improve" MSE by making the model predict less. The panel of
forecast_metrics.py is therefore reported in full -- if regularization helps only by flattening
the forecast, vol_ratio will fall in step with the MSE gain, and the improvement is cosmetic.

Nothing in the existing pipeline is modified; deleting this file reverts the experiment.

    python elastic_net_head.py
    python elastic_net_head.py --head mlp --l1 0,1e-5,1e-4 --l2 0,1e-4,1e-3
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from compare_forecast_metrics import load_module, future_window, DEVICE  # noqa: E402
from forecast_metrics import compute_metrics  # noqa: E402
from test_on_new_data import StockHead, StockHeadMLP  # noqa: E402

VARIANTS = {"univariate-lejepa": "univariate/time_oracle_lejepa.py",
            "multivariate-lejepa": "multivariate/time_oracle_lejepa.py"}


def penalties(head):
    """L1 and L2 over weight matrices only -- biases are conventionally left unpenalized."""
    l1 = sum(p.abs().sum() for n, p in head.named_parameters() if p.dim() > 1)
    l2 = sum(p.pow(2).sum() for n, p in head.named_parameters() if p.dim() > 1)
    return l1, l2


def build_cache(to, idx, ctx, ext_target, score_days, chunk=128, progress=False):
    """Precompute the frozen trunk's output for EVERY eligible window, once.

    The trunk does not change during head training, and the eligible origins are finite --
    620 of them here -- so the transformer forward that dominated runtime was being recomputed
    tens of thousands of times for windows it had already seen. Caching turns each head
    configuration from "1200 transformer passes" into "1200 matrix multiplies", which makes a
    full regularization sweep a matter of seconds. It is also exact rather than an
    approximation: sampling windows at random from the same 620 is what the original loop did.
    """
    st = torch.load(to.CKPT_PATH, map_location=DEVICE)
    online, predictor = to.Encoder(st["num_features"]).to(DEVICE), to.Predictor().to(DEVICE)
    online.load_state_dict(st["encoder"]); predictor.load_state_dict(st["predictor"])
    online.requires_grad_(False); predictor.requires_grad_(False)
    online.eval(); predictor.eval()

    max_start = to.T_TOTAL - to.TEST_DAYS - to.L
    Z, MU, SD, Y = [], [], [], []
    chunks = range(0, max_start + 1, chunk)
    if progress:
        from tqdm import tqdm
        chunks = tqdm(list(chunks), desc="    caching trunk", unit="chunk", leave=False)
    with torch.no_grad():
        for lo in chunks:
            hi = min(lo + chunk, max_start + 1)
            x = torch.stack([to.RETURNS[s:s + to.L] for s in range(lo, hi)]).to(DEVICE)
            xn, mu, sd = to.instance_norm(x)
            Z.append(predictor(online(xn, to.CTX_IDX), to.TGT_IDX))
            MU.append(mu[:, :, idx]); SD.append(sd[:, :, idx])
            Y.append(x[:, to.N_CTX * to.P:, idx])
        cache = dict(Z=torch.cat(Z), MU=torch.cat(MU), SD=torch.cat(SD), Y=torch.cat(Y))

        win = torch.cat([ctx, ext_target], 0).unsqueeze(0).to(DEVICE)
        xn, mu, sd = to.instance_norm(win)
        cache["evalZ"] = predictor(online(xn, to.CTX_IDX), to.TGT_IDX)
        cache["evalMU"], cache["evalSD"] = mu[:, :, idx], sd[:, :, idx]
    cache["actual"] = ext_target[:score_days, idx].numpy()
    cache["naive"] = ctx[-1, idx].item()
    if not progress:
        print(f"cached trunk output for {cache['Z'].size(0)} windows "
              f"(every eligible origin) -- head training now touches no transformer\n")
    return cache


def run(to, cache, head_name, hidden, l1w, l2w, steps, lr, seed, score_days, batch=64):
    torch.manual_seed(seed)
    head = (StockHead(to.D, to.P) if head_name == "linear"
            else StockHeadMLP(to.D, to.P, hidden)).to(DEVICE)
    # weight_decay=0: the L2 term is applied explicitly below so that l2=0 means no L2 at all.
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    n = cache["Z"].size(0)
    g = torch.Generator().manual_seed(seed + 1)

    for _ in range(steps):
        b = torch.randint(0, n, (batch,), generator=g)
        y = head(cache["Z"][b]) * cache["SD"][b] + cache["MU"][b]
        l1, l2 = penalties(head)
        loss = F.mse_loss(y, cache["Y"][b]) + l1w * l1 + l2w * l2
        opt.zero_grad(); loss.backward(); opt.step()

    head.eval()
    with torch.no_grad():
        pred = (head(cache["evalZ"]) * cache["evalSD"] + cache["evalMU"]
                ).squeeze(0).cpu().numpy()[:score_days]
        W = torch.cat([p.flatten() for n_, p in head.named_parameters() if p.dim() > 1])
        sparsity = float((W.abs() < 1e-4).float().mean())
        wnorm = float(W.abs().mean())
    m = compute_metrics(cache["actual"], pred, cache["naive"])
    m["sparsity"], m["mean_abs_w"] = sparsity, wnorm
    m["_pred"] = pred
    return m


def forecast_plot(actual, naive, series, out_path, title):
    """Prediction against realized returns for a few points on the regularization path.

    This is the same view used for every other forecaster in the project, and it makes the
    mechanism of the elastic-net result immediate: the unregularized head tracks some of the
    movement, while penalized heads converge onto the naive line and stop forecasting
    altogether."""
    days = np.arange(1, len(actual) + 1)
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(days, actual, color="#2a78d6", linewidth=2, label="Actual", zorder=3)
    for (lbl, pred, colour, style) in series:
        ax.plot(days, pred, color=colour, linewidth=1.9, linestyle=style, label=lbl, zorder=4)
    ax.axhline(naive, color="#898781", linewidth=1, linestyle="--", label="Naive (last value)")
    ax.set_xlabel("Day into genuine-future horizon", color="#52514e")
    ax.set_ylabel("AAPL log return", color="#52514e")
    ax.set_title(title, color="#0b0b0b", fontsize=11)
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#898781")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"saved forecast curves to {out_path}")


def path_plot(rows, l1s, l2s, out_path, title):
    """Regularization path. The story is the coupling between the two panels: any MSE change
    is accompanied by vol_ratio collapsing toward zero, i.e. the penalty buys error reduction
    by silencing the forecast rather than by improving it. l1=0 is drawn at the left edge on a
    log axis, so the first segment of each line is the jump from no L1 to the weakest L1."""
    x = [max(v, 1e-6) for v in l1s]          # 0 plotted at the axis floor
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor="#fcfcfb")
    colours = ["#2a78d6", "#eb6834", "#3a8f5a"]

    for ax, key, lbl in ((axes[0], "mse", "MSE (lower better)"),
                          (axes[1], "vol_ratio", "vol_ratio (1.0 = realistic amplitude)")):
        ax.set_facecolor("#fcfcfb")
        for c, l2 in zip(colours, l2s):
            ys = [next(a[key] for a1, a2, a in rows if a1 == l1 and a2 == l2) for l1 in l1s]
            ax.plot(x, ys, "o-", color=c, linewidth=1.6, markersize=5, label=f"l2={l2:.0e}")
        ax.set_xscale("log"); ax.set_xlabel("L1 strength (0 at left edge)", color="#52514e")
        ax.set_title(lbl, fontsize=10, color="#0b0b0b")
        ax.grid(True, color="#e1e0d9", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#898781")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].axhline(1.0, color="#898781", linestyle="--", linewidth=1)

    fig.suptitle(title, fontsize=11.5, color="#0b0b0b")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"saved regularization path to {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=list(VARIANTS), default="univariate-lejepa")
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--head", choices=["linear", "mlp"], default="linear")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--l1", default="0,1e-5,1e-4,1e-3")
    p.add_argument("--l2", default="0,1e-4,1e-2")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--score-days", type=int, default=60)
    p.add_argument("--seeds", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    to = load_module("trunk_en", VARIANTS[args.variant])
    idx = to.TICKERS.index(args.ticker)
    _, ctx, ext_target, _, _, _ = future_window(to, args.ticker, args.score_days)
    cache = build_cache(to, idx, ctx, ext_target, args.score_days)

    l1s = [float(x) for x in args.l1.split(",")]
    l2s = [float(x) for x in args.l2.split(",")]
    print(f"variant={args.variant}  head={args.head}  {args.score_days}-day genuine future, "
          f"{args.seeds} seeds each\n")
    print(f"{'l1':>8s} {'l2':>8s} | {'MSE':>10s} {'vol_ratio':>10s} {'corr':>8s} "
          f"{'dir%':>6s} | {'var%':>6s} {'|w|':>9s} {'sparse':>7s}")
    print("-" * 88)

    rows = []
    for l1w in l1s:
        for l2w in l2s:
            ms = [run(to, cache, args.head, args.hidden, l1w, l2w, args.steps, args.lr,
                       s, args.score_days) for s in range(args.seeds)]
            avg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0] if k != "_pred"}
            avg["_pred"] = np.mean([m["_pred"] for m in ms], axis=0)
            rows.append((l1w, l2w, avg))
            print(f"{l1w:8.0e} {l2w:8.0e} | {avg['mse']:10.6f} {avg['vol_ratio']:10.3f} "
                  f"{avg['corr']:+8.3f} {avg['dir_acc']:6.1f} | {avg['theil_var']*100:5.1f}% "
                  f"{avg['mean_abs_w']:9.5f} {avg['sparsity']*100:6.1f}%")

    base = next(a for l1w, l2w, a in rows if l1w == 0 and l2w == 0)
    best = min(rows, key=lambda r: r[2]["mse"])
    print(f"\nunregularized : MSE={base['mse']:.6f}  vol_ratio={base['vol_ratio']:.3f}  "
          f"corr={base['corr']:+.3f}")
    print(f"best by MSE   : l1={best[0]:.0e} l2={best[1]:.0e}  MSE={best[2]['mse']:.6f}  "
          f"vol_ratio={best[2]['vol_ratio']:.3f}  corr={best[2]['corr']:+.3f}")
    dmse = (best[2]["mse"] - base["mse"]) / base["mse"] * 100
    dvol = (best[2]["vol_ratio"] - base["vol_ratio"]) / max(base["vol_ratio"], 1e-9) * 100
    print(f"                MSE {dmse:+.1f}%   vol_ratio {dvol:+.1f}%   "
          f"corr {best[2]['corr'] - base['corr']:+.3f}")

    def pick(l1v, l2v):
        return next(a for a1, a2, a in rows if a1 == l1v and a2 == l2v)

    series = [(f"unregularized (vol_ratio {base['vol_ratio']:.2f})", base["_pred"], "#eb6834", "-")]
    if 0.0 in l1s and 1e-4 in l2s:
        a = pick(0.0, 1e-4)
        series.append((f"L2=1e-4 (vol_ratio {a['vol_ratio']:.2f})", a["_pred"], "#3a8f5a", "-"))
    if 1e-4 in l1s:
        a = pick(1e-4, l2s[0])
        series.append((f"L1=1e-4 (vol_ratio {a['vol_ratio']:.2f})", a["_pred"], "#b5493a", ":"))
    fout = REPO_ROOT / "model_predictions" / f"elastic_net_forecast_{args.variant}_{args.ticker}_{args.head}.png"
    fout.parent.mkdir(parents=True, exist_ok=True)
    forecast_plot(cache["actual"], cache["naive"], series, fout,
                  f"Elastic net collapses the forecast -- {args.ticker}, {args.score_days}-day genuine future")

    out = REPO_ROOT / "model_predictions" / f"elastic_net_path_{args.variant}_{args.ticker}_{args.head}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    path_plot(rows, l1s, l2s, out,
              f"Elastic-net path, {args.head} head, {args.ticker}, {args.score_days}-day genuine future")


if __name__ == "__main__":
    main()
