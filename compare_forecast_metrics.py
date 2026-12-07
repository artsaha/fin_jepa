"""
Evaluate every forecaster in this project on the genuine-future window under the full metric
panel of forecast_metrics.py, not MSE alone.

The point of the exercise: MSE is minimized by predicting the conditional mean, so on daily
returns it rewards forecasting nothing. This script reports, alongside MSE, whether each model
reproduces the amplitude and distribution of a return series and whether it moves at the right
times -- and decomposes each model's MSE into wrong-level, wrong-amplitude and wrong-timing
parts. The naive last-value forecast is included as a row so the "predict a flat line" corner
of the space has an explicit reference point.

Modules are loaded by explicit file path rather than by name: univariate/ and multivariate/
both contain a time_oracle_lejepa.py, so a plain `import` would silently resolve to whichever
directory landed on sys.path first.

    python compare_forecast_metrics.py                       # all models, 60-day horizon
    python compare_forecast_metrics.py --score-days 128
    python compare_forecast_metrics.py --only linear,mlp,var
"""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
EXTENSION_CSV = REPO_ROOT / "returns_extension_180.csv"
OUT_CSV = REPO_ROOT / "model_predictions" / "forecast_metrics_comparison.csv"

sys.path.insert(0, str(REPO_ROOT))
from forecast_metrics import compute_metrics, HEADER  # noqa: E402
from test_on_new_data import (  # noqa: E402  -- reuse the head definitions verbatim
    StockHead, StockHeadMLP, StockHeadLSTM, StockHeadCNN,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_module(name, relpath):
    """Import by explicit path -- avoids the univariate/ vs multivariate/ name collision."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def future_window(to, ticker, score_days):
    """Context = original data's last N_CTX*P days; target = first `score_days` genuinely new
    days. Identical construction to test_on_new_data.py."""
    ext = pd.read_csv(EXTENSION_CSV, index_col="Date", parse_dates=True)[to.TICKERS]
    horizon = to.N_TGT * to.P
    ext_target = torch.tensor(ext.values[:horizon], dtype=torch.float32)
    ctx = to.RETURNS[-to.N_CTX * to.P:]
    idx = to.TICKERS.index(ticker)
    actual = ext_target[:score_days, idx].numpy()
    naive = ctx[-1, idx].item()
    return ext, ctx, ext_target, idx, actual, naive


def run_jepa_head(to, ticker, head_name, score_days, steps=1200, lr=1e-3, hidden=128, seed=0,
                   finetune=False, finetune_lr=1e-5):
    """Train one decoding head on the trunk (original data only), then predict the
    genuinely-new window.

    With finetune=True the trunk is unfrozen and trained jointly with the head at the much
    lower finetune_lr, so backprop nudges the pretrained representation rather than
    overwriting it. The on-disk checkpoint is never modified -- weights are loaded into fresh
    module instances each call, so a fine-tuned run cannot contaminate later frozen runs."""
    torch.manual_seed(seed)
    ext, ctx, ext_target, idx, actual, naive = future_window(to, ticker, score_days)

    state = torch.load(to.CKPT_PATH, map_location=DEVICE)
    online, predictor = to.Encoder(state["num_features"]).to(DEVICE), to.Predictor().to(DEVICE)
    online.load_state_dict(state["encoder"]); predictor.load_state_dict(state["predictor"])
    online.requires_grad_(finetune); predictor.requires_grad_(finetune)
    online.train(finetune); predictor.train(finetune)

    D, P = to.D, to.P
    head = {"linear": lambda: StockHead(D, P),
            "mlp": lambda: StockHeadMLP(D, P, hidden),
            "lstm": lambda: StockHeadLSTM(D, P, hidden),
            "cnn": lambda: StockHeadCNN(D, P, hidden)}[head_name]().to(DEVICE)

    groups = [{"params": head.parameters(), "lr": lr}]
    if finetune:
        groups.append({"params": list(online.parameters()) + list(predictor.parameters()),
                        "lr": finetune_lr})
    opt = torch.optim.AdamW(groups)

    import contextlib
    for _ in range(steps):
        x = to.sample_batch().to(DEVICE)
        xn, mu, sd = to.instance_norm(x)
        with (contextlib.nullcontext() if finetune else torch.no_grad()):
            z = predictor(online(xn, to.CTX_IDX), to.TGT_IDX)
        y = head(z) * sd[:, :, idx] + mu[:, :, idx]
        loss = F.mse_loss(y, x[:, to.N_CTX * to.P:, idx])
        opt.zero_grad(); loss.backward(); opt.step()

    head.eval(); online.eval(); predictor.eval()
    with torch.no_grad():
        win = torch.cat([ctx, ext_target], 0).unsqueeze(0).to(DEVICE)
        xn, mu, sd = to.instance_norm(win)
        z = predictor(online(xn, to.CTX_IDX), to.TGT_IDX)
        pred = (head(z) * sd[:, :, idx] + mu[:, :, idx]).squeeze(0).cpu().numpy()[:score_days]
    return actual, pred, naive


def run_var(mv, ticker, score_days, lag=1):
    """VAR(1) over all 180 series, fit on the evaluation window's own context."""
    from statsmodels.tsa.api import VAR
    ext, ctx, ext_target, idx, actual, naive = future_window(mv, ticker, score_days)
    mu, sd = ctx.mean(0, keepdim=True), ctx.std(0, keepdim=True) + 1e-5
    ctx_n = ((ctx - mu) / sd).numpy()
    fitted = VAR(ctx_n).fit(lag)
    fc = fitted.forecast(ctx_n[-lag:], steps=mv.N_TGT * mv.P) * sd.numpy() + mu.numpy()
    return actual, fc[:score_days, idx], naive


def run_recurrent(mv, ticker, cell, score_days, steps=600, lr=1e-3, hidden=128, layers=2, seed=0, progress=None):
    """RNN/LSTM direct multi-horizon baseline, trained on the original data only."""
    torch.manual_seed(seed)
    ext, ctx, ext_target, idx, actual, naive = future_window(mv, ticker, score_days)
    rnn_cls = nn.LSTM if cell == "lstm" else nn.RNN

    class Direct(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = rnn_cls(mv.NUM_FEATURES, hidden, num_layers=layers, batch_first=True)
            self.head = nn.Linear(hidden, mv.N_TGT * mv.P)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1])

    model = Direct().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    it = range(steps)
    if progress:
        from tqdm import trange
        it = trange(steps, desc=progress, unit="step", leave=False)
    for _ in it:
        xn, _, _ = mv.instance_norm(mv.sample_batch().to(DEVICE))
        loss = F.mse_loss(model(xn[:, : mv.N_CTX * mv.P]), xn[:, mv.N_CTX * mv.P:, idx])
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    mu, sd = ctx.mean(0, keepdim=True), ctx.std(0, keepdim=True) + 1e-5
    with torch.no_grad():
        p = model(((ctx - mu) / sd).unsqueeze(0).to(DEVICE)).squeeze(0).cpu()
        pred = (p * sd[0, idx] + mu[0, idx]).numpy()[:score_days]
    return actual, pred, naive


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--score-days", type=int, default=60)
    p.add_argument("--only", default=None, help="Comma-separated subset of model keys to run")
    return p.parse_args()


def main():
    args = parse_args()
    uv = load_module("uv_lejepa", "univariate/time_oracle_lejepa.py")
    mv = load_module("mv_lejepa", "multivariate/time_oracle_lejepa.py")

    jobs = [
        ("UV-LeJEPA linear", "linear", lambda: run_jepa_head(uv, args.ticker, "linear", args.score_days)),
        ("UV-LeJEPA mlp",    "mlp",    lambda: run_jepa_head(uv, args.ticker, "mlp", args.score_days)),
        ("UV-LeJEPA cnn",    "cnn",    lambda: run_jepa_head(uv, args.ticker, "cnn", args.score_days)),
        ("UV-LeJEPA lstm",   "lstm",   lambda: run_jepa_head(uv, args.ticker, "lstm", args.score_days)),
        # fine-tuned variants: trunk unfrozen at 1e-5, 750 steps (the budget used for the
        # -ft rows already in model_predictions/results.csv)
        ("UV-LeJEPA cnn-ft", "cnnft",  lambda: run_jepa_head(uv, args.ticker, "cnn", args.score_days,
                                                              steps=750, finetune=True)),
        ("UV-LeJEPA linear-ft", "linearft", lambda: run_jepa_head(uv, args.ticker, "linear", args.score_days,
                                                                   steps=750, finetune=True)),
        ("MV-LeJEPA linear", "mvlinear", lambda: run_jepa_head(mv, args.ticker, "linear", args.score_days)),
        ("VAR(1)",           "var",    lambda: run_var(mv, args.ticker, args.score_days)),
        ("LSTM baseline",    "lstmb",  lambda: run_recurrent(mv, args.ticker, "lstm", args.score_days)),
        ("RNN baseline",     "rnnb",   lambda: run_recurrent(mv, args.ticker, "rnn", args.score_days)),
    ]
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        jobs = [j for j in jobs if j[1] in keep]

    rows = []
    # Reference row: the naive forecast scored against itself -- the explicit "flat line" corner.
    _, _, _, _, actual0, naive0 = future_window(uv, args.ticker, args.score_days)
    rows.append(("naive (flat)", compute_metrics(actual0, np.full_like(actual0, naive0), naive0)))
    print(f"scoring {len(jobs)} models on {args.score_days} genuinely-new days ({args.ticker})\n")

    for label, _key, fn in jobs:
        actual, pred, naive = fn()
        m = compute_metrics(actual, pred, naive)
        rows.append((label, m))
        print(f"  {label:20s} MSE={m['mse']:.6f}  vol_ratio={m['vol_ratio']:.3f}  "
              f"corr={m['corr']:+.3f}  dir={m['dir_acc']:.1f}%  "
              f"[bias {m['theil_bias']:.0%} / var {m['theil_var']:.0%} / cov {m['theil_cov']:.0%}]")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "ticker", "score_days", *HEADER])
        for label, m in rows:
            w.writerow([label, args.ticker, args.score_days, *[f"{m[k]:.6f}" for k in HEADER]])
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
