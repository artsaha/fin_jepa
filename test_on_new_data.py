"""
Genuine-future holdout test: score an already-trained trunk+head against real trading days
that occurred AFTER returns_1260x180.csv was captured (2026-01-08), downloaded fresh via
yfinance into returns_extension_180.csv (see the "download 60 more days" chat -- ended up
being 173 new trading days, 2026-01-09 to 2026-09-17, all 180 original tickers, zero gaps).

This is a strictly stronger holdout than sample_batch()'s reserved TEST_DAYS tail: that tail
was still historical data available at data-download time (2026-01-08), just excluded from
training windows by construction. These 173 days did not exist in any form -- historical or
otherwise -- when any checkpoint in this repo was trained, so there is no possible leakage
vector (not even the subtle "seen as an earlier training window's context" kind discussed for
the regular holdout).

Protocol: context = the ORIGINAL file's last N_CTX*P=384 days (ending 2026-01-08), target =
the first N_TGT*P=128 days of the NEW extension (2026-01-09 onward) -- concatenating those two
gives a continuous, realistic L=512 window straddling the true "data cutoff -> deployment"
boundary. The downstream head is trained fresh on the ORIGINAL data only (sample_batch()),
exactly as the existing forecast scripts do -- the extension is never touched until final
scoring.

    python test_on_new_data.py --variant univariate-lejepa --head mlp
    python test_on_new_data.py --variant multivariate-lejepa --ticker AAPL --head mlp
    python test_on_new_data.py --variant multivariate-vicreg --ticker AAPL --head mlp
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
MODEL_PREDICTIONS_DIR = REPO_ROOT / "model_predictions"
RESULTS_CSV = MODEL_PREDICTIONS_DIR / "results.csv"
CSV_HEADER = ["timestamp", "script", "command", "model", "ticker", "mse", "mae", "naive_mse", "plot_path"]
EXTENSION_CSV = REPO_ROOT / "returns_extension_180.csv"

VARIANTS = {
    "univariate-lejepa": dict(folder="univariate", module="time_oracle_lejepa", model_tag="LeJEPA"),
    "multivariate-lejepa": dict(folder="multivariate", module="time_oracle_lejepa", model_tag="LeJEPA-MV"),
    "multivariate-vicreg": dict(folder="multivariate", module="time_oracle", model_tag="JEPA"),
}


class StockHead(nn.Module):
    def __init__(self, D, P):
        super().__init__()
        self.fc = nn.Linear(D, P)

    def forward(self, z):
        return self.fc(z).flatten(1)


class StockHeadMLP(nn.Module):
    def __init__(self, D, P, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, hidden), nn.GELU(), nn.Linear(hidden, P))

    def forward(self, z):
        return self.net(z).flatten(1)


class StockHeadLSTM(nn.Module):
    def __init__(self, D, P, hidden=128, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=D, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, P)

    def forward(self, z):
        out, _ = self.lstm(z)
        return self.fc(out).flatten(1)


class StockHeadCNN(nn.Module):
    """1D convolution over the PATCH sequence: the N_TGT predicted embeddings are treated as
    a length-N_TGT signal with D channels, so a width-k kernel gives each decoded patch a
    receptive field of its k nearest neighbours.

    This sits between the other two heads on the axis of how much cross-patch context a
    decode sees: StockHeadMLP decodes each patch in isolation (receptive field 1), the CNN
    sees a local window, and StockHeadLSTM accumulates every earlier patch. It also differs
    from the LSTM in being non-causal -- patch j is decoded from both earlier and later
    predicted embeddings. That is admissible here because the predictor emits all N_TGT
    embeddings in a single shot rather than autoregressively, so a later embedding is not
    downstream of an earlier prediction and using it leaks nothing about the future."""
    def __init__(self, D, P, hidden=128, kernel=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(D, hidden, kernel_size=kernel, padding=kernel // 2),
            nn.GELU(),
            nn.Conv1d(hidden, P, kernel_size=kernel, padding=kernel // 2),
        )

    def forward(self, z):                      # z (B, N_TGT, D) -> (B, N_TGT * P)
        h = self.net(z.transpose(1, 2))        # (B, D, N_TGT) -> (B, P, N_TGT)
        return h.transpose(1, 2).flatten(1)    # (B, N_TGT, P) -> (B, N_TGT*P), same order as the others


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=list(VARIANTS), default="univariate-lejepa")
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--head", choices=["linear", "mlp", "lstm", "cnn"], default="mlp")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--kernel", type=int, default=3, help="Conv width for --head cnn (receptive field over patches)")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--score-days", type=int, default=None,
                    help="Scored horizon length (default: full 128-day trained horizon; e.g. 60 for "
                         "a shorter genuine-future window). The predictor always internally produces "
                         "the full 128-day forecast (fixed N_TGT patches) -- only the SCORED slice shortens.")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = VARIANTS[args.variant]

    sys.path.insert(0, str(REPO_ROOT / cfg["folder"]))
    to = __import__(cfg["module"])

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.ticker not in to.TICKERS:
        raise ValueError(f"{args.ticker!r} not in {cfg['module']}'s tickers")
    ticker_idx = to.TICKERS.index(args.ticker)

    # ---- load the genuinely-new extension and align its columns to the trunk's ticker order ----
    ext = pd.read_csv(EXTENSION_CSV, index_col="Date", parse_dates=True)
    ext = ext[to.TICKERS]                                    # same order the checkpoint expects
    if len(ext) < to.N_TGT * to.P:
        raise ValueError(f"extension only has {len(ext)} new days, need {to.N_TGT * to.P}")
    ext_target = torch.tensor(ext.values[: to.N_TGT * to.P], dtype=torch.float32)   # (128, num_features)
    print(f"genuine-future window: {ext.index[0].date()} -> {ext.index[to.N_TGT * to.P - 1].date()} "
          f"({to.N_TGT * to.P} of {len(ext)} available new trading days)")

    # ---- load trunk checkpoint ----
    ckpt_path = to.CKPT_PATH
    state = torch.load(ckpt_path, map_location=DEVICE)
    online = to.Encoder(state["num_features"]).to(DEVICE)
    predictor = to.Predictor().to(DEVICE)
    online.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    online.requires_grad_(False)
    predictor.requires_grad_(False)
    online.eval(); predictor.eval()

    # ---- train a fresh downstream head on the ORIGINAL data only (same protocol as the
    # existing forecast scripts) -- the extension is never touched until final scoring ----
    D, P = to.D, to.P
    if args.head == "mlp":
        head = StockHeadMLP(D, P, args.hidden)
    elif args.head == "lstm":
        head = StockHeadLSTM(D, P, args.hidden, args.layers)
    elif args.head == "cnn":
        head = StockHeadCNN(D, P, args.hidden, args.kernel)
    else:
        head = StockHead(D, P)
    head = head.to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in head.parameters())
    print(f"[{args.variant}] training a {args.head} head ({n_params:,} params) for {args.ticker} "
          f"on the frozen trunk ({ckpt_path.name}), original data only")
    for step in range(args.steps):
        x = to.sample_batch().to(DEVICE)
        xn, mu, sd = to.instance_norm(x)
        with torch.no_grad():
            z_hat = predictor(online(xn, to.CTX_IDX), to.TGT_IDX)
        y_hat = head(z_hat) * sd[:, :, ticker_idx] + mu[:, :, ticker_idx]
        target = x[:, to.N_CTX * to.P:, ticker_idx]
        loss = F.mse_loss(y_hat, target)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"  step {step:4d}  {args.ticker} forecast MSE {loss.item():.6f}")

    # ---- build the genuine-future eval window: original last 384 days (context) + new 128
    # days (target) -- a continuous, realistic window straddling the true data-cutoff boundary ----
    head.eval()
    with torch.no_grad():
        ctx = to.RETURNS[-to.N_CTX * to.P:]                              # (384, num_features), original data
        full_window = torch.cat([ctx, ext_target], dim=0).unsqueeze(0).to(DEVICE)  # (1, 512, num_features)
        xn, mu, sd = to.instance_norm(full_window)                       # context-only stats, as always
        z_hat = predictor(online(xn, to.CTX_IDX), to.TGT_IDX)
        y_hat = (head(z_hat) * sd[:, :, ticker_idx] + mu[:, :, ticker_idx]).squeeze(0).cpu().numpy()
        actual = ext_target[:, ticker_idx].numpy()
        naive = ctx[-1, ticker_idx].item()

    score_days = args.score_days or (to.N_TGT * to.P)
    actual = actual[:score_days]
    y_hat = y_hat[:score_days]

    mse = float(np.mean((actual - y_hat) ** 2))
    mae = float(np.mean(np.abs(actual - y_hat)))
    naive_mse = float(np.mean((actual - naive) ** 2))
    model_name = f"{cfg['model_tag']}-{args.head}-FUTURE"
    print(f"\n{args.ticker}  genuine-future {score_days}-day forecast "
          f"({ext.index[0].date()} -> {ext.index[score_days - 1].date()})")
    print(f"{model_name}  MSE={mse:.6f}  MAE={mae:.6f}")
    print(f"naive last-value  MSE={naive_mse:.6f}")

    suffix = f"_{score_days}d" if args.score_days else ""
    out_path = args.out or str(MODEL_PREDICTIONS_DIR / f"test_on_new_data_{args.variant}_{args.ticker}_{args.head}{suffix}.png")
    MODEL_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    is_new = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(CSV_HEADER)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            Path(sys.argv[0]).name,
            "python " + " ".join(sys.argv),
            model_name, args.ticker,
            f"{mse:.6f}", f"{mae:.6f}", f"{naive_mse:.6f}",
            out_path,
        ])
    print(f"appended results to {RESULTS_CSV}")

    days = np.arange(1, len(actual) + 1)
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(days, actual, color="#2a78d6", linewidth=2, label="Actual (genuinely new)")
    ax.plot(days, y_hat, color="#eb6834", linewidth=2, label="Predicted")
    ax.axhline(naive, color="#898781", linewidth=1, linestyle="--", label="Naive (last value)")
    ax.set_xlabel("Day (into genuine future)", color="#52514e")
    ax.set_ylabel(f"{args.ticker} log return", color="#52514e")
    ax.set_title(f"{model_name}: {args.ticker} vs. real {ext.index[0].date()}–{ext.index[score_days - 1].date()}", color="#0b0b0b")
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#898781")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"saved plot to {out_path}")


if __name__ == "__main__":
    main()
