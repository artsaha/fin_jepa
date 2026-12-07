"""
Produce the final, thesis-ready result set in predictions/.

Everything here is scored on the GENUINE FUTURE -- real trading days downloaded after the
modelling panel was captured (2026-01-09 onward, returns_extension_180.csv). The reserved
historical tail is not used: it was only ever a stand-in for unseen data, and unseen data is
now actually available, so the weaker holdout adds nothing.

TWO DISTINCT MODEL CLASSES are reported, and they must not be read as a single ranking:

  A. LeJEPA (two-stage).  Stage 1 learns a representation self-supervised -- no targets, no
     labels, the objective is predicting the embedding of future patches. The trunk is then
     FROZEN and Stage 2 fits a small decoding head on top of it. The heads differ only in how
     the fixed 8 x 128 predicted embeddings are turned into returns. Every head is built
     generically from (D, P, N_TGT), so every head runs on every trunk -- the univariate arm
     is NOT restricted to the subset its standalone probe happens to implement. Three trunks
     are covered (UV, MV with the db4 tokenizer, MV with db4 removed), so with --per-patch
     --heads linear,mlp,cnn,lstm,cnn-xpatch this is fifteen rows.

  B. Baselines (single-stage).  VAR(1), RNN and LSTM learn to forecast directly from raw
     returns, supervised end to end. There is no representation-learning stage and nothing is
     frozen; the model sees 384 days x 180 series and emits the horizon.

  Note the name collision: "LeJEPA . lstm" is a 134k-parameter DECODER reading eight
  predicted embeddings, while "LSTM (end-to-end)" is a complete forecaster reading the raw
  panel. They share an architecture family and nothing else.

  The naive last-value forecast is included as the reference every row must be read against.

Neural results are reported over several seeds under TWO aggregations, because they answer
different questions and were previously conflated (see aggregate_seeds()):

    ensemble    score of the averaged forecast -- how good a committee of --seeds heads is.
    seed_mean   mean of the per-seed scores -- how good a TYPICAL SINGLE head is.
    seed_sd     spread of those scores -- the error bar, and the only quantity here that can
                say whether a difference between two configurations is distinguishable from
                reseeding noise.

This is not a formality. A single-seed run of the CNN head earlier in this project reported a
correlation of +0.245 against +0.152 for the ensemble; that was read as the single-seed number
being inflated, but the two are simply different quantities and neither bounds the other. Only
seed_sd bounds reseeding noise.

Metrics are the full panel of forecast_metrics.py rather than MSE alone, because squared error
on daily returns is minimized by predicting the conditional mean and therefore rewards models
that barely move -- the VAR baseline scores respectably while drawing a nearly flat line.
vol_ratio, corr and dir_acc are what separate a forecast from a refusal to forecast.

Two metric files, because the two model classes are not measured on the same thing:

    metrics_agg.csv             DATA SPACE. Prediction against realized returns, for every
                                model including the baselines. This is the common ground on
                                which all classes can be compared.
    representation_metrics.csv  LATENT SPACE. Properties of the learned embedding itself,
                                which only the LeJEPA trunks have -- the baselines never build
                                a representation, so there is nothing to measure. These say
                                whether Stage 1 produced a well-conditioned, non-collapsed
                                embedding, independently of whether Stage 2 can forecast
                                from it.

Outputs (all under predictions/), ALL REWRITTEN FROM SCRATCH on every run:
    metrics_agg.csv   three rows per model (ensemble / seed_mean / seed_sd), every
                      data-space metric in the panel
    metrics_seeds.csv raw per-seed scores, one row per (model, seed); everything in
                      metrics_agg.csv is derivable from it
    predictions.csv   the realized series and every model's forecast, for re-plotting
    <model>.png       prediction against actual, one per model
    overview.png      all models on a shared grid

Note the filename: predictions/metrics.csv belongs to the surgical single-seed probes
(multivariate/ and univariate/time_oracle_lejepa_forecast_perpatch.py), which APPEND to it.
This script must not touch that file -- see METRICS_BASENAME below. Rows in the two files are
measured under different protocols and should not be pooled into one table.

    python run_final_predictions.py                 # 60-day horizon
    python run_final_predictions.py --score-days 128

    # seed-average the featured head only, skipping work already done elsewhere:
    python run_final_predictions.py --per-patch --heads cnn-xpatch --seeds 5 --skip-baselines
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm, trange

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "predictions"
sys.path.insert(0, str(REPO_ROOT))

# This script REWRITES its metrics file from scratch on every run (it reports a complete,
# self-consistent sweep, not an accumulating log). It must therefore never share a filename
# with predictions/metrics.csv, which the surgical probes -- multivariate/ and univariate/
# time_oracle_lejepa_forecast_perpatch.py -- APPEND single-seed rows to. It previously wrote
# to metrics.csv and silently destroyed those rows. The two files are also not comparable:
# rows here are averaged over --seeds, rows there are one seed.
METRICS_BASENAME = "metrics_agg.csv"

from compare_forecast_metrics import (  # noqa: E402
    load_module, future_window, run_var, run_recurrent, DEVICE,
)
from elastic_net_head import build_cache  # noqa: E402
from forecast_metrics import compute_metrics, HEADER  # noqa: E402
from test_on_new_data import (  # noqa: E402
    StockHead, StockHeadMLP, StockHeadCNN, StockHeadLSTM,
)

# Three frozen trunks. MV-flatten is MV-LeJEPA with the db4 decomposition deleted from
# PatchEmbed and each patch flattened through one Linear instead -- cross-ticker mixing is
# preserved, so the MV-LeJEPA/MV-flatten pair isolates the wavelet transform alone. Including
# it here puts that ablation on the same seed-averaged protocol as every other row rather than
# leaving it as a separate one-seed-per-arm experiment.
TRUNKS = {"UV-LeJEPA":  "univariate/time_oracle_lejepa.py",
          "MV-LeJEPA":  "multivariate/time_oracle_lejepa.py",
          "MV-flatten": "multivariate/time_oracle_lejepa_flatten.py"}
BUILD = {"linear": lambda D, P, N, h: StockHead(D, P),
         "mlp": lambda D, P, N, h: StockHeadMLP(D, P, h),
         "cnn": lambda D, P, N, h: StockHeadCNN(D, P, h),
         "lstm": lambda D, P, N, h: StockHeadLSTM(D, P, h)}


# ---------------------------------------------------------------- per-patch heads
# Same shapes/protocol as the BUILD heads above (input z: (B, N_TGT, D) -> output (B,
# N_TGT*P)), but each of the N_TGT target patches gets its OWN independent decode weights
# (an nn.ModuleList) instead of one layer/kernel broadcast across all patches. Mirrors
# multivariate/time_oracle_lejepa_forecast_perpatch.py and its univariate sibling, just
# parameterized by (D, P, N_TGT) instead of importing a fixed trunk module's globals, since
# this script loads two different trunks (UV/MV) dynamically under different names.
class PerPatchLinear(nn.Module):
    def __init__(self, D, P, N_TGT, hidden=None):
        super().__init__()
        self.fcs = nn.ModuleList([nn.Linear(D, P) for _ in range(N_TGT)])

    def forward(self, z):
        return torch.cat([fc(z[:, i]) for i, fc in enumerate(self.fcs)], dim=1)


class PerPatchMLP(nn.Module):
    def __init__(self, D, P, N_TGT, hidden=128):
        super().__init__()
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(D, hidden), nn.GELU(), nn.Linear(hidden, P))
            for _ in range(N_TGT)
        ])

    def forward(self, z):
        return torch.cat([net(z[:, i]) for i, net in enumerate(self.nets)], dim=1)


class PerPatchLSTM(nn.Module):
    def __init__(self, D, P, N_TGT, hidden=128, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=D, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.fcs = nn.ModuleList([nn.Linear(hidden, P) for _ in range(N_TGT)])

    def forward(self, z):
        out, _ = self.lstm(z)
        return torch.cat([fc(out[:, i]) for i, fc in enumerate(self.fcs)], dim=1)


class PerPatchCNN(nn.Module):
    def __init__(self, D, P, N_TGT, hidden=128, kernel=3):
        super().__init__()
        pad = kernel // 2
        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, hidden, kernel_size=kernel, padding=pad),
                nn.GELU(),
                nn.Conv1d(hidden, 1, kernel_size=kernel, padding=pad),
                nn.Flatten(),
                nn.Linear(D, P),
            )
            for _ in range(N_TGT)
        ])

    def forward(self, z):
        return torch.cat([net(z[:, i].unsqueeze(1)) for i, net in enumerate(self.nets)], dim=1)


class PerPatchCNNXPatch(nn.Module):
    """Cross-patch CNN with per-patch kernels: patch i is decoded from the neighbourhood
    (z_{i-1}, z_i, z_{i+1}) by a Conv1d that belongs to patch i alone (D as input channels,
    N_TGT as sequence length). Distinct from PerPatchCNN above, which convolves each patch's
    own embedding in isolation with no cross-patch mixing. Ported from
    multivariate/time_oracle_lejepa_forecast_perpatch.py:StockHeadCNNXPatch, parameterized by
    (D, P, N_TGT) rather than reading a fixed trunk module's globals.

    This is the head both featured configurations use, so it is the one most in need of the
    seed averaging only this script performs."""
    def __init__(self, D, P, N_TGT, hidden=128, kernel=3):
        super().__init__()
        pad = kernel // 2
        self.convs = nn.ModuleList([
            nn.Conv1d(D, hidden, kernel_size=kernel, padding=pad) for _ in range(N_TGT)
        ])
        self.fcs = nn.ModuleList([nn.Linear(hidden, P) for _ in range(N_TGT)])
        self.act = nn.GELU()

    def forward(self, z):                      # z (B, N_TGT, D) -> (B, N_TGT * P)
        zt = z.transpose(1, 2)                  # (B, D, N_TGT)
        outs = []
        for i, (conv, fc) in enumerate(zip(self.convs, self.fcs)):
            h = self.act(conv(zt))[:, :, i]     # (B, hidden) -- patch i's own kernel
            outs.append(fc(h))
        return torch.cat(outs, dim=1)


BUILD_PERPATCH = {"linear": lambda D, P, N, h: PerPatchLinear(D, P, N),
                   "mlp": lambda D, P, N, h: PerPatchMLP(D, P, N, h),
                   "cnn": lambda D, P, N, h: PerPatchCNN(D, P, N, h),
                   "lstm": lambda D, P, N, h: PerPatchLSTM(D, P, N, h),
                   "cnn-xpatch": lambda D, P, N, h: PerPatchCNNXPatch(D, P, N, h)}


def aggregate_seeds(actual, preds, naive):
    """Score a list of per-seed forecasts two different ways.

    NO EXTRA TRAINING HAPPENS HERE. `preds` is the list of forecasts already produced by the
    seed loop; this function only re-scores those same arrays, so adding it costs nothing
    beyond a handful of metric evaluations.

    The two aggregations answer different questions and must not be confused:

      ensemble   metrics of the MEAN FORECAST -- score once, after averaging. This is an
                 ensemble predictor: averaging reduces variance, so it typically posts a
                 better MSE than any individual seed while shrinking vol_ratio toward a flat
                 line. It says how good a committee of `len(preds)` heads is. It carries no
                 information about run-to-run reliability, because there is only one number.

      seed_mean  MEAN OF THE PER-SEED METRICS -- score each seed, then average the scores.
      seed_sd    Standard deviation of those same per-seed scores.
                 Together these say how good a TYPICAL SINGLE head is and how much that
                 varies, which is what a single-seed result elsewhere in this project must be
                 read against. `seed_sd` is the error bar; without it a difference between two
                 configurations cannot be told from reseeding noise.

    Reporting only the first is what made an earlier correlation of +0.245 appear to "fall to
    +0.152 on averaging" -- those are two different quantities, not a correction of one by the
    other.
    """
    per_seed = [compute_metrics(actual, p, naive) for p in preds]
    ens = compute_metrics(actual, np.mean(preds, axis=0), naive)
    keys = [k for k in HEADER]
    mean = {k: float(np.mean([m[k] for m in per_seed])) for k in keys}
    # ddof=1 is the sample sd; undefined for a single seed, reported as nan rather than 0 so
    # that "one run" is never mistaken for "zero spread".
    sd = {k: (float(np.std([m[k] for m in per_seed], ddof=1)) if len(per_seed) > 1
              else float("nan")) for k in keys}
    return ens, mean, sd, per_seed


def train_head(to, cache, head_name, hidden, steps, lr, seed, score_days, batch=64, desc=None,
                per_patch=False):
    torch.manual_seed(seed)
    build = BUILD_PERPATCH if per_patch else BUILD
    head = build[head_name](to.D, to.P, to.N_TGT, hidden).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    n = cache["Z"].size(0)
    g = torch.Generator().manual_seed(seed + 1)
    it = trange(steps, desc=desc, unit="step", leave=False) if desc else range(steps)
    for _ in it:
        b = torch.randint(0, n, (batch,), generator=g)
        y = head(cache["Z"][b]) * cache["SD"][b] + cache["MU"][b]
        loss = F.mse_loss(y, cache["Y"][b])
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        return (head(cache["evalZ"]) * cache["evalSD"] + cache["evalMU"]
                ).squeeze(0).cpu().numpy()[:score_days]


def representation_metrics(to, chunk=128, sig_n=1536, sig_draws=5, seed=0):
    """Latent-space diagnostics for a frozen trunk, pooled over every eligible window.

    Measured on the CONTEXT embeddings Z_ctx -- the object SIGReg actually regularizes -- and,
    for comparison, on the predictor's output. Reported quantities:

      effective_rank  exp(entropy of the normalized covariance spectrum). 1 would mean total
                      dimensional collapse, D would mean the full width is in use.
      dims_90         how many principal directions hold 90% of the variance. A blunter view
                      of the same thing.
      cond            ratio of largest to smallest covariance eigenvalue: anisotropy.
      sigreg          the training objective's own isotropy term, evaluated on a fixed-size
                      subsample so the number is comparable to the values logged during
                      training (the Epps-Pulley statistic scales with sample size, so pooling
                      all windows would inflate it).
      mean_std        average per-dimension standard deviation.
    """
    st = torch.load(to.CKPT_PATH, map_location=DEVICE)
    online = to.Encoder(st["num_features"]).to(DEVICE)
    predictor = to.Predictor().to(DEVICE)
    online.load_state_dict(st["encoder"]); predictor.load_state_dict(st["predictor"])
    online.eval(); predictor.eval()
    online.requires_grad_(False); predictor.requires_grad_(False)

    max_start = to.T_TOTAL - to.TEST_DAYS - to.L
    ctx_parts, pred_parts = [], []
    with torch.no_grad():
        for lo in tqdm(list(range(0, max_start + 1, chunk)), desc="    latent metrics",
                        unit="chunk", leave=False):
            hi = min(lo + chunk, max_start + 1)
            x = torch.stack([to.RETURNS[s:s + to.L] for s in range(lo, hi)]).to(DEVICE)
            xn, _, _ = to.instance_norm(x)
            z = online(xn, to.CTX_IDX)
            ctx_parts.append(z.reshape(-1, to.D))
            pred_parts.append(predictor(z, to.TGT_IDX).reshape(-1, to.D))

    out = {}
    g = torch.Generator().manual_seed(seed)
    for label, Z in (("ctx", torch.cat(ctx_parts)), ("pred", torch.cat(pred_parts))):
        with torch.no_grad():
            Zc = Z - Z.mean(0, keepdim=True)
            cov = (Zc.T @ Zc) / Zc.size(0)
            ev = torch.linalg.eigvalsh(cov).clamp_min(1e-12).flip(0)
            frac = (ev / ev.sum()).cumsum(0)
            out[f"{label}_effective_rank"] = to.effective_rank(Z)
            out[f"{label}_dims_90"] = int((frac < 0.90).sum().item()) + 1
            out[f"{label}_cond"] = float(ev[0] / ev[-1])
            out[f"{label}_mean_std"] = float(Z.std(0).mean())
            sig = [to.sigreg_loss(Z[torch.randint(0, Z.size(0), (sig_n,), generator=g)]).item()
                   for _ in range(sig_draws)]
            out[f"{label}_sigreg"] = float(np.mean(sig))
            out[f"{label}_n_samples"] = int(Z.size(0))
    return out


def single_plot(actual, naive, pred, name, out_path, subtitle):
    days = np.arange(1, len(actual) + 1)
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(days, actual, color="#2a78d6", linewidth=2, label="Actual")
    ax.plot(days, pred, color="#eb6834", linewidth=2, label="Predicted")
    ax.axhline(naive, color="#898781", linewidth=1, linestyle="--", label="Naive (last value)")
    ax.set_xlabel("Day into genuine-future horizon", color="#52514e")
    ax.set_ylabel("AAPL log return", color="#52514e")
    ax.set_title(f"{name}\n{subtitle}", color="#0b0b0b", fontsize=10.5)
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#898781")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def overview_plot(actual, naive, rows, out_path, title):
    n = len(rows)
    ncol, nrow = 3, int(np.ceil(n / 3))
    days = np.arange(1, len(actual) + 1)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 2.9 * nrow),
                              sharex=True, sharey=True, facecolor="#fcfcfb")
    for ax, (name, m) in zip(axes.ravel(), rows):
        ax.set_facecolor("#fcfcfb")
        ax.plot(days, actual, color="#2a78d6", linewidth=1.4)
        ax.plot(days, m["_pred"], color="#eb6834", linewidth=1.4)
        ax.axhline(naive, color="#898781", linewidth=0.8, linestyle="--")
        ax.set_title(f"{name}   MSE={m['mse']:.6f}  vr={m['vol_ratio']:.2f}  "
                      f"r={m['corr']:+.2f}", fontsize=8.5, color="#0b0b0b")
        ax.grid(True, color="#e1e0d9", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#898781", labelsize=7.5)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=12, color="#0b0b0b")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--score-days", type=int, default=60)
    p.add_argument("--heads", default="linear,mlp,cnn,lstm")
    p.add_argument("--seeds", type=int, default=3,
                    help="Seeds per DECODING HEAD. Averaged because the heads are compared "
                         "against each other and their differences are small.")
    p.add_argument("--baseline-seeds", type=int, default=1,
                    help="Seeds per RNN/LSTM baseline. One is enough: they are reference "
                         "points, not the object of comparison, and each is slow.")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--baseline-steps", type=int, default=600)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--per-patch", action="store_true",
                    help="Give each of the N_TGT target patches its OWN independent decode "
                         "weights (nn.ModuleList) instead of one layer/kernel broadcast across "
                         "all patches -- mirrors *_forecast_perpatch.py's heads. Output rows/"
                         "plots are tagged '-pp' so they don't collide with the shared-weight run.")
    p.add_argument("--skip-baselines", action="store_true",
                    help="Skip VAR(1)/RNN/LSTM. They dominate runtime, are reference points "
                         "rather than the object of comparison, and other_models/*_future.py "
                         "already produces them. Use when re-running heads only.")
    args = p.parse_args()

    heads = [h.strip() for h in args.heads.split(",")]
    build = BUILD_PERPATCH if args.per_patch else BUILD
    unknown = [h for h in heads if h not in build]
    if unknown:
        p.error(f"unknown head(s) {unknown} for "
                f"{'--per-patch' if args.per_patch else 'shared-weight'} mode; "
                f"available: {', '.join(build)}"
                + ("" if args.per_patch else
                   ". Note cnn-xpatch is per-patch by construction and requires --per-patch"))
    return args


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    heads = [h.strip() for h in args.heads.split(",")]
    D = args.score_days
    rows = []
    t_all = time.time()

    n_head_fits = len(TRUNKS) * len(heads) * args.seeds
    n_base_fits = 0 if args.skip_baselines else 1 + 2 * args.baseline_seeds
    print("=" * 78)
    print(f"FINAL PREDICTION RUN   |   {args.ticker}   |   {D} genuinely-new days from 2026-01-09")
    print("=" * 78)
    print(f"plan : {len(TRUNKS)} trunks x {len(heads)} heads x {args.seeds} seeds "
          f"= {n_head_fits} head fits ({args.steps} steps each, cached trunk)")
    if args.skip_baselines:
        print(f"       baselines SKIPPED (--skip-baselines)")
    else:
        print(f"       VAR(1) + RNN + LSTM = {n_base_fits} baseline fits "
              f"({args.baseline_steps} steps each)")
        print(f"       the recurrent baselines dominate runtime -- unlike the heads they cannot "
              f"reuse a cached trunk")
    print(f"out  : {OUT_DIR}/{METRICS_BASENAME}\n")

    stage = 0
    n_stages = len(TRUNKS) + (1 if args.skip_baselines else 2)

    # ---------------------------------------------------------------- JEPA trunks
    actual = naive = None
    rep_rows = []
    for tag, relpath in TRUNKS.items():
        stage += 1
        t0 = time.time()
        print(f"[{stage}/{n_stages}] {tag} -- frozen self-supervised trunk + {len(heads)} decoding heads")
        to = load_module(f"trunk_{tag}", relpath)
        idx = to.TICKERS.index(args.ticker)
        _, ctx, ext_target, _, _, _ = future_window(to, args.ticker, D)
        cache = build_cache(to, idx, ctx, ext_target, D, progress=True)
        print(f"    cached {cache['Z'].size(0)} windows in {time.time() - t0:.1f}s "
              f"(head training does no transformer passes)")
        actual, naive = cache["actual"], cache["naive"]
        rep = representation_metrics(to)
        rep_rows.append((tag, rep))
        print(f"    latent: effective_rank {rep['ctx_effective_rank']:.1f}/{to.D} "
              f"(ctx), {rep['pred_effective_rank']:.1f}/{to.D} (predictor)   "
              f"sigreg {rep['ctx_sigreg']:.2f}   dims for 90% var {rep['ctx_dims_90']}")
        
        bar = tqdm(total=len(heads) * args.seeds, desc="    fitting heads", unit="fit")
        for hn in heads:
            preds = []
            for s_ in range(args.seeds):
                bar.set_postfix_str(f"{hn} seed {s_}")
                preds.append(train_head(to, cache, hn, args.hidden, args.steps, args.lr, s_, D,
                                         per_patch=args.per_patch))
                bar.update(1)
            # Re-scores the forecasts already in `preds`; no head is fitted twice.
            m, mean, sd, per_seed = aggregate_seeds(actual, preds, naive)
            m["_pred"] = np.mean(preds, axis=0)
            m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
            hn_tag = f"{hn} head" + (" (per-patch)" if args.per_patch else "")
            rows.append((f"{tag} . {hn_tag}", m))
        bar.close()
        for name, m in rows[-len(heads):]:
            print(f"      {name:24s} ens MSE={m['mse']:.6f}  "
                  f"seed-mean={m['_mean']['mse']:.6f}+-{m['_sd']['mse']:.6f}  "
                  f"corr={m['_mean']['corr']:+.3f}+-{m['_sd']['corr']:.3f}  "
                  f"dir={m['_mean']['dir_acc']:.1f}%")
        print(f"    stage done in {time.time() - t0:.1f}s\n")

    # ---------------------------------------------------------------- baselines
    if not args.skip_baselines:
        stage += 1
        t0 = time.time()
        print(f"[{stage}/{n_stages}] BASELINES -- single-stage, supervised end-to-end on raw returns")
        print(f"          (no representation-learning stage; not decoders on a frozen trunk)")
        mv = load_module("baseline_mv", TRUNKS["MV-LeJEPA"])

        a, pred, nv = run_var(mv, args.ticker, D)
        # VAR(1) is closed form: one deterministic fit, so its seed_mean equals its ensemble
        # and its seed_sd is nan by construction rather than zero.
        m, mean, sd, per_seed = aggregate_seeds(a, [pred], nv)
        m["_pred"] = pred; m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
        rows.append(("VAR(1) (end-to-end)", m))
        print(f"      {'VAR(1)':20s} MSE={m['mse']:.6f}  vol_ratio={m['vol_ratio']:.3f}  "
              f"corr={m['corr']:+.3f}  dir={m['dir_acc']:.1f}%   (closed form, no training)")

        for cell in ("rnn", "lstm"):
            preds = []
            for s_ in range(args.baseline_seeds):
                a, p_, nv = run_recurrent(mv, args.ticker, cell, D, steps=args.baseline_steps,
                                           seed=s_, progress=f"    training {cell.upper()}")
                preds.append(p_)
            m, mean, sd, per_seed = aggregate_seeds(a, preds, nv)
            m["_pred"] = np.mean(preds, axis=0)
            m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
            rows.append((f"{cell.upper()} (end-to-end)", m))
            print(f"      {cell.upper() + ' (end-to-end)':24s} ens MSE={m['mse']:.6f}  "
                  f"seed-mean={m['_mean']['mse']:.6f}+-{m['_sd']['mse']:.6f}  "
                  f"corr={m['_mean']['corr']:+.3f}  dir={m['_mean']['dir_acc']:.1f}%")
        print(f"    stage done in {time.time() - t0:.1f}s\n")

    # ---------------------------------------------------------------- naive reference
    # Deterministic: no seeds, so ensemble and seed_mean coincide and seed_sd is nan.
    naive_pred = np.full_like(actual, naive)
    m, mean, sd, per_seed = aggregate_seeds(actual, [naive_pred], naive)
    m["_pred"] = naive_pred; m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
    rows.append(("naive (last value)", m))

    # ---------------------------------------------------------------- outputs
    stage += 1
    print(f"[{stage}/{n_stages}] writing outputs to {OUT_DIR}/")
    def provenance(name):
        # Keyed off TRUNKS membership, not a "LeJEPA" substring: trunk tags need not contain
        # that word (MV-flatten does not), and a substring test would silently file its rows
        # as single-stage baselines.
        if name.split(" . ")[0] in TRUNKS:
            return ("LeJEPA (two-stage)", "self-supervised trunk (frozen)",
                    f"{name.split('.')[-1].strip()}")
        if name.startswith("naive"):
            return ("reference", "none", "none")
        return ("baseline (single-stage)", "none", "supervised end-to-end")

    # Three rows per model, distinguished by `aggregation` -- see aggregate_seeds(). Reading
    # only the `ensemble` rows reproduces this script's previous output exactly.
    with open(OUT_DIR / METRICS_BASENAME, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "aggregation", "n_seeds", "family", "stage_1", "stage_2",
                    "ticker", "score_days", "horizon_start", *HEADER])
        for name, mm in rows:
            fam, s1, s2 = provenance(name)
            n_seeds = len(mm["_per_seed"])
            for agg, src in (("ensemble", mm), ("seed_mean", mm["_mean"]), ("seed_sd", mm["_sd"])):
                w.writerow([name, agg, n_seeds, fam, s1, s2, args.ticker, D, "2026-01-09",
                            *[f"{src[k]:.6f}" for k in HEADER]])

    # Raw per-seed scores, one row per (model, seed). Everything above is derivable from this;
    # kept so that a spread, a min/max range or a re-aggregation never requires re-running.
    with open(OUT_DIR / "metrics_seeds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "family", "ticker", "score_days", "horizon_start", *HEADER])
        for name, mm in rows:
            fam, _, _ = provenance(name)
            for s_, sm in enumerate(mm["_per_seed"]):
                w.writerow([name, s_, fam, args.ticker, D, "2026-01-09",
                            *[f"{sm[k]:.6f}" for k in HEADER]])

    with open(OUT_DIR / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "actual", "naive", *[n for n, _ in rows if n != "naive (last value)"]])
        for i in range(len(actual)):
            w.writerow([i + 1, f"{actual[i]:.8f}", f"{naive:.8f}",
                        *[f"{mm['_pred'][i]:.8f}" for n, mm in rows if n != "naive (last value)"]])

    rep_cols = ["effective_rank", "dims_90", "cond", "mean_std", "sigreg", "n_samples"]
    with open(OUT_DIR / "representation_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trunk", "space", "embedding_dim", *rep_cols])
        for tag, rep in rep_rows:
            for label, space in (("ctx", "context encoder output Z_ctx"),
                                  ("pred", "predictor output z_hat")):
                w.writerow([tag, space, 128,
                            *[f"{rep[f'{label}_{c}']:.4f}" if isinstance(rep[f'{label}_{c}'], float)
                              else rep[f"{label}_{c}"] for c in rep_cols]])

    for name, mm in rows:
        if name == "naive (last value)":
            continue
        single_plot(actual, naive, mm["_pred"], name,
                    OUT_DIR / f"{name.replace('(', '').replace(')', '').replace(' ', '_')}.png",
                    f"{D} genuinely-new days from 2026-01-09  |  MSE={mm['mse']:.6f}  "
                    f"vol_ratio={mm['vol_ratio']:.2f}  corr={mm['corr']:+.2f}  "
                    f"dir={mm['dir_acc']:.0f}%")

    overview_plot(actual, naive, [(n, m) for n, m in rows if n != "naive (last value)"],
                  OUT_DIR / "overview.png",
                  f"All models on {D} genuinely-new days ({args.ticker}, from 2026-01-09; "
                  f"neural models averaged over {args.seeds} seeds)")

    print(f"    {METRICS_BASENAME} (data space, {3 * len(rows)} rows = {len(rows)} models x "
          f"ensemble/seed_mean/seed_sd), metrics_seeds.csv (raw per-seed),")
    print(f"    representation_metrics.csv (latent space, {2 * len(rep_rows)} rows), "
          f"predictions.csv, overview.png and {len(rows) - 1} per-model plots")
    print(f"\ntotal runtime {time.time() - t_all:.1f}s")

    naive_mse = dict(rows)["naive (last value)"]["mse"]
    ranked = [r for r in rows if r[0] != "naive (last value)"]
    best_ens = min(ranked, key=lambda r: r[1]["mse"])
    best_typ = min(ranked, key=lambda r: r[1]["_mean"]["mse"])
    print(f"best ensemble by MSE : {best_ens[0]} ({best_ens[1]['mse']:.6f})")
    print(f"best typical single  : {best_typ[0]} ({best_typ[1]['_mean']['mse']:.6f} "
          f"+- {best_typ[1]['_sd']['mse']:.6f})")
    print(f"naive                : {naive_mse:.6f}")
    if best_ens[0] != best_typ[0]:
        print("note: the two rankings disagree -- the ensemble winner is not the head that "
              "performs best on a typical single run.")


if __name__ == "__main__":
    main()
