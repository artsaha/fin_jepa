"""
Synthetic-sine control experiment: the full final-prediction protocol of run_final_predictions.py
(three LeJEPA trunks x five per-patch heads, VAR(1)/RNN/LSTM, naive) re-run end to end on a
synthetic panel of noisy sine curves instead of S&P 500 returns.

Unlike daily returns, a sine is genuinely predictable from its own past, so this asks how each
architecture behaves when there IS a signal to forecast -- in particular whether the shared /
per-patch / cross-patch decoding heads reproduce a known period, and whether the near-constant
forecasts that win on real returns (VAR(1), small heads) are still competitive.

Panel: same shape and column names as returns_1260x180.csv (so every trunk script imports it
unchanged), continued for 173 extension days that play the role of the genuinely-new window.
Channel f is  A sin(2 pi t / T_f + phi_f) + sigma eps,  A = 0.01 (daily-return scale),
sigma = 0.1 A, T_f log-uniform on [10, 100] days, random phase. The AAPL column gets a fixed
period of 23 days -- not a multiple of the patch length P = 16, so a head's lag-P artifact is
distinguishable from the true period.

Nothing real is touched: the trunks are pretrained from scratch on the synthetic panel and saved
under logs/output_model/synthetic_sine/; every output goes to predictions_synthetic/.

    python run_synthetic_sine.py                      # pretrain (if needed) + evaluate
    python run_synthetic_sine.py --retrain            # force re-pretraining of the trunks
"""
import argparse
import contextlib
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import trange

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import compare_forecast_metrics as cfm  # noqa: E402
import run_final_predictions as rfp  # noqa: E402
from compare_forecast_metrics import load_module, future_window, run_var, run_recurrent  # noqa: E402
from elastic_net_head import build_cache  # noqa: E402
from forecast_metrics import HEADER  # noqa: E402

REAL_CSV = REPO_ROOT / "returns_1260x180.csv"
SYN_DIR = REPO_ROOT / "synthetic"
SYN_PANEL = SYN_DIR / "sine_panel.csv"
SYN_EXT = SYN_DIR / "sine_extension.csv"
CKPT_DIR = REPO_ROOT / "logs" / "output_model" / "synthetic_sine"
OUT_DIR = REPO_ROOT / "predictions_synthetic"

AMP, NOISE, TARGET_PERIOD = 0.01, 0.1, 23.0
N_EXT = 173


def make_panel(seed=0):
    """Write the synthetic panel + extension (one continuous series split at the real panel's
    length), with the real panel's column names and a business-day index."""
    cols = pd.read_csv(REAL_CSV, index_col="Date", nrows=1).columns.tolist()
    T_train = sum(1 for _ in open(REAL_CSV)) - 1
    T = T_train + N_EXT
    rng = np.random.default_rng(seed)
    periods = np.exp(rng.uniform(np.log(10), np.log(100), len(cols)))
    periods[cols.index("AAPL")] = TARGET_PERIOD
    phases = rng.uniform(0, 2 * np.pi, len(cols))
    t = np.arange(T)[:, None]
    x = AMP * np.sin(2 * np.pi * t / periods + phases) + NOISE * AMP * rng.standard_normal((T, len(cols)))
    dates = pd.bdate_range("2021-01-05", periods=T, name="Date")
    df = pd.DataFrame(x, index=dates, columns=cols)
    SYN_DIR.mkdir(exist_ok=True)
    df.iloc[:T_train].to_csv(SYN_PANEL)
    df.iloc[T_train:].to_csv(SYN_EXT)
    return periods[cols.index("AAPL")]


@contextlib.contextmanager
def synthetic_data():
    """Point every trunk module's import-time read of returns_1260x180.csv at the synthetic
    panel, and the genuine-future window at the synthetic extension."""
    real_read = pd.read_csv

    def read(path, *a, **k):
        if Path(str(path)).resolve() == REAL_CSV.resolve():
            path = SYN_PANEL
        return real_read(path, *a, **k)

    pd.read_csv = read
    old_ext = cfm.EXTENSION_CSV
    cfm.EXTENSION_CSV = SYN_EXT
    try:
        yield
    finally:
        pd.read_csv = real_read
        cfm.EXTENSION_CSV = old_ext


def load_trunk(tag, relpath):
    to = load_module(f"syn_{tag}", relpath)
    to.CKPT_PATH = CKPT_DIR / f"{tag}.pt"
    return to


def pretrain(to, tag, steps=1800):
    """Stage-1 LeJEPA pretraining, identical to the __main__ block of the trunk scripts
    (multivariate/time_oracle_lejepa.py and its univariate / flatten siblings)."""
    torch.manual_seed(0)
    online, predictor = to.Encoder(to.NUM_FEATURES), to.Predictor()
    target = copy.deepcopy(online).requires_grad_(False)
    opt = torch.optim.AdamW(list(online.parameters()) + list(predictor.parameters()), lr=3e-4,
                            weight_decay=0.01)
    pbar = trange(steps, desc=f"pretrain {tag}")
    for step in pbar:
        xn, _, _ = to.instance_norm(to.sample_batch())
        z_ctx = online(xn, to.CTX_IDX)
        with torch.no_grad():
            z_tgt = target(xn, torch.arange(to.N))[:, to.N_CTX:]
            z_tgt = F.layer_norm(z_tgt, (to.D,))
        loss_pred = F.smooth_l1_loss(predictor(z_ctx, to.TGT_IDX), z_tgt)
        loss_sig = to.sigreg_loss(z_ctx.reshape(-1, to.D))
        loss = (1 - to.LEJEPA_LAMBDA) * loss_pred + to.LEJEPA_LAMBDA * loss_sig
        opt.zero_grad(); loss.backward(); opt.step()
        tau = 0.996 + 0.004 * step / steps
        with torch.no_grad():
            for p_o, p_t in zip(online.parameters(), target.parameters()):
                p_t.mul_(tau).add_(p_o.detach(), alpha=1 - tau)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if step % 300 == 0:
            pbar.write(f"  {tag} step {step:4d}  pred {loss_pred.item():.4f}  sigreg "
                       f"{loss_sig.item():.4f}  erank {to.effective_rank(z_ctx.reshape(-1, to.D).detach()):.1f}")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": online.state_dict(), "predictor": predictor.state_dict(),
                "tickers": to.TICKERS, "num_features": to.NUM_FEATURES}, to.CKPT_PATH)


def lag_autocorr(x, lag):
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-days", type=int, default=60)
    p.add_argument("--heads", default="linear,mlp,cnn,lstm,cnn-xpatch")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--baseline-steps", type=int, default=600)
    p.add_argument("--pretrain-steps", type=int, default=1800)
    p.add_argument("--retrain", action="store_true")
    args = p.parse_args()
    heads = args.heads.split(",")
    D = args.score_days
    t_all = time.time()

    period = make_panel()
    print(f"synthetic panel -> {SYN_PANEL.relative_to(REPO_ROOT)}  (AAPL slot: period {period:.0f} days)")
    OUT_DIR.mkdir(exist_ok=True)

    rows, rep_rows = [], []
    with synthetic_data():
        for tag, relpath in rfp.TRUNKS.items():
            to = load_trunk(tag, relpath)
            if args.retrain or not to.CKPT_PATH.exists():
                pretrain(to, tag, args.pretrain_steps)
            idx = to.TICKERS.index("AAPL")
            _, ctx, ext_target, _, _, _ = future_window(to, "AAPL", D)
            cache = build_cache(to, idx, ctx, ext_target, D, progress=True)
            actual, naive = cache["actual"], cache["naive"]
            rep = rfp.representation_metrics(to)
            rep_rows.append((tag, rep))
            print(f"{tag}: ctx effective rank {rep['ctx_effective_rank']:.1f}/{to.D}, "
                  f"predictor {rep['pred_effective_rank']:.1f}/{to.D}")
            for hn in heads:
                preds = [rfp.train_head(to, cache, hn, 128, args.steps, 1e-3, s, D, per_patch=True)
                         for s in range(args.seeds)]
                m, mean, sd, per_seed = rfp.aggregate_seeds(actual, preds, naive)
                m["_pred"] = np.mean(preds, axis=0)
                m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
                rows.append((f"{tag} . {hn} head (per-patch)", m))
                print(f"  {hn:10s} U2(seed-mean)={mean['theil_u']:.3f}+-{sd['theil_u']:.3f} "
                      f"corr={m['corr']:+.3f} vol_ratio={m['vol_ratio']:.2f}")

        mv = load_trunk("baseline_mv", rfp.TRUNKS["MV-LeJEPA"])
        a, pred, nv = run_var(mv, "AAPL", D)
        m, mean, sd, per_seed = rfp.aggregate_seeds(a, [pred], nv)
        m["_pred"] = pred; m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
        rows.append(("VAR(1) (end-to-end)", m))
        for cell in ("rnn", "lstm"):
            a, p_, nv = run_recurrent(mv, "AAPL", cell, D, steps=args.baseline_steps, seed=0,
                                      progress=f"training {cell.upper()}")
            m, mean, sd, per_seed = rfp.aggregate_seeds(a, [p_], nv)
            m["_pred"] = p_; m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
            rows.append((f"{cell.upper()} (end-to-end)", m))

    naive_pred = np.full_like(actual, naive)
    m, mean, sd, per_seed = rfp.aggregate_seeds(actual, [naive_pred], naive)
    m["_pred"] = naive_pred; m["_mean"], m["_sd"], m["_per_seed"] = mean, sd, per_seed
    rows.append(("naive (last value)", m))

    P = 16
    with open(OUT_DIR / "metrics_agg.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "aggregation", *HEADER, "autocorr_lagP"])
        for name, mm in rows:
            ac = lag_autocorr(mm["_pred"], P) if np.std(mm["_pred"]) > 0 else float("nan")
            for agg, src in (("ensemble", mm), ("seed_mean", mm["_mean"]), ("seed_sd", mm["_sd"])):
                w.writerow([name, agg, *[f"{src[k]:.6f}" for k in HEADER],
                            f"{ac:.6f}" if agg == "ensemble" else ""])
    with open(OUT_DIR / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        names = [n for n, _ in rows if n != "naive (last value)"]
        w.writerow(["day", "actual", "naive", *names])
        for i in range(len(actual)):
            w.writerow([i + 1, f"{actual[i]:.8f}", f"{naive:.8f}",
                        *[f"{dict(rows)[n]['_pred'][i]:.8f}" for n in names]])
    with open(OUT_DIR / "representation_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trunk", "ctx_effective_rank", "pred_effective_rank", "ctx_sigreg"])
        for tag, rep in rep_rows:
            w.writerow([tag, f"{rep['ctx_effective_rank']:.2f}", f"{rep['pred_effective_rank']:.2f}",
                        f"{rep['ctx_sigreg']:.3f}"])
    rfp.overview_plot(actual, naive, [(n, mm) for n, mm in rows if n != "naive (last value)"],
                      OUT_DIR / "overview_sine.png",
                      f"All models on {D} synthetic sine days (AAPL slot, period "
                      f"{period:.0f} days; neural heads averaged over {args.seeds} seeds)")
    print(f"\nwrote {OUT_DIR.relative_to(REPO_ROOT)}/  in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
