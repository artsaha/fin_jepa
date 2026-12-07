"""
Time-warp stability diagnostic: does the db4 tokenizer buy deformation stability?

THE CLAIM UNDER TEST. The thesis (Section 3.4.1, the scattering argument) argues that the DWT
tokenizer's value may lie less in "separating trend from noise" than in STABILITY TO
DEFORMATIONS -- the scattering-transform property that a representation should satisfy
    || Phi(L_tau x) - Phi(x) ||  <=  C ||x|| ||tau||
for a displacement field tau. In this setting a deformation is a TIME WARP: the same market
episode unfolding at a different tempo (a drawdown and recovery over 6 trading days on one
occasion and 9 on another). A representation unstable to deformation assigns such episodes
unrelated embeddings. If that is why the decomposition helps, the DWT trunk's embeddings
should move LESS under time-warping than the flatten trunk's.

That claim was written into the thesis on the authority of the scattering literature. This
script tests it on the two trunks actually trained here.

NO TRAINING. Forward passes through two existing checkpoints:
    logs/output_model/time_oracle_lejepa_multivariate.pt          (db4 tokenizer)
    logs/output_model/time_oracle_lejepa_multivariate_flatten.pt  (flatten+Linear tokenizer)
Both mix all F=180 tickers; they differ ONLY in the tokenizer, so any difference measured here
is attributable to the decomposition.

-------------------------------------------------------------------------------------------
WHY RAW DRIFT WOULD BE A MISLEADING MEASUREMENT
-------------------------------------------------------------------------------------------
A representation that ignores its input has zero drift. Low drift is therefore NOT evidence of
stability -- it is equally consistent with insensitivity, which is the failure mode this
project keeps running into (it is why vol_ratio sits beside MSE in forecast_metrics.py: a flat
forecast scores well on squared error by declining to forecast).

The quantity reported is accordingly a RATIO:

    stability = drift(time-warped input) / drift(control perturbation of equal energy)

The control is white noise scaled to the same L2 deviation from the original window as the
warp produced, so both perturbations move the INPUT by the same amount and only their
STRUCTURE differs. Stability means responding little to a deformation RELATIVE to how the
representation responds to an equal-sized unstructured change. That is what the Lipschitz
statement asserts; the bare numerator is not.

    ratio < 1   deformation moves the representation less than unstructured noise does
                -> the representation is, to that degree, deformation-stable
    ratio ~ 1   deformation is treated like any other perturbation -> no stability
    ratio > 1   deformation is treated as MORE disruptive than noise -> anti-stable

A second control is also reported: drift when the window is replaced by a genuinely different
one, which bounds the scale of "this is a different signal" and should dwarf both.

-------------------------------------------------------------------------------------------
THREE DESIGN DECISIONS THAT MATTER
-------------------------------------------------------------------------------------------
1. WARP THE PRICE PATH, NOT THE RETURNS. Interpolating a return series smooths it and
   mechanically lowers its variance, so warping returns directly would measure a volatility
   change rather than a deformation. Instead: cumulatively sum to a log-price path, resample
   THAT at the warped rate, then re-difference. The warp then means what it should -- the same
   trajectory traversed at a different rate -- and leaves per-step return scale broadly intact.

2. REVIN IS RUN BOTH WAYS. instance_norm() takes its statistics from the context, and warping
   perturbs those statistics, so part of any drift could be the normalizer rather than the
   tokenizer. Mode "adaptive" recomputes statistics from the warped window (what the deployed
   pipeline does); mode "frozen" reuses the unwarped window's statistics (isolates the
   tokenizer). Both are reported.

3. DRIFT IS MEASURED AT THREE DEPTHS.
       tok    PatchEmbed output       -- the tokenizer alone
       ctx    encoder output Z_ctx    -- after 4 transformer layers
       pred   predictor output z_hat  -- what the decoding head actually reads
   A gap at `tok` is close to guaranteed by the frame property of a filter bank and proves
   little on its own. The question is whether it SURVIVES the trunk. `pred` is the
   decision-relevant depth: cnn-xpatch reads z_hat, so only a gap that persists to `pred` can
   explain the forecast results of sec:dwt-edge.

-------------------------------------------------------------------------------------------
MANY WINDOWS, NOT ONE
-------------------------------------------------------------------------------------------
Every other measurement in this project rests on a single evaluation window, which is its
central caveat (sec:empirical-caveats). Here repetition is free, because nothing is trained:
drift is measured over --windows context windows drawn from across the panel, and reported as
a mean with a standard deviation over windows. A difference smaller than that spread is not a
difference.

    python time_warp_diagnostic.py
    python time_warp_diagnostic.py --windows 128 --rates 0.8,0.9,1.1,1.25

Outputs:
    predictions/time_warp_metrics.csv   one row per (trunk, depth, rate, revin mode)
    predictions/time_warp_stability.png drift ratio against warp magnitude, both trunks
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "predictions"
sys.path.insert(0, str(REPO_ROOT))

from compare_forecast_metrics import load_module, DEVICE  # noqa: E402

TRUNKS = {
    "MV-DWT":     "multivariate/time_oracle_lejepa.py",
    "MV-flatten": "multivariate/time_oracle_lejepa_flatten.py",
}
DEPTHS = ("tok", "ctx", "pred")


# ------------------------------------------------------------------ time warping
def warp_window(x, rate):
    """Resample an (L, F) return window as if its episode unfolded `rate` times faster.

    Returns are integrated to a log-price path, the PATH is resampled by linear interpolation,
    and the result re-differenced. Warping the path rather than the returns is what makes this
    a deformation of the trajectory instead of a smoothing of the increments: interpolating
    returns directly would shrink their variance and confound the measurement with an
    amplitude change (see module docstring, design decision 1).

    The output is cropped or edge-padded back to exactly L rows so that every downstream
    tensor shape is unchanged.

    KNOWN SIDE EFFECT. Traversing the same path in more steps makes each step smaller, so a
    warp also changes per-step return volatility (measured: std falls to ~0.75x of the
    original at rate 1.10, ~0.87x at 0.85). A pure deformation would not do this. The
    "adaptive" RevIN mode largely neutralizes it, since instance_norm() divides each ticker by
    its own context standard deviation -- which is one reason adaptive is the cleaner test of
    deformation stability specifically, and frozen the stricter test of the raw tokenizer.
    Disagreement between the two modes should be read with this in mind.
    """
    L, F = x.shape
    path = np.concatenate([np.zeros((1, F)), np.cumsum(x, axis=0)], axis=0)   # (L+1, F)
    src = np.arange(L + 1)
    n_new = max(2, int(round((L + 1) * rate)))
    dst = np.linspace(0, L, n_new)
    warped_path = np.stack([np.interp(dst, src, path[:, f]) for f in range(F)], axis=1)
    warped = np.diff(warped_path, axis=0)                                     # (n_new-1, F)

    if warped.shape[0] >= L:
        # Keep the MOST RECENT L days: the context's right edge is what the model conditions
        # on most directly, and anchoring there keeps "now" aligned across warp rates.
        return warped[-L:]
    pad = np.repeat(warped[:1], L - warped.shape[0], axis=0)
    return np.concatenate([pad, warped], axis=0)


def warp_window_pinned(x, gamma):
    """A deformation with NO change of window content: both endpoints are pinned.

    warp_window() below changes tempo but also drops or pads days at the window edge, and the
    translation control showed that the edge effect accounts for essentially all of the
    resulting drift (warp/shift ~ 0.95). That design therefore cannot isolate deformation
    sensitivity, which is what sec:scattering actually claims.

    This version reparameterizes time by t(u) = L * u**gamma on u in [0, 1]. Since t(0) = 0
    and t(1) = L, the warped window spans exactly the same days as the original: no content
    enters or leaves. What changes is the LOCAL rate -- gamma > 1 compresses the early part of
    the window and stretches the recent part, gamma < 1 does the reverse. That is a genuine
    displacement field tau with ||grad tau|| controlled by |gamma - 1|, and it is the
    manipulation Equation (23) of the thesis is about.
    """
    L, F = x.shape
    path = np.concatenate([np.zeros((1, F)), np.cumsum(x, axis=0)], axis=0)
    src = np.arange(L + 1)
    u = np.linspace(0.0, 1.0, L + 1)
    t = L * (u ** gamma)                       # t(0)=0, t(1)=L -> endpoints pinned
    wp = np.stack([np.interp(t, src, path[:, f]) for f in range(F)], axis=1)
    return np.diff(wp, axis=0)                 # exactly L increments


def shift_days(rate, L):
    """How many days of window content a warp at `rate` effectively replaces.

    warp_window() resamples the path to round((L+1)*rate) increments and keeps the most recent
    L of them, so at rate>1 the oldest |L - L/rate| days fall out of the window and at rate<1
    the window is edge-padded by the same amount. A warp therefore ALWAYS changes window
    content as well as tempo, and the two effects must be told apart.
    """
    return int(round(abs(L - L / rate)))


def shifted_window(R, s, L, k):
    """Pure TRANSLATION control: the same-length window starting `k` days earlier.

    This is the control the first version of this diagnostic lacked, and it is decisive. A
    warp displaces window content as well as retiming it, so a large warp drift is ambiguous
    between "this representation is deformation-unstable" and "this representation is
    sensitive to which days are in the window at all". Comparing the warp against a
    translation that replaces the SAME number of days separates them:

        warp_drift >> shift_drift   warping is disruptive beyond mere content replacement
        warp_drift ~= shift_drift   the warp result is explained by translation sensitivity,
                                    and says nothing specific about deformations

    Relevant because the scattering construction buys translation invariance and deformation
    stability TOGETHER, whereas this trunk uses absolute positional embeddings and no pooling,
    so it has no mechanism for the former.
    """
    lo = max(0, min(len(R) - L, s - k))
    return R[lo:lo + L]


def matched_noise(x, target_delta, rng):
    """White noise scaled so that ||noise|| equals `target_delta` -- an equal-energy control.

    The point is that the warp and the control displace the INPUT by the same L2 amount, so
    that any difference in how far the REPRESENTATION moves is attributable to the structure
    of the perturbation rather than its size.
    """
    n = rng.standard_normal(x.shape)
    nrm = np.linalg.norm(n)
    return x + n * (target_delta / (nrm + 1e-12)) if nrm > 0 else x


# ------------------------------------------------------------------ trunk evaluation
def load_trunk(tag, relpath):
    to = load_module(f"trunk_{tag}", relpath)
    enc = to.Encoder(to.RETURNS.size(1)).to(DEVICE).eval()
    pred = to.Predictor().to(DEVICE).eval()
    st = torch.load(to.CKPT_PATH, map_location=DEVICE)
    enc.load_state_dict(st["encoder"])
    pred.load_state_dict(st["predictor"])
    return to, enc, pred


@torch.no_grad()
def embed(to, enc, pred, win, stats=None):
    """Run one (L, F) window to all three depths.

    `stats` is (mu, sd) to reuse instead of recomputing -- the "frozen" RevIN mode. The window
    is padded to the full L=N*P length because instance_norm() and PatchEmbed index by patch.
    """
    x = torch.tensor(win, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    full = torch.zeros(1, to.N * to.P, x.size(-1), device=DEVICE)
    full[:, :x.size(1)] = x

    if stats is None:
        xn, mu, sd = to.instance_norm(full)
    else:
        mu, sd = stats
        xn = (full - mu) / sd

    ctx_idx = list(range(to.N_CTX))
    tgt_idx = list(range(to.N_CTX, to.N))
    tok = enc.embed(xn, ctx_idx)
    z_ctx = enc(xn, ctx_idx)
    z_hat = pred(z_ctx, tgt_idx)
    return {"tok": tok, "ctx": z_ctx, "pred": z_hat}, (mu, sd)


def rel_drift(a, b):
    """Relative Frobenius drift, ||b - a|| / ||a||.

    Relative rather than absolute because the two trunks' embeddings differ in overall scale,
    which would otherwise dominate any comparison between them.
    """
    return ((b - a).norm() / (a.norm() + 1e-12)).item()


# ------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", type=int, default=64,
                   help="Context windows sampled across the panel. Repetition is free here "
                        "(no training), so this is the error bar every other measurement in "
                        "the project lacks.")
    p.add_argument("--rates", default="0.85,0.90,0.95,1.05,1.10,1.15",
                   help="Rate warps (edge-changing). 1.0 is the identity, excluded "
                        "automatically. Confounded with translation -- see --gammas.")
    p.add_argument("--gammas", default="0.80,0.90,1.10,1.25",
                   help="PINNED warp exponents t(u)=L*u**gamma. Endpoints fixed, so the "
                        "window spans identical days and no translation confound exists. "
                        "This is the measurement that actually tests deformation stability.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rates = [float(r) for r in args.rates.split(",") if abs(float(r) - 1.0) > 1e-9]
    gammas = [float(g) for g in args.gammas.split(",") if abs(float(g) - 1.0) > 1e-9]
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("TIME-WARP STABILITY DIAGNOSTIC   |   no training, forward passes only")
    print("=" * 78)

    trunks = {}
    for tag, rel in TRUNKS.items():
        to, enc, pred = load_trunk(tag, rel)
        trunks[tag] = (to, enc, pred)
        print(f"loaded {tag:11s} <- {to.CKPT_PATH.name}  (F={to.RETURNS.size(1)})")

    any_to = next(iter(trunks.values()))[0]
    L_ctx = any_to.N_CTX * any_to.P
    R = any_to.RETURNS.numpy()
    starts = rng.choice(np.arange(0, len(R) - L_ctx), size=args.windows, replace=False)
    print(f"\n{args.windows} context windows of {L_ctx} days")
    print(f"  pinned warps (same days, retimed): gamma {gammas}   <- the real test")
    print(f"  rate warps  (edge-changing)      : rate  {rates}")
    print(f"depths: tok (tokenizer) -> ctx (encoder) -> pred (predictor output, what the "
          f"head reads)\n")

    # acc[(tag, mode, depth, rate)] -> list over windows of (warp_drift, noise_drift)
    acc, pacc, other_acc = {}, {}, {}
    for s in starts:
        base = R[s:s + L_ctx]
        other = R[rng.integers(0, len(R) - L_ctx):][:L_ctx]   # "different signal" reference
        for tag, (to, enc, pred) in trunks.items():
            for mode in ("adaptive", "frozen"):
                E0, stats = embed(to, enc, pred, base)
                reuse = stats if mode == "frozen" else None
                Eo, _ = embed(to, enc, pred, other, reuse)
                for d in DEPTHS:
                    other_acc.setdefault((tag, mode, d), []).append(rel_drift(E0[d], Eo[d]))
                # ---- PINNED warps: same days, different local tempo. No translation
                # confound, so the equal-energy noise ratio is interpretable as written.
                for g in gammas:
                    wp = warp_window_pinned(base, g)
                    dg = np.linalg.norm(wp - base)
                    nzg = matched_noise(base, dg, rng)
                    Ep, _ = embed(to, enc, pred, wp, reuse)
                    Eng, _ = embed(to, enc, pred, nzg, reuse)
                    for d in DEPTHS:
                        pacc.setdefault((tag, mode, d, g), []).append(
                            (rel_drift(E0[d], Ep[d]), rel_drift(E0[d], Eng[d])))

                for rate in rates:
                    w = warp_window(base, rate)
                    delta = np.linalg.norm(w - base)
                    nz = matched_noise(base, delta, rng)
                    sh = shifted_window(R, s, L_ctx, shift_days(rate, L_ctx))
                    Ew, _ = embed(to, enc, pred, w, reuse)
                    En, _ = embed(to, enc, pred, nz, reuse)
                    Es, _ = embed(to, enc, pred, sh, reuse)
                    for d in DEPTHS:
                        acc.setdefault((tag, mode, d, rate), []).append(
                            (rel_drift(E0[d], Ew[d]), rel_drift(E0[d], En[d]),
                             rel_drift(E0[d], Es[d])))

    rows = []
    for (tag, mode, d, g), vals in pacc.items():
        warp = np.array([v[0] for v in vals]); noise = np.array([v[1] for v in vals])
        ratio = warp / (noise + 1e-12)
        rows.append({
            "trunk": tag, "revin": mode, "depth": d, "warp_type": "pinned", "param": g,
            "n_windows": len(vals), "shift_days": 0,
            "warp_drift": warp.mean(), "warp_drift_sd": warp.std(ddof=1),
            "noise_drift": noise.mean(), "noise_drift_sd": noise.std(ddof=1),
            "shift_drift": float("nan"), "shift_drift_sd": float("nan"),
            "ratio": ratio.mean(), "ratio_sd": ratio.std(ddof=1),
            "warp_over_shift": float("nan"), "warp_over_shift_sd": float("nan"),
            "other_window_drift": float(np.mean(other_acc[(tag, mode, d)])),
        })
    for (tag, mode, d, rate), vals in acc.items():
        warp = np.array([v[0] for v in vals])
        noise = np.array([v[1] for v in vals])
        shift = np.array([v[2] for v in vals])
        ratio = warp / (noise + 1e-12)
        # The decisive quantity: warp drift against a pure translation replacing the same
        # number of days. ~1 means the warp result is just translation sensitivity.
        vs_shift = warp / (shift + 1e-12)
        rows.append({
            "trunk": tag, "revin": mode, "depth": d, "warp_type": "rate", "param": rate,
            "n_windows": len(vals), "shift_days": shift_days(rate, L_ctx),
            "warp_drift": warp.mean(), "warp_drift_sd": warp.std(ddof=1),
            "noise_drift": noise.mean(), "noise_drift_sd": noise.std(ddof=1),
            "shift_drift": shift.mean(), "shift_drift_sd": shift.std(ddof=1),
            "ratio": ratio.mean(), "ratio_sd": ratio.std(ddof=1),
            "warp_over_shift": vs_shift.mean(), "warp_over_shift_sd": vs_shift.std(ddof=1),
            "other_window_drift": float(np.mean(other_acc[(tag, mode, d)])),
        })

    out_csv = Path(args.out) if args.out else OUT_DIR / "time_warp_metrics.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------------------------ report
    for mode in ("adaptive", "frozen"):
        print(f"\n{'=' * 78}\nPINNED WARPS (same days, retimed) -- RevIN {mode}\n{'=' * 78}")
        print("  ratio = drift(deformation) / drift(equal-energy noise).")
        print("  < 1 => deformation-stable.  This is the measurement that tests sec:scattering.")
        for d in DEPTHS:
            print(f"\n  depth = {d}")
            print(f"    {'gamma':>6}  {'MV-DWT ratio':>20}  {'MV-flatten ratio':>20}   verdict")
            for g in gammas:
                q = {t: next(r for r in rows if r["trunk"] == t and r["revin"] == mode
                             and r["depth"] == d and r["warp_type"] == "pinned"
                             and r["param"] == g) for t in ("MV-DWT", "MV-flatten")}
                r1, r2 = q["MV-DWT"], q["MV-flatten"]
                gap = r2["ratio"] - r1["ratio"]
                pooled = np.hypot(r1["ratio_sd"], r2["ratio_sd"]) / np.sqrt(r1["n_windows"])
                verdict = ("DWT more stable" if gap > 2 * pooled else
                           "flatten more stable" if gap < -2 * pooled else
                           "indistinguishable")
                print(f"    {g:>6.2f}  {r1['ratio']:>12.3f} +-{r1['ratio_sd']:<6.3f}"
                      f"  {r2['ratio']:>12.3f} +-{r2['ratio_sd']:<6.3f}   {verdict}")

    for mode in ("adaptive", "frozen"):
        print(f"\n{'=' * 78}\nRATE WARPS (edge-changing; confounded) -- RevIN {mode}\n{'=' * 78}")
        for d in DEPTHS:
            print(f"\n  depth = {d}")
            print(f"    {'rate':>6}  {'MV-DWT ratio':>20}  {'MV-flatten ratio':>20}   verdict")
            for rate in rates:
                r1 = next(r for r in rows if r["trunk"] == "MV-DWT" and r["revin"] == mode
                          and r["depth"] == d and r["warp_type"] == "rate" and r["param"] == rate)
                r2 = next(r for r in rows if r["trunk"] == "MV-flatten" and r["revin"] == mode
                          and r["depth"] == d and r["warp_type"] == "rate" and r["param"] == rate)
                gap = r2["ratio"] - r1["ratio"]
                pooled = np.hypot(r1["ratio_sd"], r2["ratio_sd"]) / np.sqrt(r1["n_windows"])
                verdict = ("DWT more stable" if gap > 2 * pooled else
                           "flatten more stable" if gap < -2 * pooled else
                           "indistinguishable")
                print(f"    {rate:>6.2f}  {r1['ratio']:>12.3f} +-{r1['ratio_sd']:<6.3f}"
                      f"  {r2['ratio']:>12.3f} +-{r2['ratio_sd']:<6.3f}   {verdict}")
            o1 = next(r for r in rows if r["trunk"] == "MV-DWT" and r["revin"] == mode
                      and r["depth"] == d and r["warp_type"] == "rate")["other_window_drift"]
            o2 = next(r for r in rows if r["trunk"] == "MV-flatten" and r["revin"] == mode
                      and r["depth"] == d and r["warp_type"] == "rate")["other_window_drift"]
            print(f"    reference -- drift to a DIFFERENT window: "
                  f"DWT {o1:.3f}, flatten {o2:.3f}")
            print(f"    warp / pure-translation-of-same-content "
                  f"(~1.0 => warp adds nothing beyond shifting):")
            for rate in rates:
                r1 = next(r for r in rows if r["trunk"] == "MV-DWT" and r["revin"] == mode
                          and r["depth"] == d and r["warp_type"] == "rate" and r["param"] == rate)
                r2 = next(r for r in rows if r["trunk"] == "MV-flatten" and r["revin"] == mode
                          and r["depth"] == d and r["warp_type"] == "rate" and r["param"] == rate)
                print(f"      rate {rate:.2f} ({r1['shift_days']:>3d}d shifted): "
                      f"DWT {r1['warp_over_shift']:.3f}, flatten {r2['warp_over_shift']:.3f}")

    # ------------------------------------------------------------------ plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, mode in enumerate(("adaptive", "frozen")):
        for j, d in enumerate(DEPTHS):
            ax = axes[i, j]
            for tag, color in (("MV-DWT", "#2b6cb0"), ("MV-flatten", "#c05621")):
                sel = sorted((r for r in rows if r["trunk"] == tag and r["revin"] == mode
                              and r["depth"] == d and r["warp_type"] == "pinned"),
                             key=lambda r: r["param"])
                xs = [r["param"] for r in sel]
                ys = np.array([r["ratio"] for r in sel])
                es = np.array([r["ratio_sd"] / np.sqrt(r["n_windows"]) for r in sel])
                ax.plot(xs, ys, "o-", color=color, label=tag)
                ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.18)
            ax.axhline(1.0, color="0.4", ls="--", lw=1)
            ax.set_title(f"{d}  |  RevIN {mode}", fontsize=10)
            ax.set_xlabel("pinned warp exponent $\\gamma$")
            if j == 0:
                ax.set_ylabel("drift ratio\n(warp / equal-energy noise)")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Time-warp stability: below the dashed line = deformation moves the "
                 "representation less than equal-energy noise\n"
                 f"({args.windows} windows; band is standard error over windows)",
                 fontsize=11)
    fig.tight_layout()
    png = OUT_DIR / "time_warp_stability.png"
    fig.savefig(png, dpi=150)
    print(f"\nwrote {out_csv}")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
