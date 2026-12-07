"""
Forecast evaluation beyond MSE.

Motivation: on a near-unpredictable target like daily returns, squared error is minimized by
predicting the conditional mean, which is close to flat. A model that forecasts almost nothing
therefore scores well -- the VAR baseline in this project draws a nearly horizontal line
through the middle of the data and still beats several models on MSE. Squared error is not
"wrong" for this (if returns are a martingale, the flat forecast really is optimal), but it
answers only one question: how close is the prediction, pointwise? It says nothing about
whether the model reproduced the *behaviour* of a return series, or whether it moved at the
right times.

The panel below separates three axes that MSE conflates:

  1. POINTWISE ACCURACY   -- mse, mae, theil_u.  How close, day by day.
  2. AMPLITUDE / SHAPE    -- vol_ratio, wasserstein, ks.  Does the forecast look like a
                             return series at all, or is it a flat line?
  3. TIMING / CO-MOVEMENT -- corr, directional_accuracy.  Does it move when the truth moves?

A flat forecast scores: good on (1), terrible on (2), zero on (3).
A confident but mistimed forecast scores: poor on (1), good on (2), zero on (3).
Only a genuinely informative forecast scores well on all three.

The Theil decomposition (theil_bias/var/cov) is the most directly diagnostic entry: it splits
MSE itself into the part caused by a wrong average level, the part caused by wrong amplitude,
and the part caused by wrong timing, as exact proportions summing to one.

CAVEAT worth keeping in mind when reading axis (2): distributional realism is not accuracy.
A forecast of correctly-scaled random noise matches the return distribution perfectly while
being worthless. High vol_ratio and low wasserstein are necessary for a forecast to be
interesting, not sufficient for it to be good -- they must be read alongside axis (3).
"""
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def theil_decomposition(actual, pred):
    """Split MSE into interpretable proportions (Theil, 1961).

        MSE = (P̄ - Ā)^2  +  (σ_P - σ_A)^2  +  2(1 - ρ)σ_P σ_A
              ^ bias        ^ variance        ^ covariance

    The three terms are exact and sum to MSE (population variances, ddof=0), so dividing by
    MSE gives proportions summing to 1:

      bias fraction       -- error from forecasting the wrong average level.
      variance fraction   -- error from forecasting the wrong amount of movement. A flat
                             forecast puts essentially ALL of its error here: σ_P = 0, so the
                             term becomes σ_A^2, the entire variance of the target.
      covariance fraction -- error from moving at the wrong times. This is the benign one:
                             for an unforecastable series the ideal is bias ≈ 0, variance ≈ 0
                             and covariance ≈ 1, i.e. all remaining error is irreducible.

    Returns (bias_frac, var_frac, cov_frac).
    """
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    mse = float(np.mean((actual - pred) ** 2))
    if mse == 0:
        return 0.0, 0.0, 0.0
    sa, sp = actual.std(ddof=0), pred.std(ddof=0)
    if sa == 0 or sp == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(actual, pred)[0, 1])
    bias = (pred.mean() - actual.mean()) ** 2
    var = (sp - sa) ** 2
    cov = 2 * (1 - rho) * sp * sa
    return float(bias / mse), float(var / mse), float(cov / mse)


def directional_accuracy(actual, pred):
    """Fraction of days on which the forecast gets the SIGN of the return right, in percent.

    The standard financial-forecasting criterion, and one that a flat forecast cannot game:
    a constant prediction is committed to a single sign and scores roughly the base rate of
    that sign in the target (typically near 50%). Days where the actual return is exactly
    zero are excluded."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(100.0 * np.mean(np.sign(pred[mask]) == np.sign(actual[mask])))


def compute_metrics(actual, pred, naive):
    """Full panel. `naive` is the scalar last-value baseline used elsewhere in this project."""
    actual = np.asarray(actual, float)
    pred = np.asarray(pred, float)
    naive_arr = np.full_like(actual, float(naive))

    mse = float(np.mean((actual - pred) ** 2))
    naive_mse = float(np.mean((actual - naive_arr) ** 2))
    sa, sp = actual.std(ddof=0), pred.std(ddof=0)
    bias_f, var_f, cov_f = theil_decomposition(actual, pred)

    return {
        # --- axis 1: pointwise accuracy ---
        "mse": mse,
        "mae": float(np.mean(np.abs(actual - pred))),
        # Theil's U2: RMSE relative to the naive forecast. <1 beats naive, >1 loses to it.
        "theil_u": float(np.sqrt(mse / naive_mse)) if naive_mse > 0 else float("nan"),
        # --- axis 2: amplitude / distributional realism ---
        # 1.0 = forecast fluctuates as much as the truth; →0 = flat line.
        "vol_ratio": float(sp / sa) if sa > 0 else float("nan"),
        # Earth-mover distance between the two sets of values, ignoring their time order:
        # purely "do these look like draws from the same distribution".
        "wasserstein": float(wasserstein_distance(actual, pred)),
        # Kolmogorov-Smirnov statistic, same idea, max gap between empirical CDFs.
        "ks": float(ks_2samp(actual, pred).statistic),
        # --- axis 3: timing / co-movement ---
        "corr": float(np.corrcoef(actual, pred)[0, 1]) if sa > 0 and sp > 0 else float("nan"),
        "dir_acc": directional_accuracy(actual, pred),
        # --- MSE decomposition (proportions, sum to 1) ---
        "theil_bias": bias_f,
        "theil_var": var_f,
        "theil_cov": cov_f,
    }


HEADER = ("mse", "mae", "theil_u", "vol_ratio", "wasserstein", "ks", "corr", "dir_acc",
          "theil_bias", "theil_var", "theil_cov")


def format_metrics(m, label=""):
    """One-line human-readable summary, grouped by axis."""
    return (
        f"{label}\n"
        f"  accuracy     MSE={m['mse']:.6f}  MAE={m['mae']:.6f}  TheilU={m['theil_u']:.3f}"
        f" {'(beats naive)' if m['theil_u'] < 1 else '(loses to naive)'}\n"
        f"  amplitude    vol_ratio={m['vol_ratio']:.3f}  wasserstein={m['wasserstein']:.6f}"
        f"  KS={m['ks']:.3f}\n"
        f"  timing       corr={m['corr']:+.3f}  directional_acc={m['dir_acc']:.1f}%\n"
        f"  MSE split    bias={m['theil_bias']:.1%}  variance={m['theil_var']:.1%}"
        f"  covariance={m['theil_cov']:.1%}"
    )


if __name__ == "__main__":
    # Sanity checks on synthetic cases, including the exactness of the Theil identity.
    rng = np.random.default_rng(0)
    actual = rng.normal(0, 0.02, 128)

    flat = np.full(128, actual.mean())                       # predicts the mean: no movement
    noisy = rng.normal(0, 0.02, 128)                          # right scale, random timing
    good = 0.7 * actual + rng.normal(0, 0.008, 128)           # genuinely informative

    for name, pred in [("flat (predicts the mean)", flat),
                        ("right amplitude, random timing", noisy),
                        ("genuinely informative", good)]:
        m = compute_metrics(actual, pred, naive=actual[0])
        print(format_metrics(m, f"--- {name} ---"))
        s = m["theil_bias"] + m["theil_var"] + m["theil_cov"]
        assert abs(s - 1.0) < 1e-9, f"Theil proportions must sum to 1, got {s}"
        print()
    print("Theil identity verified on all cases (proportions sum to 1).")
