
"""
Minimal JEPA for univariate time-series forecasting -- AAPL only -- augmented with ideas
from Balestriero & LeCun's "LeJEPA: Provable and Scalable Self-Supervised Learning Without
the Heuristics" (2025, arXiv:2511.08544): an isotropic-Gaussian regularizer (SIGReg)
combined with the standard JEPA prediction loss via a single trade-off hyperparameter, in
place of hand-tuned anti-collapse heuristics.

Same scaffold as time_oracle_univariate.py (patch embedding, dual EMA encoders, predictor
cross-attention, stop-gradient, two-stage training) -- this file does NOT modify
time_oracle.py, time_oracle_univariate.py, or time_oracle_forecast.py. It is a third,
parallel variant with its own checkpoint (logs/output_model/time_oracle_lejepa.pt) and its
own downstream forecasting script, time_oracle_lejepa_forecast.py (mirrors
time_oracle_forecast.py, just pointed at this module).

    x[0:N_CTX*P] ──patchify──> context encoder f_θ  ──┐
                                                       ├─> predictor g_φ ─> ẑ  ≈  sg(f̄(x))[future]
    x[0:L]       ──patchify──> target  encoder f_θ̄ ──┘                          (EMA weights, no grad)

What's added on top of the plain univariate JEPA:
  - SIGReg (Sketched Isotropic Gaussian Regularization): a sliced characteristic-function
    goodness-of-fit test (Epps-Pulley) that pushes the online encoder's context embeddings
    towards a standard isotropic Gaussian along random projection directions. Per the
    paper's Theorem 1 (isotropic Gaussian optimality for linear/nonlinear probes), this is
    the embedding distribution that minimizes worst-case downstream-probe risk. Unlike this
    project's earlier VICReg-style anti-collapse terms (time_oracle.py's
    vicreg_variance_loss/vicreg_covariance_loss), which only match the first two moments,
    SIGReg matches the full distributional shape and has provably bounded gradients
    regardless of the input distribution (paper's Theorem 4) -- see sigreg_loss() below.
  - The combined LeJEPA loss: (1 - λ) * JEPA prediction loss + λ * SIGReg, a single
    trade-off hyperparameter in place of separately-tuned regularizer weights.

Stage 1: learn by predicting FUTURE EMBEDDINGS while regularizing the online encoder's
         context embeddings towards an isotropic Gaussian (no value-space reconstruction).
Stage 2: freeze the trunk, attach a linear de-embedding decoder, forecast AAPL's real
         returns (sanity check). The trunk is also checkpointed here for
         time_oracle_lejepa_forecast.py, matching the other variants' pattern.
"""
import copy
from pathlib import Path

import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from tqdm import trange

torch.manual_seed(0)

# ---------------------------------------------------------------- data
DATA_CSV = Path(__file__).resolve().parent.parent / "returns_1260x180.csv"
CKPT_PATH = Path(__file__).resolve().parent.parent / "logs" / "output_model" / "time_oracle_lejepa.pt"
TICKER = "AAPL"

_df = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
_df = _df[[TICKER]]                                        # keep only AAPL, stays a DataFrame (2D)
RETURNS = torch.tensor(_df.values, dtype=torch.float32)    # (T_total, 1)
TICKERS = _df.columns.tolist()                              # ["AAPL"]
T_TOTAL, NUM_FEATURES = RETURNS.shape                        # NUM_FEATURES = 1

# ---------------------------------------------------------------- config (matches
# time_oracle.py / time_oracle_univariate.py exactly -- P=16, 128-day horizon -- so this
# stays a controlled comparison: any difference vs. those two is attributable to the
# SIGReg/LeJEPA loss, not a confound from also changing the windowing.)
L, P = 512, 16
N = L // P                 # 32 tokens
N_CTX = 24                 # context tokens -> 384 days of history
N_TGT = N - N_CTX          # 8 target tokens -> horizon of 128 days
D, D_PRED = 128, 64        # encoder width vs. deliberately narrower predictor
BATCH = 64

TEST_DAYS = N_TGT * P      # held-out tail: exactly one eval window's target horizon

CTX_IDX = torch.arange(N_CTX)
TGT_IDX = torch.arange(N_CTX, N)

assert T_TOTAL >= L + TEST_DAYS, (
    f"only {T_TOTAL} days of data, need at least {L + TEST_DAYS} "
    f"({L} for one window + {TEST_DAYS} held out for testing)"
)

# ---------------------------------------------------------------- LeJEPA hyperparameters
# SIGReg config follows the paper's own ablation-backed defaults (Table 1a: negligible
# sensitivity to integration domain/quadrature points, so no reason to deviate): 17
# quadrature points over [-5, 5], Gaussian-weighted trapezoidal integration of the
# Epps-Pulley characteristic-function statistic. num_slices=64 is a scaled-down version of
# the paper's guidance that O(K) directions suffice (thm. 5) for our much smaller K=D=128
# embedding dimension and dataset -- an untuned first guess, like this project's other
# regularizer weights (see time_oracle.py's VICREG_VAR_WEIGHT/VICREG_COV_WEIGHT comments).
SIGREG_NUM_SLICES = 64
SIGREG_T_RANGE = 5.0
SIGREG_T_POINTS = 17

# LEJEPA_LAMBDA: single trade-off hyperparameter between the JEPA prediction loss and
# SIGReg, per (LeJEPA) = (1-λ)·pred_loss + λ·SIGReg. 0.05 is the paper's own recommended
# robust default (Section 6.1: "leading us to recommend λ=0.05 as a robust default"),
# carried over as a starting point -- it was tuned on vision multi-crop SSL, not this
# task/dataset, so treat it as a first guess subject to retuning here.
LEJEPA_LAMBDA = 0.05


def sample_batch(batch=BATCH):
    """Same leak-free sampler as time_oracle.py/time_oracle_univariate.py -- see those
    files for the full explanation."""
    max_start = T_TOTAL - TEST_DAYS - L
    starts = torch.randint(0, max_start + 1, (batch,))
    return torch.stack([RETURNS[s:s + L] for s in starts])   # (B, L, 1)


def instance_norm(x):
    """RevIN-style, computed on the CONTEXT ONLY so no future statistics leak in."""
    ctx = x[:, :N_CTX * P]
    mu = ctx.mean(1, keepdim=True)
    sd = ctx.std(1, keepdim=True) + 1e-5
    return (x - mu) / sd, mu, sd


def sigreg_loss(z, num_slices=SIGREG_NUM_SLICES, t_range=SIGREG_T_RANGE, t_points=SIGREG_T_POINTS):
    """Sketched Isotropic Gaussian Regularization (SIGReg), Balestriero & LeCun 2025.

    Sketches the multivariate two-sample problem "does z follow a standard isotropic
    Gaussian?" into `num_slices` univariate tests along random unit directions (justified
    by a directional Cramer-Wold argument -- matching on every 1D projection implies
    matching the full joint distribution). Each univariate test is the Epps-Pulley
    characteristic-function statistic: compare the empirical characteristic function of the
    projected samples against N(0,1)'s target exp(-t^2/2), Gaussian-weighted and
    trapezoidal-integrated over `t_points` points in [-t_range, t_range]. Averaging
    (not maxing) over directions keeps gradients dense across all of them.

    Unlike moment-matching regularizers (e.g. VICReg's separate variance/covariance
    penalties), this is a single term that matches the full 1D marginal shape -- not just
    its first two moments -- and has bounded gradients/curvature regardless of the input
    distribution (the paper's Theorem 4), so it does not blow up on outlier batches the way
    higher-moment penalties can.

    z: (n_samples, D) -- rows are samples (e.g. flattened (batch*tokens, D) embeddings).
    Returns a scalar; 0 for a perfect isotropic Gaussian, growing for collapsed/anisotropic/
    non-Gaussian embeddings (see the module-level sanity check in the file's __main__ diagnostics).
    """
    d = z.size(1)
    A = torch.randn(d, num_slices, device=z.device)
    A = A / A.norm(p=2, dim=0, keepdim=True)                  # unit-norm projection directions
    t = torch.linspace(-t_range, t_range, t_points, device=z.device)
    target_cf = torch.exp(-0.5 * t ** 2)                      # N(0,1) characteristic function (real)
    proj = z @ A                                              # (n_samples, num_slices)
    phase = proj.unsqueeze(-1) * t                            # (n_samples, num_slices, t_points)
    ecf = torch.exp(1j * phase).mean(0)                       # (num_slices, t_points) empirical CF
    err = (ecf - target_cf).abs().square() * target_cf        # Gaussian-weighted squared error
    per_slice = torch.trapz(err, t, dim=-1) * z.size(0)       # Epps-Pulley statistic, per direction
    return per_slice.mean()                                   # SIGReg: mean (not max) over directions


def effective_rank(z):
    """Roy & Vetterli's entropy-based effective rank of z's covariance (borrowed from
    time_oracle.py): exp(entropy of the normalized eigenvalue spectrum). ~1 means every
    sample lands on the same direction (full dimensional collapse); ~D means the embedding
    is using its full nominal capacity. Diagnostic only -- not part of the training loss."""
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / zc.size(0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return (-(p * p.log()).sum()).exp().item()


# ---------------------------------------------------------------- modules
class PatchEmbed(nn.Module):
    """Flatten + Linear tokenizer (same as time_oracle_univariate.py -- with num_features=1
    there's no cross-ticker mixing to preserve across a decomposition/projection split,
    so a DWT/CNN tokenizer wouldn't buy anything here)."""
    def __init__(self, num_features):
        super().__init__()
        self.proj = nn.Linear(P * num_features, D)
        self.pos = nn.Parameter(torch.randn(N, D) * 0.02)

    def forward(self, x, idx):                       # x (B, L, 1) -> (B, len(idx), D)
        patches = x.reshape(x.size(0), N, P * x.size(-1))[:, idx]   # tokens are DROPPED, not zero-masked
        return self.proj(patches) + self.pos[idx]


class Encoder(nn.Module):
    """Deep + wide. Bidirectional self-attention over whatever tokens it is handed."""
    def __init__(self, num_features, layers=4, heads=4):
        super().__init__()
        self.embed = PatchEmbed(num_features)
        layer = nn.TransformerEncoderLayer(D, heads, 4 * D, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)

    def forward(self, x, idx):
        return self.norm(self.blocks(self.embed(x, idx)))


class Predictor(nn.Module):
    """Shallow + narrow world model. Cross-attends from positional queries into context."""
    def __init__(self, layers=2, heads=4):
        super().__init__()
        self.into = nn.Linear(D, D_PRED)
        self.outof = nn.Linear(D_PRED, D)
        self.mask_tok = nn.Parameter(torch.randn(D_PRED) * 0.02)
        self.pos = nn.Parameter(torch.randn(N, D_PRED) * 0.02)
        layer = nn.TransformerDecoderLayer(D_PRED, heads, 4 * D_PRED, dropout=0.0,
                                            batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)

    def forward(self, z_ctx, tgt_idx):
        memory = self.into(z_ctx)
        q = (self.mask_tok + self.pos[tgt_idx]).unsqueeze(0).expand(memory.size(0), -1, -1)
        return self.outof(self.dec(q, memory))       # (B, len(tgt_idx), D)


class Head(nn.Module):
    """Decoder: per-token de-embedding back to a patch of raw AAPL returns."""
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.fc = nn.Linear(D, P * num_features)

    def forward(self, z):                             # (B, N_TGT, D) -> (B, N_TGT * P, 1)
        return self.fc(z).reshape(z.size(0), N_TGT * P, self.num_features)


if __name__ == "__main__":
    # ------------------------------------------------------------ stage 1: JEPA + SIGReg pretraining
    online, predictor = Encoder(NUM_FEATURES), Predictor()
    target = copy.deepcopy(online).requires_grad_(False)

    opt = torch.optim.AdamW(list(online.parameters()) + list(predictor.parameters()), lr=3e-4)

    @torch.no_grad()
    def ema_update(tau):
        for p_o, p_t in zip(online.parameters(), target.parameters()):
            p_t.mul_(tau).add_(p_o.detach(), alpha=1 - tau)

    STAGE1_STEPS = 1800        # was 1000 (matching time_oracle_univariate.py's budget);
                                # bumped to match multivariate/time_oracle_lejepa.py's budget

    print(f"stage 1 — LeJEPA: predicting embeddings + SIGReg isotropic-Gaussian "
          f"regularization (univariate, {TICKER} only, λ={LEJEPA_LAMBDA})  "
          f"({T_TOTAL} days, {T_TOTAL - L + 1} unique windows)")
    pbar = trange(STAGE1_STEPS, desc="stage 1 (lejepa)")
    for step in pbar:
        xn, _, _ = instance_norm(sample_batch())

        z_ctx = online(xn, CTX_IDX)                                  # sees only the past
        with torch.no_grad():
            z_tgt = target(xn, torch.arange(N))[:, N_CTX:]           # sees the full window
            z_tgt = F.layer_norm(z_tgt, (D,))                        # kills the trivial scale solution

        loss_pred = F.smooth_l1_loss(predictor(z_ctx, TGT_IDX), z_tgt)
        loss_sigreg = sigreg_loss(z_ctx.reshape(-1, D))               # pushes z_ctx towards N(0, I)
        loss = (1 - LEJEPA_LAMBDA) * loss_pred + LEJEPA_LAMBDA * loss_sigreg

        opt.zero_grad(); loss.backward(); opt.step()
        ema_update(tau=0.996 + 0.004 * step / STAGE1_STEPS)          # 0.996 -> 1.0

        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if step % 150 == 0:
            collapse = z_tgt.std(0).mean().item()   # ~0 would mean representation collapse
            erank = effective_rank(z_ctx.reshape(-1, D).detach())    # ~1 would mean dimensional collapse
            pbar.write(f"  step {step:4d}  loss {loss.item():.4f} "
                       f"(pred {loss_pred.item():.4f}  sigreg {loss_sigreg.item():.4f})"
                       f"  target std {collapse:.3f}  effective rank {erank:.1f}/{D}")

    # ------------------------------------------------------------ stage 2: attach a decoder
    print("stage 2 — decoding latents into returns (trunk frozen)")
    online.requires_grad_(False); predictor.requires_grad_(False)
    head = Head(NUM_FEATURES)
    opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3)

    pbar = trange(600, desc="stage 2 (lejepa)")
    for step in pbar:
        x = sample_batch(); xn, mu, sd = instance_norm(x)
        with torch.no_grad():
            z_hat = predictor(online(xn, CTX_IDX), TGT_IDX)          # rollout happens in LATENT space
        y_hat = head(z_hat) * sd + mu                                # ...and is decoded exactly once
        loss = F.mse_loss(y_hat, x[:, N_CTX * P:])
        opt2.zero_grad(); loss.backward(); opt2.step()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if step % 150 == 0:
            pbar.write(f"  step {step:4d}  forecast MSE {loss.item():.4f}")

    # ------------------------------------------------------------ sanity check
    with torch.no_grad():
        x = sample_batch(512); xn, mu, sd = instance_norm(x)
        y = x[:, N_CTX * P:]
        y_hat = head(predictor(online(xn, CTX_IDX), TGT_IDX)) * sd + mu
        naive = x[:, N_CTX * P - 1:N_CTX * P].expand_as(y)           # last-value baseline
        print(f"\nheld-out  LeJEPA-univariate MSE {F.mse_loss(y_hat, y):.4f}"
              f"   |   naive last-value MSE {F.mse_loss(naive, y):.4f}")
        print(f"(note: these windows are freshly sampled from the same TRAINING-eligible range\n"
              f" (sample_batch() excludes the last {TEST_DAYS} days), so this checks generalization\n"
              f" across random crops, not the reserved test tail. The genuine holdout -- the last\n"
              f" {TEST_DAYS} days, never seen as a target during training -- is evaluated separately\n"
              f" by time_oracle_lejepa_forecast.py.)")

    # ------------------------------------------------------------ checkpoint (for time_oracle_lejepa_forecast.py)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder": online.state_dict(),
        "predictor": predictor.state_dict(),
        "tickers": TICKERS,
        "num_features": NUM_FEATURES,
    }, CKPT_PATH)
    print(f"\nsaved encoder + predictor checkpoint to {CKPT_PATH}")
