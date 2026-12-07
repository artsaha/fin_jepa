
"""
Tokenizer comparison arm for multivariate/time_oracle_lejepa.py: identical scaffold (SIGReg/LeJEPA
loss, dual EMA encoders, predictor cross-attention, stop-gradient, two-stage training, all
hyperparameters) but with the DWT tokenizer's PatchEmbed swapped for the plain flatten+Linear
tokenizer univariate/time_oracle_univariate.py uses -- see predictions/tokenizer_DWT_need.txt
for the question this file exists to answer: is MV-JEPA's edge over UV-JEPA coming from the
DWT decomposition itself, or just from the cross-ticker mixing that both tokenizers perform
(DWT's proj: Linear(num_features*coeff_len*2, D); this file's proj: Linear(num_features*P, D)
-- both linearly mix every ticker's raw patch into D at once, so cross-ticker mixing survives
the swap intact and only the DWT decomposition is removed)?

This file does NOT modify time_oracle_lejepa.py -- it is a fourth, parallel variant with its
own checkpoint (logs/output_model/time_oracle_lejepa_multivariate_flatten.pt) and its own
downstream forecasting script, time_oracle_lejepa_forecast_perpatch_flatten.py.

    x[0:N_CTX*P] ──patchify──> context encoder f_θ  ──┐
                                                       ├─> predictor g_φ ─> ẑ  ≈  sg(f̄(x))[future]
    x[0:L]       ──patchify──> target  encoder f_θ̄ ──┘                          (EMA weights, no grad)

Stage 1: learn by predicting FUTURE EMBEDDINGS while regularizing the online encoder's
         context embeddings towards an isotropic Gaussian (no value-space reconstruction).
Stage 2: freeze the trunk, attach a linear de-embedding decoder, forecast real returns for
         every ticker jointly (sanity check). The trunk is also checkpointed here for
         time_oracle_lejepa_forecast_perpatch_flatten.py.
"""
import copy
from pathlib import Path

import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from tqdm import trange

torch.manual_seed(0)

# ---------------------------------------------------------------- data
DATA_CSV = Path(__file__).resolve().parent.parent / "returns_1260x180.csv"
CKPT_PATH = Path(__file__).resolve().parent.parent / "logs" / "output_model" / "time_oracle_lejepa_multivariate_flatten.pt"

_df = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
RETURNS = torch.tensor(_df.values, dtype=torch.float32)   # (T_total, num_features)
TICKERS = _df.columns.tolist()
T_TOTAL, NUM_FEATURES = RETURNS.shape

# ---------------------------------------------------------------- config (matches
# time_oracle_lejepa.py exactly -- P=16, 128-day horizon, 1800 stage-1 steps -- so this stays
# a controlled comparison: any difference vs. that file is attributable to the tokenizer, not
# a windowing/budget confound.)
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
# Same defaults as time_oracle_lejepa.py -- unchanged, so SIGReg contributes identically in
# both arms of the comparison.
SIGREG_NUM_SLICES = 64
SIGREG_T_RANGE = 5.0
SIGREG_T_POINTS = 17
LEJEPA_LAMBDA = 0.05

STAGE2_TARGET_ABS = False


def sample_batch(batch=BATCH):
    """Random contiguous L-day windows, restricted to end before the held-out TEST_DAYS
    at the tail -- see time_oracle.py for the full explanation."""
    max_start = T_TOTAL - TEST_DAYS - L
    starts = torch.randint(0, max_start + 1, (batch,))
    return torch.stack([RETURNS[s:s + L] for s in starts])   # (B, L, num_features)


def instance_norm(x):
    """RevIN-style, per ticker, computed on the CONTEXT ONLY so no future statistics leak in."""
    ctx = x[:, :N_CTX * P]
    mu = ctx.mean(1, keepdim=True)
    sd = ctx.std(1, keepdim=True) + 1e-5
    return (x - mu) / sd, mu, sd


def sigreg_loss(z, num_slices=SIGREG_NUM_SLICES, t_range=SIGREG_T_RANGE, t_points=SIGREG_T_POINTS):
    """Sketched Isotropic Gaussian Regularization (SIGReg), Balestriero & LeCun 2025.
    See univariate/time_oracle_lejepa.py for the full docstring/derivation -- identical
    implementation, just called on this file's (larger, 180-ticker-derived) embeddings.

    z: (n_samples, D) -- rows are samples (e.g. flattened (batch*tokens, D) embeddings).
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
    """Roy & Vetterli's entropy-based effective rank of z's covariance. ~1 means every sample
    lands on the same direction (full dimensional collapse); ~D means the embedding is using
    its full nominal capacity. Diagnostic only -- not part of the loss."""
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / zc.size(0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return (-(p * p.log()).sum()).exp().item()


# ---------------------------------------------------------------- modules (identical to
# time_oracle_lejepa.py except PatchEmbed)
class PatchEmbed(nn.Module):
    """Flatten + Linear tokenizer (no DWT decomposition at all). Each patch's
    P*num_features raw values are flattened and linearly projected to D in one shot -- this
    Linear still mixes every ticker together (num_features*P -> D), so cross-ticker mixing is
    preserved; only the DWT approx/detail decomposition ahead of it is removed. Mirrors
    univariate/time_oracle_univariate.py's PatchEmbed exactly, just with num_features=180
    instead of 1."""
    def __init__(self, num_features):
        super().__init__()
        self.proj = nn.Linear(P * num_features, D)
        self.pos = nn.Parameter(torch.randn(N, D) * 0.02)

    def forward(self, x, idx):                       # x (B, L, num_features) -> (B, len(idx), D)
        patches = x.reshape(x.size(0), N, P * x.size(-1))[:, idx]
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
    """Decoder: per-token de-embedding back to a patch of raw returns, all tickers at once."""
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.fc = nn.Linear(D, P * num_features)

    def forward(self, z):                             # (B, N_TGT, D) -> (B, N_TGT * P, F)
        return self.fc(z).reshape(z.size(0), N_TGT * P, self.num_features)


if __name__ == "__main__":
    # ------------------------------------------------------------ stage 1: JEPA + SIGReg pretraining
    online, predictor = Encoder(NUM_FEATURES), Predictor()
    target = copy.deepcopy(online).requires_grad_(False)

    JEPA_WEIGHT_DECAY = 0.01
    opt = torch.optim.AdamW(list(online.parameters()) + list(predictor.parameters()), lr=3e-4,
                             weight_decay=JEPA_WEIGHT_DECAY)

    @torch.no_grad()
    def ema_update(tau):
        for p_o, p_t in zip(online.parameters(), target.parameters()):
            p_t.mul_(tau).add_(p_o.detach(), alpha=1 - tau)

    STAGE1_STEPS = 1800        # matches time_oracle_lejepa.py's budget for a controlled comparison

    print(f"stage 1 — LeJEPA (flatten tokenizer arm): predicting embeddings + SIGReg "
          f"isotropic-Gaussian regularization ({NUM_FEATURES} tickers, λ={LEJEPA_LAMBDA})  "
          f"({T_TOTAL} days, {T_TOTAL - L + 1} unique windows)")
    pbar = trange(STAGE1_STEPS, desc="stage 1 (lejepa-multivariate-flatten)")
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

    pbar = trange(600, desc="stage 2 (lejepa-multivariate-flatten)")
    for step in pbar:
        x = sample_batch(); xn, mu, sd = instance_norm(x)
        with torch.no_grad():
            z_hat = predictor(online(xn, CTX_IDX), TGT_IDX)          # rollout happens in LATENT space
        y_hat = head(z_hat) * sd + mu                                # ...and is decoded exactly once
        y_target = x[:, N_CTX * P:].abs() if STAGE2_TARGET_ABS else x[:, N_CTX * P:]
        loss = F.mse_loss(y_hat, y_target)
        opt2.zero_grad(); loss.backward(); opt2.step()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if step % 150 == 0:
            pbar.write(f"  step {step:4d}  forecast MSE {loss.item():.4f}")

    # ------------------------------------------------------------ sanity check
    with torch.no_grad():
        x = sample_batch(512); xn, mu, sd = instance_norm(x)
        y = x[:, N_CTX * P:].abs() if STAGE2_TARGET_ABS else x[:, N_CTX * P:]
        y_hat = head(predictor(online(xn, CTX_IDX), TGT_IDX)) * sd + mu
        naive = x[:, N_CTX * P - 1:N_CTX * P].expand_as(x[:, N_CTX * P:])  # last-value baseline
        naive = naive.abs() if STAGE2_TARGET_ABS else naive
        print(f"\nheld-out  LeJEPA-multivariate-flatten MSE {F.mse_loss(y_hat, y):.4f}"
              f"   |   naive last-value MSE {F.mse_loss(naive, y):.4f}")
        print(f"(note: these windows are freshly sampled from the same TRAINING-eligible range\n"
              f" (sample_batch() excludes the last {TEST_DAYS} days), so this checks generalization\n"
              f" across random crops, not the reserved test tail. The genuine holdout -- the last\n"
              f" {TEST_DAYS} days, never seen as a target during training -- is evaluated separately\n"
              f" by time_oracle_lejepa_forecast_perpatch_flatten.py.)")

    # ------------------------------------------------------------ checkpoint (for time_oracle_lejepa_forecast_perpatch_flatten.py)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder": online.state_dict(),
        "predictor": predictor.state_dict(),
        "tickers": TICKERS,
        "num_features": NUM_FEATURES,
    }, CKPT_PATH)
    print(f"\nsaved encoder + predictor checkpoint to {CKPT_PATH}")
