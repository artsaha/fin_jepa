
"""
Minimal JEPA for multivariate time-series forecasting on real S&P 500 returns.

    x[0:N_CTX*P] ──patchify──> context encoder f_θ  ──┐
                                                       ├─> predictor g_φ ─> ẑ  ≈  sg(f̄(x))[future]
    x[0:L]       ──patchify──> target  encoder f_θ̄ ──┘                          (EMA weights, no grad)

Each patch is a (patch_len, num_tickers) slab of daily returns, tokenized by a small
1D-CNN that convolves along the time axis with tickers as input channels (per Ennadir
et al.'s TS-JEPA tokenizer), so a single token both mixes information across ALL tickers
at those timesteps (channel-mixed, not channel-independent -- cross-sectional structure
like sector co-movement or a market factor helps predict any one ticker) and picks up
local temporal shape within the patch, which a flatten+Linear projection can't.

Stage 1: learn by predicting FUTURE EMBEDDINGS (no value-space reconstruction).
Stage 2: freeze the trunk, attach a linear de-embedding decoder, forecast real returns
         for every ticker jointly (sanity check). The trunk is also checkpointed here
         for time_oracle_forecast.py, which probes a single chosen ticker downstream.
"""
import copy
from pathlib import Path

import pandas as pd
import pywt
import torch, torch.nn as nn, torch.nn.functional as F
from tqdm import trange

torch.manual_seed(0)

# ---------------------------------------------------------------- data
DATA_CSV = Path(__file__).resolve().parent.parent / "returns_1260x180.csv"
CKPT_PATH = Path(__file__).resolve().parent.parent / "logs" / "output_model" / "time_oracle_jepa.pt"

_df = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
RETURNS = torch.tensor(_df.values, dtype=torch.float32)   # (T_total, num_features)
TICKERS = _df.columns.tolist()
T_TOTAL, NUM_FEATURES = RETURNS.shape

# ---------------------------------------------------------------- config
L, P = 512, 16             # window length, patch length (trading days) -- reverted to
                            # the original P=16 for a controlled comparison against the
                            # P=4/P=1 experiments: same 384-day context, 128-day horizon,
                            # same STAGE1_STEPS budget as time_oracle_rnn.py below, so any
                            # difference we see is actually attributable to patch size /
                            # encoder architecture, not a confound from also having
                            # changed the horizon or training budget at the same time.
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


def sample_batch(batch=BATCH):
    """Random contiguous L-day windows, restricted to end before the held-out TEST_DAYS
    at the tail. This means training never sees the last TEST_DAYS days as a prediction
    target (time_oracle_forecast.py's eval window's target IS those days), so that eval
    is a genuine holdout -- not just a nominal one. Earlier training windows may still
    have used some of the same days as CONTEXT (conditioning info, not something being
    predicted), which is standard and not a leak.
    """
    max_start = T_TOTAL - TEST_DAYS - L
    starts = torch.randint(0, max_start + 1, (batch,))
    return torch.stack([RETURNS[s:s + L] for s in starts])   # (B, L, num_features)


def instance_norm(x):
    """RevIN-style, per ticker, computed on the CONTEXT ONLY so no future statistics leak in."""
    ctx = x[:, :N_CTX * P]
    mu = ctx.mean(1, keepdim=True)
    sd = ctx.std(1, keepdim=True) + 1e-5
    return (x - mu) / sd, mu, sd


def vicreg_variance_loss(z, gamma=1.0, eps=1e-4):
    """Hinge on the per-dimension std of z (rows = samples, cols = the D embedding
    dims): penalizes any dimension whose std across the batch falls below gamma.
    On its own the stop-gradient+EMA+layer-norm scaffold only defends against every
    embedding collapsing to the SAME point (magnitude collapse) -- it does nothing
    to stop the embedding from living on a lower-dimensional subspace of its nominal
    D dims (dimensional collapse), which is what this term (and the covariance term
    below) is for, per Bardes et al.'s VICReg."""
    std = (z.var(dim=0) + eps).sqrt()
    return F.relu(gamma - std).mean()


def vicreg_covariance_loss(z):
    """Penalizes off-diagonal covariance between embedding dimensions, so the model
    can't satisfy the variance term above by just copying one informative dimension
    into several others -- it has to actually decorrelate them."""
    z = z - z.mean(dim=0, keepdim=True)
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    return off_diag.pow(2).sum() / d


def effective_rank(z):
    """Roy & Vetterli's entropy-based effective rank of z's covariance: exp(entropy
    of the normalized eigenvalue spectrum). ~1 means every sample lands on the same
    direction (full dimensional collapse); ~D means the embedding is using its full
    nominal capacity. Diagnostic only -- not part of the training loss."""
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / zc.size(0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return (-(p * p.log()).sum()).exp().item()


# ---------------------------------------------------------------- modules
class PatchEmbed(nn.Module):
    """DWT tokenizer, in place of a learned 1D-CNN. A discrete wavelet transform is
    mathematically a strided sliding-window dot product with a fixed low-pass/high-pass
    quadrature-mirror filter pair, so it plays the same role as the CNN's Conv1d --
    just with FIXED (non-trainable) weights instead of learned ones. Each patch is
    explicitly split into a low-frequency approximation (trend) and high-frequency
    detail (noise) component per ticker, instead of asking a learned filter to discover
    that split from a small dataset; cross-ticker mixing still happens afterward in the
    learned Linear projection, same division of labor as the CNN version. Uses
    Daubechies-4 (db4), the same wavelet family already used for this kind of return
    data in the companion var_paper research (dwt_filtering.py).

    Implemented via unfold+matmul rather than F.conv1d: conv1d turned out to be a slow
    path here (~114ms/iter measured) when called on a huge batch (B*K*num_features) of
    tiny length-P/1-channel signals -- not the groups=num_features depthwise conv that
    looked like the obvious suspect (measured no different from groups=1), but generic
    conv1d dispatch overhead at that batch size. unfold+matmul computes the identical
    values (verified via torch.allclose) ~500x faster."""
    def __init__(self, num_features, wavelet="db4"):
        super().__init__()
        w = pywt.Wavelet(wavelet)
        filt_len = len(w.dec_lo)
        pad = filt_len - 1
        lo = torch.tensor(w.dec_lo, dtype=torch.float32).flip(0)   # (filt_len,) -- same filter for every channel
        hi = torch.tensor(w.dec_hi, dtype=torch.float32).flip(0)
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        self.pad = pad
        self.filt_len = filt_len

        with torch.no_grad():
            padded = F.pad(torch.zeros(1, P), (pad, pad))
            coeff_len = padded.unfold(-1, filt_len, 2).size(-2)
        self.proj = nn.Linear(num_features * coeff_len * 2, D)
        self.pos = nn.Parameter(torch.randn(N, D) * 0.02)

    def forward(self, x, idx):                       # x (B, L, num_features) -> (B, len(idx), D)
        B, num_features = x.size(0), x.size(-1)
        patches = x.reshape(B, N, P, num_features)[:, idx]                    # (B, K, P, F) -- tokens DROPPED, not zero-masked
        K = patches.size(1)
        flat = patches.permute(0, 1, 3, 2).reshape(B * K * num_features, P)   # (B*K*F, P): channel folded into batch
        padded = F.pad(flat, (self.pad, self.pad))                            # (B*K*F, P + 2*pad)
        windows = padded.unfold(-1, self.filt_len, 2)                         # (B*K*F, coeff_len, filt_len)
        approx = windows @ self.lo                                            # (B*K*F, coeff_len)
        detail = windows @ self.hi                                            # (B*K*F, coeff_len)
        coeffs = torch.cat([approx, detail], dim=-1).reshape(B, K, -1)        # (B, K, F*coeff_len*2)
        return self.proj(coeffs) + self.pos[idx]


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
    # ------------------------------------------------------------ stage 1: JEPA pretraining
    online, predictor = Encoder(NUM_FEATURES), Predictor()
    target = copy.deepcopy(online).requires_grad_(False)

    opt = torch.optim.AdamW(list(online.parameters()) + list(predictor.parameters()), lr=3e-4)

    @torch.no_grad()
    def ema_update(tau):
        for p_o, p_t in zip(online.parameters(), target.parameters()):
            p_t.mul_(tau).add_(p_o.detach(), alpha=1 - tau)

    STAGE1_STEPS = 1000        # matches time_oracle_rnn.py's budget for a controlled
                                # comparison. The EMA schedule below is calibrated off
                                # this constant, so it stays correct automatically if you
                                # change it again.

    # VICReg-style auxiliary terms (Bardes et al.) added on top of the invariance loss
    # below, applied to the ONLINE ENCODER's own context embeddings z_ctx -- not the
    # predictor's output -- since target = EMA(online encoder), so it's z_ctx's
    # structure, not the predictor's, that actually gets carried into the target
    # encoder being diagnosed below.
    # Diagnostics on the plain invariance-only loss showed no magnitude collapse (target
    # std stayed ~1) but a clear DIMENSIONAL collapse: effective rank fell from ~60/128
    # at init to a ~33-42/128 plateau by step 300 (see Thesis, sec. "Representation
    # Collapse Diagnostics"). These weights are un-tuned first guesses, picked only so
    # neither term dominates the invariance loss (which sits in the 0.15-0.5 range).
    VICREG_VAR_WEIGHT = 1.0
    VICREG_COV_WEIGHT = 1.0

    print(f"stage 1 — predicting embeddings  "
          f"({NUM_FEATURES} tickers, {T_TOTAL} days, {T_TOTAL - L + 1} unique windows)")
    pbar = trange(STAGE1_STEPS, desc="stage 1")
    for step in pbar:
        xn, _, _ = instance_norm(sample_batch())

        z_ctx = online(xn, CTX_IDX)                                  # sees only the past
        with torch.no_grad():
            z_tgt = target(xn, torch.arange(N))[:, N_CTX:]           # sees the full window
            z_tgt = F.layer_norm(z_tgt, (D,))                        # kills the trivial scale solution

        z_pred = predictor(z_ctx, TGT_IDX)
        flat_ctx = z_ctx.reshape(-1, D)                              # (B*N_CTX, D) for the VICReg terms

        loss_inv = F.smooth_l1_loss(z_pred, z_tgt)
        loss_var = vicreg_variance_loss(flat_ctx)
        loss_cov = vicreg_covariance_loss(flat_ctx)
        loss = loss_inv + VICREG_VAR_WEIGHT * loss_var + VICREG_COV_WEIGHT * loss_cov

        opt.zero_grad(); loss.backward(); opt.step()
        ema_update(tau=0.996 + 0.004 * step / STAGE1_STEPS)          # 0.996 -> 1.0

        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if step % 150 == 0:
            collapse = z_tgt.std(0).mean().item()   # ~0 would mean representation collapse
            erank = effective_rank(z_tgt.reshape(-1, D).detach())    # ~1 would mean dimensional collapse
            pbar.write(f"  step {step:4d}  loss {loss.item():.4f} "
                       f"(inv {loss_inv.item():.4f}  var {loss_var.item():.4f}  cov {loss_cov.item():.4f})"
                       f"  target std {collapse:.3f}  effective rank {erank:.1f}/{D}")

    # ------------------------------------------------------------ stage 2: attach a decoder
    print("stage 2 — decoding latents into returns (trunk frozen)")
    online.requires_grad_(False); predictor.requires_grad_(False)
    head = Head(NUM_FEATURES)
    opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3)

    pbar = trange(600, desc="stage 2")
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
        print(f"\nheld-out  JEPA MSE {F.mse_loss(y_hat, y):.4f}"
              f"   |   naive last-value MSE {F.mse_loss(naive, y):.4f}")
        print(f"(note: these windows are freshly sampled from the same TRAINING-eligible range\n"
              f" (sample_batch() excludes the last {TEST_DAYS} days), so this checks generalization\n"
              f" across random crops, not the reserved test tail. The genuine holdout -- the last\n"
              f" {TEST_DAYS} days, never seen as a target during training -- is evaluated separately\n"
              f" by time_oracle_forecast.py.)")

    # ------------------------------------------------------------ checkpoint (for time_oracle_forecast.py)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder": online.state_dict(),
        "predictor": predictor.state_dict(),
        "tickers": TICKERS,
        "num_features": NUM_FEATURES,
    }, CKPT_PATH)
    print(f"\nsaved encoder + predictor checkpoint to {CKPT_PATH}")
