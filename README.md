# JEPA for Financial Time Series: code

Code for the MSc thesis *Joint Embedding Predictive Architecture for Financial Time Series*
(Artur Sahakyan, Pázmány Péter Catholic University). It trains the three JEPA trunks with
SIGReg (UV-JEPA, MV-JEPA with the db4 wavelet tokenizer, MV-flatten), fits the five decoding
heads, runs the VAR(1), RNN and LSTM baselines and the naive forecast, and produces the result
tables and figures of the thesis.

Repository: <https://github.com/artsaha/fin_jepa>

## Data

- `returns_1260x180.csv`: daily log returns of 180 S&P 500 stocks, 5 January 2021 to
  8 January 2026 (the training panel).
- `returns_extension_180.csv`: the same stocks from 9 January 2026 on (the out-of-sample
  evaluation window, never seen in training).

Both are the exact snapshots used in the thesis. `download_data.py` shows how a panel is
downloaded with yfinance; Yahoo Finance revises adjusted prices over time, so a fresh download
will not match the snapshot exactly.

## Setup

```bash
pip install -r requirements.txt
```

Everything runs on a CPU. Run all commands from this folder.

## Reproducing the results

```bash
# 1. Pretrain the three trunks (checkpoints go to logs/output_model/)
python univariate/time_oracle_lejepa.py          # UV-JEPA
python multivariate/time_oracle_lejepa.py        # MV-JEPA (db4 tokenizer)
python multivariate/time_oracle_lejepa_flatten.py  # MV-flatten ablation

# 2. Decoding heads, baselines, metrics and latent diagnostics (writes predictions/)
python run_final_predictions.py --per-patch \
    --heads linear,mlp,cnn,lstm,cnn-xpatch --seeds 3 --baseline-seeds 3 --score-days 60

# 3. Synthetic sine control experiment (writes predictions_synthetic/)
python run_synthetic_sine.py

# 4. Deformation-stability test of the wavelet tokenizer (writes predictions/)
python time_warp_diagnostic.py

# 5. Tables and figures
python tables/make_unified_table.py      # result tables
python figures/make_result_figures.py    # forecast grids, time-warp figure
python figures/make_perf_axes.py         # three evaluation axes
python make_tsne_figure.py               # t-SNE of the representations
python generate_wavelet_plots.py         # db4 / db8 wavelets (appendix)
```

`multivariate/time_oracle.py` is the earlier JEPA scaffold behind the preliminary collapse
diagnostic of Appendix A.4. Set `VICREG_VAR_WEIGHT` and `VICREG_COV_WEIGHT` to 0 for the run
without a regularizer, and keep them at 1 for the VICReg run.

## Layout

| Path | Purpose |
|---|---|
| `univariate/`, `multivariate/` | the JEPA trunks: tokenizer, encoder, predictor, SIGReg, pretraining |
| `run_final_predictions.py` | the evaluation protocol of the thesis (all models, three seeds) |
| `compare_forecast_metrics.py`, `test_on_new_data.py`, `elastic_net_head.py` | shared loaders, decoding heads and the cached frozen-trunk outputs |
| `forecast_metrics.py` | $U_2$, volatility ratio, correlation, directional accuracy, lag-$P$ autocorrelation |
| `run_synthetic_sine.py`, `time_warp_diagnostic.py` | the synthetic control and the deformation test |
| `tables/`, `figures/`, `make_tsne_figure.py`, `generate_wavelet_plots.py` | tables and figures |
