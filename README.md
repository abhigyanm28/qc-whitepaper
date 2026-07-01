# Deep Weighted Monte Carlo (Refactored, Real-Data-Only)

This repository is now structured around the same core objective:

`Real implied-vol surface learning -> latent representation -> neural weight decoder -> weighted Monte Carlo -> vanilla + exotic pricing`

The repository is intended to stay source-only on GitHub: generated artifacts, raw/cached data, logs, and local environment folders are ignored and recreated when you run the pipeline.

## What This Refactor Changes

- Removes synthetic fallback from the main pipeline.
- Enforces a canonical options market schema.
- Uses strict chronological splits for train/val/test.
- Implements staged training:
  - Stage A: VAE surface learning.
  - Stage B: Frozen encoder, train bid/ask + weight decoder.
  - Stage C: Joint low-LR fine-tuning.
- Adds benchmark comparison (Black-Scholes, SABR, Heston MC baseline).
- Adds no-arbitrage diagnostics.

## Repository Layout

- `configs/`
  - `data.yaml`: ingestion, schema, surface grid settings.
  - `model.yaml`: deep architecture and MC settings.
  - `train.yaml`: stage-wise training configuration.
  - `eval.yaml`: metrics, bucketing, diagnostics outputs.
- `src/data/`
  - `free_data_ingestion.py`: free data ingestion (yfinance snapshots + OnclickMedia historical backfill + free risk-free rate).
  - `schema.py`: canonical schema validation and call/put pairing.
  - `surface_builder.py`: per-date implied-vol surface construction.
  - `dataset.py`: datasets for Stage A/B/C.
- `src/models/`
  - `vae_surface.py`: deep encoder + pointwise decoder VAE.
  - `bid_ask_head.py`: multitask call/put bid-ask head.
  - `weight_decoder.py`: latent-to-path-weights network.
  - `monte_carlo.py`: weighted MC engine for vanilla and barrier options.
  - `baselines.py`: Black-Scholes, SABR, Heston-MC baselines.
- `src/training/`
  - `losses.py`: VAE + parity + WMC loss components.
  - `stage_a_vae.py`, `stage_b_pricing.py`, `stage_c_joint.py`.
  - `orchestrator.py`: staged training orchestration.
- `src/eval/`
  - `metrics.py`: MAPE/RMSE/MAE/PE5/PE10/correlation.
  - `arbitrage_checks.py`: parity/butterfly/calendar/spread diagnostics.
  - `evaluator.py`: model and baseline evaluation.
- `scripts/`
  - `collect_free_data.py`: ingestion-only run.
  - `data_coverage_report.py`: snapshot coverage readiness report.
  - `run_pipeline.py`: full end-to-end run.
- `main.py`: top-level pipeline entrypoint.

## Free Data Workflow

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Collect free real data

```bash
python scripts/collect_free_data.py
```

This uses:
- `yfinance` options chain snapshot (free, latest market date).
- `OnclickMedia` free historical option-chain snapshots (auto-backfill past dates).
- FRED CSV endpoint for risk-free rate (free).
- Cached snapshots from `data/raw/yfinance/*.parquet` and `data/raw/onclickmedia/*.parquet` are automatically merged.

Check coverage:

```bash
python scripts/data_coverage_report.py
```

### 3) Build enough date history

The full research pipeline enforces strict chronological splitting.

By default, `configs/data.yaml` requires at least `30` unique trade dates.
The collector now tries to reach this automatically by pulling historical dates from free sources.

Why this is needed:
- The pipeline must have enough distinct market dates to avoid leakage in chronological train/val/test splits.
- Backfill is configured in `configs/data.yaml` under `data.historical_backfill`.
- If needed, run `python scripts/collect_free_data.py` again to continue filling cache.

Quick run option:
- Set `data.min_unique_trade_dates_for_training: 1` for an immediate smoke run.
- Restore it to `30` (or higher) for publication-grade research.

### 4) Run full pipeline

```bash
python main.py
```

Outputs:
- `artifacts/results/evaluation_results.json`
- `artifacts/results/arbitrage_diagnostics.json`
- `artifacts/results/bucketed_metrics.json`
- `artifacts/results/test_predictions.parquet`
- `artifacts/results/training_histories.json`

## Canonical Market Schema

Required fields:
- `trade_date, underlying, expiry, strike, option_type`
- `bid, ask, mid, volume, open_interest`
- `underlying_spot, r`

Optional fields:
- `implied_volatility, greeks, dividend_yield`

Pairing rule:
- Call/put pairs are matched strictly on exact
  `(trade_date, underlying, expiry, strike)`.

## Metrics and Diagnostics

Primary regression metrics:
- `MAPE, RMSE, MAE, PE5, PE10, Correlation`

Reporting:
- by moneyness bucket
- by maturity bucket

No-arbitrage diagnostics:
- put-call parity gap
- butterfly convexity checks
- calendar monotonicity checks
- spread sanity
- martingale diagnostic (from weighted paths)

## Important Practical Note

This pipeline is real-data-only for training and evaluation.
It does **not** fabricate synthetic market samples when data is missing.
If data coverage is insufficient, the run stops with an explicit error so results remain defensible.
