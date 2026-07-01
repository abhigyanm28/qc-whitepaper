# Deep Weighted Monte Carlo

Deep Weighted Monte Carlo is a real-data option-pricing pipeline that learns implied-volatility surfaces, maps them into latent representations, decodes path weights, and prices vanilla and exotic options with a weighted Monte Carlo engine.

## Overview

The project is organized around five stages:

1. Real market data ingestion and canonical schema normalization.
2. Implied-volatility surface construction.
3. Staged model training with a VAE, bid/ask head, and weight decoder.
4. Baseline pricing and no-arbitrage evaluation.
5. Reporting of results, diagnostics, and figures.

## Project Structure

- `configs/`: YAML configuration for data, models, training, and evaluation.
- `src/data/`: ingestion, schema validation, surface building, and datasets.
- `src/models/`: VAE surface model, bid/ask head, weight decoder, Monte Carlo engine, and baselines.
- `src/training/`: stage-wise losses and orchestrated training.
- `src/eval/`: metrics, arbitrage checks, and evaluation utilities.
- `scripts/`: command-line helpers for data collection, coverage reporting, and pipeline execution.
- `main.py`: top-level entrypoint for the full pipeline.

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Collect free market data:

```bash
python scripts/collect_free_data.py
```

Check dataset coverage:

```bash
python scripts/data_coverage_report.py
```

Run the full pipeline:

```bash
python main.py
```

## Data Sources

The ingestion pipeline merges free option data from Yahoo Finance snapshots, OnclickMedia historical snapshots, and a free risk-free-rate source. Cached snapshots are stored locally and reused when available.

## Canonical Schema

Required fields:

- `trade_date`, `underlying`, `expiry`, `strike`, `option_type`
- `bid`, `ask`, `mid`, `volume`, `open_interest`
- `underlying_spot`, `r`

Optional fields:

- `implied_volatility`
- `greeks`
- `dividend_yield`

Call and put pairs are matched on exact `(trade_date, underlying, expiry, strike)` keys.

## Outputs

The pipeline writes results under `artifacts/results/` and model checkpoints under `artifacts/checkpoints/`.

Typical outputs include:

- `evaluation_results.json`
- `arbitrage_diagnostics.json`
- `bucketed_metrics.json`
- `test_predictions.parquet`
- `training_histories.json`

## Notes

Generated artifacts, cached raw data, logs, and local environment folders are ignored in Git and recreated by the pipeline as needed.
