"""End-to-end pipeline orchestration for Deep Weighted Monte Carlo project."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Dict

import pandas as pd

from src.data.dataset import attach_surfaces_to_pairs, build_and_save_paired_options, build_pricing_groups
from src.data.free_data_ingestion import FreeDataIngestor, IngestionResult
from src.data.surface_builder import SurfaceBuilder
from src.eval.evaluator import ModelEvaluator
from src.eval.plots import generate_evaluation_figures
from src.models import BidAskHead, MonteCarloConfig, MonteCarloEngine, SurfaceVAE, WeightDecoder
from src.training.orchestrator import TrainingOrchestrator, split_pricing_groups_by_date, evenly_subsample_groups
from src.utils.config import load_all_configs
from src.utils.io import load_dataframe, save_dataframe, save_json
from src.utils.seeds import resolve_device, set_global_seed


@dataclass
class PipelineSummary:
    source_rows: int
    cleaned_rows: int
    paired_rows: int
    surfaces: int
    split_summary: Dict[str, int]
    results_path: str



def initialize_models(config: Dict, input_dim: int, device: str):
    latent_dim = int(config["model"]["latent_dim"])

    vae = SurfaceVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        encoder_hidden_dims=config["surface_vae"]["encoder_hidden_dims"],
        decoder_hidden_dims=config["surface_vae"]["decoder_hidden_dims"],
        activation=config["surface_vae"]["activation"],
        dropout=float(config["surface_vae"]["dropout"]),
        use_batch_norm=bool(config["surface_vae"]["use_batch_norm"]),
    )

    bid_ask = BidAskHead(
        input_dim=latent_dim + 4,
        hidden_dims=config["bid_ask_head"]["hidden_dims"],
        activation=config["bid_ask_head"]["activation"],
        dropout=float(config["bid_ask_head"]["dropout"]),
        use_layer_norm=bool(config["bid_ask_head"]["use_layer_norm"]),
    )

    wd = WeightDecoder(
        latent_dim=latent_dim,
        hidden_dims=config["weight_decoder"]["hidden_dims"],
        num_paths=int(config["weight_decoder"]["num_paths"]),
        activation=config["weight_decoder"]["activation"],
        dropout=float(config["weight_decoder"]["dropout"]),
    )

    mc_cfg = MonteCarloConfig(
        num_paths=int(config["monte_carlo"]["num_paths"]),
        num_steps=int(config["monte_carlo"]["num_steps"]),
        dt=float(config["monte_carlo"]["dt"]),
        model=str(config["monte_carlo"]["model"]),
        seed=int(config["monte_carlo"]["seed"]),
    )
    mc_engine = MonteCarloEngine(mc_cfg, device=device)

    return {
        "vae": vae,
        "bid_ask": bid_ask,
        "weight_decoder": wd,
        "mc_engine": mc_engine,
    }



def run_pipeline(config_dir: str = "configs") -> PipelineSummary:
    config = load_all_configs(config_dir)

    set_global_seed(int(config["project"]["seed"]))
    device = resolve_device(str(config["hardware"]["device"]))
    runtime_cfg = config.get("runtime", {})

    # 1) Real data ingestion
    t_ingest = time.time()
    canonical_file = Path(config["paths"]["canonical_options_file"])
    reuse_processed = bool(runtime_cfg.get("reuse_processed_data_if_available", True))

    if reuse_processed and canonical_file.exists():
        print("[1/5] Loading cached canonical dataset...", flush=True)
        canonical_df = load_dataframe(canonical_file)
        ingestion = IngestionResult(
            canonical=canonical_df,
            source_rows=len(canonical_df),
            cleaned_rows=len(canonical_df),
            source_name="cached_canonical",
        )
    else:
        print("[1/5] Ingesting real market data...", flush=True)
        ingestor = FreeDataIngestor(config)
        ingestion = ingestor.ingest(persist=True)
    print(
        f"[1/5] Done in {time.time() - t_ingest:.1f}s | rows={ingestion.cleaned_rows} | "
        f"unique_dates={ingestion.canonical['trade_date'].dt.normalize().nunique()}",
        flush=True,
    )

    unique_dates = ingestion.canonical["trade_date"].dt.normalize().nunique()
    min_dates = int(config["data"].get("min_unique_trade_dates_for_training", 30))
    if unique_dates < min_dates:
        raise RuntimeError(
            f"Need at least {min_dates} unique trade dates for strict chronological research training, "
            f"but found {unique_dates}. "
            "The pipeline auto-collects free market data (Yahoo snapshots + OnclickMedia historical backfill + FRED rates). "
            "If this still happens, run collect_free_data.py again to continue backfill and check data_coverage_report.py. "
            "For a quick smoke test, set data.min_unique_trade_dates_for_training=1 in configs/data.yaml. "
            "For research mode, keep it at 30+."
        )

    # 2) Surface building
    t_surface = time.time()
    print("[2/5] Building implied volatility surfaces...", flush=True)
    surface_builder = SurfaceBuilder(config)
    surfaces_result = surface_builder.build(ingestion.canonical, persist=True)
    print(f"[2/5] Done in {time.time() - t_surface:.1f}s | surfaces={len(surfaces_result.surfaces)}", flush=True)

    # 3) Canonical call/put pairing
    t_pair = time.time()
    print("[3/5] Building call-put pairs and attaching surfaces...", flush=True)
    paired = build_and_save_paired_options(
        ingestion.canonical,
        output_path=config["paths"]["paired_options_file"],
    )

    attached = attach_surfaces_to_pairs(paired, surfaces_result.surfaces)
    attached_path = "data/processed/paired_with_surfaces.parquet"
    save_dataframe(attached, attached_path)
    print(f"[3/5] Done in {time.time() - t_pair:.1f}s | paired_rows={len(paired)}", flush=True)

    # 4) Models and staged training
    t_train = time.time()
    print("[4/5] Initializing models and training stages...", flush=True)
    n_strikes = int(config["data"]["surface"]["n_strike_bins"])
    n_maturity = int(config["data"]["surface"]["n_maturity_bins"])
    input_dim = n_strikes * n_maturity

    models = initialize_models(config, input_dim=input_dim, device=device)
    trainer = TrainingOrchestrator(config=config, models=models, device=device)
    train_artifacts = trainer.run(surfaces_result.surfaces, attached)
    print(f"[4/5] Done in {time.time() - t_train:.1f}s | splits={train_artifacts.split_summary}", flush=True)

    # 5) Evaluation on untouched chronological test groups
    t_eval = time.time()
    print("[5/5] Evaluating deep model and baselines...", flush=True)
    groups = build_pricing_groups(attached)
    split_cfg = config["split"]
    _, _, test_groups = split_pricing_groups_by_date(
        groups,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
    )
    max_test_groups = int(config.get("reporting", {}).get("max_test_groups", 0))
    test_groups = evenly_subsample_groups(test_groups, max_test_groups)
    print(f"[5/5] Test groups selected: {len(test_groups)}", flush=True)

    evaluator = ModelEvaluator(models=models, config=config, device=device)
    eval_result = evaluator.evaluate(test_groups)

    results_path = config["output"]["results_json"]
    diagnostics_path = config["output"]["diagnostics_json"]
    bucketed_path = config["output"]["bucketed_json"]
    predictions_path = "artifacts/results/test_predictions.parquet"

    save_json(eval_result.metrics, results_path)
    save_json(eval_result.diagnostics, diagnostics_path)
    save_json(eval_result.bucketed, bucketed_path)
    save_dataframe(eval_result.predictions, predictions_path)
    figures = generate_evaluation_figures(
        eval_result.predictions,
        eval_result.metrics,
        output_dir="artifacts/figures",
    )
    save_json(figures, "artifacts/results/figures_manifest.json")

    save_json(train_artifacts.histories, "artifacts/results/training_histories.json")
    save_json(train_artifacts.split_summary, "artifacts/results/data_splits.json")
    print(f"[5/5] Done in {time.time() - t_eval:.1f}s | results saved to {results_path}", flush=True)

    return PipelineSummary(
        source_rows=ingestion.source_rows,
        cleaned_rows=ingestion.cleaned_rows,
        paired_rows=len(paired),
        surfaces=len(surfaces_result.surfaces),
        split_summary=train_artifacts.split_summary,
        results_path=results_path,
    )


if __name__ == "__main__":
    summary = run_pipeline()
    print(asdict(summary))
