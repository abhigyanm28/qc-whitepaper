"""Plot helpers for evaluation outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.io import ensure_dir


def _metric_pair(metrics: Dict, model_key: str):
    node = metrics.get(model_key, {})
    call = node.get("call", node.get("call_mid", {}))
    put = node.get("put", node.get("put_mid", {}))
    return float(call.get("rmse", np.nan)), float(put.get("rmse", np.nan))


def generate_evaluation_figures(pred_df: pd.DataFrame, metrics: Dict, output_dir: str = "artifacts/figures") -> Dict[str, str]:
    """Generate key plots and return their file paths."""
    out_dir = ensure_dir(Path(output_dir))
    paths: Dict[str, str] = {}

    # 1) RMSE comparison across deep and baselines.
    model_order = [
        ("deep_learning", "Deep NN"),
        ("weighted_mc", "Weighted MC"),
        ("black_scholes", "Black-Scholes"),
        ("sabr", "SABR"),
        ("heston", "Heston"),
    ]
    call_rmse = []
    put_rmse = []
    labels = []
    for key, label in model_order:
        c, p = _metric_pair(metrics, key)
        labels.append(label)
        call_rmse.append(c)
        put_rmse.append(p)

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, call_rmse, width, label="Call RMSE")
    ax.bar(x + width / 2, put_rmse, width, label="Put RMSE")
    ax.set_xticks(x, labels, rotation=15)
    ax.set_ylabel("RMSE")
    ax.set_title("Out-of-Sample RMSE: Deep Model vs Baselines")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    rmse_path = out_dir / "rmse_model_comparison.png"
    fig.savefig(rmse_path, dpi=180)
    plt.close(fig)
    paths["rmse_model_comparison"] = str(rmse_path)

    # 2) Deep model predicted vs market scatter (calls and puts).
    sample = pred_df.sample(n=min(15000, len(pred_df)), random_state=42) if len(pred_df) > 0 else pred_df
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(sample["market_call_mid"], sample["pred_call_mid"], s=6, alpha=0.35)
    max_call = float(np.nanmax([sample["market_call_mid"].max(), sample["pred_call_mid"].max()])) if len(sample) else 1.0
    axes[0].plot([0, max_call], [0, max_call], "r--", linewidth=1.0)
    axes[0].set_title("Calls: Market vs Deep Pred")
    axes[0].set_xlabel("Market Mid")
    axes[0].set_ylabel("Pred Mid")
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].scatter(sample["market_put_mid"], sample["pred_put_mid"], s=6, alpha=0.35)
    max_put = float(np.nanmax([sample["market_put_mid"].max(), sample["pred_put_mid"].max()])) if len(sample) else 1.0
    axes[1].plot([0, max_put], [0, max_put], "r--", linewidth=1.0)
    axes[1].set_title("Puts: Market vs Deep Pred")
    axes[1].set_xlabel("Market Mid")
    axes[1].set_ylabel("Pred Mid")
    axes[1].grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    scatter_path = out_dir / "deep_vs_market_scatter.png"
    fig.savefig(scatter_path, dpi=180)
    plt.close(fig)
    paths["deep_vs_market_scatter"] = str(scatter_path)

    # 3) Error by moneyness buckets for deep model.
    temp = pred_df.copy()
    temp["call_abs_pct_err"] = np.abs((temp["market_call_mid"] - temp["pred_call_mid"]) / (np.abs(temp["market_call_mid"]) + 1e-12)) * 100
    temp["put_abs_pct_err"] = np.abs((temp["market_put_mid"] - temp["pred_put_mid"]) / (np.abs(temp["market_put_mid"]) + 1e-12)) * 100
    bins = [0.0, 0.9, 0.97, 1.03, 1.1, 99.0]
    labels_b = ["deep_otm", "otm", "atm", "itm", "deep_itm"]
    temp["moneyness_bucket"] = pd.cut(temp["moneyness"], bins=bins, labels=labels_b, include_lowest=True)
    grp = temp.groupby("moneyness_bucket", observed=False)[["call_abs_pct_err", "put_abs_pct_err"]].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(grp))
    ax.bar(x - width / 2, grp["call_abs_pct_err"], width, label="Call MAPE")
    ax.bar(x + width / 2, grp["put_abs_pct_err"], width, label="Put MAPE")
    ax.set_xticks(x, grp["moneyness_bucket"].astype(str).tolist(), rotation=15)
    ax.set_ylabel("Absolute % Error")
    ax.set_title("Deep Model Error by Moneyness Bucket")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    bucket_path = out_dir / "deep_error_by_moneyness.png"
    fig.savefig(bucket_path, dpi=180)
    plt.close(fig)
    paths["deep_error_by_moneyness"] = str(bucket_path)

    return paths
