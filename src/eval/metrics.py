"""Evaluation metrics for option-pricing regression."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


EPS = 1e-12



def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + EPS))) * 100.0)



def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))



def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))



def pe_within(y_true: np.ndarray, y_pred: np.ndarray, threshold_pct: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = np.abs((y_true - y_pred) / (np.abs(y_true) + EPS)) * 100.0
    return float(np.mean(err <= threshold_pct) * 100.0)



def correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(y_true) < 2:
        return float("nan")
    c = np.corrcoef(y_true, y_pred)[0, 1]
    return float(c)



def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mape": mape(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "pe5": pe_within(y_true, y_pred, 5.0),
        "pe10": pe_within(y_true, y_pred, 10.0),
        "correlation": correlation(y_true, y_pred),
    }



def bucketed_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    bucket_col: str,
) -> Dict[str, Dict[str, float]]:
    output: Dict[str, Dict[str, float]] = {}
    for bucket, g in df.groupby(bucket_col):
        if len(g) == 0:
            continue
        output[str(bucket)] = compute_metrics(g[y_true_col].to_numpy(), g[y_pred_col].to_numpy())
        output[str(bucket)]["count"] = int(len(g))
    return output



def add_buckets(
    df: pd.DataFrame,
    moneyness_bins: Iterable[float],
    moneyness_labels: Iterable[str],
    maturity_bins: Iterable[float],
    maturity_labels: Iterable[str],
) -> pd.DataFrame:
    out = df.copy()
    out["moneyness_bucket"] = pd.cut(out["moneyness"], bins=list(moneyness_bins), labels=list(moneyness_labels), include_lowest=True)
    out["maturity_bucket"] = pd.cut(out["ttm_days"], bins=list(maturity_bins), labels=list(maturity_labels), include_lowest=True)
    return out
