"""No-arbitrage diagnostic checks."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd



def put_call_parity_diagnostic(df: pd.DataFrame, call_col: str, put_col: str) -> Dict[str, float]:
    rhs = df["underlying_spot"] - df["strike"] * np.exp(-df["r"] * df["ttm_years"])
    gap = (df[call_col] - df[put_col]) - rhs
    return {
        "mean_abs_gap": float(np.mean(np.abs(gap))),
        "median_abs_gap": float(np.median(np.abs(gap))),
        "p95_abs_gap": float(np.percentile(np.abs(gap), 95)),
    }



def butterfly_convexity_violations(df: pd.DataFrame, call_col: str) -> Dict[str, float]:
    total_checks = 0
    violations = 0

    for _, g in df.groupby(["trade_date", "underlying", "expiry"]):
        g = g.sort_values("strike")
        prices = g[call_col].to_numpy(dtype=float)
        strikes = g["strike"].to_numpy(dtype=float)
        if len(prices) < 3:
            continue

        for i in range(1, len(prices) - 1):
            total_checks += 1
            # Approx convexity finite difference with unequal grid.
            h1 = strikes[i] - strikes[i - 1]
            h2 = strikes[i + 1] - strikes[i]
            if h1 <= 0 or h2 <= 0:
                continue
            second = 2 * (
                prices[i - 1] / (h1 * (h1 + h2))
                - prices[i] / (h1 * h2)
                + prices[i + 1] / (h2 * (h1 + h2))
            )
            if second < -1e-8:
                violations += 1

    ratio = (violations / total_checks) if total_checks else 0.0
    return {
        "checks": int(total_checks),
        "violations": int(violations),
        "violation_ratio": float(ratio),
    }



def calendar_monotonicity_violations(df: pd.DataFrame, call_col: str) -> Dict[str, float]:
    total_checks = 0
    violations = 0

    for _, g in df.groupby(["trade_date", "underlying", "strike"]):
        g = g.sort_values("ttm_years")
        prices = g[call_col].to_numpy(dtype=float)
        if len(prices) < 2:
            continue

        diffs = np.diff(prices)
        total_checks += len(diffs)
        violations += int(np.sum(diffs < -1e-8))

    ratio = (violations / total_checks) if total_checks else 0.0
    return {
        "checks": int(total_checks),
        "violations": int(violations),
        "violation_ratio": float(ratio),
    }



def spread_sanity(df: pd.DataFrame, bid_col: str, ask_col: str) -> Dict[str, float]:
    bid = df[bid_col].to_numpy(dtype=float)
    ask = df[ask_col].to_numpy(dtype=float)
    valid = ask >= bid
    spread = ask - bid

    return {
        "invalid_count": int(np.sum(~valid)),
        "invalid_ratio": float(np.mean(~valid)),
        "mean_spread": float(np.mean(spread)),
        "median_spread": float(np.median(spread)),
    }



def aggregate_arbitrage_diagnostics(df: pd.DataFrame, pred_prefix: str = "pred") -> Dict[str, Dict[str, float]]:
    call_mid_col = f"{pred_prefix}_call_mid"
    put_mid_col = f"{pred_prefix}_put_mid"
    call_bid_col = f"{pred_prefix}_call_bid"
    call_ask_col = f"{pred_prefix}_call_ask"

    return {
        "put_call_parity": put_call_parity_diagnostic(df, call_mid_col, put_mid_col),
        "butterfly_convexity": butterfly_convexity_violations(df, call_mid_col),
        "calendar_monotonicity": calendar_monotonicity_violations(df, call_mid_col),
        "spread_sanity_call": spread_sanity(df, call_bid_col, call_ask_col),
    }
