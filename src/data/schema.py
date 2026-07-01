"""Canonical market schema and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


CANONICAL_REQUIRED_COLUMNS: List[str] = [
    "trade_date",
    "underlying",
    "expiry",
    "strike",
    "option_type",
    "bid",
    "ask",
    "mid",
    "volume",
    "open_interest",
    "underlying_spot",
    "r",
]

CANONICAL_OPTIONAL_COLUMNS: List[str] = [
    "implied_volatility",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "dividend_yield",
]

ALL_CANONICAL_COLUMNS: List[str] = CANONICAL_REQUIRED_COLUMNS + CANONICAL_OPTIONAL_COLUMNS


@dataclass
class SchemaReport:
    rows_before: int
    rows_after: int
    dropped_rows: int
    warnings: List[str]



def _coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df



def ensure_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure dataframe includes all canonical columns (missing optional become NaN)."""
    out = df.copy()
    for col in CANONICAL_REQUIRED_COLUMNS:
        if col not in out.columns:
            raise ValueError(f"Missing required canonical column: {col}")
    for col in CANONICAL_OPTIONAL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    ordered_cols = ALL_CANONICAL_COLUMNS + [
        c for c in out.columns if c not in ALL_CANONICAL_COLUMNS
    ]
    return out[ordered_cols]



def validate_and_clean_canonical(df: pd.DataFrame) -> tuple[pd.DataFrame, SchemaReport]:
    """Validate canonical schema and remove invalid rows."""
    warnings: List[str] = []
    rows_before = len(df)

    cleaned = ensure_canonical_columns(df)

    cleaned["trade_date"] = pd.to_datetime(cleaned["trade_date"], errors="coerce", utc=True).dt.tz_convert(None)
    cleaned["expiry"] = pd.to_datetime(cleaned["expiry"], errors="coerce", utc=True).dt.tz_convert(None)
    cleaned["underlying"] = cleaned["underlying"].astype(str).str.upper().str.strip()
    cleaned["option_type"] = cleaned["option_type"].astype(str).str.upper().str.strip()

    numeric_cols = [
        "strike",
        "bid",
        "ask",
        "mid",
        "volume",
        "open_interest",
        "underlying_spot",
        "r",
        "implied_volatility",
        "delta",
        "gamma",
        "vega",
        "theta",
        "rho",
        "dividend_yield",
    ]
    cleaned = _coerce_numeric(cleaned, numeric_cols)

    valid_option_type = cleaned["option_type"].isin(["CALL", "PUT"])
    if (~valid_option_type).any():
        warnings.append("Dropped rows with invalid option_type values.")

    basic_valid = (
        cleaned["trade_date"].notna()
        & cleaned["expiry"].notna()
        & cleaned["underlying"].ne("")
        & valid_option_type
        & cleaned["strike"].gt(0)
        & cleaned["underlying_spot"].gt(0)
        & cleaned["ask"].gt(0)
        & cleaned["bid"].ge(0)
        & cleaned["ask"].ge(cleaned["bid"])
    )

    if (~basic_valid).any():
        warnings.append("Dropped rows that fail market sanity constraints.")

    cleaned = cleaned[basic_valid].copy()

    # Recompute mid from bid/ask to avoid source inconsistencies.
    cleaned["mid"] = (cleaned["bid"] + cleaned["ask"]) / 2.0

    # Core derived fields used across training/evaluation.
    cleaned["ttm_days"] = (cleaned["expiry"] - cleaned["trade_date"]).dt.days
    cleaned["ttm_years"] = cleaned["ttm_days"] / 365.25
    cleaned["moneyness"] = cleaned["strike"] / cleaned["underlying_spot"]
    cleaned["log_moneyness"] = np.log(cleaned["moneyness"])

    positive_ttm = cleaned["ttm_years"] > 0
    if (~positive_ttm).any():
        warnings.append("Dropped expired or same-day contracts (ttm <= 0).")
        cleaned = cleaned[positive_ttm].copy()

    rows_after = len(cleaned)
    report = SchemaReport(
        rows_before=rows_before,
        rows_after=rows_after,
        dropped_rows=max(0, rows_before - rows_after),
        warnings=warnings,
    )

    return cleaned.reset_index(drop=True), report



def enforce_call_put_pairing(canonical_df: pd.DataFrame) -> pd.DataFrame:
    """Return paired call/put dataset with exact date-expiry-strike alignment."""
    key_cols = ["trade_date", "underlying", "expiry", "strike"]

    calls = canonical_df[canonical_df["option_type"] == "CALL"].copy()
    puts = canonical_df[canonical_df["option_type"] == "PUT"].copy()

    call_cols = {
        "bid": "call_bid",
        "ask": "call_ask",
        "mid": "call_mid",
        "volume": "call_volume",
        "open_interest": "call_open_interest",
        "implied_volatility": "call_iv",
    }
    put_cols = {
        "bid": "put_bid",
        "ask": "put_ask",
        "mid": "put_mid",
        "volume": "put_volume",
        "open_interest": "put_open_interest",
        "implied_volatility": "put_iv",
    }

    calls = calls[key_cols + [
        "bid", "ask", "mid", "volume", "open_interest", "implied_volatility",
        "underlying_spot", "r", "ttm_days", "ttm_years", "moneyness", "log_moneyness"
    ]].rename(columns=call_cols)
    puts = puts[key_cols + ["bid", "ask", "mid", "volume", "open_interest", "implied_volatility"]].rename(columns=put_cols)

    paired = calls.merge(puts, on=key_cols, how="inner", validate="one_to_one")

    paired["parity_rhs"] = paired["underlying_spot"] - paired["strike"] * np.exp(-paired["r"] * paired["ttm_years"])
    paired["parity_gap_mid"] = (paired["call_mid"] - paired["put_mid"]) - paired["parity_rhs"]

    return paired.sort_values(["trade_date", "underlying", "expiry", "strike"]).reset_index(drop=True)
