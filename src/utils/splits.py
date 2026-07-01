"""Chronological splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame



def chronological_split(
    df: pd.DataFrame,
    date_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> SplitResult:
    """Strict chronological split by date."""
    if df.empty:
        raise ValueError("Cannot split empty dataframe.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")

    ordered = df.sort_values(date_col).reset_index(drop=True)
    unique_dates = ordered[date_col].drop_duplicates().sort_values().tolist()

    if len(unique_dates) < 3:
        raise ValueError(
            "Need at least 3 unique dates for train/val/test chronological split."
        )

    n_dates = len(unique_dates)
    train_cut = max(1, int(n_dates * train_ratio))
    val_cut = max(train_cut + 1, int(n_dates * (train_ratio + val_ratio)))

    train_dates = set(unique_dates[:train_cut])
    val_dates = set(unique_dates[train_cut:val_cut])
    test_dates = set(unique_dates[val_cut:])

    train_df = ordered[ordered[date_col].isin(train_dates)].copy()
    val_df = ordered[ordered[date_col].isin(val_dates)].copy()
    test_df = ordered[ordered[date_col].isin(test_dates)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Chronological split produced an empty subset. Increase data coverage."
        )

    return SplitResult(train=train_df, val=val_df, test=test_df)


def split_dict(result: SplitResult) -> Dict[str, pd.DataFrame]:
    """Return split result as dictionary."""
    return {"train": result.train, "val": result.val, "test": result.test}
