"""I/O utilities for artifacts and datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import pickle

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists and return it as Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save dataframe as parquet or csv depending on suffix."""
    path = Path(path)
    ensure_dir(path.parent)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load dataframe from parquet or csv based on suffix."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def save_json(obj: Any, path: str | Path) -> None:
    """Save Python object as JSON."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)


def save_pickle(obj: Any, path: str | Path) -> None:
    """Serialize object with pickle."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path: str | Path) -> Any:
    """Load object from pickle file."""
    with open(path, "rb") as handle:
        return pickle.load(handle)
