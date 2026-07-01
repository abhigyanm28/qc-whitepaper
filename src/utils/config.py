"""Utility helpers for loading YAML config files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def merge_dicts(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge overlay values into base dictionary."""
    merged = dict(base)
    for key, value in overlay.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_all_configs(config_dir: str | Path = "configs") -> Dict[str, Any]:
    """Load all project config files and return one merged dictionary."""
    config_dir = Path(config_dir)
    files = [
        config_dir / "data.yaml",
        config_dir / "model.yaml",
        config_dir / "train.yaml",
        config_dir / "eval.yaml",
    ]
    merged: Dict[str, Any] = {}
    for file_path in files:
        merged = merge_dicts(merged, load_yaml(file_path))
    return merged
