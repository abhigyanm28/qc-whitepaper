"""Build implied-volatility surfaces from canonical options data."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils.io import save_dataframe


logger = logging.getLogger(__name__)


@dataclass
class SurfaceBuildResult:
    surfaces: pd.DataFrame
    metadata: pd.DataFrame


class SurfaceBuilder:
    """Construct fixed-grid daily implied-volatility surfaces."""

    def __init__(self, config: Dict):
        self.config = config
        self.data_cfg = config.get("data", {})
        self.surface_cfg = self.data_cfg.get("surface", {})
        self.paths_cfg = config.get("paths", {})

        self.option_type = str(self.surface_cfg.get("option_type_for_surface", "CALL")).upper()
        self.strike_offset_min = float(self.surface_cfg.get("strike_offset_min", -0.30))
        self.strike_offset_max = float(self.surface_cfg.get("strike_offset_max", 0.30))
        self.n_strike_bins = int(self.surface_cfg.get("n_strike_bins", 21))
        self.maturity_min = float(self.surface_cfg.get("maturity_min_years", 1.0 / 365.25))
        self.maturity_max = float(self.surface_cfg.get("maturity_max_years", 2.0))
        self.n_maturity_bins = int(self.surface_cfg.get("n_maturity_bins", 12))

        self.strike_grid = np.linspace(self.strike_offset_min, self.strike_offset_max, self.n_strike_bins)
        self.maturity_grid = np.linspace(self.maturity_min, self.maturity_max, self.n_maturity_bins)

    def build(self, canonical_df: pd.DataFrame, persist: bool = True) -> SurfaceBuildResult:
        """Build fixed-size implied-vol surfaces grouped by trade_date and underlying."""
        df = canonical_df.copy()
        df = df[df["option_type"] == self.option_type].copy()
        df = df[df["implied_volatility"].notna()].copy()
        df = df[df["implied_volatility"] > 0].copy()

        if df.empty:
            raise RuntimeError(
                "No implied-volatility rows available for surface building. "
                "Ensure provider returns impliedVolatility or enrich the dataset first."
            )

        df["strike_offset"] = (df["strike"] / df["underlying_spot"]) - 1.0
        df = df[(df["strike_offset"] >= self.strike_offset_min) & (df["strike_offset"] <= self.strike_offset_max)]
        df = df[(df["ttm_years"] >= self.maturity_min) & (df["ttm_years"] <= self.maturity_max)]

        if df.empty:
            raise RuntimeError("No rows remain after surface grid filtering.")

        groups = df.groupby(["trade_date", "underlying"], as_index=False)

        surface_rows: List[Dict] = []
        meta_rows: List[Dict] = []

        for (trade_date, underlying), g in groups:
            matrix, missing_ratio, quality_score = self._build_single_surface(g)
            surface_id = f"{underlying}_{pd.Timestamp(trade_date).strftime('%Y%m%d')}"

            surface_vector = matrix.reshape(-1)
            atm_idx = self._atm_index()
            atm_iv = float(surface_vector[atm_idx])

            row = {
                "surface_id": surface_id,
                "trade_date": pd.Timestamp(trade_date),
                "underlying": underlying,
                "option_type": self.option_type,
                "n_contracts": int(len(g)),
                "missing_ratio_before_interp": float(missing_ratio),
                "quality_score": float(quality_score),
                "underlying_spot": float(g["underlying_spot"].median()),
                "r": float(g["r"].median()),
                "atm_iv": atm_iv,
                "iv_median": float(np.median(surface_vector)),
                "n_strike_bins": self.n_strike_bins,
                "n_maturity_bins": self.n_maturity_bins,
                "strike_grid_json": json.dumps(self.strike_grid.tolist()),
                "maturity_grid_json": json.dumps(self.maturity_grid.tolist()),
                "surface_vector_json": json.dumps(surface_vector.tolist()),
            }
            surface_rows.append(row)

            meta_rows.append(
                {
                    "surface_id": surface_id,
                    "trade_date": pd.Timestamp(trade_date),
                    "underlying": underlying,
                    "quality_score": float(quality_score),
                    "missing_ratio_before_interp": float(missing_ratio),
                    "n_contracts": int(len(g)),
                }
            )

        surfaces_df = pd.DataFrame(surface_rows).sort_values(["trade_date", "underlying"]).reset_index(drop=True)
        meta_df = pd.DataFrame(meta_rows).sort_values(["trade_date", "underlying"]).reset_index(drop=True)

        if persist:
            save_dataframe(surfaces_df, self.paths_cfg["surfaces_file"])
            save_dataframe(meta_df, self.paths_cfg["surface_meta_file"])
            logger.info("Saved surfaces to %s", self.paths_cfg["surfaces_file"])

        return SurfaceBuildResult(surfaces=surfaces_df, metadata=meta_df)

    def _build_single_surface(self, frame: pd.DataFrame) -> Tuple[np.ndarray, float, float]:
        strike_idx = np.array([self._nearest_idx(v, self.strike_grid) for v in frame["strike_offset"].to_numpy()])
        mat_idx = np.array([self._nearest_idx(v, self.maturity_grid) for v in frame["ttm_years"].to_numpy()])

        matrix = np.full((self.n_strike_bins, self.n_maturity_bins), np.nan, dtype=float)

        temp = pd.DataFrame(
            {
                "s_idx": strike_idx,
                "t_idx": mat_idx,
                "iv": frame["implied_volatility"].to_numpy(),
            }
        )
        agg = temp.groupby(["s_idx", "t_idx"], as_index=False)["iv"].mean()
        matrix[agg["s_idx"].to_numpy(), agg["t_idx"].to_numpy()] = agg["iv"].to_numpy()

        missing_ratio = float(np.isnan(matrix).mean())

        mdf = pd.DataFrame(matrix)
        mdf = mdf.interpolate(axis=0, limit_direction="both")
        mdf = mdf.interpolate(axis=1, limit_direction="both")
        mdf = mdf.ffill(axis=0).bfill(axis=0).ffill(axis=1).bfill(axis=1)

        filled = mdf.to_numpy(dtype=float)
        if np.isnan(filled).any():
            global_med = float(np.nanmedian(matrix)) if not np.isnan(np.nanmedian(matrix)) else 0.25
            filled = np.where(np.isnan(filled), global_med, filled)

        outlier_ratio = float(np.mean((filled <= 0.0) | (filled > 3.0)))
        quality_score = max(0.0, 1.0 - missing_ratio - 0.25 * outlier_ratio)

        return filled, missing_ratio, quality_score

    def _nearest_idx(self, value: float, grid: np.ndarray) -> int:
        return int(np.argmin(np.abs(grid - value)))

    def _atm_index(self) -> int:
        strike_center = self._nearest_idx(0.0, self.strike_grid)
        maturity_center = self._nearest_idx(30.0 / 365.25, self.maturity_grid)
        return strike_center * self.n_maturity_bins + maturity_center
