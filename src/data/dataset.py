"""Dataset builders for staged training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.schema import enforce_call_put_pairing
from src.utils.io import save_dataframe


try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover
    torch = None
    Dataset = object



def parse_surface_vector(row: pd.Series) -> np.ndarray:
    return np.array(json.loads(row["surface_vector_json"]), dtype=np.float32)


def parse_surface_grids(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    strike_grid = np.array(json.loads(row["strike_grid_json"]), dtype=np.float32)
    maturity_grid = np.array(json.loads(row["maturity_grid_json"]), dtype=np.float32)
    return strike_grid, maturity_grid


def attach_surfaces_to_pairs(paired_df: pd.DataFrame, surfaces_df: pd.DataFrame) -> pd.DataFrame:
    """Attach surface_id and surface vector metadata to paired options rows."""
    key_cols = ["trade_date", "underlying"]
    surface_cols = [
        "trade_date",
        "underlying",
        "surface_id",
        "surface_vector_json",
        "strike_grid_json",
        "maturity_grid_json",
        "quality_score",
        "atm_iv",
    ]
    merged = paired_df.merge(
        surfaces_df[surface_cols],
        on=key_cols,
        how="inner",
        validate="many_to_one",
    )
    return merged


def build_and_save_paired_options(
    canonical_df: pd.DataFrame,
    output_path: str | None = None,
) -> pd.DataFrame:
    """Build strict call/put paired dataset and optionally persist it."""
    paired = enforce_call_put_pairing(canonical_df)
    if output_path:
        save_dataframe(paired, output_path)
    return paired


@dataclass
class PricingGroup:
    trade_date: pd.Timestamp
    underlying: str
    expiry: pd.Timestamp
    surface_vector: np.ndarray
    strike_grid: np.ndarray
    maturity_grid: np.ndarray
    strikes: np.ndarray
    ttm_years: np.ndarray
    moneyness: np.ndarray
    spot: float
    rate: float
    call_bid: np.ndarray
    call_ask: np.ndarray
    put_bid: np.ndarray
    put_ask: np.ndarray
    call_mid: np.ndarray
    put_mid: np.ndarray
    call_iv: np.ndarray
    put_iv: np.ndarray



def build_pricing_groups(attached_df: pd.DataFrame, min_contracts_per_group: int = 8) -> List[PricingGroup]:
    """Create grouped pricing samples by (date, underlying, expiry)."""
    groups: List[PricingGroup] = []

    for (trade_date, underlying, expiry), g in attached_df.groupby(["trade_date", "underlying", "expiry"]):
        g = g.sort_values("strike")
        if len(g) < min_contracts_per_group:
            continue

        srow = g.iloc[0]
        surface_vector = np.array(json.loads(srow["surface_vector_json"]), dtype=np.float32)
        strike_grid = np.array(json.loads(srow["strike_grid_json"]), dtype=np.float32)
        maturity_grid = np.array(json.loads(srow["maturity_grid_json"]), dtype=np.float32)

        groups.append(
            PricingGroup(
                trade_date=pd.Timestamp(trade_date),
                underlying=str(underlying),
                expiry=pd.Timestamp(expiry),
                surface_vector=surface_vector,
                strike_grid=strike_grid,
                maturity_grid=maturity_grid,
                strikes=g["strike"].to_numpy(dtype=np.float32),
                ttm_years=g["ttm_years"].to_numpy(dtype=np.float32),
                moneyness=g["moneyness"].to_numpy(dtype=np.float32),
                spot=float(g["underlying_spot"].median()),
                rate=float(g["r"].median()),
                call_bid=g["call_bid"].to_numpy(dtype=np.float32),
                call_ask=g["call_ask"].to_numpy(dtype=np.float32),
                put_bid=g["put_bid"].to_numpy(dtype=np.float32),
                put_ask=g["put_ask"].to_numpy(dtype=np.float32),
                call_mid=g["call_mid"].to_numpy(dtype=np.float32),
                put_mid=g["put_mid"].to_numpy(dtype=np.float32),
                call_iv=g["call_iv"].to_numpy(dtype=np.float32),
                put_iv=g["put_iv"].to_numpy(dtype=np.float32),
            )
        )

    return groups


class SurfaceDataset(Dataset):
    """PyTorch dataset of fixed-grid surfaces for Stage A."""

    def __init__(self, surfaces_df: pd.DataFrame):
        if torch is None:
            raise RuntimeError("PyTorch is required to construct SurfaceDataset.")

        self.surfaces = surfaces_df.reset_index(drop=True)
        if self.surfaces.empty:
            raise ValueError("SurfaceDataset cannot be created from empty dataframe.")

        first = self.surfaces.iloc[0]
        self.strike_grid = np.array(json.loads(first["strike_grid_json"]), dtype=np.float32)
        self.maturity_grid = np.array(json.loads(first["maturity_grid_json"]), dtype=np.float32)

        sk, tm = np.meshgrid(self.strike_grid, self.maturity_grid, indexing="ij")
        self.dk_coords = sk.reshape(-1).astype(np.float32)
        self.t_coords = tm.reshape(-1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.surfaces)

    def __getitem__(self, idx: int):
        row = self.surfaces.iloc[idx]
        x_flat = np.array(json.loads(row["surface_vector_json"]), dtype=np.float32)

        item = {
            "surface_id": row["surface_id"],
            "x_flat": torch.tensor(x_flat, dtype=torch.float32),
            "dK": torch.tensor(self.dk_coords, dtype=torch.float32).unsqueeze(-1),
            "T": torch.tensor(self.t_coords, dtype=torch.float32).unsqueeze(-1),
            "atm_iv": torch.tensor([row["atm_iv"]], dtype=torch.float32),
            "quality_score": torch.tensor([row["quality_score"]], dtype=torch.float32),
        }
        return item


class PricingGroupDataset(Dataset):
    """PyTorch dataset of grouped market slices for Stage B/C."""

    def __init__(self, groups: List[PricingGroup]):
        if torch is None:
            raise RuntimeError("PyTorch is required to construct PricingGroupDataset.")
        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int):
        g = self.groups[idx]
        return {
            "trade_date": g.trade_date,
            "underlying": g.underlying,
            "expiry": g.expiry,
            "surface_vector": torch.tensor(g.surface_vector, dtype=torch.float32),
            "strikes": torch.tensor(g.strikes, dtype=torch.float32),
            "ttm_years": torch.tensor(g.ttm_years, dtype=torch.float32),
            "moneyness": torch.tensor(g.moneyness, dtype=torch.float32),
            "spot": torch.tensor([g.spot], dtype=torch.float32),
            "rate": torch.tensor([g.rate], dtype=torch.float32),
            "call_bid": torch.tensor(g.call_bid, dtype=torch.float32),
            "call_ask": torch.tensor(g.call_ask, dtype=torch.float32),
            "put_bid": torch.tensor(g.put_bid, dtype=torch.float32),
            "put_ask": torch.tensor(g.put_ask, dtype=torch.float32),
            "call_mid": torch.tensor(g.call_mid, dtype=torch.float32),
            "put_mid": torch.tensor(g.put_mid, dtype=torch.float32),
            "call_iv": torch.tensor(g.call_iv, dtype=torch.float32),
            "put_iv": torch.tensor(g.put_iv, dtype=torch.float32),
        }
