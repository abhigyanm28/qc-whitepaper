"""Training orchestration for Stage A/B/C pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import PricingGroupDataset, SurfaceDataset, build_pricing_groups
from src.training.stage_a_vae import StageATrainer
from src.training.stage_b_pricing import StageBTrainer
from src.training.stage_c_joint import StageCTrainer
from src.utils.splits import chronological_split


@dataclass
class TrainingArtifacts:
    histories: Dict[str, Dict]
    split_summary: Dict[str, int]


def evenly_subsample_groups(groups, max_groups: int):
    """Deterministically keep an evenly spaced subset of groups if needed."""
    if max_groups <= 0 or len(groups) <= max_groups:
        return groups
    idx = np.linspace(0, len(groups) - 1, max_groups, dtype=int)
    return [groups[int(i)] for i in idx]


def split_pricing_groups_by_date(groups, train_ratio: float, val_ratio: float, test_ratio: float):
    if not groups:
        raise ValueError("No pricing groups were created for Stage B/C.")

    gdf = pd.DataFrame(
        {
            "idx": list(range(len(groups))),
            "trade_date": [g.trade_date for g in groups],
        }
    )
    split = chronological_split(gdf, "trade_date", train_ratio, val_ratio, test_ratio)

    train_groups = [groups[i] for i in split.train["idx"].tolist()]
    val_groups = [groups[i] for i in split.val["idx"].tolist()]
    test_groups = [groups[i] for i in split.test["idx"].tolist()]
    return train_groups, val_groups, test_groups


class TrainingOrchestrator:
    """Run staged training with strict chronological splits."""

    def __init__(self, config: Dict, models: Dict, device: str = "cpu"):
        self.config = config
        self.models = models
        self.device = device

    def run(self, surfaces_df: pd.DataFrame, attached_pairs_df: pd.DataFrame) -> TrainingArtifacts:
        histories: Dict[str, Dict] = {}
        runtime_cfg = self.config.get("runtime", {})
        reuse_checkpoints = bool(runtime_cfg.get("reuse_checkpoints", True))
        skip_if_checkpoint = bool(runtime_cfg.get("skip_training_if_checkpoint_exists", True))

        split_cfg = self.config["split"]
        train_ratio = float(split_cfg["train_ratio"])
        val_ratio = float(split_cfg["val_ratio"])
        test_ratio = float(split_cfg["test_ratio"])

        # Stage A split on surfaces.
        surface_split = chronological_split(
            surfaces_df,
            date_col="trade_date",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        train_surface_ds = SurfaceDataset(surface_split.train)
        val_surface_ds = SurfaceDataset(surface_split.val)

        stage_a_cfg = self.config["stage_a"]
        train_loader_a = DataLoader(train_surface_ds, batch_size=int(stage_a_cfg["batch_size"]), shuffle=False)
        val_loader_a = DataLoader(val_surface_ds, batch_size=int(stage_a_cfg["batch_size"]), shuffle=False)

        if self.config["stage_a"].get("enabled", True):
            trainer_a = StageATrainer(self.models["vae"], self.config, device=self.device)
            stage_a_ckpt = Path(self.config["artifacts"]["stage_a_checkpoint"])

            if reuse_checkpoints and stage_a_ckpt.exists() and skip_if_checkpoint:
                trainer_a.load_checkpoint(str(stage_a_ckpt))
                histories["stage_a"] = {"status": ["loaded_existing_checkpoint"]}
            else:
                if reuse_checkpoints and stage_a_ckpt.exists():
                    trainer_a.load_checkpoint(str(stage_a_ckpt))
                result_a = trainer_a.train(
                    train_loader=train_loader_a,
                    val_loader=val_loader_a,
                    checkpoint_path=self.config["artifacts"]["stage_a_checkpoint"],
                )
                histories["stage_a"] = result_a.history

        # Stage B/C split on pricing groups.
        pricing_groups = build_pricing_groups(attached_pairs_df)
        train_groups, val_groups, test_groups = split_pricing_groups_by_date(
            pricing_groups, train_ratio, val_ratio, test_ratio
        )

        stage_b_cfg = self.config.get("stage_b", {})
        train_groups = evenly_subsample_groups(train_groups, int(stage_b_cfg.get("max_train_groups", 0)))
        val_groups = evenly_subsample_groups(val_groups, int(stage_b_cfg.get("max_val_groups", 0)))
        test_groups = evenly_subsample_groups(test_groups, int(stage_b_cfg.get("max_test_groups", 0)))

        passthrough_collate = lambda batch: batch[0]
        train_group_loader = DataLoader(
            PricingGroupDataset(train_groups),
            batch_size=1,
            shuffle=False,
            collate_fn=passthrough_collate,
        )
        val_group_loader = DataLoader(
            PricingGroupDataset(val_groups),
            batch_size=1,
            shuffle=False,
            collate_fn=passthrough_collate,
        )
        _ = val_group_loader  # reserved for future validation logic

        if self.config["stage_b"].get("enabled", True):
            trainer_b = StageBTrainer(
                vae=self.models["vae"],
                bid_ask_head=self.models["bid_ask"],
                weight_decoder=self.models["weight_decoder"],
                mc_engine=self.models["mc_engine"],
                config=self.config,
                device=self.device,
            )
            stage_b_ckpt = Path(self.config["artifacts"]["stage_b_checkpoint"])

            if reuse_checkpoints and stage_b_ckpt.exists() and skip_if_checkpoint:
                trainer_b.load_checkpoint(str(stage_b_ckpt))
                histories["stage_b"] = {"status": ["loaded_existing_checkpoint"]}
            else:
                if reuse_checkpoints and stage_b_ckpt.exists():
                    trainer_b.load_checkpoint(str(stage_b_ckpt))
                result_b = trainer_b.train(
                    group_loader=train_group_loader,
                    checkpoint_path=self.config["artifacts"]["stage_b_checkpoint"],
                )
                histories["stage_b"] = result_b.history

        if self.config["stage_c"].get("enabled", True):
            trainer_c = StageCTrainer(
                vae=self.models["vae"],
                bid_ask_head=self.models["bid_ask"],
                weight_decoder=self.models["weight_decoder"],
                mc_engine=self.models["mc_engine"],
                config=self.config,
                device=self.device,
            )
            stage_c_ckpt = Path(self.config["artifacts"]["stage_c_checkpoint"])

            if reuse_checkpoints and stage_c_ckpt.exists() and skip_if_checkpoint:
                trainer_c.load_checkpoint(str(stage_c_ckpt))
                histories["stage_c"] = {"status": ["loaded_existing_checkpoint"]}
            else:
                if reuse_checkpoints and stage_c_ckpt.exists():
                    trainer_c.load_checkpoint(str(stage_c_ckpt))
                result_c = trainer_c.train(
                    group_loader=train_group_loader,
                    checkpoint_path=self.config["artifacts"]["stage_c_checkpoint"],
                )
                histories["stage_c"] = result_c.history

        split_summary = {
            "surface_train": len(surface_split.train),
            "surface_val": len(surface_split.val),
            "surface_test": len(surface_split.test),
            "group_train": len(train_groups),
            "group_val": len(val_groups),
            "group_test": len(test_groups),
        }

        return TrainingArtifacts(histories=histories, split_summary=split_summary)
