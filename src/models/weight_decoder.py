"""Latent-to-path-weight decoder for weighted Monte Carlo."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import MLP


class WeightDecoder(nn.Module):
    """Map latent coordinates to risk-neutral path weights."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: Iterable[int],
        num_paths: int,
        activation: str = "elu",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_paths = num_paths
        hdims = list(hidden_dims)
        if len(hdims) < 1:
            raise ValueError("hidden_dims must contain at least one layer")

        self.backbone = MLP(
            input_dim=latent_dim,
            hidden_dims=hdims,
            output_dim=hdims[-1],
            activation=activation,
            dropout=dropout,
            # Stage B/C currently trains one pricing group at a time, so BatchNorm
            # is unstable (batch size = 1). LayerNorm is batch-size agnostic.
            use_batch_norm=False,
            use_layer_norm=True,
        )
        self.logits = nn.Linear(hdims[-1], num_paths)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.backbone(z)
        return F.softmax(self.logits(h), dim=-1)
