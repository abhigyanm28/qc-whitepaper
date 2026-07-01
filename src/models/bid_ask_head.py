"""Bid/ask pricing head with monotonic spread constraint."""

from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import MLP


class BidAskHead(nn.Module):
    """Predict call and put bid/ask prices from latent + market features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int],
        activation: str = "gelu",
        dropout: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()

        hidden_dims = list(hidden_dims)
        self.backbone = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=hidden_dims[-1],
            activation=activation,
            dropout=dropout,
            use_batch_norm=False,
            use_layer_norm=use_layer_norm,
        )

        # Separate heads for call and put, each as [base_price, spread].
        hdim = hidden_dims[-1]
        self.call_head = nn.Linear(hdim, 2)
        self.put_head = nn.Linear(hdim, 2)

    def _project_bid_ask(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = F.softplus(raw[:, 0:1])
        spread = F.softplus(raw[:, 1:2])
        bid = base
        ask = base + spread
        mid = 0.5 * (bid + ask)
        return bid, ask, mid

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.backbone(features)

        call_raw = self.call_head(h)
        put_raw = self.put_head(h)

        call_bid, call_ask, call_mid = self._project_bid_ask(call_raw)
        put_bid, put_ask, put_mid = self._project_bid_ask(put_raw)

        return {
            "call_bid": call_bid,
            "call_ask": call_ask,
            "call_mid": call_mid,
            "put_bid": put_bid,
            "put_ask": put_ask,
            "put_mid": put_mid,
        }
