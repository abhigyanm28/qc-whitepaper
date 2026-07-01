"""Surface VAE with pointwise decoder for implied volatility surfaces."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import MLP


class SurfaceVAE(nn.Module):
    """Variational autoencoder for fixed-grid volatility surfaces."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        encoder_hidden_dims: Iterable[int],
        decoder_hidden_dims: Iterable[int],
        activation: str = "elu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        enc_hidden = list(encoder_hidden_dims)
        if len(enc_hidden) < 1:
            raise ValueError("encoder_hidden_dims must contain at least one layer")

        self.encoder_backbone = MLP(
            input_dim=input_dim,
            hidden_dims=enc_hidden,
            output_dim=enc_hidden[-1],
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            use_layer_norm=False,
        )
        self.mu_head = nn.Linear(enc_hidden[-1], latent_dim)
        self.logvar_head = nn.Linear(enc_hidden[-1], latent_dim)

        self.pointwise_decoder = MLP(
            input_dim=latent_dim + 2,
            hidden_dims=list(decoder_hidden_dims),
            output_dim=1,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            use_layer_norm=False,
        )

    def encode(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder_backbone(x_flat)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_pointwise(
        self,
        z: torch.Tensor,
        dK: torch.Tensor,
        T: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latent state and point coordinates to implied volatility."""
        if dK.dim() == 2:
            dK = dK.unsqueeze(0)
        if T.dim() == 2:
            T = T.unsqueeze(0)

        if dK.dim() != 3 or T.dim() != 3:
            raise ValueError("dK and T must be [batch, n_points, 1] or [n_points, 1]")

        batch_size = z.size(0)
        n_points = dK.size(1)

        if dK.size(0) == 1 and batch_size > 1:
            dK = dK.expand(batch_size, -1, -1)
            T = T.expand(batch_size, -1, -1)

        z_rep = z.unsqueeze(1).expand(-1, n_points, -1)
        decoder_input = torch.cat([z_rep, dK, T], dim=-1)
        flat_in = decoder_input.reshape(batch_size * n_points, -1)

        iv = F.softplus(self.pointwise_decoder(flat_in))
        return iv.reshape(batch_size, n_points)

    def forward(self, x_flat: torch.Tensor, dK: torch.Tensor, T: torch.Tensor) -> Dict[str, torch.Tensor]:
        z, mu, logvar = self.encode(x_flat)
        recon = self.decode_pointwise(z, dK, T)
        return {
            "reconstruction": recon,
            "z": z,
            "mu": mu,
            "logvar": logvar,
        }

    @torch.no_grad()
    def infer_latent(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Deterministic latent embedding (uses mu)."""
        h = self.encoder_backbone(x_flat)
        return self.mu_head(h)
