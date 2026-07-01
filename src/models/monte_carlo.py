"""Monte Carlo path engine for vanilla and exotic pricing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class MonteCarloConfig:
    num_paths: int
    num_steps: int
    dt: float
    model: str = "geometric_brownian"
    seed: int = 42


class MonteCarloEngine:
    """Generate paths and compute weighted option prices."""

    def __init__(self, cfg: MonteCarloConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.rng = np.random.default_rng(cfg.seed)

    def generate_paths(
        self,
        spot: float,
        vol: float,
        maturity_years: float,
        rate: float,
        dividend_yield: float = 0.0,
    ) -> torch.Tensor:
        """Generate simulation paths up to maturity under selected diffusion."""
        maturity_years = max(float(maturity_years), 1e-6)
        n_steps = max(2, int(np.ceil(maturity_years / self.cfg.dt)))
        dt = maturity_years / (n_steps - 1)

        paths = np.zeros((self.cfg.num_paths, n_steps), dtype=np.float32)
        paths[:, 0] = float(spot)

        z = self.rng.standard_normal((self.cfg.num_paths, n_steps - 1)).astype(np.float32)
        drift = float(rate - dividend_yield)

        for t in range(1, n_steps):
            if self.cfg.model == "bachelier":
                paths[:, t] = (
                    paths[:, t - 1]
                    + drift * paths[:, t - 1] * dt
                    + float(vol) * np.sqrt(dt) * z[:, t - 1]
                )
            else:  # geometric_brownian
                paths[:, t] = paths[:, t - 1] * np.exp(
                    (drift - 0.5 * float(vol) ** 2) * dt + float(vol) * np.sqrt(dt) * z[:, t - 1]
                )

        return torch.tensor(paths, dtype=torch.float32, device=self.device)

    def price_vanilla(
        self,
        paths: torch.Tensor,
        strikes: torch.Tensor,
        rate: float,
        maturity_years: float,
        option_type: str,
    ) -> torch.Tensor:
        """Unweighted Monte Carlo vanilla prices."""
        st = paths[:, -1].unsqueeze(-1)
        strikes = strikes.reshape(1, -1)

        if option_type.lower() == "call":
            payoffs = torch.clamp(st - strikes, min=0.0)
        else:
            payoffs = torch.clamp(strikes - st, min=0.0)

        discount = torch.exp(torch.tensor(-rate * maturity_years, device=paths.device))
        return discount * payoffs.mean(dim=0)

    def price_vanilla_weighted(
        self,
        paths: torch.Tensor,
        weights: torch.Tensor,
        strikes: torch.Tensor,
        rate: float,
        maturity_years: float,
        option_type: str,
    ) -> torch.Tensor:
        """Weighted Monte Carlo vanilla prices using path weights."""
        st = paths[:, -1].unsqueeze(-1)
        strikes = strikes.reshape(1, -1)

        if option_type.lower() == "call":
            payoffs = torch.clamp(st - strikes, min=0.0)
        else:
            payoffs = torch.clamp(strikes - st, min=0.0)

        if weights.dim() == 2:
            weights = weights.squeeze(0)
        weights = weights / (weights.sum() + 1e-12)

        discount = torch.exp(torch.tensor(-rate * maturity_years, device=paths.device))
        return discount * (weights.unsqueeze(-1) * payoffs).sum(dim=0)

    def price_barrier_weighted(
        self,
        paths: torch.Tensor,
        weights: torch.Tensor,
        strike: float,
        barrier: float,
        rate: float,
        maturity_years: float,
        barrier_type: str = "up_and_out",
        option_type: str = "call",
    ) -> torch.Tensor:
        """Weighted barrier option pricing for exotic demonstration."""
        weights = weights.reshape(-1)
        weights = weights / (weights.sum() + 1e-12)

        if barrier_type == "up_and_out":
            alive = (paths.max(dim=1).values < barrier)
        elif barrier_type == "down_and_out":
            alive = (paths.min(dim=1).values > barrier)
        elif barrier_type == "up_and_in":
            alive = (paths.max(dim=1).values >= barrier)
        elif barrier_type == "down_and_in":
            alive = (paths.min(dim=1).values <= barrier)
        else:
            raise ValueError(f"Unsupported barrier_type: {barrier_type}")

        st = paths[:, -1]
        if option_type.lower() == "call":
            payoff = torch.clamp(st - strike, min=0.0)
        else:
            payoff = torch.clamp(strike - st, min=0.0)

        payoff = payoff * alive.float()
        discount = torch.exp(torch.tensor(-rate * maturity_years, device=paths.device))
        return discount * torch.sum(weights * payoff)

    @staticmethod
    def martingale_gap(paths: torch.Tensor, weights: torch.Tensor, spot: float, rate: float, maturity_years: float) -> torch.Tensor:
        """Return martingale diagnostic gap E[S_T]-S_0*exp(rT)."""
        if weights.dim() == 2:
            weights = weights.squeeze(0)
        weights = weights / (weights.sum() + 1e-12)
        lhs = torch.sum(weights * paths[:, -1])
        rhs = torch.tensor(spot * np.exp(rate * maturity_years), dtype=paths.dtype, device=paths.device)
        return lhs - rhs
