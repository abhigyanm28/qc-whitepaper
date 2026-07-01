"""Loss functions for staged deep weighted Monte Carlo training."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F



def vae_loss(
    x_true: torch.Tensor,
    x_recon: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    n_strikes: int,
    n_maturities: int,
    beta_kl: float,
    lambda_smoothness: float,
) -> Dict[str, torch.Tensor]:
    """VAE reconstruction + KL + smoothness penalties."""
    recon = F.mse_loss(x_recon, x_true)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # Smoothness across 2D surface neighbors.
    batch = x_recon.size(0)
    surface = x_recon.reshape(batch, n_strikes, n_maturities)
    ds = surface[:, 1:, :] - surface[:, :-1, :]
    dt = surface[:, :, 1:] - surface[:, :, :-1]
    smooth = (ds.pow(2).mean() + dt.pow(2).mean())

    total = recon + beta_kl * kl + lambda_smoothness * smooth
    return {
        "total": total,
        "reconstruction": recon,
        "kl": kl,
        "smoothness": smooth,
    }



def bid_ask_supervised_loss(
    preds: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Bid/ask regression loss."""
    call_bid = F.mse_loss(preds["call_bid"].reshape(-1), targets["call_bid"].reshape(-1))
    call_ask = F.mse_loss(preds["call_ask"].reshape(-1), targets["call_ask"].reshape(-1))
    put_bid = F.mse_loss(preds["put_bid"].reshape(-1), targets["put_bid"].reshape(-1))
    put_ask = F.mse_loss(preds["put_ask"].reshape(-1), targets["put_ask"].reshape(-1))

    spread_pen = (
        F.relu(preds["call_bid"] - preds["call_ask"]).mean()
        + F.relu(preds["put_bid"] - preds["put_ask"]).mean()
    )

    total = call_bid + call_ask + put_bid + put_ask + 10.0 * spread_pen
    return {
        "total": total,
        "call_bid": call_bid,
        "call_ask": call_ask,
        "put_bid": put_bid,
        "put_ask": put_ask,
        "spread_constraint": spread_pen,
    }



def put_call_parity_penalty(
    call_mid: torch.Tensor,
    put_mid: torch.Tensor,
    spot: torch.Tensor,
    strikes: torch.Tensor,
    rate: torch.Tensor,
    maturity: torch.Tensor,
) -> torch.Tensor:
    """Mean squared put-call parity gap."""
    rhs = spot.reshape(-1, 1) - strikes.reshape(1, -1) * torch.exp(-rate.reshape(-1, 1) * maturity.reshape(1, -1))
    lhs = call_mid.reshape(1, -1) - put_mid.reshape(1, -1)
    return torch.mean((lhs - rhs) ** 2)



def weighted_mc_loss(
    weights: torch.Tensor,
    wmc_call_prices: torch.Tensor,
    wmc_put_prices: torch.Tensor,
    market_call_mid: torch.Tensor,
    market_put_mid: torch.Tensor,
    martingale_gap: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Weighted MC fit + entropy regularization + martingale penalty."""
    fit_call = F.mse_loss(wmc_call_prices.reshape(-1), market_call_mid.reshape(-1))
    fit_put = F.mse_loss(wmc_put_prices.reshape(-1), market_put_mid.reshape(-1))
    fit = fit_call + fit_put

    # Maximize entropy -> minimize negative entropy.
    entropy = -torch.sum(weights * torch.log(weights + 1e-12))
    entropy_reg = -entropy / weights.numel()

    martingale = martingale_gap.pow(2)
    total = fit + 0.01 * entropy_reg + 0.05 * martingale

    return {
        "total": total,
        "fit": fit,
        "fit_call": fit_call,
        "fit_put": fit_put,
        "entropy_reg": entropy_reg,
        "martingale": martingale,
    }
