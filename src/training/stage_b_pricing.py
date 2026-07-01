"""Stage B: Train bid/ask head and weight decoder with frozen VAE encoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.models.monte_carlo import MonteCarloEngine
from src.training.losses import (
    bid_ask_supervised_loss,
    put_call_parity_penalty,
    weighted_mc_loss,
)


@dataclass
class StageBResult:
    history: Dict[str, List[float]]


class StageBTrainer:
    """Stage B trainer: frozen VAE + train bid/ask and WMC decoder."""

    def __init__(
        self,
        vae,
        bid_ask_head,
        weight_decoder,
        mc_engine: MonteCarloEngine,
        config: Dict,
        device: str = "cpu",
    ):
        self.vae = vae.to(device)
        self.bid_ask = bid_ask_head.to(device)
        self.weight_decoder = weight_decoder.to(device)
        self.mc_engine = mc_engine
        self.cfg = config
        self.device = device

        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.eval()

        stage_cfg = config["stage_b"]
        self.epochs = int(stage_cfg["epochs"])
        self.grad_clip = float(stage_cfg.get("gradient_clip", 1.0))
        self.loss_w = stage_cfg["loss_weights"]

        self.opt_bidask = optim.Adam(
            self.bid_ask.parameters(),
            lr=float(stage_cfg["learning_rate_bid_ask"]),
            weight_decay=float(stage_cfg["weight_decay"]),
        )
        self.opt_wd = optim.Adam(
            self.weight_decoder.parameters(),
            lr=float(stage_cfg["learning_rate_weight_decoder"]),
            weight_decay=float(stage_cfg["weight_decay"]),
        )

    def _unpack_group(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                out[key] = val.to(self.device)
            else:
                out[key] = val

        # DataLoader with batch_size=1 wraps vectors into leading dim.
        for key in [
            "surface_vector",
            "strikes",
            "ttm_years",
            "moneyness",
            "call_bid",
            "call_ask",
            "put_bid",
            "put_ask",
            "call_mid",
            "put_mid",
        ]:
            out[key] = out[key].squeeze(0)

        out["spot"] = out["spot"].reshape(-1)[0]
        out["rate"] = out["rate"].reshape(-1)[0]
        return out

    def train(self, group_loader: DataLoader, checkpoint_path: str | None = None) -> StageBResult:
        hist = {
            "total": [],
            "bidask": [],
            "parity": [],
            "wmc_fit": [],
            "wmc_entropy": [],
            "wmc_martingale": [],
        }

        for _ in range(self.epochs):
            self.bid_ask.train()
            self.weight_decoder.train()

            agg = {k: 0.0 for k in hist.keys()}

            for batch in group_loader:
                g = self._unpack_group(batch)

                surface_vec = g["surface_vector"].unsqueeze(0)
                with torch.no_grad():
                    z = self.vae.infer_latent(surface_vec)

                n = g["strikes"].numel()
                z_rep = z.repeat(n, 1)
                spot_col = torch.full((n, 1), float(g["spot"].item()), device=self.device)
                rate_col = torch.full((n, 1), float(g["rate"].item()), device=self.device)

                features = torch.cat(
                    [
                        z_rep,
                        spot_col,
                        g["strikes"].reshape(-1, 1),
                        g["ttm_years"].reshape(-1, 1),
                        rate_col,
                    ],
                    dim=1,
                )

                preds = self.bid_ask(features)
                targets = {
                    "call_bid": g["call_bid"],
                    "call_ask": g["call_ask"],
                    "put_bid": g["put_bid"],
                    "put_ask": g["put_ask"],
                }
                ba_losses = bid_ask_supervised_loss(preds, targets)

                parity = put_call_parity_penalty(
                    call_mid=preds["call_mid"].reshape(-1),
                    put_mid=preds["put_mid"].reshape(-1),
                    spot=g["spot"].reshape(1),
                    strikes=g["strikes"],
                    rate=g["rate"].reshape(1),
                    maturity=g["ttm_years"],
                )

                weights = self.weight_decoder(z)

                maturity = float(torch.median(g["ttm_years"]).item())
                iv_est = float(torch.clamp(surface_vec.mean(), 0.05, 1.5).item())
                paths = self.mc_engine.generate_paths(
                    spot=float(g["spot"].item()),
                    vol=iv_est,
                    maturity_years=maturity,
                    rate=float(g["rate"].item()),
                )

                wmc_call = self.mc_engine.price_vanilla_weighted(
                    paths=paths,
                    weights=weights,
                    strikes=g["strikes"],
                    rate=float(g["rate"].item()),
                    maturity_years=maturity,
                    option_type="call",
                )
                wmc_put = self.mc_engine.price_vanilla_weighted(
                    paths=paths,
                    weights=weights,
                    strikes=g["strikes"],
                    rate=float(g["rate"].item()),
                    maturity_years=maturity,
                    option_type="put",
                )
                mart_gap = self.mc_engine.martingale_gap(
                    paths=paths,
                    weights=weights,
                    spot=float(g["spot"].item()),
                    rate=float(g["rate"].item()),
                    maturity_years=maturity,
                )

                wmc_losses = weighted_mc_loss(
                    weights=weights,
                    wmc_call_prices=wmc_call,
                    wmc_put_prices=wmc_put,
                    market_call_mid=g["call_mid"],
                    market_put_mid=g["put_mid"],
                    martingale_gap=mart_gap,
                )

                total = (
                    float(self.loss_w["bid_ask"]) * ba_losses["total"]
                    + float(self.loss_w["parity"]) * parity
                    + float(self.loss_w["wmc_fit"]) * wmc_losses["fit"]
                    + float(self.loss_w["entropy"]) * wmc_losses["entropy_reg"]
                    + float(self.loss_w["martingale"]) * wmc_losses["martingale"]
                )

                self.opt_bidask.zero_grad(set_to_none=True)
                self.opt_wd.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.bid_ask.parameters(), self.grad_clip)
                torch.nn.utils.clip_grad_norm_(self.weight_decoder.parameters(), self.grad_clip)
                self.opt_bidask.step()
                self.opt_wd.step()

                agg["total"] += float(total.item())
                agg["bidask"] += float(ba_losses["total"].item())
                agg["parity"] += float(parity.item())
                agg["wmc_fit"] += float(wmc_losses["fit"].item())
                agg["wmc_entropy"] += float(wmc_losses["entropy_reg"].item())
                agg["wmc_martingale"] += float(wmc_losses["martingale"].item())

            denom = max(1, len(group_loader))
            for k in hist:
                hist[k].append(agg[k] / denom)

        if checkpoint_path:
            self.save_checkpoint(checkpoint_path)

        return StageBResult(history=hist)

    def save_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "bid_ask_state": self.bid_ask.state_dict(),
                "weight_decoder_state": self.weight_decoder.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.bid_ask.load_state_dict(ckpt["bid_ask_state"])
        self.weight_decoder.load_state_dict(ckpt["weight_decoder_state"])
