"""Stage A: Train VAE on real historical volatility surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.training.losses import vae_loss


@dataclass
class StageAResult:
    history: Dict[str, List[float]]
    best_val_loss: float


class StageATrainer:
    """Trainer for Stage A (surface VAE pretraining)."""

    def __init__(self, model, config: Dict, device: str = "cpu"):
        self.model = model.to(device)
        self.cfg = config
        self.device = device

        stage_cfg = config["stage_a"]
        self.epochs = int(stage_cfg["epochs"])
        self.grad_clip = float(stage_cfg.get("gradient_clip", 1.0))
        self.patience = int(stage_cfg.get("early_stopping_patience", 15))

        self.beta_kl = float(config["surface_vae"]["beta_kl"])
        self.lambda_smoothness = float(config["surface_vae"]["lambda_smoothness"])
        self.n_strikes = int(config["data"]["surface"]["n_strike_bins"])
        self.n_maturities = int(config["data"]["surface"]["n_maturity_bins"])

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(stage_cfg["learning_rate"]),
            weight_decay=float(stage_cfg["weight_decay"]),
        )

    def _step(self, batch) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = batch["x_flat"].to(self.device)
        dK = batch["dK"].to(self.device)
        T = batch["T"].to(self.device)

        out = self.model(x, dK, T)
        losses = vae_loss(
            x_true=x,
            x_recon=out["reconstruction"],
            mu=out["mu"],
            logvar=out["logvar"],
            n_strikes=self.n_strikes,
            n_maturities=self.n_maturities,
            beta_kl=self.beta_kl,
            lambda_smoothness=self.lambda_smoothness,
        )
        return losses["total"], losses

    def train(self, train_loader: DataLoader, val_loader: DataLoader, checkpoint_path: str | None = None) -> StageAResult:
        history = {
            "train_total": [],
            "val_total": [],
            "train_recon": [],
            "val_recon": [],
            "train_kl": [],
            "val_kl": [],
        }

        best_val = float("inf")
        wait = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_tot = train_recon = train_kl = 0.0

            for batch in train_loader:
                self.optimizer.zero_grad(set_to_none=True)
                total, parts = self._step(batch)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                train_tot += float(parts["total"].item())
                train_recon += float(parts["reconstruction"].item())
                train_kl += float(parts["kl"].item())

            n_train = max(1, len(train_loader))
            train_tot /= n_train
            train_recon /= n_train
            train_kl /= n_train

            self.model.eval()
            val_tot = val_recon = val_kl = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    _, parts = self._step(batch)
                    val_tot += float(parts["total"].item())
                    val_recon += float(parts["reconstruction"].item())
                    val_kl += float(parts["kl"].item())

            n_val = max(1, len(val_loader))
            val_tot /= n_val
            val_recon /= n_val
            val_kl /= n_val

            history["train_total"].append(train_tot)
            history["val_total"].append(val_tot)
            history["train_recon"].append(train_recon)
            history["val_recon"].append(val_recon)
            history["train_kl"].append(train_kl)
            history["val_kl"].append(val_kl)

            if val_tot < best_val:
                best_val = val_tot
                wait = 0
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path)
            else:
                wait += 1
                if wait >= self.patience:
                    break

        return StageAResult(history=history, best_val_loss=best_val)

    def save_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": self.model.state_dict()}, path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
