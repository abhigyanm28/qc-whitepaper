"""Evaluation pipeline for deep and baseline option-pricing models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.eval.arbitrage_checks import aggregate_arbitrage_diagnostics
from src.eval.metrics import add_buckets, bucketed_metrics, compute_metrics
from src.models.baselines import BlackScholes, HestonMonteCarlo, SABR


@dataclass
class EvaluationResult:
    metrics: Dict
    bucketed: Dict
    diagnostics: Dict
    predictions: pd.DataFrame


class ModelEvaluator:
    """Evaluate deep model and baselines on out-of-sample groups."""

    def __init__(self, models: Dict, config: Dict, device: str = "cpu"):
        self.models = models
        self.config = config
        self.device = device

        self.vae = models["vae"].to(device)
        self.bid_ask = models["bid_ask"].to(device)
        self.weight_decoder = models["weight_decoder"].to(device)
        self.mc_engine = models["mc_engine"]

        self.vae.eval()
        self.bid_ask.eval()
        self.weight_decoder.eval()

        self.model_cfg = config
        self.eval_cfg = config["reporting"]

    def evaluate(self, groups) -> EvaluationResult:
        rows: List[Dict] = []

        use_bs = bool(self.model_cfg["baselines"]["black_scholes"])
        use_sabr = bool(self.model_cfg["baselines"]["sabr"])
        use_heston = bool(self.model_cfg["baselines"]["heston"])

        for g in groups:
            group_rows = self._predict_group(g, use_bs=use_bs, use_sabr=use_sabr, use_heston=use_heston)
            rows.extend(group_rows)

        pred_df = pd.DataFrame(rows)
        if pred_df.empty:
            raise RuntimeError("No predictions generated for evaluation.")

        metrics = self._compute_all_metrics(pred_df)

        bucketed_df = add_buckets(
            pred_df,
            moneyness_bins=self.eval_cfg["moneyness_bins"],
            moneyness_labels=self.eval_cfg["moneyness_labels"],
            maturity_bins=self.eval_cfg["maturity_days_bins"],
            maturity_labels=self.eval_cfg["maturity_labels"],
        )

        bucketed = {
            "deep_call_by_moneyness": bucketed_metrics(bucketed_df, "market_call_mid", "pred_call_mid", "moneyness_bucket"),
            "deep_put_by_moneyness": bucketed_metrics(bucketed_df, "market_put_mid", "pred_put_mid", "moneyness_bucket"),
            "deep_call_by_maturity": bucketed_metrics(bucketed_df, "market_call_mid", "pred_call_mid", "maturity_bucket"),
            "deep_put_by_maturity": bucketed_metrics(bucketed_df, "market_put_mid", "pred_put_mid", "maturity_bucket"),
        }

        diagnostics = aggregate_arbitrage_diagnostics(pred_df, pred_prefix="pred")

        return EvaluationResult(metrics=metrics, bucketed=bucketed, diagnostics=diagnostics, predictions=pred_df)

    def _predict_group(self, g, use_bs: bool, use_sabr: bool, use_heston: bool) -> List[Dict]:
        surface_vec = torch.tensor(g.surface_vector, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            z = self.vae.infer_latent(surface_vec)

        strikes = torch.tensor(g.strikes, dtype=torch.float32, device=self.device)
        ttm = torch.tensor(g.ttm_years, dtype=torch.float32, device=self.device)
        spot = float(g.spot)
        rate = float(g.rate)

        n = len(g.strikes)
        z_rep = z.repeat(n, 1)
        features = torch.cat(
            [
                z_rep,
                torch.full((n, 1), spot, device=self.device),
                strikes.reshape(-1, 1),
                ttm.reshape(-1, 1),
                torch.full((n, 1), rate, device=self.device),
            ],
            dim=1,
        )

        with torch.no_grad():
            pred = self.bid_ask(features)
            weights = self.weight_decoder(z)

        maturity = float(np.median(g.ttm_years))
        iv_est = float(np.clip(np.mean(g.call_iv[np.isfinite(g.call_iv)]), 0.05, 1.5)) if np.isfinite(g.call_iv).any() else 0.25
        paths = self.mc_engine.generate_paths(spot=spot, vol=iv_est, maturity_years=maturity, rate=rate)

        with torch.no_grad():
            wmc_call = self.mc_engine.price_vanilla_weighted(paths, weights, strikes, rate, maturity, "call").cpu().numpy()
            wmc_put = self.mc_engine.price_vanilla_weighted(paths, weights, strikes, rate, maturity, "put").cpu().numpy()

        strike_np = g.strikes
        ttm_np = g.ttm_years

        # Baselines
        iv_for_bs = np.where(np.isfinite(g.call_iv), g.call_iv, g.put_iv)
        iv_for_bs = np.where(np.isfinite(iv_for_bs), iv_for_bs, np.nanmedian(iv_for_bs))
        iv_for_bs = np.where(np.isfinite(iv_for_bs), iv_for_bs, iv_est)

        bs_call = bs_put = np.full_like(strike_np, np.nan, dtype=float)
        sabr_call = sabr_put = np.full_like(strike_np, np.nan, dtype=float)
        heston_call = heston_put = np.full_like(strike_np, np.nan, dtype=float)

        if use_bs:
            bs_call = BlackScholes.price(spot, strike_np, ttm_np, rate, iv_for_bs, "call")
            bs_put = BlackScholes.price(spot, strike_np, ttm_np, rate, iv_for_bs, "put")

        if use_sabr:
            try:
                sabr = SABR()
                sabr.calibrate(
                    forward=np.full_like(strike_np, spot, dtype=float),
                    strike=strike_np,
                    maturity=float(np.median(ttm_np)),
                    market_vol=iv_for_bs,
                )
                sabr_call = sabr.price(np.full_like(strike_np, spot), strike_np, ttm_np, rate, "call")
                sabr_put = sabr.price(np.full_like(strike_np, spot), strike_np, ttm_np, rate, "put")
            except Exception:
                pass

        if use_heston:
            try:
                heston = HestonMonteCarlo(
                    num_paths=int(self.model_cfg["baselines"].get("heston_num_paths", 4000)),
                    num_steps=int(self.model_cfg["baselines"].get("heston_num_steps", 200)),
                    seed=int(self.model_cfg["monte_carlo"]["seed"]),
                )
                heston.calibrate(
                    spot=spot,
                    strikes=strike_np,
                    maturity=float(np.median(ttm_np)),
                    rate=rate,
                    market_calls=g.call_mid,
                    maxiter=int(self.model_cfg["baselines"].get("heston_max_calibration_iter", 50)),
                )
                heston_call = heston.price(spot, strike_np, float(np.median(ttm_np)), rate, "call")
                heston_put = heston.price(spot, strike_np, float(np.median(ttm_np)), rate, "put")
            except Exception:
                pass

        rows: List[Dict] = []
        pred_call_bid = pred["call_bid"].detach().cpu().numpy().reshape(-1)
        pred_call_ask = pred["call_ask"].detach().cpu().numpy().reshape(-1)
        pred_call_mid = pred["call_mid"].detach().cpu().numpy().reshape(-1)
        pred_put_bid = pred["put_bid"].detach().cpu().numpy().reshape(-1)
        pred_put_ask = pred["put_ask"].detach().cpu().numpy().reshape(-1)
        pred_put_mid = pred["put_mid"].detach().cpu().numpy().reshape(-1)

        for i in range(n):
            rows.append(
                {
                    "trade_date": pd.Timestamp(g.trade_date),
                    "underlying": g.underlying,
                    "expiry": pd.Timestamp(g.expiry),
                    "strike": float(strike_np[i]),
                    "ttm_years": float(ttm_np[i]),
                    "ttm_days": float(ttm_np[i] * 365.25),
                    "moneyness": float(g.moneyness[i]),
                    "underlying_spot": float(spot),
                    "r": float(rate),
                    "market_call_mid": float(g.call_mid[i]),
                    "market_put_mid": float(g.put_mid[i]),
                    "pred_call_bid": float(pred_call_bid[i]),
                    "pred_call_ask": float(pred_call_ask[i]),
                    "pred_call_mid": float(pred_call_mid[i]),
                    "pred_put_bid": float(pred_put_bid[i]),
                    "pred_put_ask": float(pred_put_ask[i]),
                    "pred_put_mid": float(pred_put_mid[i]),
                    "wmc_call": float(wmc_call[i]),
                    "wmc_put": float(wmc_put[i]),
                    "bs_call": float(bs_call[i]),
                    "bs_put": float(bs_put[i]),
                    "sabr_call": float(sabr_call[i]),
                    "sabr_put": float(sabr_put[i]),
                    "heston_call": float(heston_call[i]),
                    "heston_put": float(heston_put[i]),
                }
            )

        return rows

    def _compute_all_metrics(self, pred_df: pd.DataFrame) -> Dict:
        result = {
            "deep_learning": {
                "call_mid": compute_metrics(pred_df["market_call_mid"], pred_df["pred_call_mid"]),
                "put_mid": compute_metrics(pred_df["market_put_mid"], pred_df["pred_put_mid"]),
            },
            "weighted_mc": {
                "call": compute_metrics(pred_df["market_call_mid"], pred_df["wmc_call"]),
                "put": compute_metrics(pred_df["market_put_mid"], pred_df["wmc_put"]),
            },
            "black_scholes": {
                "call": compute_metrics(pred_df["market_call_mid"], pred_df["bs_call"]),
                "put": compute_metrics(pred_df["market_put_mid"], pred_df["bs_put"]),
            },
            "sabr": {
                "call": compute_metrics(pred_df["market_call_mid"], pred_df["sabr_call"]),
                "put": compute_metrics(pred_df["market_put_mid"], pred_df["sabr_put"]),
            },
            "heston": {
                "call": compute_metrics(pred_df["market_call_mid"], pred_df["heston_call"]),
                "put": compute_metrics(pred_df["market_put_mid"], pred_df["heston_put"]),
            },
        }
        return result
