"""Classical baseline models for benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def _safe_sqrt(x: np.ndarray | float, eps: float = 1e-12):
    return np.sqrt(np.maximum(x, eps))


class BlackScholes:
    """Black-Scholes pricing and Greeks."""

    @staticmethod
    def price(
        spot: np.ndarray,
        strike: np.ndarray,
        maturity: np.ndarray,
        rate: float,
        vol: np.ndarray,
        option_type: str = "call",
    ) -> np.ndarray:
        spot = np.asarray(spot, dtype=float)
        strike = np.asarray(strike, dtype=float)
        maturity = np.asarray(maturity, dtype=float)
        vol = np.asarray(vol, dtype=float)

        d1 = (np.log(np.maximum(spot, 1e-12) / np.maximum(strike, 1e-12)) + (rate + 0.5 * vol**2) * maturity) / (vol * _safe_sqrt(maturity))
        d2 = d1 - vol * _safe_sqrt(maturity)

        if option_type.lower() == "call":
            px = spot * norm.cdf(d1) - strike * np.exp(-rate * maturity) * norm.cdf(d2)
        else:
            px = strike * np.exp(-rate * maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1)

        return np.maximum(px, 0.0)

    @staticmethod
    def greeks(
        spot: np.ndarray,
        strike: np.ndarray,
        maturity: np.ndarray,
        rate: float,
        vol: np.ndarray,
        option_type: str = "call",
    ) -> Dict[str, np.ndarray]:
        spot = np.asarray(spot, dtype=float)
        strike = np.asarray(strike, dtype=float)
        maturity = np.asarray(maturity, dtype=float)
        vol = np.asarray(vol, dtype=float)

        d1 = (np.log(np.maximum(spot, 1e-12) / np.maximum(strike, 1e-12)) + (rate + 0.5 * vol**2) * maturity) / (vol * _safe_sqrt(maturity))
        d2 = d1 - vol * _safe_sqrt(maturity)

        delta = norm.cdf(d1) if option_type.lower() == "call" else norm.cdf(d1) - 1.0
        gamma = norm.pdf(d1) / (spot * vol * _safe_sqrt(maturity) + 1e-12)
        vega = spot * norm.pdf(d1) * _safe_sqrt(maturity)

        if option_type.lower() == "call":
            theta = (-spot * norm.pdf(d1) * vol / (2.0 * _safe_sqrt(maturity)) - rate * strike * np.exp(-rate * maturity) * norm.cdf(d2))
        else:
            theta = (-spot * norm.pdf(d1) * vol / (2.0 * _safe_sqrt(maturity)) + rate * strike * np.exp(-rate * maturity) * norm.cdf(-d2))

        return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


class SABR:
    """SABR model using Hagan approximation."""

    def __init__(self):
        self.params = {"alpha": 0.2, "beta": 0.5, "nu": 0.3, "rho": 0.0}

    @staticmethod
    def hagan_vol(forward: np.ndarray, strike: np.ndarray, maturity: float, alpha: float, beta: float, nu: float, rho: float) -> np.ndarray:
        forward = np.asarray(forward, dtype=float)
        strike = np.asarray(strike, dtype=float)

        eps = 1e-12
        fk = np.maximum(forward * strike, eps)
        log_fk = np.log(np.maximum(forward, eps) / np.maximum(strike, eps))

        one_minus_beta = 1.0 - beta
        z = (nu / np.maximum(alpha, eps)) * fk ** (0.5 * one_minus_beta) * log_fk
        xz = np.log((np.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho + eps) + eps)

        z_over_xz = np.where(np.abs(z) < 1e-8, 1.0, z / np.maximum(xz, eps))

        term1 = alpha / (fk ** (0.5 * one_minus_beta))
        term2 = 1 + ((one_minus_beta**2 / 24) * log_fk**2 + (one_minus_beta**4 / 1920) * log_fk**4)
        term3 = 1 + maturity * (
            ((one_minus_beta**2 / 24) * alpha**2 / (fk ** one_minus_beta))
            + 0.25 * rho * beta * nu * alpha / (fk ** (0.5 * one_minus_beta))
            + ((2 - 3 * rho**2) / 24) * nu**2
        )

        vol = term1 * z_over_xz * term2 * term3
        return np.maximum(vol, 1e-6)

    def calibrate(self, forward: np.ndarray, strike: np.ndarray, maturity: float, market_vol: np.ndarray) -> Dict[str, float]:
        forward = np.asarray(forward, dtype=float)
        strike = np.asarray(strike, dtype=float)
        market_vol = np.asarray(market_vol, dtype=float)

        def objective(x):
            alpha, beta, nu, rho = x
            pred = self.hagan_vol(forward, strike, maturity, alpha, beta, nu, rho)
            return np.mean((pred - market_vol) ** 2)

        x0 = np.array([0.2, 0.5, 0.4, 0.0], dtype=float)
        bounds = [(1e-4, 5.0), (0.0, 1.0), (1e-4, 5.0), (-0.999, 0.999)]

        res = minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B")
        alpha, beta, nu, rho = res.x
        self.params = {"alpha": float(alpha), "beta": float(beta), "nu": float(nu), "rho": float(rho)}
        return self.params

    def price(self, forward: np.ndarray, strike: np.ndarray, maturity: np.ndarray, rate: float, option_type: str = "call") -> np.ndarray:
        p = self.params
        iv = self.hagan_vol(forward, strike, float(np.mean(maturity)), p["alpha"], p["beta"], p["nu"], p["rho"])
        return BlackScholes.price(forward, strike, maturity, rate, iv, option_type)


@dataclass
class HestonParams:
    kappa: float = 1.5
    theta: float = 0.04
    xi: float = 0.4
    rho: float = -0.5
    v0: float = 0.04


class HestonMonteCarlo:
    """Simple Heston MC baseline with lightweight calibration."""

    def __init__(self, num_paths: int = 4000, num_steps: int = 200, seed: int = 42):
        self.num_paths = num_paths
        self.num_steps = num_steps
        self.seed = seed
        self.params = HestonParams()

    def _simulate_terminal(self, spot: float, rate: float, maturity: float, params: HestonParams) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        dt = max(maturity / self.num_steps, 1e-5)

        s = np.full(self.num_paths, spot, dtype=float)
        v = np.full(self.num_paths, max(params.v0, 1e-8), dtype=float)

        for _ in range(self.num_steps):
            z1 = rng.standard_normal(self.num_paths)
            z2 = rng.standard_normal(self.num_paths)
            z2 = params.rho * z1 + np.sqrt(max(1 - params.rho**2, 1e-8)) * z2

            v = np.maximum(v + params.kappa * (params.theta - v) * dt + params.xi * np.sqrt(np.maximum(v, 1e-8) * dt) * z2, 1e-8)
            s = s * np.exp((rate - 0.5 * v) * dt + np.sqrt(v * dt) * z1)

        return s

    def _price(self, spot: float, strikes: np.ndarray, maturity: float, rate: float, option_type: str, params: HestonParams) -> np.ndarray:
        st = self._simulate_terminal(spot, rate, maturity, params)
        if option_type.lower() == "call":
            payoffs = np.maximum(st[:, None] - strikes[None, :], 0.0)
        else:
            payoffs = np.maximum(strikes[None, :] - st[:, None], 0.0)

        return np.exp(-rate * maturity) * payoffs.mean(axis=0)

    def calibrate(self, spot: float, strikes: np.ndarray, maturity: float, rate: float, market_calls: np.ndarray, maxiter: int = 50) -> HestonParams:
        strikes = np.asarray(strikes, dtype=float)
        market_calls = np.asarray(market_calls, dtype=float)

        def objective(x):
            p = HestonParams(kappa=float(x[0]), theta=float(x[1]), xi=float(x[2]), rho=float(x[3]), v0=float(x[4]))
            model_calls = self._price(spot, strikes, maturity, rate, "call", p)
            return np.mean((model_calls - market_calls) ** 2)

        x0 = np.array([self.params.kappa, self.params.theta, self.params.xi, self.params.rho, self.params.v0])
        bounds = [(0.1, 8.0), (0.001, 1.0), (0.01, 2.0), (-0.99, 0.99), (0.001, 1.0)]

        res = minimize(objective, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": maxiter})
        x = res.x
        self.params = HestonParams(kappa=float(x[0]), theta=float(x[1]), xi=float(x[2]), rho=float(x[3]), v0=float(x[4]))
        return self.params

    def price(self, spot: float, strikes: np.ndarray, maturity: float, rate: float, option_type: str = "call") -> np.ndarray:
        return self._price(spot, np.asarray(strikes, dtype=float), maturity, rate, option_type, self.params)
