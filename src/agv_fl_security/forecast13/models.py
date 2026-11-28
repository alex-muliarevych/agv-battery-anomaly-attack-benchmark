"""Cheap CPU-only predictors for dV (change 13, Phase 2): persistence, damped smoothed trend, Huber-ridge.

All fit/selection uses train (and validation for the tiny grids) only. numpy only.
"""
from dataclasses import dataclass

import numpy as np

from . import protocol as P


class Persistence:
    name = "persistence"

    def fit(self, *a, **k):
        return self

    def predict(self, X=None, n=None, **k):
        return np.zeros(n if X is None else len(X))


@dataclass
class DampedTrend:
    """dV_hat = c + (L_w - V) + g * slope_w * H  with c = train median of the remaining residual.

    ``feats`` must contain d{w} (= V - L_w) and s{w} columns. g = 0 is a causal smoothed level plus a
    train-fitted drift constant (the strongest 'no extrapolation' member of the family).
    """
    w: int
    g: float
    horizon_s: float
    c: float = 0.0
    name: str = "trend"

    def raw(self, f: dict) -> np.ndarray:
        return -f[f"d{self.w}"] + self.g * f[f"s{self.w}"] * self.horizon_s

    def fit(self, f: dict, y: np.ndarray):
        self.c = float(np.median(y - self.raw(f)))
        return self

    def predict(self, f: dict) -> np.ndarray:
        return self.c + self.raw(f)

    def config(self) -> dict:
        return dict(family="trend", w=self.w, g=self.g, c=self.c)


@dataclass
class HuberRidge:
    alpha: float
    loss: str                  # "l2" | "huber"
    iters: int = 30
    beta: np.ndarray | None = None
    b0: float = 0.0
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    name: str = "ridge"

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        w = np.ones(n)
        beta, b0 = np.zeros(d), float(np.median(y))
        for _ in range(self.iters if self.loss == "huber" else 1):
            Zc = np.column_stack([np.ones(n), Z])
            reg = np.eye(d + 1) * self.alpha
            reg[0, 0] = 0.0                                   # intercept unpenalised
            A = (Zc * w[:, None]).T @ Zc / n + reg
            sol = np.linalg.solve(A, (Zc * w[:, None]).T @ y / n)
            b0, beta = float(sol[0]), sol[1:]
            if self.loss != "huber":
                break
            r = y - b0 - Z @ beta
            sig = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            k = P.HUBER_K * sig
            w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        self.beta, self.b0 = beta, b0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b0 + ((X - self.mu) / self.sd) @ self.beta

    def config(self) -> dict:
        return dict(family="ridge", alpha=self.alpha, loss=self.loss)
