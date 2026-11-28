"""Change 07: bounded-influence centered clipping with an optional quality allowance (EXPLORATORY).

Update contract
    input   list[ClientUpdate]  (finite 1-D deltas = local - global, positive integer num_examples)
            plus an optional per-client quality score q_i in [0, 1] (1 = best); q is metadata
            ONLY: it never carries attack labels and is validated, not trusted.
    output  (delta, diagnostics); delta is a finite vector with the update shape.

Mechanism (one server step, deterministic, input-order independent: clients are sorted by id)
    c        = robust center of the deltas (coordinate median, or trimmed mean)
    r_i      = ||u_i - c||_2                         distance from the robust center
    s        = median_j r_j                           data-driven scale (robust to < n/2 outliers)
    tau_i    = kappa * s * (1 + beta * (1 - q_i))     per-client radius; q_i := 1 if metadata absent
    d_i      = (u_i - c) * min(1, tau_i / r_i)        clipped deviation
    w_i      = min(n_i, cap * mean(n)) / sum(...)     sample weight with a cap (self-reported n is
                                                      untrusted: weight-attack limit)
    delta    = c + sum_i w_i d_i

beta = 0 is the exact UPDATE-ONLY counterpart (same architecture, no quality). beta > 0 lets low
quality clients deviate up to (1 + beta) times further before being clipped, a bounded allowance:
a client claiming the worst quality gains at most the factor (1 + beta) in its radius.

Properties (tested): shape/finiteness; permutation invariance; bound ||delta - c|| <= sum_i w_i tau_i;
kappa = inf, cap = inf  =>  weighted FedAvg exactly; missing/invalid q falls back to q = 1; no use of
attack labels or evaluation data. NO Byzantine guarantee is claimed: the center is a coordinate
median/trimmed mean of the honest-or-not updates, whose breakdown behavior under non-IID updates is
exactly what the experiments measure.

Quality-only ablation: quality_weighted_fedavg (no robustness mechanism).
"""
from dataclasses import dataclass

import numpy as np

from ..domain import ClientUpdate, validate_round

EPS_SCALE = 1e-12


@dataclass(frozen=True)
class DefenseConfig:
    center: str = "median"  # "median" | "trimmed_mean"
    trim_fraction: float = 0.2
    kappa: float = 2.0  # radius = kappa x median distance to the robust center
    beta: float = 0.0  # quality allowance; 0 = update-only counterpart
    weight_cap: float = 2.0  # per-client weight <= cap x mean weight; inf = uncapped

    def __post_init__(self):
        if self.center not in ("median", "trimmed_mean"):
            raise ValueError("center must be median or trimmed_mean")
        if not self.kappa > 0 or self.beta < 0 or not self.weight_cap >= 1:
            raise ValueError("need kappa > 0, beta >= 0, weight_cap >= 1")
        if not 0 <= self.trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")


def safe_norm(v: np.ndarray) -> float:
    """||v||_2 without overflow for huge finite entries."""
    m = float(np.max(np.abs(v))) if v.size else 0.0
    if m == 0.0:
        return 0.0
    return m * float(np.linalg.norm(v / m))


def screen_raw(raw: list[tuple[str, int, np.ndarray, int]]) -> tuple[list[ClientUpdate], list[str]]:
    """Admission control for raw (client_id, round, delta, n) tuples: non-finite or mis-shaped
    deltas and invalid example counts are REJECTED (listed), never repaired or clipped."""
    ok, rejected = [], []
    shape = None
    for cid, rnd, delta, n in sorted(raw, key=lambda t: t[0]):
        v = np.asarray(delta, dtype=np.float64)
        if v.ndim != 1 or v.size == 0 or not np.all(np.isfinite(v)) or int(n) < 1:
            rejected.append(cid)
            continue
        shape = shape or v.shape
        if v.shape != shape:
            rejected.append(cid)
            continue
        ok.append(ClientUpdate(cid, rnd, v, int(n)))
    return ok, rejected


def _quality(q) -> float:
    """Validated quality in [0, 1]; missing / non-finite / out of range -> 1.0 (quality-blind)."""
    if q is None:
        return 1.0
    try:
        qf = float(q)
    except (TypeError, ValueError):
        return 1.0
    return qf if np.isfinite(qf) and 0.0 <= qf <= 1.0 else 1.0


def _center(arr: np.ndarray, cfg: DefenseConfig) -> np.ndarray:
    if cfg.center == "median":
        return np.median(arr, axis=0)
    n = len(arr)
    k = int(np.floor(n * cfg.trim_fraction))
    if 2 * k >= n:
        raise ValueError("too few clients for trimming")
    return np.mean(np.sort(arr, axis=0)[k:n - k], axis=0)


def aggregate_defense(updates: list[ClientUpdate], quality: dict | None, cfg: DefenseConfig):
    validate_round(updates)
    ups = sorted(updates, key=lambda u: u.client_id)
    ids = [u.client_id for u in ups]
    arr = np.stack([u.delta for u in ups])
    n = np.array([u.num_examples for u in ups], dtype=np.float64)
    q = np.array([_quality((quality or {}).get(c)) for c in ids])
    c = _center(arr, cfg)
    dev = arr - c
    r = np.array([safe_norm(d) for d in dev])
    s = max(float(np.median(r)), EPS_SCALE)
    tau = cfg.kappa * s * (1.0 + cfg.beta * (1.0 - q))
    scale = np.where(r > tau, tau / np.maximum(r, EPS_SCALE), 1.0) if np.isfinite(cfg.kappa) else np.ones_like(r)
    d = dev * scale[:, None]
    wn = np.minimum(n, cfg.weight_cap * n.mean()) if np.isfinite(cfg.weight_cap) else n
    w = wn / wn.sum()
    delta = c + w @ d
    diag = {"ids": ids, "center_norm": safe_norm(c), "scale": s, "radius": tau.tolist(), "dist": r.tolist(),
            "clip_factor": scale.tolist(), "clipped": (scale < 1.0).tolist(), "weight": w.tolist(),
            "quality_used": q.tolist(), "bound": float(w @ (tau if np.isfinite(cfg.kappa) else r)),
            "applied_shift_norm": safe_norm(delta - c)}
    if not np.all(np.isfinite(delta)):
        raise ArithmeticError("non-finite aggregate")
    return delta, diag


def quality_weighted_fedavg(updates: list[ClientUpdate], quality: dict | None, strength: float = 0.5):
    """Quality-ONLY ablation: FedAvg with weights n_i * (1 - strength * (1 - q_i)); no robustness."""
    validate_round(updates)
    if not 0 <= strength < 1:
        raise ValueError("strength in [0, 1)")
    ups = sorted(updates, key=lambda u: u.client_id)
    w = np.array([u.num_examples * (1.0 - strength * (1.0 - _quality((quality or {}).get(u.client_id))))
                  for u in ups])
    return np.average(np.stack([u.delta for u in ups]), axis=0, weights=w)


def participation_from_diag(diag: dict) -> dict:
    """Aggregator-native participation, mean 1: weight x clip factor (comparable to clipped FedAvg's)."""
    p = np.array(diag["weight"]) * np.array(diag["clip_factor"])
    idx = p / p.mean() if p.mean() > 0 else p
    return dict(zip(diag["ids"], idx.tolist()))
