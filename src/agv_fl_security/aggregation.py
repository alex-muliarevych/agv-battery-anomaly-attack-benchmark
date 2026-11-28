"""Small, independently testable robustness baselines. Not Byzantine guarantees."""
from dataclasses import dataclass

import numpy as np

from .domain import ClientUpdate, validate_round


def fedavg(updates: list[ClientUpdate]) -> np.ndarray:
    validate_round(updates)
    weights = np.array([u.num_examples for u in updates], dtype=np.float64)
    return np.average(np.stack([u.delta for u in updates]), axis=0, weights=weights)


def coordinate_median(updates: list[ClientUpdate]) -> np.ndarray:
    validate_round(updates)
    # Coordinate-wise median is NOT sample-count-weighted.
    return np.median(np.stack([u.delta for u in updates]), axis=0)


def trimmed_mean(updates: list[ClientUpdate], trim_fraction: float = 0.2) -> np.ndarray:
    validate_round(updates)
    if not (0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0,0.5)")
    n = len(updates)
    k = int(np.floor(n * trim_fraction))
    if 2 * k >= n:
        raise ValueError("too few clients for trimming")
    arr = np.sort(np.stack([u.delta for u in updates]), axis=0)
    return np.mean(arr[k : n - k], axis=0)


def clipped_fedavg(updates: list[ClientUpdate], max_norm: float = 1.0) -> np.ndarray:
    validate_round(updates)
    if max_norm <= 0 or not np.isfinite(max_norm):
        raise ValueError("max_norm must be > 0")
    limited = []
    for update in updates:
        norm = float(np.linalg.norm(update.delta))
        limited.append(update.with_delta(update.delta * min(1.0, max_norm / max(norm, 1e-12))))
    return fedavg(limited)


@dataclass(frozen=True)
class AggregationConfig:
    name: str = "fedavg"
    trim_fraction: float = 0.2
    max_norm: float = 1.0


def aggregate(updates: list[ClientUpdate], cfg: AggregationConfig) -> np.ndarray:
    if cfg.name == "fedavg":
        return fedavg(updates)
    if cfg.name == "median":
        return coordinate_median(updates)
    if cfg.name == "trimmed_mean":
        return trimmed_mean(updates, cfg.trim_fraction)
    if cfg.name == "clipped_fedavg":
        return clipped_fedavg(updates, cfg.max_norm)
    if cfg.name == "quality_conditioned":
        raise NotImplementedError(
            "Quality-conditioned aggregation is an OPEN RESEARCH CHANGE, not an implemented method. "
            "See openspec/changes/02-quality-conditioned-aggregation/"
        )
    raise ValueError(f"unknown aggregation method: {cfg.name}")
