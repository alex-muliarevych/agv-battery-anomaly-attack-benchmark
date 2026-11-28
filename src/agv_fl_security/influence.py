"""Aggregator-agnostic update-influence diagnostics (change 01, slice 4).

Influence of client i in one round = ||agg(all) - agg(all \\ i)|| / ||agg(all \\ i)||, on the
SUBMITTED updates. It is a descriptive measurement, not a detection or reject decision,
so no false-positive rate is defined for it.
"""
import numpy as np

from .aggregation import AggregationConfig, aggregate
from .domain import ClientUpdate, validate_round


def leave_one_out_influence(updates: list[ClientUpdate], cfg: AggregationConfig) -> dict:
    validate_round(updates)
    if len(updates) < 2:
        raise ValueError("influence needs at least two clients")
    full = aggregate(updates, cfg)
    out = {}
    for i, u in enumerate(updates):
        rest = updates[:i] + updates[i + 1:]
        try:
            without = aggregate(rest, cfg)
        except ValueError:  # e.g. trimming impossible with one client fewer
            out[u.client_id] = None
            continue
        denom = float(np.linalg.norm(without))
        out[u.client_id] = None if denom == 0 else float(np.linalg.norm(full - without) / denom)
    return out


def aggregation_weights(updates: list[ClientUpdate], cfg: AggregationConfig) -> dict:
    """Explicit per-client weights/factors where the method defines them, else None."""
    validate_round(updates)
    n = np.array([u.num_examples for u in updates], dtype=np.float64)
    if cfg.name == "fedavg":
        return {u.client_id: float(w) for u, w in zip(updates, n / n.sum())}
    if cfg.name == "clipped_fedavg":
        return {u.client_id: float(min(1.0, cfg.max_norm / max(np.linalg.norm(u.delta), 1e-12)))
                for u in updates}
    return {u.client_id: None for u in updates}


def summarize_by_label(values: dict, compromised: set[str]) -> dict:
    """Mean of a per-client diagnostic, split by ground-truth label (no thresholding)."""
    def mean(keys):
        xs = [values[k] for k in keys if values.get(k) is not None]
        return float(np.mean(xs)) if xs else None
    benign = [k for k in values if k not in compromised]
    return {"benign_mean": mean(benign), "compromised_mean": mean(sorted(compromised))}
