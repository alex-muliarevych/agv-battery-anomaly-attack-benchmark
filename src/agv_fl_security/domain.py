"""Explicit, versionable contract between local FL training and security evaluation."""
from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class QualityProfile:
    """Client-reported observational metadata; NEVER authenticated evidence by default."""

    anomaly_fraction: float | None = None
    gap_fraction: float | None = None
    validation_mae: float | None = None
    detector_weights: Mapping[str, float] = field(default_factory=dict)
    provenance: str = "self_reported_unverified"

    def __post_init__(self):
        for name in ("anomaly_fraction", "gap_fraction"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0,1]")
        if self.validation_mae is not None and not (
            np.isfinite(self.validation_mae) and self.validation_mae >= 0
        ):
            raise ValueError("validation_mae must be nonnegative and finite")


@dataclass(frozen=True)
class ClientUpdate:
    """Delta update, i.e. local_weights - global_weights (not absolute weights)."""

    client_id: str
    round_id: int
    delta: np.ndarray
    num_examples: int
    quality: QualityProfile | None = None

    def __post_init__(self):
        if not self.client_id:
            raise ValueError("client_id cannot be empty")
        if self.round_id < 0 or self.num_examples < 1:
            raise ValueError("round_id >= 0 and num_examples >= 1 required")
        v = np.asarray(self.delta, dtype=np.float64)
        if v.ndim != 1 or v.size == 0 or not np.all(np.isfinite(v)):
            raise ValueError("delta must be a non-empty finite 1D vector")
        # Own the buffer to avoid modifying the caller's model through aliasing.
        object.__setattr__(self, "delta", v.copy())

    def with_delta(self, delta: np.ndarray) -> "ClientUpdate":
        return replace(self, delta=delta)


def validate_round(updates: list[ClientUpdate]) -> None:
    if not updates:
        raise ValueError("no updates")
    ids = [u.client_id for u in updates]
    if len(set(ids)) != len(ids):
        raise ValueError("client IDs must be unique within a round")
    if len({u.round_id for u in updates}) != 1:
        raise ValueError("all updates must originate from the same round")
    if len({u.delta.shape for u in updates}) != 1:
        raise ValueError("parameter-vector shapes must match")
