"""Research-only, deterministic model-update attack injectors; all label their target."""
from dataclasses import dataclass

import numpy as np

from .domain import ClientUpdate


@dataclass(frozen=True)
class AttackConfig:
    kind: str = "none"
    client_id: str = "client_03"
    intensity: float = 3.0
    start_round: int = 0
    seed: int = 7


def poison_update(
    update: ClientUpdate,
    attack: AttackConfig,
    previous: ClientUpdate | None = None,
) -> ClientUpdate:
    if update.client_id != attack.client_id or update.round_id < attack.start_round:
        return update
    if attack.kind == "none":
        return update
    if attack.intensity <= 0 or not np.isfinite(attack.intensity):
        raise ValueError("intensity must be finite and positive")
    if attack.kind == "sign_flip":
        return update.with_delta(-attack.intensity * update.delta)
    if attack.kind == "scale":
        return update.with_delta(attack.intensity * update.delta)
    if attack.kind == "gaussian":
        # Stable across calls/order and platforms (PCG64): seed plus round.
        rng = np.random.default_rng([attack.seed, update.round_id])
        return update.with_delta(update.delta + rng.normal(0, attack.intensity, update.delta.shape))
    if attack.kind == "replay":
        if previous is None:
            return update  # Round 0 has no previous update; recorded in experiment metadata.
        if previous.client_id != update.client_id or previous.delta.shape != update.delta.shape:
            raise ValueError("previous update must belong to the same client/model shape")
        return update.with_delta(previous.delta)
    raise ValueError(f"unknown attack: {attack.kind}")
