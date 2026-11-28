"""Round-level model-poisoning treatment with ground-truth labels (change 01, slice 3).

Applied by the controller AFTER local training and BEFORE aggregation. Labels come
from the experiment configuration, never from observed losses or update statistics.
TensorFlow-free so it can be tested in the core environment.
"""
from dataclasses import asdict, dataclass, field
from hashlib import sha256

import numpy as np

from .attacks import AttackConfig, poison_update
from .domain import ClientUpdate, validate_round


@dataclass(frozen=True)
class AttackBudget:
    """Predeclared adversary budget; recorded with every treatment, not tuned on test data."""

    compromised_clients: tuple[str, ...]
    max_attacked_rounds: int | None = None  # None = every round from start_round on
    note: str = "single compromised logical client; physical identity UNKNOWN"


@dataclass
class TreatmentState:
    """Per-run memory: each client's previous HONEST update (replay source)."""

    attack: AttackConfig
    budget: AttackBudget
    previous_honest: dict[str, ClientUpdate] = field(default_factory=dict)
    attacked_rounds: int = 0

    def __post_init__(self):
        if self.attack.kind != "none" and self.budget.compromised_clients != (
                self.attack.client_id,):
            raise ValueError("budget must name exactly the configured attacker")


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return None if na == 0 or nb == 0 else float(a @ b / (na * nb))


def apply_treatment(honest: list[ClientUpdate], state: TreatmentState
                    ) -> tuple[list[ClientUpdate], list[dict]]:
    """Return (submitted updates, one ground-truth label row per client) for one round."""
    validate_round(honest)
    attack, rnd = state.attack, honest[0].round_id
    budget_left = (state.budget.max_attacked_rounds is None
                   or state.attacked_rounds < state.budget.max_attacked_rounds)
    submitted, labels, any_targeted = [], [], False
    for u in honest:
        targeted = (attack.kind != "none" and u.client_id == attack.client_id
                    and rnd >= attack.start_round and budget_left)
        out = poison_update(u, attack, state.previous_honest.get(u.client_id)) if targeted else u
        changed = not np.array_equal(out.delta, u.delta)
        any_targeted |= targeted
        note = None
        if (attack.kind != "none" and u.client_id == attack.client_id
                and rnd >= attack.start_round and not budget_left):
            note = "attack_budget_exhausted"
        if targeted and not changed:
            note = ("replay_without_previous_update" if attack.kind == "replay"
                    else "attack_left_update_unchanged")
        labels.append({"round": rnd + 1, "client": u.client_id,
                       "compromised": u.client_id in state.budget.compromised_clients
                       and attack.kind != "none",
                       "targeted_this_round": targeted, "update_changed": changed,
                       "attack_kind": attack.kind if targeted else "none",
                       "intensity": attack.intensity if targeted else None,
                       "start_round": attack.start_round + 1, "attack_seed": attack.seed,
                       "honest_delta_l2": float(np.linalg.norm(u.delta)),
                       "submitted_delta_l2": float(np.linalg.norm(out.delta)),
                       "honest_delta_sha256": sha256(u.delta.tobytes()).hexdigest(),
                       "submitted_delta_sha256": sha256(out.delta.tobytes()).hexdigest(),
                       "cosine_submitted_vs_honest": _cosine(out.delta, u.delta),
                       "note": note})
        submitted.append(out)
    for u in honest:  # replay source is always the honest local update, never a poisoned one
        state.previous_honest[u.client_id] = u
    if any_targeted:
        state.attacked_rounds += 1
    return submitted, labels


def treatment_metadata(state: TreatmentState) -> dict:
    return {"attack": asdict(state.attack), "budget": asdict(state.budget),
            "label_source": "controller configuration (ground truth), not inferred",
            "injection_point": "after local fit, before server aggregation"}
