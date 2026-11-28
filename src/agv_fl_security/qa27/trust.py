"""r: independent update-trust audit from the SUBMITTED updates only (no server validation data, no sensor evidence, no labels).

Evidence per round (K clients, deltas D[K, d]): (1) norm ratio to the round median; (2) directional agreement = max cosine with ANY peer.
With K = 3 this is a peer-consensus heuristic, NOT a Byzantine guarantee: one attacker is outvoted by two agreeing peers; two attackers or two
honest-but-dissimilar clients break it. An honest non-IID client whose update disagrees with both peers is penalised (the RQ2 tension).
"""
from __future__ import annotations

import numpy as np

from . import protocol as P

EPS = 1e-12


def cosines(D: np.ndarray) -> np.ndarray:
    nrm = np.maximum(np.linalg.norm(D, axis=1), EPS)
    U = D / nrm[:, None]
    C = U @ U.T
    np.fill_diagonal(C, -np.inf)
    return C


def evidence(D: np.ndarray, rank: int = 1) -> dict:
    nrm = np.linalg.norm(D, axis=1)
    med = max(float(np.median(nrm)), EPS)
    C = cosines(D)
    return dict(norm=nrm, norm_ratio=nrm / med, max_peer_cos=(np.sort(C, axis=1)[:, ::-1][:, min(rank, len(D) - 1) - 1]) if len(D) > 1 else np.ones(len(D)), median_norm=med)


def r_scores(D: np.ndarray, mode: str, cos_lo: float, cos_hi: float, rank: int = 1) -> tuple[np.ndarray, dict]:
    """mode: 'full' (norm x direction) | 'norm' | 'cos' | 'const'. Returns (r in [R_MIN,1], evidence)."""
    ev = evidence(D, rank)
    if mode == "const":
        return np.ones(len(D)), ev
    s_norm = np.minimum(1.0, P.R_NORM_TAU / np.maximum(ev["norm_ratio"], EPS))
    s_cos = np.clip((ev["max_peer_cos"] - cos_lo) / max(cos_hi - cos_lo, 1e-6), 0.0, 1.0)
    s = {"full": s_norm * s_cos, "norm": s_norm, "cos": s_cos}[mode]
    r = np.clip(s, P.R_MIN, 1.0)
    return np.where(np.isfinite(r), r, P.R_MIN), dict(ev, s_norm=s_norm, s_cos=s_cos)
