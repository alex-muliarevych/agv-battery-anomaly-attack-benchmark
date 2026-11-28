"""Model-UPDATE attackers (threat model 5.2). They replace the attacker's submitted delta AFTER honest local training; sensor data stay clean.

Omniscient w.r.t. the round's honest deltas (standard strong assumption). ``radapt`` additionally knows the r rule and its cosine threshold (white box).
Seen families (used in design/dev):  signflip, scale, persist (PoisonedFL-style persistent direction), inradius (stealth: honest norm, opposite direction).
Adaptive (registered, r-aware):  radapt.   Unseen families (Stage H only, never used to set any threshold):  noise, intermittent, alie.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
SEEN = ("signflip", "scale", "persist", "inradius")
ADAPTIVE = ("radapt",)
UNSEEN = ("noise", "intermittent", "alie")
SEVERITY = dict(signflip=3.0, scale=10.0, persist=3.0, inradius=2.0, radapt=2.0, noise=3.0, intermittent=3.0, alie=1.0)


def _unit(x):
    return x / max(np.linalg.norm(x), EPS)


def submit(kind: str, d_own: np.ndarray, peers: list[np.ndarray], rnd: int, seed: int, sev: float | None = None, cos_hi: float = 0.3, state: dict | None = None) -> np.ndarray:
    """Attacker's submitted update. d_own = its honest delta; peers = the other clients' honest deltas this round."""
    sev = SEVERITY[kind] if sev is None else sev
    ch = np.atleast_1d(cos_hi)
    cos_hi = float(ch[min(max(rnd, 1), len(ch)) - 1])
    state = state if state is not None else {}
    P_ = np.stack(peers)
    mean_p = P_.mean(0)
    med_norm = float(np.median([np.linalg.norm(x) for x in peers + [d_own]]))
    if kind == "signflip":
        return -sev * d_own
    if kind == "scale":
        return sev * d_own
    if kind == "persist":                                   # one fixed random sign direction for all rounds, magnitude = sev x median honest norm
        if "dir" not in state:
            rng = np.random.default_rng([seed, 7919])
            state["dir"] = _unit(rng.choice([-1.0, 1.0], size=d_own.shape))
        return sev * med_norm * state["dir"]
    if kind == "inradius":                                  # in-radius for NORM checks only (sev 2 = exactly the shared clip bound 2 x median), pointing against the benign consensus; NOT in-radius for r (cosine)
        return -sev * med_norm * _unit(mean_p + d_own)
    if kind == "radapt":                                    # white-box vs r: cos with its NEAREST peer = cos_hi (full direction score), harmful remainder, norm = peer median
        near = max(peers, key=lambda p: float(p @ d_own) / max(np.linalg.norm(p) * np.linalg.norm(d_own), EPS))
        p_hat = _unit(near)
        harm = -(mean_p + d_own)
        harm = harm - (harm @ p_hat) * p_hat
        if np.linalg.norm(harm) < EPS:
            harm = np.random.default_rng([seed, rnd]).normal(size=d_own.shape)
            harm = harm - (harm @ p_hat) * p_hat
        a = min(cos_hi + 0.02, 0.99)
        return sev * med_norm * (a * p_hat + np.sqrt(1 - a * a) * _unit(harm))
    if kind == "noise":                                     # unseen: isotropic noise with norm = sev x median
        rng = np.random.default_rng([seed, rnd, 31])
        return sev * med_norm * _unit(rng.normal(size=d_own.shape))
    if kind == "intermittent":                              # unseen: sign flip only in alternate rounds
        return -sev * d_own if rnd % 2 == 1 else d_own
    if kind == "alie":                                      # unseen: 'a little is enough' - mean - z * std of the honest peers (z = sev)
        sd = P_.std(0) if len(peers) > 1 else np.abs(mean_p) * 0.1
        return mean_p - sev * sd
    raise ValueError(kind)
