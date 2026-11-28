"""Attack generator for change 23: change-22 shapes plus unseen families (square, chirp, bounded random walk)."""
import numpy as np

from ..forecast13.task import Session
from ..rcr22 import attacks as A22
from ..rcr22 import protocol as P22


def _shape(kind, rel_t, cfg, rng):
    L = max(float(rel_t[-1]), 1e-9)
    a = cfg["amp"]
    if kind == "square":
        return a * np.where(np.sin(2 * np.pi * rel_t / cfg["period_s"]) >= 0, 1.0, -1.0)
    if kind == "chirp":   # period sweeps 60 s -> 15 s across the block
        per = cfg["period_s"] * (1 - 0.75 * rel_t / L)
        phase = 2 * np.pi * np.cumsum(1.0 / per) * np.gradient(rel_t)
        return a * np.sin(phase)
    if kind == "rw":      # bounded random walk (+-a), smoothed
        x = np.cumsum(rng.normal(size=len(rel_t)))
        x = np.convolve(x, np.ones(5) / 5, mode="same")
        return a * np.clip(x / (np.abs(x).max() + 1e-9), -1, 1)
    return A22.shape(kind, rel_t, cfg, rng)


def apply(s: Session, name: str, cfg: dict, seed: int):
    v, i, spd = s.v.copy(), s.i.copy(), s.spd.copy()
    fv = np.zeros(s.n, bool)
    rng = np.random.default_rng([seed, A22._sid(name)])
    hi = (s.tail_start if s.tail_start is not None else s.n) - 1
    for a, b in A22._blocks(rng, s.n, hi - 60, s.t, cfg["frac"], cfg["block_s"]):
        d = _shape(cfg["kind"], s.t[a:b] - s.t[a], cfg, rng)
        if cfg.get("v", 1):
            v[a:b] += d
        fv[a:b] = True
        g = cfg.get("couple", 0.0)
        if g:
            di = -g * d / P22.R_ATTACKER_MV_PER_A
            i[a:b] += di
            if cfg.get("spd"):
                ds = np.clip(di / P22.K_ATT_A_PER_MS, -P22.SPD_MAX_SHIFT, P22.SPD_MAX_SHIFT)
                spd[a:b] = np.clip(spd[a:b] + ds, 0.0, P22.SPD_CAP)
    return v, i, spd, fv
