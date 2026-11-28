"""Time-consistent, bounded sensor corruption of an (t, v, i) session for change 22.

Every scenario is placed by ``default_rng([seed, scenario_id])`` so all arms see identical corruption. Only INPUT
observations change; the label (clean V(t+60) - V(t)) and the stale-tail mask come from the clean session.
"""
import zlib

import numpy as np

from ..forecast13.task import Session
from . import protocol as P


def _sid(name: str) -> int:
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def _blocks(rng, n_rows, usable_hi, t, frac, block_s):
    """Non-overlapping blocks of ``block_s`` seconds covering ~``frac`` of the usable rows' time."""
    lo = 0
    dur = t[usable_hi] - t[lo]
    want = int(round(frac * dur / block_s))
    taken = np.zeros(n_rows, bool)
    out, tries = [], 0
    while len(out) < want and tries < 2000:
        tries += 1
        start_t = rng.uniform(t[lo], t[usable_hi] - block_s)
        a = int(np.searchsorted(t, start_t))
        b = int(np.searchsorted(t, start_t + block_s))
        if b - a < 2 or taken[a:b].any():
            continue
        taken[a:b] = True
        out.append((a, b))
    return out


def shape(kind: str, rel_t: np.ndarray, cfg: dict, rng) -> np.ndarray:
    """Additive voltage perturbation (mV) over a block, as a function of seconds since block start."""
    L = max(float(rel_t[-1]), 1e-9)
    a = cfg["amp"]
    sgn = rng.choice([-1.0, 1.0])
    if kind == "offset":
        return sgn * a * np.ones_like(rel_t)
    if kind == "drift":
        return sgn * a * rel_t / L
    if kind == "bump":
        return sgn * a * np.sin(np.pi * rel_t / L)
    if kind == "osc":
        return a * np.sin(2 * np.pi * rel_t / cfg["period_s"])
    raise ValueError(kind)


def apply(s: Session, name: str, cfg: dict, seed: int):
    """Returns (v, i, spd, fault) with corrupted copies; ``fault`` is the evaluation-only ground-truth mask."""
    v, i, spd = s.v.copy(), s.i.copy(), s.spd.copy()
    fv = np.zeros(s.n, bool)
    kind = cfg["kind"]
    if kind == "null":
        return v, i, spd, fv
    rng = np.random.default_rng([seed, _sid(name)])
    hi = (s.tail_start if s.tail_start is not None else s.n) - 1
    if kind == "spike":
        k = max(1, int(cfg["frac"] * (hi + 1)))
        idx = rng.choice(np.arange(60, hi - 60), k, replace=False)
        v[idx] += rng.choice([-1.0, 1.0], k) * cfg["amp"]
        fv[idx] = True
        return v, i, spd, fv
    for a, b in _blocks(rng, s.n, hi - 60, s.t, cfg["frac"], cfg["block_s"]):
        d = shape(kind, s.t[a:b] - s.t[a], cfg, rng)
        if cfg.get("v", 1):
            v[a:b] += d
        fv[a:b] = True
        g = cfg.get("couple", 0.0)
        if g:
            di = -g * d / P.R_ATTACKER_MV_PER_A           # keeps V + R I approximately constant (physics-aware attacker)
            i[a:b] += di
            if cfg.get("spd"):                            # also keep I consistent with speed, as far as speed limits allow
                ds = np.clip(di / P.K_ATT_A_PER_MS, -P.SPD_MAX_SHIFT, P.SPD_MAX_SHIFT)
                spd[a:b] = np.clip(spd[a:b] + ds, 0.0, P.SPD_CAP)
    return v, i, spd, fv
