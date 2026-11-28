"""Change 24 tiered attacker (reuses rcr22 oscillation attack) and honest sensor faults."""
import dataclasses
import zlib

import numpy as np

from ..rcr22 import attacks as AT22
from . import protocol as P


def cfg_of(amp: float, period: float, couple: float, spd: int) -> dict:
    return dict(kind="osc", amp=amp, period_s=period, frac=P.FRAC, block_s=P.BLOCK_S, couple=couple, spd=spd)


def attack(s, tier: str, amp: float, period: float, couple: float, seed: int):
    """Returns (session_with_spoofed_wheels, v, i, spd). Wheel channels follow the navigation-speed shift (T4 only)."""
    t = P.TIERS[tier]
    v, i, spd, _ = AT22.apply(s, "C24_osc", cfg_of(amp, period, couple, t["spd"]), seed)
    if t["wheels"]:
        d = (spd - s.spd) * 1000.0
        sg = lambda w: np.where(w >= 0, 1.0, -1.0)  # noqa: E731
        s = dataclasses.replace(s, wl=s.wl + sg(s.wl) * d, wr=s.wr + sg(s.wr) * d)
    return s, v, i, spd


def honest(s, name: str, seed: int):
    cfg = P.HONEST[name]
    v, i, spd = s.v.copy(), s.i.copy(), s.spd.copy()
    if cfg["kind"] == "voffset":
        return s, v + cfg["shift"], i, spd
    rng = np.random.default_rng([seed, zlib.crc32(name.encode()) & 0x7FFFFFFF])
    hi = (s.tail_start if s.tail_start is not None else s.n) - 1
    for a, b in AT22._blocks(rng, s.n, hi - 60, s.t, cfg["frac"], cfg["block_s"]):
        v[a:b] = 0.0 if cfg["kind"] == "dropout" else v[a - 1]
    return s, v, i, spd
