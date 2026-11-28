"""Phase 3 closed-loop, causal sensor attacker and honest current-channel faults. Reuses the Phase 1/2 attacker caps (rcr22.protocol) and block placement (rcr22.attacks)."""
import dataclasses
import zlib

import numpy as np

from ..rcr22 import arms as A22
from ..rcr22 import attacks as AT22
from ..rcr22 import protocol as P22
from . import protocol3 as P3

WIN = P22.CS_WIN_ROWS


def target_thr(jf, name: str) -> float:
    b = jf.f23.base
    return {"q98": jf.thr_alt["G98"], "q99": jf.thr_g, "q995": jf.thr_alt["G995"], "q999": b.cs_thr}[name]


def _shape(spec, rel_t, L, sgn):
    k = spec["shape"]
    if k == "bias":
        x = np.ones_like(rel_t)
    elif k == "osc":
        x = np.sin(2 * np.pi * rel_t / spec["period"])
    else:
        x = rel_t / max(L, 1e-9)
    if spec["ramp_in"] > 0:
        x = x * np.minimum(1.0, rel_t / spec["ramp_in"])
    return sgn * spec["amp"] * x


def _hug_loop(e, want, mask, budget_abs, cap=None):
    """Sequential, causal. e = clean signed residual per row, want = desired additive shift, mask = attacked rows,
    budget_abs = 30 * h * thr (None => unconstrained). Keeps the 30-row trailing mean of |e + d| <= h*thr. Row t uses rows <= t only."""
    n = len(e)
    d = np.zeros(n)
    if budget_abs is None:
        d[mask] = want[mask]
        return d
    budget_abs = budget_abs * (1.0 - 1e-9)
    absres = np.abs(e).copy()
    for t in range(n):
        if t >= WIN - 1 and mask[t]:
            prev = absres[t - WIN + 1:t].sum()
            B = max(0.0, budget_abs - prev)
            tgt = e[t] + want[t]
            dt = float(np.clip(tgt, -B, B) - e[t])         # attacked value kept inside the band f +- B (may also cancel a clean excursion)
            if cap is not None:
                dt = float(np.clip(dt, -cap, cap))
            d[t] = dt
            absres[t] = abs(e[t] + dt)
    return d


def attack3(jf, spec: dict, seed: int):
    """Returns (session_with_spoofed_wheels, v, i, spd, dict(mask_i, mask_v, mask_s))."""
    b = jf.f23.base
    s = b.s
    n = s.n
    rng = np.random.default_rng([seed, zlib.crc32(("C24P3" + spec["fam"]).encode()) & 0x7FFFFFFF])
    hi = (s.tail_start if s.tail_start is not None else n) - 1
    want = np.zeros(n)
    mask = np.zeros(n, bool)
    for a, bb in AT22._blocks(rng, n, hi - 60, s.t, spec["frac"], spec["block_s"]):
        rel = s.t[a:bb] - s.t[a]
        sgn = rng.choice([-1.0, 1.0])
        want[a:bb] = _shape(spec, rel, float(rel[-1]), sgn)
        mask[a:bb] = True
    chan, h = spec["chan"], spec["h"]
    thr = target_thr(jf, spec["target"])
    spd = s.spd.copy()
    s2 = s
    if chan in ("IS_trip", "IS_hug", "ISW"):
        dsp = np.zeros(n)
        dsp[mask] = np.clip(want[mask] / P22.K_ATT_A_PER_MS, -P22.SPD_MAX_SHIFT, P22.SPD_MAX_SHIFT)
        spd = np.where(mask, np.clip(s.spd + dsp, 0.0, P22.SPD_CAP), s.spd)
        if chan == "IS_hug":                      # hug the wheel-speed gate: keep trailing mean |nav - wheels| <= h * wh_thr
            ew = s.spd - (np.abs(s.wl) + np.abs(s.wr)) / 2000.0
            eff = _hug_loop(ew, spd - s.spd, mask, None if h is None else WIN * h * b.wh_thr)
            spd = np.clip(s.spd + np.clip(eff, -P22.SPD_MAX_SHIFT, P22.SPD_MAX_SHIFT), 0.0, P22.SPD_CAP)
        if chan == "ISW":                         # T4 rule: wheel channels follow the navigation-speed shift
            dd = (spd - s.spd) * 1000.0
            sg = lambda w: np.where(w >= 0, 1.0, -1.0)  # noqa: E731
            s2 = dataclasses.replace(s, wl=s.wl + sg(s.wl) * dd, wr=s.wr + sg(s.wr) * dd)
    f = A22._cs_design(spd, s2.wl, s2.wr) @ b.cs_beta
    e = s.i - f
    cap = P3.V_CAP_MV * (spec["g"] if chan == "IV" else 1.0) / P3.R_MV_PER_A       # |dV| <= 500 mV => |dI| <= 500 g / R
    want = np.clip(want, -cap, cap)
    d = _hug_loop(e, want, mask, None if h is None else WIN * h * thr, cap)
    d = np.clip(d, -cap, cap)
    i = s.i + d
    v = s.v.copy()
    if chan == "IV":                              # voltage swing whose current compensation is d: dV = -(R/g) d (Phase 1 coupling; g = compensated fraction)
        v = v + np.where(d != 0, -P22.R_ATTACKER_MV_PER_A * d / spec["g"], 0.0)
    ms = np.abs(spd - s.spd) > 0
    return s2, v, i, spd, dict(mask_i=np.abs(d) > 0, mask_v=np.abs(v - s.v) > 0, mask_s=ms)


def honest_i(s, name: str, seed: int):
    """Honest current-channel fault (no attacker): returns (s, v, i, spd)."""
    cfg = P3.HONEST_I[name]
    i = s.i.copy()
    rng = np.random.default_rng([seed, zlib.crc32(name.encode()) & 0x7FFFFFFF])
    hi = (s.tail_start if s.tail_start is not None else s.n) - 1
    k = cfg["kind"]
    if k == "spike":
        m = max(1, int(cfg["frac"] * (hi + 1)))
        idx = rng.choice(np.arange(60, hi - 60), m, replace=False)
        i[idx] += rng.choice([-1.0, 1.0], m) * cfg["amp"]
        return s, s.v.copy(), i, s.spd.copy()
    for a, b in AT22._blocks(rng, s.n, hi - 60, s.t, cfg["frac"], cfg["block_s"]):
        L = float(s.t[b - 1] - s.t[a])
        if k == "dropout":
            i[a:b] = 0.0
        elif k == "stuck":
            i[a:b] = i[max(a - 1, 0)]
        elif k == "bias":
            i[a:b] += rng.choice([-1.0, 1.0]) * cfg["amp"]
        elif k == "drift":
            i[a:b] += rng.choice([-1.0, 1.0]) * cfg["amp"] * (s.t[a:b] - s.t[a]) / max(L, 1e-9)
        elif k == "noise":
            i[a:b] += rng.normal(0.0, cfg["sigma"], b - a)
    return s, s.v.copy(), i, s.spd.copy()
