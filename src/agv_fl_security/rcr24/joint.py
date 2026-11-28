"""Phase 2 joint recovery + routing arms. New module: rcr22/rcr23/prior_benchmark are untouched.

All arms except OL+* are causal (trailing windows only). Arms:
  RCX8 / ATX48   frozen Change 22/23 routing, re-implemented here on a shared gate run (equivalence is tested)
  VG8            V-free + q99 current-speed gate -> speed-only; no V-I gate (plain current-gate control)
  G8 / GATX48    RCX/ATX with the current-speed gate threshold at training q99 (the 'simple current gate')
  C2             G8 + current replacement: rows where the gate fires get I := speed regression prediction (instead of routing to speed-only)
  B / B50        RCX + recovery-reliability gate: a flagged V is routed away from only after the flag run exceeds L* (calibrated on training
                 sessions only; strict tolerance 10 mV / lenient 50 mV)
  RACR / RACR50  B / B50 + G8 threshold
  OL+RCX8/OL+G8  Olena V20.9 native chain (OFFLINE, look-ahead, client1 constants) applied to V before the same routing
Adapting Olena's chain to the routing front end is an experimental extension; her code is not modified.
"""
import dataclasses
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..forecast13 import quality as Q
from ..rcr22 import arms as A22
from ..rcr22 import attacks as AT22
from ..rcr22 import runner as R22
from ..rcr23 import runner as R23
from . import protocol2 as P2

N_V = A22.N_V
CACHE = Path(os.environ.get("C24_CACHE", Path(__file__).resolve().parents[3] / ".c24cache"))


def run_seconds(t: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """Seconds since the onset of the current contiguous True run (0 where False). Causal."""
    k = np.arange(len(t))
    onset = flag & ~np.r_[False, flag[:-1]]
    st = np.maximum.accumulate(np.where(onset, k, 0))
    return np.where(flag, t - t[st], 0.0)


@dataclass
class JFold:
    f23: object
    thr_g: float
    lstar: dict
    table: list
    thr_alt: dict


def _calibrate_reliability(base: A22.Fold, others) -> tuple[dict, list]:
    errs, runs = [], []
    for o in others:
        for L in P2.CAL_LENGTHS:
            cfg = dict(kind="offset", amp=P2.CAL_AMP, frac=P2.CAL_FRAC, block_s=L)
            v2, _, _, fv = AT22.apply(o, f"C24P2cal{L}", cfg, P2.CAL_SEED)
            g = Q.run_gate(o.t, v2, o.i, base.cal, 8.0)
            fl = ~g["trust_v"]
            rs = run_seconds(o.t, fl)
            m = fl & fv
            errs.append(np.abs(g["v"] - o.v)[m])
            runs.append(rs[m])
    e, r = np.concatenate(errs), np.concatenate(runs)
    table = []
    for lo, hi in zip(P2.CAL_EDGES[:-1], P2.CAL_EDGES[1:]):
        m = (r >= lo) & (r < hi)
        table.append(dict(lo=lo, hi=hi, n=int(m.sum()), q90_err_mv=float(np.quantile(e[m], 0.9)) if m.sum() >= 20 else float("nan")))
    lstar = {}
    for name, tol in (("strict", P2.RELIAB_TOL_MV), ("lenient", P2.RELIAB_TOL_ALT_MV)):
        L = 0.0
        for row in table:
            if np.isnan(row["q90_err_mv"]) or row["q90_err_mv"] > tol:
                break
            L = row["hi"]
        lstar[name] = L
    return lstar, table


_J: dict = {}


def jfold(held: str) -> JFold:
    if held not in _J:
        f23 = R23.fold(held)
        others = [o for k, o in R22._CACHE["sessions"].items() if k != held]
        b = f23.base
        res = np.concatenate([A22.cs_residual(b.cs_beta, o, o.i, o.spd)[:o.tail_start or o.n] for o in others])
        thr = float(np.nanquantile(res, P2.G_Q))
        lstar, table = _calibrate_reliability(b, others)
        alt = {k: float(np.nanquantile(res, q)) for k, q in P2.G_Q_ALT.items()}
        _J[held] = JFold(f23, thr, lstar, table, alt)
    return _J[held]


def members(f23, atx: bool):
    b = f23.base
    return f23.at[48] if atx else (b.full, b.vfree, b.sonly)


def route(jf: JFold, v, i, spd, *, atx=False, thr=None, c2=False, reliab=None, gate=None, kappa=8.0, always_vfree=False):
    """Shared RCX-family routing. Returns (prediction, info with per-window uV/uI/uS arrays)."""
    b = jf.f23.base
    s, w = b.s, b.w
    full, vf, so = members(jf.f23, atx)
    thr = b.cs_thr if thr is None else thr
    r = A22.cs_residual(b.cs_beta, s, i, spd)
    i_use = i
    uI_pre = None
    if c2:
        flag = r > thr
        uI_pre = A22._ctx_frac(s, flag, w.rows)       # Phase 3A telemetry: fire fraction BEFORE replacement (prediction path unchanged)
        i_use = np.where(flag, A22._cs_design(spd, s.wl, s.wr) @ b.cs_beta, i)
        r = A22.cs_residual(b.cs_beta, s, i_use, spd)
    c = gate if (gate is not None and not c2) else Q.clean_arm("E", kappa, s.t, v, i_use, spd, b.cal)
    X = A22._X(Q.as_session(s, c), w.rows)
    uI = A22._ctx_frac(s, r > thr, w.rows)
    uS = A22._ctx_frac(s, A22.wheel_residual(s, spd) > b.wh_thr, w.rows)
    unt = ~c.trust_v
    if reliab and jf.lstar[reliab] > 0:           # L* = 0 means 'recovery never reliable' => exactly RCX (no onset-row exception)
        unt = unt & (run_seconds(s.t, unt) > jf.lstar[reliab])
    uV = np.clip(A22._ctx_frac(s, unt, w.rows) - uI, 0.0, 1.0)
    if always_vfree:
        uV = np.ones_like(uV)
    p = (1 - uS) * ((1 - uI) * ((1 - uV) * full.predict(X) + uV * vf.predict(X[:, N_V:])) + uI * so.predict(X[:, 9:12]))
    return p, dict(uV=uV, uI=uI, uI_pre=uI if uI_pre is None else uI_pre, uS=uS, i_use=i_use, v_use=c.v, trust_v=c.trust_v)


def olena_v(v: np.ndarray) -> np.ndarray:
    """Olena native chain output on V, disk-cached by content hash (OFFLINE)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest() + ".npy")
    if f.exists():
        return np.load(f)
    rec, _ = A22.olena_clean(v)
    np.save(f, rec)
    return rec


def predict(arm: str, jf: JFold, v, i, spd, gate=None, s_clean=None):
    """Returns (prediction, info). ``gate`` = precomputed Q.clean_arm('E', 8, ...) on the same (v, i, spd) (identical result)."""
    f23 = jf.f23
    b = f23.base
    if arm in ("raw", "vfree", "sonly", "med9"):
        return A22.predict(arm, b, v, i, spd)[0], {}
    if arm == "RCX8":
        return route(jf, v, i, spd, gate=gate)
    if arm == "ATX48":
        return route(jf, v, i, spd, atx=True, gate=gate)
    if arm == "G8":
        return route(jf, v, i, spd, thr=jf.thr_g, gate=gate)
    if arm == "GATX48":
        return route(jf, v, i, spd, atx=True, thr=jf.thr_g, gate=gate)
    if arm == "VG8":
        return route(jf, v, i, spd, thr=jf.thr_g, always_vfree=True, gate=gate)
    if arm in P2.G_Q_ALT:
        return route(jf, v, i, spd, thr=jf.thr_alt[arm], gate=gate)
    if arm == "C2":
        return route(jf, v, i, spd, thr=jf.thr_g, c2=True)
    if arm in ("B", "B50"):
        return route(jf, v, i, spd, reliab="strict" if arm == "B" else "lenient", gate=gate)
    if arm in ("RACR", "RACR50"):
        return route(jf, v, i, spd, thr=jf.thr_g, reliab="strict" if arm == "RACR" else "lenient", gate=gate)
    if arm in P2.OFFLINE_ARMS:
        return predict(P2.OFFLINE_PARENT[arm], jf, olena_v(v), i, spd)
    if arm == "ORACLE":              # diagnostic, NON-DEPLOYABLE, NOT an upper bound at T3/T4 (uS = 0, ignores spoofed speed/wheels)
        s, w = b.s, b.w
        mi, mv = np.abs(i - s_clean.i) > 0, np.abs(v - s_clean.v) > 0
        c = Q.clean_arm("E", 8.0, s.t, v, i, spd, b.cal)
        X = A22._X(Q.as_session(s, c), w.rows)
        uI = A22._ctx_frac(s, mi, w.rows)
        uV = np.clip(A22._ctx_frac(s, mv, w.rows) - uI, 0.0, 1.0)
        return (1 - uI) * ((1 - uV) * b.full.predict(X) + uV * b.vfree.predict(X[:, N_V:])) + uI * b.sonly.predict(X[:, 9:12]), {}
    raise ValueError(arm)


def gate_of(jf: JFold, v, i, spd):
    b = jf.f23.base
    return Q.clean_arm("E", 8.0, b.s.t, v, i, spd, b.cal)


def with_session(jf: JFold, s2) -> JFold:
    """JFold whose base session is s2 (spoofed wheels etc.); trained models and thresholds are unchanged."""
    f23 = dataclasses.replace(jf.f23, base=dataclasses.replace(jf.f23.base, s=s2))
    return dataclasses.replace(jf, f23=f23)
