"""q: calibrated client sensor-data quality from (i) the ORIGINAL Olena V20.9 detector ensemble (prior_benchmark verbatim port) and (ii) RCX physical consistency.

Evidence is computed on the client's OBSERVED train+val segments only (no test rows, no labels, no attack information).
Raw evidence is always kept next to the final q. Definitions (frozen in the protocol):
  u_O      = mean Olena ensemble flag                      (Olena-only, regime-UNAWARE)
  u_Oreg   = mean( flag & (RCX evidence | votes>=4/7) )     (regime-aware: a lone weak-vote flag on a physics-consistent row is treated as natural behaviour)
  u_R      = mean( RCX_any )  = V-gate untrusted | current-speed residual | wheel-speed residual   (RCX-only; power is NOT used: it is derived from V and I)
  u_comb   = mean( flag_reg | RCX_any )                     (primary: union of the two evidence masks, so no double counting)
  u_rate   = mean( Olena 'shesd' vote )                     (simple anomaly rate)
  q = clip(1 - max(0, u - u0)/S, Q_MIN, 1);  u0_k = the client's own rate on the SECOND HALF of its trusted commissioning period (gates are fitted on the FIRST half: cross-fit).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..forecast13 import quality as Q
from ..prior_benchmark import ensemble as E
from ..prior_benchmark.protocol import DETECTION_METHODS
from ..rcr22 import arms as A22
from ..unified25 import core as C
from ..unified25 import protocol as P25
from . import protocol as P

ESTIMATORS = ("comb", "O", "Oreg", "R", "rate", "combU")
_cache_dir = {"p": None}


def set_cache(path):
    _cache_dir["p"] = Path(path)
    _cache_dir["p"].mkdir(parents=True, exist_ok=True)


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, float).tobytes()).hexdigest()


def olena_evidence(v: np.ndarray) -> dict:
    """Original ensemble on one voltage segment. Cached by content. Returns flag, votes (0..7), severity, per-detector masks, calibrated detector weights."""
    key = _sha(v)
    f = _cache_dir["p"] / f"{key}.npz" if _cache_dir["p"] else None
    if f is not None and f.exists():
        z = np.load(f, allow_pickle=False)
        return dict(flag=z["flag"], votes=z["votes"], severity=z["severity"], det=z["det"], weights=z["weights"], threshold=float(z["threshold"]), score=z["score"])
    full = E.calibrate_detectors_full(np.asarray(v, float), "client1", 8)
    c = full["calibration"]
    _, an, score, detail = E.detect_ensemble(v, c["binary_detector_weights"], c["variance_alpha"], c["ensemble_threshold"])
    out = dict(flag=an, votes=detail["vote_count"].to_numpy().astype(np.int8), severity=detail["variance_severity"].to_numpy().astype(np.float32),
               det=np.stack([detail[f"det_{m}"].to_numpy() for m in DETECTION_METHODS]), weights=np.array([c["binary_detector_weights"].get(m, 0.0) for m in DETECTION_METHODS]),
               threshold=float(c["ensemble_threshold"]), score=np.asarray(score, np.float32))
    if f is not None:
        tmp = f.with_name(f"{key}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(f)
    return out


def _robust_beta(D, y, it: int = 6):
    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    for _ in range(it):
        res = y - D @ beta
        sg = max(1.4826 * float(np.median(np.abs(res - np.median(res)))), 1e-9)
        w = np.minimum(1.0, 1.345 * sg / np.maximum(np.abs(res), 1e-12))
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)[0]
    return beta


def cs_self(sub, gt) -> np.ndarray:
    """Current-speed residual alarm: robust (Huber-IRLS) regression of I on the speed/wheel design FITTED ON THE RUN ITSELF, absolute alarm level = the commissioning 99.9 % residual quantile.
    (A single regression fitted on the commissioning period flagged 25-62 % of clean body rows: a natural regime shift mistaken for a fault. Dev finding; the multiple-of-median
    alternative flagged 4-16 %. See change27-quality-profile-design.md.)"""
    D = A22._cs_design(sub.spd, sub.wl, sub.wr)
    beta = _robust_beta(D, sub.i)
    res = np.nan_to_num(A22._roll(np.abs(sub.i - D @ beta)), nan=0.0)
    return res > gt.cs_thr


def rcx_evidence(sv, lo: int, hi: int, gt) -> dict:
    """RCX masks on rows lo..hi of the observed session view; thresholds/calibration `gt` = commissioning Gates (clean reference)."""
    sub = C.sub_session(sv, lo, hi)
    c = Q.clean_arm("E", P25.KAPPA, sub.t, sub.v, sub.i, sub.spd, gt.cal)
    m_v = ~np.asarray(c.trust_v, bool)
    m_cs = cs_self(sub, gt)
    m_wh = np.nan_to_num(A22.wheel_residual(sub, sub.spd), nan=0.0) > gt.wh_thr
    return dict(v=m_v, cs=m_cs, wh=m_wh)


def segment_masks(sv, lo: int, hi: int, gt) -> dict:
    o = olena_evidence(np.asarray(sv.v[lo:hi + 1], float))
    r = rcx_evidence(sv, lo, hi, gt)
    rcx_any = r["v"] | r["cs"] | r["wh"]
    flag = o["flag"].astype(bool)
    reg = flag & (rcx_any | (o["votes"] >= P.OLENA_VOTE_REGIME))
    return dict(O=flag, Oreg=reg, R=rcx_any, comb=reg | rcx_any, combU=flag | rcx_any, rate=o["det"][DETECTION_METHODS.index("shesd")].astype(bool),
                rcx_v=r["v"], rcx_cs=r["cs"], rcx_wh=r["wh"], votes=o["votes"], severity=o["severity"])


def profile(sv, segs: list[tuple[int, int]], gt) -> dict:
    """Pooled-over-segments evidence rates (row-weighted) + diagnostics. segs = [(lo, hi), ...] (train, val)."""
    ms = [segment_masks(sv, lo, hi, gt) for lo, hi in segs]
    n = sum(len(m["O"]) for m in ms)
    rate = lambda k: float(sum(m[k].sum() for m in ms) / n)  # noqa: E731
    prof = {f"u_{k}": rate(k) for k in ESTIMATORS}
    prof.update(u_rcx_v=rate("rcx_v"), u_rcx_cs=rate("rcx_cs"), u_rcx_wh=rate("rcx_wh"), n_rows=int(n),
                mean_votes_on_flags=float(np.mean(np.concatenate([m["votes"][m["O"]] for m in ms]))) if sum(m["O"].sum() for m in ms) else 0.0,
                mean_severity=float(np.mean(np.concatenate([m["severity"] for m in ms]))))
    return prof


def q_of(u: float, u0: float, s: float = P.Q_SCALE_S, qmin: float = P.Q_MIN) -> float:
    return float(np.clip(1.0 - max(0.0, u - u0) / s, qmin, 1.0))


def q_vector(profs: dict, u0: dict, est: str = "comb", s: float = P.Q_SCALE_S) -> dict:
    return {c: q_of(p[f"u_{est}"], u0[est], s) for c, p in profs.items()}


def commissioning_u0(profs_clean: dict) -> dict:
    """u0 per estimator = max over clients on the CLEAN reference profiles (a trusted commissioning pass)."""
    return {e: float(max(p[f"u_{e}"] for p in profs_clean.values())) for e in ESTIMATORS}
