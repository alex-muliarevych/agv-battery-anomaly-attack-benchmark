"""Defence arms for change 22. All input-side arms are causal except ``olena`` (offline, look-ahead: labelled)."""
import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..forecast13 import quality as Q
from ..forecast13.features import feature_matrix, window_mean
from ..forecast13.models import HuberRidge
from ..forecast13.task import Session, Windows, build_windows, select
from . import protocol as P

N_V = 6                                   # first 6 group-B columns are voltage-derived (GROUP_A)


@dataclass
class Fold:
    held: str
    s: Session
    w: Windows                           # held-out tail-free windows (clean labels)
    full: HuberRidge
    vfree: HuberRidge
    sonly: HuberRidge
    cal: Q.Calib
    cs_beta: np.ndarray = None           # current-speed map (A) fitted on clean training rows
    cs_thr: float = 0.0
    wh_thr: float = 0.0


def tail_free_windows(s: Session) -> Windows:
    w = build_windows(s, P.HORIZON_S, (0, s.n - 1))
    return select(w, np.array(w.in_tail_free))


def _cs_design(spd, wl, wr) -> np.ndarray:
    sm = lambda x, k: pd.Series(x).rolling(k, min_periods=1).mean().to_numpy()  # noqa: E731
    mov = (spd > 0.05).astype(float)
    return np.column_stack([np.ones(len(spd)), spd, sm(spd, 10), sm(spd, 30), mov, sm(mov, 10),
                            (np.abs(wl) + np.abs(wr)) / 2000.0])


def _roll(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rolling(P.CS_WIN_ROWS, min_periods=P.CS_WIN_ROWS).mean().to_numpy()


def cs_residual(beta, s: Session, i, spd) -> np.ndarray:
    """Causal rolling mean |I - f(speed, wheels)| (A): current-speed consistency (NaN until the window is full)."""
    return _roll(np.abs(i - _cs_design(spd, s.wl, s.wr) @ beta))


def wheel_residual(s: Session, spd) -> np.ndarray:
    """Causal rolling mean |nav speed - mean |wheel speed|| (m/s): speed-channel redundancy check."""
    return _roll(np.abs(spd - (np.abs(s.wl) + np.abs(s.wr)) / 2000.0))


def make_fold(sessions: dict, held: str) -> Fold:
    others = [o for k, o in sessions.items() if k != held]
    Xs, ys = [], []
    for o in others:
        w = tail_free_windows(o)
        Xs.append(feature_matrix(o, w.rows, "B")[0])
        ys.append(w.y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    full = HuberRidge(P.RIDGE_ALPHA, P.RIDGE_LOSS).fit(X, y)
    vfree = HuberRidge(P.RIDGE_ALPHA, P.RIDGE_LOSS).fit(X[:, N_V:], y)
    sonly = HuberRidge(P.RIDGE_ALPHA, P.RIDGE_LOSS).fit(X[:, 9:12], y)
    cal = Q.fit_calib([(o, (0, o.n - 1)) for o in others])
    D = np.vstack([_cs_design(o.spd, o.wl, o.wr)[:o.tail_start or o.n] for o in others])
    yi = np.concatenate([o.i[:o.tail_start or o.n] for o in others])
    beta = np.linalg.lstsq(D, yi, rcond=None)[0]
    cs_thr = float(np.nanquantile(np.concatenate([cs_residual(beta, o, o.i, o.spd)[:o.tail_start or o.n]
                                                  for o in others]), P.CS_Q))
    wh_thr = float(np.nanquantile(np.concatenate([wheel_residual(o, o.spd)[:o.tail_start or o.n]
                                                  for o in others]), P.CS_Q))
    s = sessions[held]
    return Fold(held, s, tail_free_windows(s), full, vfree, sonly, cal, beta, cs_thr, wh_thr)


def _X(s: Session, rows) -> np.ndarray:
    return feature_matrix(s, rows, "B")[0]


def olena_clean(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Olena V20.9 native chain on a voltage series: ensemble detect -> NaN -> weighted ensemble recovery (OFFLINE)."""
    from ..prior_benchmark import ensemble as E
    from ..prior_benchmark import recovery as RC
    full = E.calibrate_detectors_full(v, "client1", 8)
    c = full["calibration"]
    cwg, anomaly, _, _ = E.detect_ensemble(v, c["binary_detector_weights"], c["variance_alpha"], c["ensemble_threshold"])
    wts, _, _ = RC.calibrate_recovery(cwg, "client1", 8)
    return RC.recover_ensemble(cwg, wts), anomaly


def predict(arm: str, f: Fold, v: np.ndarray, i: np.ndarray, spd: np.ndarray) -> tuple[np.ndarray, dict]:
    """Prediction of dV at the held-out windows from the (possibly corrupted) observations (v, i)."""
    s, w = f.s, f.w
    info = {}
    if arm == "raw":
        c = Q.clean_arm("A", None, s.t, v, i, spd, f.cal)
        return f.full.predict(_X(Q.as_session(s, c), w.rows)), info
    if arm.startswith("med"):
        c = Q.clean_arm("B", int(arm[3:]), s.t, v, i, spd, f.cal)
        return f.full.predict(_X(Q.as_session(s, c), w.rows)), info
    if arm == "olena":
        rec, an = olena_clean(v)
        info["flag_frac"] = float(an.mean())
        s2 = dataclasses.replace(s, v=rec, i=i, spd=spd)
        return f.full.predict(_X(s2, w.rows)), info
    if arm in ("vfree", "sonly"):
        c = Q.clean_arm("A", None, s.t, v, i, spd, f.cal)
        X = _X(Q.as_session(s, c), w.rows)
        return (f.vfree.predict(X[:, N_V:]) if arm == "vfree" else f.sonly.predict(X[:, 9:12])), info
    kappa = float(arm.lstrip("ERCX"))
    if arm.startswith("E"):
        c = Q.clean_arm("E", kappa, s.t, v, i, spd, f.cal)
        p = f.full.predict(_X(Q.as_session(s, c), w.rows))
        fb = Q.fallback_mask(s.t, c, w.rows, "E")
        info["flag_frac"] = float(c.flag_v.mean())
        return np.where(fb, 0.0, p), info
    if arm.startswith("RCX"):
        return _rcx(f, v, i, spd, float(arm[3:]))
    if arm.startswith("RC"):
        c = Q.clean_arm("E", kappa, s.t, v, i, spd, f.cal)
        X = _X(Q.as_session(s, c), w.rows)
        u = np.clip(window_mean(s.t, (~c.trust_v).astype(float), 60.0, w.rows), 0.0, 1.0)
        info["flag_frac"] = float(c.flag_v.mean())
        info["u_mean"] = float(u.mean())
        return (1 - u) * f.full.predict(X) + u * f.vfree.predict(X[:, N_V:]), info
    raise ValueError(arm)


def _ctx_frac(s: Session, flag: np.ndarray, rows) -> np.ndarray:
    return np.clip(window_mean(s.t, np.nan_to_num(flag.astype(float)), 60.0, rows), 0.0, 1.0)


def _rcx(f: Fold, v, i, spd, kappa: float) -> tuple[np.ndarray, dict]:
    """Consistency routing: V-I gate (V untrusted), current-speed gate (I untrusted), wheel-nav-speed gate (speed untrusted).

    p = (1 - uS) * [ (1 - uI) * ((1 - uV) p_full + uV p_vfree) + uI * p_speed_only ]  (uS -> persistence, i.e. 0).
    uV counts V-I inconsistency only beyond what the current-speed gate already attributes to the current.
    """
    s, w = f.s, f.w
    c = Q.clean_arm("E", kappa, s.t, v, i, spd, f.cal)
    X = _X(Q.as_session(s, c), w.rows)
    uI = _ctx_frac(s, cs_residual(f.cs_beta, s, i, spd) > f.cs_thr, w.rows)
    uS = _ctx_frac(s, wheel_residual(s, spd) > f.wh_thr, w.rows)
    uV = np.clip(_ctx_frac(s, ~c.trust_v, w.rows) - uI, 0.0, 1.0)
    p_ok = (1 - uI) * ((1 - uV) * f.full.predict(X) + uV * f.vfree.predict(X[:, N_V:])) \
        + uI * f.sonly.predict(X[:, 9:12])
    return (1 - uS) * p_ok, dict(uV=float(uV.mean()), uI=float(uI.mean()), uS=float(uS.mean()))


def block_sums(err: np.ndarray, t_dec: np.ndarray) -> list:
    bid = np.floor((t_dec - t_dec.min()) / P.BLOCK_S).astype(int)
    ub = np.unique(bid)
    return [[float(np.abs(err[bid == b]).sum()), int((bid == b).sum())] for b in ub]
