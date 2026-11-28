"""Input-cleaning arms for the Phase 4 fault pilot (change 13): A quality-blind, B causal median,
C V7 detector-profile cleaning, E physics-consistency quality gating (CR-QGRF candidate).

Every arm is CAUSAL (output at row r uses observations at rows <= r) and receives only (t, v, i, spd) with
NaN = missing. No arm sees fault labels, P, E73, cumulative energy or SoC (design.md Amendment 1).
The predictor is never retrained; arms only change what features it sees.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..diagnostics.v7_replay import _defs, load_v7_cleaning, make_replay_config
from ..integration.my3_data import DATA_DIR
from ..integration.v7 import V7_NOTEBOOK
from .features import window_mean
from .task import Session

OCV_ALPHA = 0.05                  # alpha-beta tracker of OCV = V + R*I: level gain
OCV_BETA = 0.0013                 # trend gain (alpha^2 / (2 - alpha)); tracks a steady discharge slope without lag
MIN_RUN_S = 15.0                  # floor of the frozen-run rule (a sample-and-hold repeat lasts seconds)
ACCEPT_AFTER_S = 120.0            # persistent flagged level is accepted as a regime change after this long


def ffill(x: np.ndarray) -> np.ndarray:
    """Causal forward fill; leading NaNs (no past) are left as the first observed value (documented, 0 in practice)."""
    s = pd.Series(x).ffill()
    return s.fillna(s.dropna().iloc[0] if s.notna().any() else 0.0).to_numpy()


@dataclass
class Cleaned:
    v: np.ndarray
    i: np.ndarray
    spd: np.ndarray
    missing: np.ndarray               # observable missing flag (shared by all arms)
    trust_v: np.ndarray               # arm's trust in the voltage at each row (True for arms without a model)
    flag_v: np.ndarray                # arm flagged V as untrusted (for diagnostics)
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- calibration
@dataclass
class Calib:
    r_mv_per_a: float
    sigma_r: float
    run_len_v_s: float
    run_len_i_s: float
    i_range: tuple
    v7: dict | None = None


def _run_durations(t, x):
    chg = np.flatnonzero(np.diff(x) != 0)
    starts = np.concatenate([[0], chg + 1])
    ends = np.concatenate([chg, [len(x) - 1]])
    return t[ends] - t[starts]


def fit_calib(parts: list, with_v7: bool = False) -> Calib:
    """parts = [(Session, (lo, hi))] CLEAN calibration rows (train segments); pooled across parts."""
    dv, di, runs_v, runs_i, ranges = [], [], [], [], []
    for s, (lo, hi) in parts:
        end = hi + 1 if s.tail_start is None else min(hi + 1, s.tail_start)
        v, i, t = s.v[lo:end], s.i[lo:end], s.t[lo:end]
        dv.append(v[5:] - v[:-5])
        di.append(i[5:] - i[:-5])
        runs_v.append(_run_durations(t, v))
        runs_i.append(_run_durations(t, i))
        ranges.append((i.min(), i.max()))
    dv, di = np.concatenate(dv), np.concatenate(di)
    r = float(-np.polyfit(di, dv, 1)[0])
    cal = Calib(r_mv_per_a=r, sigma_r=1.0,
                run_len_v_s=max(2.0 * float(np.quantile(np.concatenate(runs_v), 0.999)), MIN_RUN_S),
                run_len_i_s=max(2.0 * float(np.quantile(np.concatenate(runs_i), 0.999)), MIN_RUN_S),
                i_range=(min(a for a, _ in ranges), max(b for _, b in ranges)))
    res = []
    for s, (lo, hi) in parts:
        end = hi + 1 if s.tail_start is None else min(hi + 1, s.tail_start)
        out = run_gate(s.t[lo:end], s.v[lo:end], s.i[lo:end], cal, kappa=1e9)   # tracker only, never flags
        res.append(out["resid"])
    res = np.concatenate(res)
    cal.sigma_r = float(1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6)
    if with_v7:
        cal.v7 = fit_v7(parts)
    return cal


# ----------------------------------------------------------------------------- arm E (CR-QGRF candidate)
def run_gate(t, v_obs, i_obs, cal: Calib, kappa: float) -> dict:
    """Sequential causal gate on (V, I) with the coupling V + R*I = OCV (slowly varying).

    Flags: missing; V frozen longer than a train-calibrated run length; |V + R I - OCV_hat| > kappa*sigma_r.
    A flagged V is reconstructed as OCV_hat - R*I (physics), a frozen I as (OCV_hat - V)/R; both unknown -> hold.
    A genuine load step moves V and I consistently (coupling residual ~ 0) and is NOT flagged.
    """
    n = len(t)
    R = cal.r_mv_per_a
    v_hat, i_hat = np.zeros(n), np.zeros(n)
    flag_v, trust_v, resid = np.zeros(n, bool), np.ones(n, bool), np.zeros(n)
    ocv, slope = None, 0.0
    last_v = last_i = np.nan
    run_v_start = run_i_start = t[0]
    prev_v = prev_i = np.nan
    flag_since = None
    for k in range(n):
        v, i = v_obs[k], i_obs[k]
        if np.isnan(v) or np.isnan(i):
            v_hat[k], i_hat[k] = last_v, last_i
            flag_v[k], trust_v[k] = True, False
            continue
        if ocv is None:
            ocv, last_v, last_i = v + R * i, v, i
        if v != prev_v:
            run_v_start = t[k]
        if i != prev_i:
            run_i_start = t[k]
        prev_v, prev_i = v, i
        m = v + R * i                      # mV; OCV estimate if (v, i) are consistent
        dt = float(np.clip(t[k] - t[k - 1], 0.2, 5.0)) if k else 1.0
        pred = ocv + slope * dt            # drift-aware prediction (a steady discharge slope is not an outlier)
        r = m - pred
        resid[k] = r
        v_frozen = (t[k] - run_v_start) >= cal.run_len_v_s
        i_frozen = (t[k] - run_i_start) >= cal.run_len_i_s
        bad_v = v_frozen or abs(r) > kappa * cal.sigma_r
        if bad_v and not i_frozen:
            if flag_since is None:
                flag_since = t[k]
            if t[k] - flag_since >= ACCEPT_AFTER_S:         # persistent consistent level: accept as regime change
                ocv, flag_since, bad_v, r = m, None, False, 0.0
                pred = m
        if not bad_v:
            flag_since = None
        if bad_v and not i_frozen:
            v_hat[k], i_hat[k] = pred - R * i, i
            flag_v[k], trust_v[k] = True, False
        elif i_frozen and not bad_v:
            ih = float(np.clip((pred - v) / R, cal.i_range[0], cal.i_range[1]))
            v_hat[k], i_hat[k] = v, ih
        elif bad_v and i_frozen:
            v_hat[k], i_hat[k] = last_v, last_i
            flag_v[k], trust_v[k] = True, False
        else:
            ocv = pred + OCV_ALPHA * r
            slope += OCV_BETA / dt * r
            v_hat[k], i_hat[k] = v, i
        if bad_v or i_frozen:
            ocv = pred                    # coast on the drift model while the data are untrusted
        last_v, last_i = v_hat[k], i_hat[k]
    return dict(v=v_hat, i=i_hat, flag_v=flag_v, trust_v=trust_v, resid=resid)


# ----------------------------------------------------------------------------- V7 extraction (arm C)
_NS = {}


def v7_ns():
    if "ns" not in _NS:
        ns = load_v7_cleaning()
        cells = ["".join(c["source"]) for c in json.loads(V7_NOTEBOOK.read_bytes())["cells"] if c["cell_type"] == "code"]
        _defs(next(c for c in cells if "V7 METHOD HARDENING" in c), {"_v7_recovery_errors"}, ns)  # pinned, unmodified
        cfg = make_replay_config(ns, str(DATA_DIR))
        cfg.phys_clip = False                     # NEVER clip against an early-discharge train floor
        _NS.update(ns=ns, cfg=cfg)
    return _NS["ns"], _NS["cfg"]


def _v7_scores(det_objs, x_filled):
    ns, cfg = v7_ns()
    resid = ns["level_resid"](x_filled, np.array([]), cfg.detrend_window)
    sc = {}
    for name, det in det_objs.items():
        sig = resid if det.uses == "resid" else x_filled
        ctx = np.array([])
        sc[name] = np.nan_to_num(det.score(sig, ctx))
    return sc


def fit_v7(parts: list) -> dict:
    """Fit V7's own detectors on clean train channels and recalibrate w by V7's update rule (self-masked recovery error).

    Returns per channel: detector objects, weights ``w``, recovery weights ``q`` (degenerate in causal mode),
    train score vector, mask share ``rho`` and self-masked causal recovery error ``e`` (V7 definitions).
    """
    ns, cfg = v7_ns()
    out = {}
    for ch in ("v", "i"):
        xs = []
        for s, (lo, hi) in parts:
            end = hi + 1 if s.tail_start is None else min(hi + 1, s.tail_start)
            xs.append(getattr(s, ch)[lo:end])
        x = np.concatenate(xs)
        names = [d for d in cfg.detectors if ns["DETECTOR_CLASSES"][d].causal]
        resid = ns["level_resid"](x, np.array([]), cfg.detrend_window)
        det_objs = {}
        for d in names:
            det = ns["DETECTOR_CLASSES"][d](cfg, 0)
            det.fit(resid if det.uses == "resid" else x)
            det_objs[d] = det
        sc = _v7_scores(det_objs, x)
        scale = ns["_robust_scale"](x)[1]
        bounds = (float(x.min()), float(x.max()))
        q = {m: 1.0 / len(cfg.recovery_methods) for m in cfg.recovery_methods}
        rng = np.random.default_rng(0)
        e_d = {}
        for d in names:
            tau = max(float(np.quantile(sc[d], 1 - cfg.max_anomaly_ratio)), cfg.tau_floor)
            errs, e = ns["_v7_recovery_errors"](x, sc[d] > tau, cfg, q, bounds, rng, scale)
            e_d[d] = e if e is not None else np.nan
        z = ns["standardize"](e_d, names)
        w = {d: 1.0 / len(names) for d in names}
        for rnd in range(5):                                       # V7: 5 adaptive rounds
            w = ns["update_weights"](w, z, rnd, 5, cfg, names)
        S = sum(w[d] * sc[d] for d in names)
        tau0 = max(float(np.quantile(S, 1 - cfg.max_anomaly_ratio)), cfg.tau_floor)
        errs, e = ns["_v7_recovery_errors"](x, S > tau0, cfg, q, bounds, rng, scale)
        out[ch] = dict(det=det_objs, names=names, w=w, q=q, S_train=S, rho=float((S > tau0).mean()),
                       e=e, e_per_detector=e_d, scale=scale)
    return out


def v7_clean_channel(x_obs, v7ch: dict, ratio: float):
    ns, cfg = v7_ns()
    miss = np.isnan(x_obs)
    xf = ffill(x_obs)
    sc = _v7_scores(v7ch["det"], xf)
    S = sum(v7ch["w"][d] * sc[d] for d in v7ch["names"])
    tau = max(float(np.quantile(v7ch["S_train"], 1 - ratio)), cfg.tau_floor)
    mask = (S > tau) | miss
    x = x_obs.copy()
    x[mask] = np.nan
    return ffill(x), mask


# ----------------------------------------------------------------------------- the arms
def clean_arm(arm: str, setting, t, v_obs, i_obs, spd_obs, cal: Calib) -> Cleaned:
    miss = np.isnan(v_obs) | np.isnan(i_obs)
    n = len(t)
    ones = np.ones(n, bool)
    if arm == "A":
        return Cleaned(ffill(v_obs), ffill(i_obs), ffill(spd_obs), miss, ones, np.zeros(n, bool))
    if arm == "B":
        k = int(setting)
        f = lambda x: pd.Series(ffill(x)).rolling(k, min_periods=1).median().to_numpy()  # noqa: E731
        return Cleaned(f(v_obs), f(i_obs), f(spd_obs), miss, ones, np.zeros(n, bool))
    if arm == "C":
        v, mv = v7_clean_channel(v_obs, cal.v7["v"], float(setting))
        i, mi = v7_clean_channel(i_obs, cal.v7["i"], float(setting))
        return Cleaned(v, i, ffill(spd_obs), miss, ones, mv)
    if arm == "E":
        g = run_gate(t, v_obs, i_obs, cal, float(setting))
        return Cleaned(g["v"], g["i"], ffill(spd_obs), miss, g["trust_v"], g["flag_v"])
    raise ValueError(arm)


def fallback_mask(t, cleaned: Cleaned, rows, arm: str) -> np.ndarray:
    """Windows that fall back to persistence: >=50 % missing context rows (all arms), plus for E >=50 % untrusted V."""
    fm = window_mean(t, cleaned.missing.astype(float), 60.0, rows) >= 0.5
    if arm == "E":
        fm |= window_mean(t, (~cleaned.trust_v).astype(float), 60.0, rows) >= 0.5
    return fm


def as_session(s: Session, c: Cleaned) -> Session:
    return Session(s.name, s.t, c.v, c.i, c.spd, s.wl, s.wr, s.tail_start)
