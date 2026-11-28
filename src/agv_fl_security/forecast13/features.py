"""Causal features at decision rows (change 13). Every feature at row r uses rows with t_row <= t_r only."""
import numpy as np

from . import protocol as P
from .task import Session


def _cs(x):
    return np.concatenate([[0.0], np.cumsum(x)])


def _window_start(t, w):
    return np.searchsorted(t, t - w, side="left")


def window_mean(t, x, w, rows=None):
    cs = _cs(x)
    r = np.arange(len(t)) if rows is None else rows
    ws = np.searchsorted(t, t[r] - w, side="left")
    return (cs[r + 1] - cs[ws]) / (r + 1 - ws)


def window_slope(t, x, w, rows=None):
    """OLS slope of x on t over rows with t in [t_r - w, t_r] (units of x per second); 0 if < 3 rows."""
    r = np.arange(len(t)) if rows is None else rows
    ws = np.searchsorted(t, t[r] - w, side="left")
    n = (r + 1 - ws).astype(float)
    ref = t[0] + (t[-1] - t[0]) / 2
    xt = t - ref
    sx, sy, sxy, sxx = _cs(xt), _cs(x), _cs(xt * x), _cs(xt * xt)
    mx = (sx[r + 1] - sx[ws]) / np.maximum(n, 1)
    my = (sy[r + 1] - sy[ws]) / np.maximum(n, 1)
    cov = (sxy[r + 1] - sxy[ws]) - n * mx * my
    var = (sxx[r + 1] - sxx[ws]) - n * mx * mx
    ok = (n >= 3) & (var > 1e-6)
    return np.where(ok, cov / np.where(ok, var, 1.0), 0.0)


def voltage_features(s: Session, rows) -> dict:
    out = {}
    for w in P.TREND_WINDOWS_S:
        out[f"d{w}"] = s.v[rows] - window_mean(s.t, s.v, w, rows)
        out[f"s{w}"] = window_slope(s.t, s.v, w, rows)
    return out


def load_features(s: Session, rows) -> dict:
    mov = (s.spd > P.MOVING_SPEED_MS).astype(float)
    return dict(i_last=s.i[rows], i_m10=window_mean(s.t, s.i, 10, rows), i_m60=window_mean(s.t, s.i, 60, rows),
                spd_m10=window_mean(s.t, s.spd, 10, rows), spd_m60=window_mean(s.t, s.spd, 60, rows),
                mov60=window_mean(s.t, mov, 60, rows))


def feature_matrix(s: Session, rows, group: str = "A") -> tuple[np.ndarray, tuple]:
    f = voltage_features(s, rows)
    names = list(P.GROUP_A)
    if group == "B":
        f.update(load_features(s, rows))
        names += list(P.GROUP_B_EXTRA)
    return np.column_stack([f[k] for k in names]), tuple(names)
