"""Time-based forecasting task: windows, interpolated targets and splits (change 13).

Decision times are the logger rows. The target is dV = V(t+H) - V(t), V(t+H) by linear
interpolation between the two samples bracketing t+H, accepted only if that bracket spans at
most ``TARGET_BRACKET_TOL_S``. A window is valid only if its whole span [t-CONTEXT, t+H] has no
sampling gap above ``CONTEXT_MAX_DT_S``, lies inside ONE split segment and (headline) ends before the
stale tail. Nothing is repaired or imputed.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..diagnostics.boundaries import BoundaryConfig, detect_boundaries
from ..integration.my3_data import DATA_DIR, SESSION_FILES, frozen_tail_start
from ..integration.my3_schema import read_session_fields
from . import protocol as P

CLIENTS = ("session1", "session2", "session3")
LOAD_KEYS = ("v_mv", "i_ma", "speed_ms", "wheel_l_mms", "wheel_r_mms")


@dataclass
class Session:
    name: str
    t: np.ndarray            # seconds since first row
    v: np.ndarray            # mV
    i: np.ndarray            # A (discharge positive)
    spd: np.ndarray          # m/s
    wl: np.ndarray
    wr: np.ndarray
    tail_start: int | None   # first row of the stale tail (None: no tail)

    @property
    def n(self) -> int:
        return len(self.t)


def make_session(name, t, v, i=None, spd=None, wl=None, wr=None) -> Session:
    t = np.asarray(t, float)
    z = np.zeros_like(t)
    ts = pd.Series(pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s"))
    b = detect_boundaries(ts, np.asarray(v, float), BoundaryConfig())
    tail = frozen_tail_start(ts, np.asarray(v, float), b, P.TAIL_MIN_ROWS)
    f = lambda a: z.copy() if a is None else np.asarray(a, float)  # noqa: E731
    return Session(name, t, np.asarray(v, float), f(i), f(spd), f(wl), f(wr), tail)


def load_sessions(data_dir=DATA_DIR) -> dict[str, Session]:
    out = {}
    for name, fname in zip(CLIENTS, SESSION_FILES):
        d, t = read_session_fields(data_dir / fname, LOAD_KEYS)
        out[name] = make_session(name, t, d.v_mv, d.i_ma / 1000.0, d.speed_ms,
                                 d.wheel_l_mms, d.wheel_r_mms)
    return out


def _first_row_at_or_after(s: Session, time_s: float) -> int:
    return int(np.searchsorted(s.t, time_s, side="left"))


def split_rows(s: Session, fractions=P.SPLIT_FRACTIONS, gap_s: float = P.SPLIT_GAP_S) -> dict:
    """Forward train/val/test row ranges (inclusive): time shares ``fractions`` of the session duration
    left after removing two ``gap_s`` gaps; the gaps separate the segments (no shared context/target)."""
    T = s.t[-1] - s.t[0]
    usable = T - 2 * gap_s
    t0 = s.t[0]
    e_tr = t0 + fractions[0] * usable
    s_va = e_tr + gap_s
    e_va = s_va + fractions[1] * usable
    s_te = e_va + gap_s
    r = lambda x: _first_row_at_or_after(s, x)  # noqa: E731
    return dict(train=(0, r(e_tr) - 1), val=(r(s_va), r(e_va) - 1), test=(r(s_te), s.n - 1))


def nested_rows(s: Session, frac: float = P.NESTED_TRAIN_FRACTION, gap_s: float = P.SPLIT_GAP_S) -> dict:
    """LOSO inner split of a non-held-out session: train share ``frac`` of (duration - gap), then val."""
    T = s.t[-1] - s.t[0]
    e_tr = s.t[0] + frac * (T - gap_s)
    return dict(train=(0, _first_row_at_or_after(s, e_tr) - 1),
                val=(_first_row_at_or_after(s, e_tr + gap_s), s.n - 1))


@dataclass
class Windows:
    rows: np.ndarray      # decision row r
    c0: np.ndarray        # first context row
    r1: np.ndarray        # row at or before t+H (target bracket is r1, r1+1)
    y: np.ndarray         # dV target (mV)
    in_tail_free: np.ndarray  # bracket ends before the stale tail


def build_windows(s: Session, horizon_s: float, row_range=None) -> Windows:
    """All valid windows (optionally inside ``row_range`` = (first, last) inclusive rows)."""
    t, v, n = s.t, s.v, s.n
    dt = np.diff(t, prepend=t[0])
    bad = np.cumsum((dt > P.CONTEXT_MAX_DT_S).astype(int))     # bad[k] = # gaps in rows 1..k
    r = np.arange(n)
    c0 = np.searchsorted(t, t - P.CONTEXT_S, side="left")
    tt = t + horizon_s
    r1 = np.searchsorted(t, tt, side="right") - 1
    ok = (r1 + 1 < n)
    r1c = np.minimum(r1, n - 2)
    span = t[r1c + 1] - t[r1c]
    ok &= span <= P.TARGET_BRACKET_TOL_S
    ok &= (t[c0] - (t - P.CONTEXT_S)) <= P.CONTEXT_MAX_DT_S          # context really reaches back 60 s
    ok &= (t - P.CONTEXT_S) >= t[0]
    # no gap in (c0, r1+1]  <=>  bad[r1+1] - bad[c0] == 0
    ok &= (bad[np.minimum(r1c + 1, n - 1)] - bad[c0]) == 0
    if row_range is not None:
        ok &= (c0 >= row_range[0]) & (r1c + 1 <= row_range[1])
    idx = r[ok]
    frac = (tt[idx] - t[r1c[idx]]) / np.maximum(t[r1c[idx] + 1] - t[r1c[idx]], 1e-9)
    v_tt = v[r1c[idx]] + (v[r1c[idx] + 1] - v[r1c[idx]]) * frac
    y = v_tt - v[idx]
    tail_free = np.ones(len(idx), bool) if s.tail_start is None else (r1c[idx] + 1 < s.tail_start)
    return Windows(idx, c0[idx], r1c[idx], y, tail_free)


def select(w: Windows, mask) -> Windows:
    return Windows(w.rows[mask], w.c0[mask], w.r1[mask], w.y[mask], w.in_tail_free[mask])
