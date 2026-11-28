"""Shared building blocks for Change 25: unified windows/targets, causal LSTM sequences, anchors, attack registry,
content-addressed Olena reconstruction, atomic parquet output. Wraps (never edits) the frozen Change 13-24 code."""
from __future__ import annotations

import dataclasses
import os
import warnings
from pathlib import Path

import numpy as np

from ..forecast13.task import Session, build_windows, select
from ..rcr22 import attacks as AT22
from ..rcr22 import protocol as P22
from ..rcr24 import attacks as AT1
from ..rcr24 import attacks3 as AT3
from ..rcr24 import runner2 as R2
from . import protocol as P

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- windows / targets
def tail_free(s: Session, row_range=None):
    """Eligible decision windows (single source for Ridge, LSTM and FL): time-based 60 s target, tail-free."""
    w = build_windows(s, P.HORIZON_S, row_range if row_range is not None else (0, s.n - 1))
    return select(w, np.array(w.in_tail_free))


def thin(w, stride: int):
    """Training subsample: every ``stride``-th eligible decision row (eval always uses all rows)."""
    k = np.arange(len(w.rows)) % stride == 0
    return select(w, k)


def abs_future(s_ref: Session, w) -> np.ndarray:
    """V_ref(t+60) = V_ref(t) + y with y the clean interpolated dV target (reference session, never modified)."""
    return s_ref.v[w.rows] + w.y


# ----------------------------------------------------------------------------- causal LSTM sequences
def seq_index(t: np.ndarray, rows: np.ndarray, K: int = P.SEQ_K) -> np.ndarray:
    """idx[n, k] = last row with t <= t_row - (K-1-k) s (k = K-1 is the decision row itself). Causal; no interpolation."""
    tau = t[rows][:, None] - (K - 1 - np.arange(K))[None, :]
    return np.clip(np.searchsorted(t, tau, side="right") - 1, 0, None)


def make_seq(t, v, i, spd, rows, K: int = P.SEQ_K) -> np.ndarray:
    """[N, K, 3] float32: (V - V(t))/100 mV, I (A), speed (m/s). I/speed are scaled by train statistics inside the model wrapper."""
    idx = seq_index(t, rows, K)
    vr = (v[idx] - v[rows][:, None]) / P.V_SCALE_MV
    return np.stack([vr, i[idx], spd[idx]], axis=2).astype(np.float32)


def level(v: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return v[rows].astype(np.float64)


# ----------------------------------------------------------------------------- attack registry
def attack_on_session(s: Session, name: str, seed: int):
    """(s2, v, i, spd, family) for a registered scenario on a session; s2 differs from s only if wheels are spoofed."""
    if name == "null":
        return s, s.v.copy(), s.i.copy(), s.spd.copy(), "null"
    if name in P.C22_SCENARIOS:
        v, i, spd, _ = AT22.apply(s, name, P22.SCENARIOS[name], seed)
        return s, v, i, spd, "C22"
    if name in P.C24_FIXED:
        s2, v, i, spd = R2.scenario(s, name, seed)
        return s2, v, i, spd, "C24"
    if name.startswith("HI"):
        s2, v, i, spd = AT3.honest_i(s, name, seed)
        return s2, v, i, spd, "HONEST"
    s2, v, i, spd = AT1.honest(s, name, seed)
    return s2, v, i, spd, "HONEST"


ALL_SCENARIOS = ("null",) + P.C22_SCENARIOS + P.C24_FIXED + P.HONEST


def sub_session(s: Session, lo: int, hi: int) -> Session:
    """Rows lo..hi inclusive as a stand-alone session (Protocol B: attacks confined to a client's test segment)."""
    tail = None if s.tail_start is None or s.tail_start > hi else max(s.tail_start - lo, 0)
    sl = slice(lo, hi + 1)
    return Session(s.name, s.t[sl], s.v[sl], s.i[sl], s.spd[sl], s.wl[sl], s.wr[sl], tail)


def attack_in_segment(s: Session, lo: int, hi: int, name: str, seed: int):
    """LABELLED WRAPPER for Protocol B: same generators, blocks/exposure confined to rows lo..hi. Returns full-length arrays."""
    sub = sub_session(s, lo, hi)
    s2, v, i, spd, fam = attack_on_session(sub, name, seed)
    V, I, S = s.v.copy(), s.i.copy(), s.spd.copy()
    V[lo:hi + 1], I[lo:hi + 1], S[lo:hi + 1] = v, i, spd
    wl, wr = s.wl.copy(), s.wr.copy()
    wl[lo:hi + 1], wr[lo:hi + 1] = s2.wl, s2.wr
    return dataclasses.replace(s, wl=wl, wr=wr), V, I, S, fam


def channels_changed(s: Session, s2: Session, v, i, spd) -> dict:
    return dict(V=v != s.v, I=i != s.i, S=spd != s.spd, W=(s2.wl != s.wl) | (s2.wr != s.wr))


# ----------------------------------------------------------------------------- Olena reconstruction (OFFLINE, content addressed)
_STORE = {"obj": None}


def store(root=None):
    from ..article_a.notebook_chain import OlenaStore
    if _STORE["obj"] is None:
        root = root or os.environ.get("C25_OLENA_STORE") or Path(__file__).resolve().parents[3] / ".c25cache" / "olena"
        _STORE["obj"] = OlenaStore(Path(root))
    return _STORE["obj"]


def olena_rec(v: np.ndarray, tail_start: int | None = None):
    """Olena native chain on the pre-tail span of ``v`` (stale tail kept raw). Returns (rec, anomaly_flags), both full length."""
    from ..rcr22 import arms as A22
    n = len(v) if tail_start is None else tail_start
    seg = np.ascontiguousarray(np.asarray(v, float)[:n])
    st = store()
    key = st.key(seg)
    if st.has(key):
        rec, an = st.get(key)
    else:
        rec, an = A22.olena_clean(seg)
        st.put(key, rec, an, dict(n=int(n), role="change25"))
    out, flags = np.asarray(v, float).copy(), np.zeros(len(v), bool)
    out[:n], flags[:n] = rec, an
    return out, flags


def cleaned_session(s: Session) -> Session:
    """Olena-reconstructed training series. ``dataclasses.replace`` keeps t, tail_start and window eligibility unchanged."""
    rec, _ = olena_rec(s.v, s.tail_start)
    return dataclasses.replace(s, v=rec)


def ref_windows_with_labels(s_labels: Session, w):
    """Windows rebuilt on ``s_labels`` (same rows by construction); returns its dV targets (used for FT cleaning)."""
    w2 = build_windows(s_labels, P.HORIZON_S, (0, s_labels.n - 1))
    pos = {int(r): k for k, r in enumerate(w2.rows)}
    return np.array([w2.y[pos[int(r)]] for r in w.rows])


def block_split(s: Session):
    """Amendment 2 inner split of a TRAINING session: windows whose whole span [t-60, t+60] lies in one 600 s block; block id % 5 == 4 -> validation."""
    w = tail_free(s)
    t0 = s.t[0]
    t = s.t[w.rows]
    b_lo = np.floor((t - P.CONTEXT_S_ - t0) / P.BLOCK_S).astype(int)
    b_hi = np.floor((t + P.HORIZON_S - t0) / P.BLOCK_S).astype(int)
    one = b_lo == b_hi
    val = one & (b_lo % P.VAL_EVERY == P.VAL_EVERY - 1)
    trn = one & ~val
    return select(w, trn), select(w, val)
