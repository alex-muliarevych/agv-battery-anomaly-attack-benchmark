"""Candidate recording-session boundaries from timestamps and signal values.

A candidate boundary is EVIDENCE of a discontinuity (timing gap, non-monotone clock,
level jump). Its physical cause (charge, battery swap, logger restart, sensor fault) is
UNKNOWN and is never inferred here. Thresholds are configurable for sensitivity analysis.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ("bad_timestamp", "negative_dt", "time_gap", "level_jump_up", "level_jump_down")


@dataclass(frozen=True)
class BoundaryConfig:
    gap_seconds: float = 60.0        # dt >= gap_seconds
    jump_up_mv: float = 5000.0       # dv >= jump_up_mv
    jump_down_mv: float = 5000.0     # -dv >= jump_down_mv
    cut_kinds: frozenset = field(default_factory=lambda: frozenset(KINDS))


@dataclass(frozen=True)
class Boundary:
    index: int                       # first sample of the NEW segment
    kinds: tuple
    timestamp_before: str | None
    timestamp_after: str | None
    dt_seconds: float | None
    dv_mv: float
    v_before: float
    v_after: float
    selected: bool                   # True if any of its kinds is in cfg.cut_kinds


def detect_boundaries(timestamps, values, cfg: BoundaryConfig = BoundaryConfig()) -> list[Boundary]:
    ts = pd.Series(pd.to_datetime(timestamps, errors="coerce"))
    v = np.asarray(values, dtype=float)
    if len(ts) != len(v):
        raise ValueError("timestamps and values differ in length")
    dt = ts.diff().dt.total_seconds().to_numpy()
    dv = np.diff(v, prepend=v[:1])
    out = []
    for i in range(1, len(v)):
        kinds = []
        if np.isnan(dt[i]):
            kinds.append("bad_timestamp")
        else:
            if dt[i] < 0:
                kinds.append("negative_dt")
            if dt[i] >= cfg.gap_seconds:
                kinds.append("time_gap")
        if dv[i] >= cfg.jump_up_mv:
            kinds.append("level_jump_up")
        if -dv[i] >= cfg.jump_down_mv:
            kinds.append("level_jump_down")
        if kinds:
            out.append(Boundary(
                index=i, kinds=tuple(kinds),
                timestamp_before=None if pd.isna(ts.iloc[i - 1]) else str(ts.iloc[i - 1]),
                timestamp_after=None if pd.isna(ts.iloc[i]) else str(ts.iloc[i]),
                dt_seconds=None if np.isnan(dt[i]) else float(dt[i]),
                dv_mv=float(dv[i]), v_before=float(v[i - 1]), v_after=float(v[i]),
                selected=bool(set(kinds) & set(cfg.cut_kinds))))
    return out


def segment_ids(n: int, boundaries: list[Boundary]) -> np.ndarray:
    """Non-decreasing segment id per sample; id increments at each SELECTED boundary."""
    cut = np.zeros(n, dtype=int)
    for b in boundaries:
        if b.selected and 0 < b.index < n:
            cut[b.index] = 1
    return np.cumsum(cut)
