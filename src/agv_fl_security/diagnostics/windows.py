"""Forecast windows that optionally never cross a segment boundary.

With ``segment_ids=None`` this is exactly V7's contiguous ``build_windows`` index rule:
window i uses samples i..i+W-1 as input and sample i+W+H-1 as target.
"""
import numpy as np


def window_starts(n: int, window: int, horizon: int, segment_ids=None) -> np.ndarray:
    if window < 1 or horizon < 1:
        raise ValueError("window and horizon must be >= 1")
    m = n - window - horizon + 1
    if m <= 0:
        return np.empty(0, dtype=int)
    starts = np.arange(m)
    if segment_ids is None:
        return starts
    ids = np.asarray(segment_ids)
    if len(ids) != n:
        raise ValueError("segment_ids length must equal n")
    if np.any(np.diff(ids) < 0):
        raise ValueError("segment_ids must be non-decreasing")
    # ids are monotone, so equal ids at both ends imply one segment across the whole window+target
    return starts[ids[starts] == ids[starts + window + horizon - 1]]


def build_windows(inputs, target, window: int, horizon: int, segment_ids=None):
    """Return (X, y, starts). ``inputs`` may be 1-D or 2-D; X is (m, window, features)."""
    x = np.asarray(inputs, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(target, dtype=float)
    if len(x) != len(y):
        raise ValueError("inputs and target differ in length")
    starts = window_starts(len(x), window, horizon, segment_ids)
    if len(starts) == 0:
        return np.empty((0, window, x.shape[1])), np.empty(0), starts
    ix = starts[:, None] + np.arange(window)[None, :]
    return x[ix], y[starts + window + horizon - 1], starts


def count_crossing(starts, window: int, horizon: int, segment_ids) -> int:
    ids = np.asarray(segment_ids)
    starts = np.asarray(starts, dtype=int)
    if len(starts) == 0:
        return 0
    return int((ids[starts] != ids[starts + window + horizon - 1]).sum())
