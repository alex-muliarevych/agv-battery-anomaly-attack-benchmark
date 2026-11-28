"""Verbatim port of the notebook's ten recovery candidates, their self-supervised calibration and the weighted ensemble.

Facts verified from the source: ``time`` returns the same linear interpolation as ``linear`` (index-based, no
timestamps are available), so there are nine distinct candidates; smoothing candidates only fill NaN positions;
the native recovery is the WEIGHTED ENSEMBLE of all ten candidates. File writes of the notebook are removed.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .ensemble import softmax_weights
from .protocol import RECOVERY_MASK_RATIO, RECOVERY_METHODS, RECOVERY_RANDOM_SEED


def interpolate_candidate(values, method):
    s = pd.Series(np.asarray(values, dtype=float))
    base = s.interpolate(method="linear", limit_direction="both")
    if method in ("linear", "time"):
        return base
    if method == "polynomial":
        try:
            return s.interpolate(method="polynomial", order=2, limit_direction="both").fillna(base)
        except Exception:
            return base
    if method == "spline":
        try:
            return s.interpolate(method="spline", order=2, limit_direction="both").fillna(base)
        except Exception:
            return base
    if method == "pchip":
        try:
            return s.interpolate(method="pchip", limit_direction="both").fillna(base)
        except Exception:
            return base
    if method == "rolling_median":
        sm = base.rolling(7, center=True, min_periods=1).median()
        out = s.copy()
        out[s.isna()] = sm[s.isna()]
        return out.fillna(base)
    if method == "moving_average":
        sm = base.rolling(11, center=True, min_periods=1).mean()
        out = s.copy()
        out[s.isna()] = sm[s.isna()]
        return out.fillna(base)
    if method == "exponential":
        sm = base.ewm(alpha=.15, adjust=False).mean()
        out = s.copy()
        out[s.isna()] = sm[s.isna()]
        return out.fillna(base)
    if method == "median_smoothing":
        sm = base.rolling(9, center=True, min_periods=1).median()
        out = s.copy()
        out[s.isna()] = sm[s.isna()]
        return out.fillna(base)
    if method == "gaussian":
        arr = base.to_numpy(float)
        sm = gaussian_filter1d(arr, sigma=3, mode="nearest")
        out = s.copy()
        miss = s.isna().to_numpy()
        out.iloc[np.flatnonzero(miss)] = sm[miss]
        return out.fillna(base)
    return base


def calibrate_recovery(clean_x, client, round_id):
    """Returns (weights, mean_errors, errors). Calibrated on artificial masks of the (already cleaned-with-gaps) series."""
    x = np.asarray(clean_x, dtype=float)
    valid = np.flatnonzero(np.isfinite(x))
    if len(valid) < 50:
        return {m: 1 / len(RECOVERY_METHODS) for m in RECOVERY_METHODS}, {}, {}
    rng = np.random.default_rng(RECOVERY_RANDOM_SEED + round_id * 2027 + sum(map(ord, client)))
    errors = {m: [] for m in RECOVERY_METHODS}
    for scenario in range(3):
        candidates = valid[(valid > 0) & (valid < len(x) - 1)]
        if scenario == 0:
            ix = rng.choice(candidates, min(len(candidates), max(5, int(RECOVERY_MASK_RATIO * len(valid)))),
                            replace=False)
        else:
            block = max(3, int((.003 if scenario == 1 else .008) * len(x)))
            start = int(rng.integers(0, max(1, len(x) - block)))
            ix = np.arange(start, min(start + block, len(x)))
            ix = ix[np.isfinite(x[ix])]
        damaged = x.copy()
        truth = x[ix].copy()
        damaged[ix] = np.nan
        for method in RECOVERY_METHODS:
            rec = interpolate_candidate(damaged, method).to_numpy(float)
            errors[method].append(float(np.mean(np.abs(rec[ix] - truth))) if len(ix) else np.inf)
    mean_errors = {m: float(np.mean(v)) for m, v in errors.items()}
    weights = softmax_weights(mean_errors, higher=False)
    return weights, mean_errors, errors


def recover_candidates(x):
    return {m: interpolate_candidate(x, m).to_numpy(float) for m in RECOVERY_METHODS}


def recover_ensemble(x, weights, candidates=None):
    x = np.asarray(x, dtype=float)
    missing = ~np.isfinite(x)
    if not missing.any():
        return x.copy()
    if candidates is None:
        candidates = recover_candidates(x)
    w = {m: max(0.0, float(weights.get(m, 0))) for m in RECOVERY_METHODS}
    total = sum(w.values())
    w = ({m: v / total for m, v in w.items()} if total > 0 else {m: 1 / len(RECOVERY_METHODS) for m in RECOVERY_METHODS})
    result = np.zeros(len(x), dtype=float)
    for m in RECOVERY_METHODS:
        result += w[m] * candidates[m]
    bad = ~np.isfinite(result)
    if bad.any():
        result[bad] = candidates["linear"][bad]
    if not np.isfinite(result).all():
        good = result[np.isfinite(result)]
        result[~np.isfinite(result)] = np.median(good) if len(good) else 0.0
    return result
