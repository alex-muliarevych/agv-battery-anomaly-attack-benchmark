"""Verbatim port of the notebook's seven detectors (cell 0, section DETECTION METHODS). Univariate, battery-voltage only.

Deviations from the source: none in algorithm or defaults. ``logger`` is a module logger instead of the Drive-bound one.
"""
import logging

import numpy as np
import pandas as pd

from .protocol import (
    LOCAL_VARIANCE_MIN_PERIODS,
    LOCAL_VARIANCE_SIGMA,
    LOCAL_VARIANCE_WINDOW,
    RANDOM_SEED,
    VARIANCE_SEVERITY_FULL,
)

logger = logging.getLogger("prior_benchmark.detectors")


def robust_scale(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    s = 1.4826 * np.nanmedian(np.abs(x - med))
    if not np.isfinite(s) or s < 1e-9:
        s = np.nanstd(x)
    return max(float(s) if np.isfinite(s) else 0.0, 1e-8)


def rolling_context(x, window=LOCAL_VARIANCE_WINDOW, context=None):
    """Causal rolling-median baseline; context contains preceding observations only."""
    x = np.asarray(x, dtype=float)
    ctx = np.asarray(context, dtype=float) if context is not None else np.empty(0, dtype=float)
    joined = np.concatenate([ctx, x])
    series = pd.Series(joined)
    hist = series.shift(1)
    med = hist.rolling(window, min_periods=max(3, min(LOCAL_VARIANCE_MIN_PERIODS, window))).median()
    med = med.fillna(hist.expanding(min_periods=1).median())
    first = series.dropna().iloc[0] if series.notna().any() else 0.0
    med = med.fillna(first)
    resid = series - med
    return med.to_numpy()[-len(x):], resid.to_numpy()[-len(x):]


def local_zscore(x, context=None):
    x = np.asarray(x, dtype=float)
    ctx = np.asarray(context, dtype=float) if context is not None else np.empty(0, dtype=float)
    joined = np.concatenate([ctx, x])
    s = pd.Series(joined)
    hist = s.shift(1)
    mean = hist.rolling(LOCAL_VARIANCE_WINDOW, min_periods=LOCAL_VARIANCE_MIN_PERIODS).mean()
    std = hist.rolling(LOCAL_VARIANCE_WINDOW, min_periods=LOCAL_VARIANCE_MIN_PERIODS).std(ddof=0)
    floor = max(robust_scale(joined) * 0.05, 1e-8)
    std = std.clip(lower=floor)
    z = ((s - mean) / std).to_numpy()
    return z[-len(x):]


def variance_severity(x, context=None):
    """Continuous [0,1] local-deviation strength, not a second binary vote."""
    z = np.abs(local_zscore(x, context=context))
    sev = np.clip((z - LOCAL_VARIANCE_SIGMA) / max(VARIANCE_SEVERITY_FULL - LOCAL_VARIANCE_SIGMA, 1e-8), 0.0, 1.0)
    sev[~np.isfinite(sev)] = 0.0
    return sev


def detect_one(method, x, context=None):
    from sklearn.cluster import DBSCAN
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor

    x = np.asarray(x, dtype=float)
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    finite = np.isfinite(x)
    if finite.sum() < 30:
        return mask
    ids = np.flatnonzero(finite)
    xf = x.copy()
    if (~finite).any():
        xf[~finite] = np.interp(np.flatnonzero(~finite), ids, x[finite])
    _, resid = rolling_context(xf, context=context)
    scale = robust_scale(resid[finite])
    try:
        if method == "local_variance":
            z = np.abs(local_zscore(xf, context=context))
            mask = np.isfinite(z) & (z >= LOCAL_VARIANCE_SIGMA)
        elif method == "shesd":
            med = np.nanmedian(resid[finite])
            rs = robust_scale(resid[finite])
            mask = np.abs(resid - med) >= 3.5 * rs
        elif method == "zscore":
            med = np.nanmedian(resid[finite])
            sd = np.nanstd(resid[finite])
            mask = np.abs(resid - med) >= 3.0 * max(sd, 1e-8)
        elif method == "iqr":
            q1, q3 = np.nanpercentile(resid[finite], [25, 75])
            iqr = max(q3 - q1, 1e-8)
            mask = (resid < q1 - 1.5 * iqr) | (resid > q3 + 1.5 * iqr)
        elif method in ("lof", "dbscan", "isolation_forest"):
            local_med = pd.Series(resid).rolling(7, center=True, min_periods=1).median().to_numpy()
            feat = np.column_stack([resid / max(scale, 1e-8),
                                    (resid - local_med) / robust_scale(resid - local_med)])
            f = feat[finite]
            if method == "lof":
                k = min(len(f) - 1, max(5, min(25, int(0.03 * len(f)))))
                labels = LocalOutlierFactor(n_neighbors=k, contamination="auto").fit_predict(f)
            elif method == "dbscan":
                labels = DBSCAN(eps=1.15, min_samples=max(5, min(12, int(.005 * n)))).fit_predict(f)
            else:
                labels = IsolationForest(n_estimators=200, contamination="auto",
                                         random_state=RANDOM_SEED).fit_predict(f)
            mask[np.flatnonzero(finite)] = labels == -1
        else:
            raise ValueError(f"Unknown detector: {method}")
    except Exception as exc:
        logger.warning("Detector %s failed; returning empty mask: %s", method, exc)
        return np.zeros(n, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    mask[~finite] = False
    return mask
