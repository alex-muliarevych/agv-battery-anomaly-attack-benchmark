"""Verbatim port of the notebook's adaptive ensemble and its self-supervised calibration.

Deviations (side-effect and caching only, no change of algorithm or defaults):
* ``save_json`` / ``safe_csv`` writes are removed (the notebook writes into its global ``OUT``);
* ``calibrate_detectors_full`` additionally returns the per-scenario cache and the clean-series masks so that the
  heavy detector passes are computed once; ``calibrate_detectors`` keeps the notebook's return signature;
* ``alpha_grid`` is a keyword that defaults to the notebook's grid (only used by labelled ablations).
"""
import numpy as np
import pandas as pd

from .detectors import detect_one, robust_scale, rolling_context, variance_severity
from .protocol import (
    BINARY_METHODS,
    CALIBRATION_SCENARIOS,
    DETECTION_METHODS,
    DETECTOR_MIN_CALIBRATION_F1,
    MIN_CALIBRATION_PRECISION,
    MIN_METHOD_WEIGHT,
    RECOVERY_RANDOM_SEED,
    THRESHOLD_GRID_SIZE,
    VARIANCE_ALPHA_GRID,
    WEIGHT_TEMPERATURE,
)


def safe_float(x, default=np.nan):
    try:
        z = float(x)
        return z if np.isfinite(z) else default
    except Exception:
        return default


def ensemble_score_from_masks(masks, weights, severity, alpha):
    """Blend weighted independent votes with continuous local-variance severity."""
    n = len(severity)
    w = {m: max(0.0, float(weights.get(m, 0.0))) for m in BINARY_METHODS}
    total = sum(w.values())
    if total <= 0:
        w = {m: 1.0 / len(BINARY_METHODS) for m in BINARY_METHODS}
    else:
        w = {m: v / total for m, v in w.items()}
    vote_score = np.zeros(n, dtype=float)
    votes = np.zeros(n, dtype=int)
    for method in BINARY_METHODS:
        mask = np.asarray(masks[method], dtype=bool)
        vote_score += w[method] * mask.astype(float)
        votes += mask.astype(int)
    score = (1.0 - float(alpha)) * vote_score + float(alpha) * np.asarray(severity, dtype=float)
    return score, votes, w, vote_score


def softmax_weights(scores, higher=True):
    keys = list(scores)
    vals = {k: safe_float(v, np.nan) for k, v in scores.items()}
    vals = {k: (v if higher else -v) for k, v in vals.items() if np.isfinite(v)}
    if not vals:
        return {k: 1 / max(len(keys), 1) for k in keys}
    arr = np.array(list(vals.values()), dtype=float)
    temp = max(float(np.std(arr)), 1e-5) * WEIGHT_TEMPERATURE
    z = {k: v / temp for k, v in vals.items()}
    zmax = max(z.values())
    ex = {k: np.exp(np.clip(v - zmax, -50, 0)) for k, v in z.items()}
    total = sum(ex.values())
    w = {k: ex.get(k, 0.0) / total for k in keys}
    w = {k: max(MIN_METHOD_WEIGHT, v) for k, v in w.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def inject_anomalies(x, rng, scenario):
    """The notebook's OWN synthetic injections used for self-supervised calibration (not our fault families)."""
    y = np.asarray(x, dtype=float).copy()
    truth = np.zeros(len(y), dtype=bool)
    valid = np.flatnonzero(np.isfinite(y))
    if len(valid) < 50:
        return y, truth
    _, r = rolling_context(y)
    scale = robust_scale(r[valid])
    n = max(3, int(.015 * len(valid)))
    if scenario == 0:
        ix = rng.choice(valid, min(n, len(valid)), replace=False)
        y[ix] += rng.choice([-1, 1], len(ix)) * rng.uniform(4, 8, len(ix)) * scale
        truth[ix] = True
    else:
        block = max(4, int((.004 if scenario == 1 else .01 if scenario == 2 else .02) * len(y)))
        start = int(rng.integers(0, max(1, len(y) - block)))
        ix = np.arange(start, min(start + block, len(y)))
        if scenario == 1:
            y[ix] += rng.choice([-1, 1]) * rng.uniform(3, 6) * scale
        elif scenario == 2:
            y[ix] += rng.choice([-1, 1]) * rng.uniform(2.5, 5) * scale
        else:
            y[ix] += np.linspace(.5, 4, len(ix)) * rng.choice([-1, 1]) * scale
        truth[ix] = True
    return y, truth


def calibrate_detectors_full(x, client, round_id, *, alpha_grid=VARIANCE_ALPHA_GRID, clean_masks=None,
                             scenario_cache=None, weights_override=None):
    """Learn binary-detector weights, variance alpha and threshold on the supplied (TRAIN) series.

    ``clean_masks`` / ``scenario_cache`` may be passed to skip the (deterministic) heavy detector passes.
    ``weights_override`` is only for labelled ablations; native use leaves it ``None``.
    Returns a dict with the calibration record plus the caches.
    """
    if scenario_cache is None:
        rng = np.random.default_rng(RECOVERY_RANDOM_SEED + round_id * 1009 + sum(map(ord, client)))
        scenario_cache = []
        for scenario in range(CALIBRATION_SCENARIOS):
            corrupted, truth = inject_anomalies(x, rng, scenario)
            masks = {m: detect_one(m, corrupted) for m in DETECTION_METHODS}
            severity = variance_severity(corrupted)
            scenario_cache.append((masks, severity, truth))
    f1s = {m: [] for m in DETECTION_METHODS}
    for masks, _severity, truth in scenario_cache:
        for method in DETECTION_METHODS:
            pred = masks[method]
            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1s[method].append(float(2 * precision * recall / max(precision + recall, 1e-12)))

    detector_scores = {m: float(np.mean(v)) for m, v in f1s.items()}
    best = max(detector_scores.values()) if detector_scores else 0.0
    best_binary = max(detector_scores[m] for m in BINARY_METHODS)
    if weights_override is not None:
        weights = dict(weights_override)
        fallback = None
    elif best_binary < DETECTOR_MIN_CALIBRATION_F1:
        weights = {m: 1 / len(BINARY_METHODS) for m in BINARY_METHODS}
        fallback = True
    else:
        learned = softmax_weights({m: detector_scores[m] for m in BINARY_METHODS}, True)
        uniform = 1 / len(BINARY_METHODS)
        weights = {m: .7 * learned[m] + .3 * uniform for m in BINARY_METHODS}
        total = sum(weights.values())
        weights = {m: v / total for m, v in weights.items()}
        fallback = False

    best_eval = None
    for alpha in alpha_grid:
        scored = []
        for masks, severity, truth in scenario_cache:
            score, _, _, _ = ensemble_score_from_masks(masks, weights, severity, alpha)
            scored.append((score, truth))
        all_scores = np.concatenate([a for a, _ in scored])
        positive = all_scores[all_scores > 0]
        if len(positive):
            candidates = np.unique(np.r_[0.0, np.quantile(positive, np.linspace(.05, 1.0, THRESHOLD_GRID_SIZE)),
                                         np.nextafter(np.max(all_scores), np.inf)])
        else:
            candidates = np.array([np.inf])
        for threshold in candidates:
            tp = fp = fn = 0
            for score, truth in scored:
                pred = score >= threshold
                tp += int(np.sum(pred & truth))
                fp += int(np.sum(pred & ~truth))
                fn += int(np.sum(~pred & truth))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            feasible = precision >= MIN_CALIBRATION_PRECISION
            candidate = (f1, precision, recall, float(threshold), float(alpha), feasible)
            rank = (int(feasible), f1, recall, precision, float(threshold))
            if best_eval is None or rank > best_eval[0]:
                best_eval = (rank, candidate)
    f1, precision, recall, threshold, alpha, feasible = best_eval[1]

    # Transfer correction (notebook comment preserved in meaning): bound the synthetic-optimal threshold by the
    # TRAIN-only 99.5 % quantile of the ensemble score of the unmodified signal.
    if clean_masks is None:
        clean_masks = {m: detect_one(m, x) for m in DETECTION_METHODS}
    clean_severity = variance_severity(x)
    clean_scores, _, _, _ = ensemble_score_from_masks(clean_masks, weights, clean_severity, alpha)
    clean_q995 = float(np.quantile(clean_scores[np.isfinite(clean_scores)], 0.995))
    synthetic_threshold = float(threshold)
    threshold = min(synthetic_threshold, clean_q995)
    if clean_q995 <= 0.0:
        threshold = synthetic_threshold
    calibration = {"client": client, "round": round_id, "scenario_f1": f1s, "mean_f1": detector_scores,
                   "best_detector_f1_including_variance_audit": best, "best_binary_detector_f1": best_binary,
                   "uniform_fallback": fallback, "binary_detector_weights": weights, "variance_alpha": alpha,
                   "ensemble_threshold": threshold,
                   "threshold_calibration": {"f1": f1, "precision": precision, "recall": recall,
                                             "minimum_precision_preference": MIN_CALIBRATION_PRECISION,
                                             "constraint_feasible": bool(feasible),
                                             "synthetic_optimal_threshold": synthetic_threshold,
                                             "clean_train_score_q995": clean_q995}}
    return {"calibration": calibration, "scenario_cache": scenario_cache, "clean_masks": clean_masks}


def calibrate_detectors(x, client, round_id):
    """Notebook signature: (weights, detector_scores, alpha, threshold, threshold_info)."""
    c = calibrate_detectors_full(x, client, round_id)["calibration"]
    return (c["binary_detector_weights"], c["mean_f1"], c["variance_alpha"], c["ensemble_threshold"],
            c["threshold_calibration"])


def detect_ensemble(x, weights, alpha, threshold, context=None, masks=None):
    """Returns (series with NaN at flagged samples, anomaly mask, score, detail). ``masks`` may be pre-computed."""
    x = np.asarray(x, dtype=float)
    if masks is None:
        masks = {m: detect_one(m, x, context=context) for m in DETECTION_METHODS}
    severity = variance_severity(x, context=context)
    score, votes, w, vote_score = ensemble_score_from_masks(masks, weights, severity, alpha)
    anomaly = (score >= float(threshold)) & np.isfinite(x)
    detail = pd.DataFrame({"value_original": x, "is_anomaly": anomaly, "weighted_score": score,
                           "binary_vote_score": vote_score, "variance_severity": severity, "vote_count": votes})
    for m in DETECTION_METHODS:
        detail[f"det_{m}"] = masks[m]
    return np.where(anomaly, np.nan, x), anomaly, score, detail
