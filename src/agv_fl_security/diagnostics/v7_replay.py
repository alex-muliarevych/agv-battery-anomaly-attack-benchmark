"""TensorFlow-free replay of V7's data preparation and cleaning (change 03, Phase A).

Loads the SHA256-pinned notebook, executes only its data/detector/cleaning definitions
(never ``build_model``/training) into a fresh namespace and reuses V7's own ``FileBundle``,
``cleaning_pass`` (V7 patched version) and ``recover_series`` (V6 patch). ``reference/olena``
is never modified. Requires scikit-learn and scipy (the ``v7`` extra without TensorFlow).

Known fidelity limits (reported in the diagnostics output, not hidden):
 * statsmodels is not required: ``shesd`` falls back to V7's own median-STL fallback; with
   ``causal_eval=True`` shesd is not an active detector, so masks are unaffected.
 * The detector weights V7 used in its final baseline pass (``self.w[c]`` after the last
   update) were never logged; only per-round weights *used* are in ``results.json`` (6 d.p.).
"""
import ast
import copy
import glob
import hashlib
import json
import os
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

from ..integration.v7 import V7_NOTEBOOK, V7_SHA256
from .windows import window_starts


def _defs(src: str, names, ns: dict) -> None:
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in body}
    if missing:
        raise RuntimeError(f"pinned notebook lacks expected definitions: {sorted(missing)}")
    exec(compile(ast.Module(body, []), "<v7-defs>", "exec"), ns)


def load_v7_cleaning(notebook: Path = V7_NOTEBOOK) -> dict:
    raw = Path(notebook).read_bytes()
    if hashlib.sha256(raw).hexdigest() != V7_SHA256:
        raise ValueError("V7 notebook does not match the pinned SHA256")
    cells = ["".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
    import logging
    import math
    import random
    import sys
    import time
    import warnings

    from scipy import stats
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    warnings.filterwarnings("ignore")
    ns = dict(__name__="v7_replay", os=os, sys=sys, json=json, time=time, glob=glob, math=math,
              hmac=None, copy=copy, random=random, hashlib=hashlib, logging=logging,
              warnings=warnings, types=types, np=np, pd=pd, stats=stats,
              IsolationForest=IsolationForest, LocalOutlierFactor=LocalOutlierFactor,
              HAS_TF=False, HAS_STL=False, IN_COLAB=False)
    # cells 1..7 (config, logging, data manager, detectors, bundles, cleaning); cell 0 imports Colab.
    # Located by content, not position, so a re-ordered notebook fails loudly.
    by_marker = {
        "cfg": next(c for c in cells if "BASE_CFG = dict(" in c),
        "log": next(c for c in cells if "def setup_logging" in c),
        "dm": next(c for c in cells if "class DataManager" in c),
        "det": next(c for c in cells if "class DetSHESD" in c),
        "bundle": next(c for c in cells if "class FileBundle" in c),
        "clean": next(c for c in cells if "def cleaning_pass" in c),
        "nn": next(c for c in cells if "def build_windows" in c),
        "v6": next(c for c in cells if "V6 HARDENING PATCH" in c),
        "v7": next(c for c in cells if "V7 METHOD HARDENING" in c),
    }
    for key in ("cfg", "log", "dm", "det", "bundle", "clean", "nn"):
        exec(compile(by_marker[key], f"<v7:{key}>", "exec"), ns)
    _defs(by_marker["v6"], {"_fill_causal", "recover_series"}, ns)
    ns["_old_cleaning_pass_v7"] = ns["cleaning_pass"]
    _defs(by_marker["v7"], {"_v7_cleaning_pass"}, ns)
    ns["cleaning_pass"] = ns["_v7_cleaning_pass"]
    ns["logger"].handlers.clear()
    return ns


def make_replay_config(ns: dict, data_dir: str, results_json: str | None = None):
    over = {}
    if results_json:
        over = {k: v for k, v in json.load(open(results_json))["config"].items()
                if k in ns["BASE_CFG"] or k in ("preset", "target", "feature_cols")}
    over.update(datasets_path=str(data_dir), results_root=tempfile.gettempdir())
    return ns["make_cfg"](**over)


def build_bundles(ns: dict, cfg):
    """Mirror ``Experiment.__init__`` file preparation (no model, no scaler)."""
    dm = ns["DataManager"](cfg)
    bundles, frames = {}, {}
    for fi, path in enumerate(dm.files):
        client = next((k for k, v in dm.client_files.items() if path in v), None)
        if client is None:
            continue
        df = dm.load(path)
        bundles[(client, path)] = ns["FileBundle"](cfg, client, path, df, fi)
        frames[path] = read_timestamps(path, dm.header, cfg, len(df))
    return dm, bundles, frames


def read_timestamps(path, header, cfg, expected_len):
    """Timestamps aligned row-for-row with V7's ``DataManager.load`` (drops only NaN-target rows)."""
    idx = header.index(cfg.target)
    df = pd.read_csv(path, header=None, usecols=[0, idx], skiprows=cfg.skiprows, low_memory=False)
    df.columns = ["t", "v"]
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.dropna(subset=["v"]).reset_index(drop=True)
    if len(df) != expected_len:
        raise RuntimeError(f"{os.path.basename(path)}: timestamp frame misaligned with V7 frame")
    return pd.to_datetime(df["t"], errors="coerce", format="mixed")


def err_stats(pred, truth) -> dict:
    e = np.asarray(pred, float) - np.asarray(truth, float)
    if len(e) == 0:
        return dict(n=0, mae=None, rmse=None)
    return dict(n=int(len(e)), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())))


def v7_persistence(signal, truth, window, horizon, starts=None):
    """V7 persistence: last element of the input window vs target ``horizon`` steps ahead."""
    if starts is None:
        starts = window_starts(len(truth), window, horizon)
    return signal[starts + window - 1], truth[starts + window + horizon - 1], starts


def pre_clip_fill(ns, cfg, obs, mask, bounds, causal):
    """Recovery values BEFORE ``phys_clip`` (single-mode V7 recovery)."""
    x = np.asarray(obs, float).copy()
    x[mask] = np.nan
    if causal:
        return ns["_fill_causal"](x, bounds[0])
    return ns["_interp"](x, cfg.recovery_single, cfg.interp_order)


def segment_report(ns, cfg, b, seg, cl_seg, window, horizon):
    """Raw vs cleaned diagnostics for one split segment under one cleaning result."""
    sl = b.sp[seg]
    truth = b.truth[sl]
    obs = b.obs[sl]
    cleaned, mask = cl_seg
    causal = bool(cfg.causal_eval) and seg != "train"
    pre = pre_clip_fill(ns, cfg, obs, mask, b.bounds, causal)
    clipped = np.clip(pre, b.bounds[0], b.bounds[1]) if cfg.phys_clip else pre
    clip_changed = mask & (np.abs(pre - clipped) > 0)
    first_unmasked = int(np.argmin(mask)) if (~mask).any() else len(mask)
    lead = np.zeros(len(mask), bool)
    if causal:
        lead[:first_unmasked] = True   # filled with train lower bound by _fill_causal
    disp = np.abs(cleaned - truth)
    sig_raw, y, starts = v7_persistence(truth, truth, window, horizon)
    sig_cl, _, _ = v7_persistence(cleaned, truth, window, horizon, starts)
    last = starts + window - 1
    abs_cl = np.abs(sig_cl - y)
    tot = float(abs_cl.sum()) or 1.0
    below_floor = y < b.bounds[0]
    tail = np.arange(len(starts)) >= int(0.9 * len(starts))
    out = dict(
        n_samples=int(len(truth)), n_masked=int(mask.sum()), masked_frac=float(mask.mean()),
        n_masked_valid_replaced=int((mask & np.isfinite(obs)).sum()),
        n_leading_fallback=int(lead.sum()), n_clip_changed=int(clip_changed.sum()),
        mean_clip_shift_mv=float(np.abs(pre - clipped)[clip_changed].mean()) if clip_changed.any() else 0.0,
        disp_mae_all_mv=float(disp.mean()),
        disp_mae_masked_mv=float(disp[mask].mean()) if mask.any() else 0.0,
        disp_max_mv=float(disp.max()),
        windows=int(len(starts)),
        raw_pers=err_stats(sig_raw, y), cleaned_pers=err_stats(sig_cl, y),
        err_share_last_input_masked=float(abs_cl[mask[last]].sum() / tot),
        err_share_leading_fallback=float(abs_cl[lead[last]].sum() / tot),
        err_share_truth_below_train_floor=float(abs_cl[below_floor].sum() / tot),
        err_share_last_10pct_windows=float(abs_cl[tail].sum() / tot),
        windows_truth_below_train_floor=int(below_floor.sum()),
        train_floor_mv=float(b.bounds[0]), train_ceiling_mv=float(b.bounds[1]),
        truth_min_mv=float(truth.min()), truth_max_mv=float(truth.max()),
    )
    return out, abs_cl, starts


def tau_of(ns, cfg, b, w):
    act = ns["active_detectors"](b, cfg)
    ww = ns["normalized"](w, act)
    S = sum(ww[d] * b.scores[d]["train"] for d in act)
    return max(float(np.quantile(S, 1 - cfg.max_anomaly_ratio)), cfg.tau_floor)


def cleaning_variants(ns, cfg, b, logged_weights: dict | None):
    """Yield (name, cleaning-result) for the weight sets that can be evaluated honestly."""
    names = list(cfg.detectors)
    uniform = {d: 1.0 / len(names) for d in names}
    q = {m: 1.0 / len(cfg.recovery_methods) for m in cfg.recovery_methods}
    if logged_weights:
        for r, w in enumerate(logged_weights[b.client], 1):
            yield f"logged_round_{r}", ns["cleaning_pass"](b, cfg, w, q), w
    yield "uniform", ns["cleaning_pass"](b, cfg, uniform, q), uniform
    for d in ns["active_detectors"](b, cfg):
        yield f"single_{d}", ns["cleaning_pass"](b, cfg, uniform, q, detector=d), uniform
    noclip = copy.copy(cfg)
    noclip.phys_clip = False        # counterfactual: isolates the train-bounds clip
    yield "uniform_noclip", ns["cleaning_pass"](b, noclip, uniform, q), uniform
    none_cfg = copy.copy(cfg)
    none_cfg.cleaning = "none"
    yield "none", ns["cleaning_pass"](b, none_cfg, uniform, q), uniform
