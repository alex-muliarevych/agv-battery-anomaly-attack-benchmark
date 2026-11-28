"""Change 29 variant runner: NATIVE-equivalent core loop with explicit factor switches.

`run_variant` re-implements the core loop of the notebook's ``run_streaming_fl_and_detection`` (no logging,
no plots) and calls the *notebook's own functions* (``detect_enabled_methods``, ``repair_window_hybrid``,
``federated_lstm_step``, ``lstm_window_predict_and_metrics``, ``_build_shared_clean_eval_mask``, ...) from the
verbatim namespace ``ns``.  With every factor at NATIVE it reproduces the native per-window metrics
(see tests/test_olena29_variants.py and audits/variants_native_equivalence.csv).

Factors (protocol-corrected.md):
  init        native | paired          (rep net init = seed+1000 | same init as raw net)
  batches     native | paired          (seed_offset 5000 | 0 for the repaired net)
  epochs      native | fixed           (early stopping on | disabled: warm-up 8 / OOS 6 epochs)
  repair      native | none | no_smoothing | causal (DIAGNOSTIC: hold last clean value on the left, no future)
  eval_input  native | raw_input       (rep net predicts from REPAIRED | RAW input window)
  scaling     window | past            (median/MAD of the evaluated window | of the previous window)
  aggregation native | fedprox_std     (fedprox_inv_loss weights n/loss^tau | FedProx mu with n_c weights)
  scale_guard none | floor01           (DIAGNOSTIC mechanism test: robust scaling falls back to std/1.0 when MAD <= 0.1;
                                        identical to native on every non-degenerate window)

Always recorded for BOTH row sets (all_valid = idx>=seq_len; clean_mask = native shared clean mask):
MSE/MAE of the raw net, the rep net on raw input, the rep net on repaired input, and the baselines
persistence, rolling-median-5 and range-filter persistence on EXACTLY the same rows.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CODE_VERSION = "variants-v2"
PRED_NAMES = ("raw", "rep_rawin", "rep_repin", "persist", "med5", "rangef")
ROWSETS = ("all", "clean")
RANGEF_K = 4.0        # protocol: k = 4, fixed a priori
RANGEF_RELEASE = 5    # disclosed implementation detail: after 5 consecutive rejections accept a level shift
NO_EARLY_STOP = 10 ** 6


@dataclass(frozen=True)
class Factors:
    init: str = "native"
    batches: str = "native"
    epochs: str = "native"
    repair: str = "native"
    eval_input: str = "native"
    scaling: str = "window"
    aggregation: str = "native"
    scale_guard: str = "none"

    def __post_init__(self):
        allowed = {"init": ("native", "paired"), "batches": ("native", "paired"), "epochs": ("native", "fixed"),
                   "repair": ("native", "none", "no_smoothing", "causal"), "eval_input": ("native", "raw_input"),
                   "scaling": ("window", "past"), "aggregation": ("native", "fedprox_std"),
                   "scale_guard": ("none", "floor01")}
        for k, v in allowed.items():
            if getattr(self, k) not in v:
                raise ValueError(f"factor {k}={getattr(self, k)!r} not in {v}")

    def as_dict(self) -> Dict[str, str]:
        return dataclasses.asdict(self)


C1 = Factors(init="paired", batches="paired", epochs="fixed", repair="native", eval_input="raw_input", scaling="past")
VARIANTS: Dict[str, Factors] = {
    "native": Factors(),
    "init_paired": Factors(init="paired"),
    "batches_paired": Factors(batches="paired"),
    "init_batches_paired": Factors(init="paired", batches="paired"),
    "epochs_fixed": Factors(epochs="fixed"),
    "repair_none": Factors(repair="none"),
    "repair_no_smoothing": Factors(repair="no_smoothing"),
    "repair_causal": Factors(repair="causal"),
    "eval_raw_input": Factors(eval_input="raw_input"),
    "scaling_past": Factors(scaling="past"),
    "C1": C1,
    "C1_none": dataclasses.replace(C1, repair="none"),
    "C1_noise": dataclasses.replace(C1, init="native", batches="native", repair="none"),
    "C1_fedprox_std": dataclasses.replace(C1, aggregation="fedprox_std"),
    "scale_guard": Factors(scale_guard="floor01"),   # DIAGNOSTIC (post-hoc mechanism test, not a protocol factor)
    # Amendment A1 (post-hoc SENSITIVITY, 2026-11-23): C1 conclusions depend on past scaling, which alone
    # worsens the raw net; C2 keeps every other C1 factor but uses the native window scaling.
    "C2_windowscale": dataclasses.replace(C1, scaling="window"),
    "C2_noise": dataclasses.replace(C1, scaling="window", init="native", batches="native", repair="none"),
}
PAIRED_TRAINING_VARIANTS = ("init_paired", "batches_paired", "init_batches_paired")
MODES = ("local_only", "fedavg", "fedprox_inv_loss")


def variant_modes(variant: str) -> Tuple[str, ...]:
    return ("fedprox_std",) if VARIANTS[variant].aggregation == "fedprox_std" else MODES


def variant_dir(run_root, variant: str, mode: str, seed: int) -> Path:
    base = "paired_training" if variant in PAIRED_TRAINING_VARIANTS else "raw_replication/corrected"
    return Path(run_root) / base / variant / mode / f"seed{seed}"


# ---------------------------------------------------------------------------------------------- baselines
def _diff_scale(y: np.ndarray) -> float:
    """Robust scale of the first differences (notebook convention: 1.4826*MAD, std fallback, then 1)."""
    d = np.diff(np.asarray(y, dtype=np.float64))
    if len(d) == 0:
        return 1.0
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med)))
    if mad > 1e-9:
        return mad
    sd = float(np.std(d))
    return sd if sd > 1e-9 else 1.0


def persistence_pred(y: np.ndarray) -> np.ndarray:
    p = np.empty(len(y), dtype=np.float64)
    p[0] = y[0]
    p[1:] = y[:-1]
    return p


def median5_pred(y: np.ndarray) -> np.ndarray:
    n = len(y)
    p = persistence_pred(y)
    if n > 5:
        sw = np.lib.stride_tricks.sliding_window_view(np.asarray(y, dtype=np.float64), 5)  # sw[i] = y[i:i+5]
        p[5:] = np.median(sw[: n - 5], axis=1)                                            # predicts y[i+5]
    return p


def rangefilter_pred(y: np.ndarray, scale: float, k: float = RANGEF_K, release: int = RANGEF_RELEASE) -> np.ndarray:
    """Persistence of the last ACCEPTED value; y[t-1] is accepted if |y[t-1]-accepted| <= k*scale.

    `scale` is computed from the PREVIOUS window (causal).  Disclosed addition: a run of `release` consecutive
    rejections is taken as a level shift and re-anchors the filter (otherwise a staircase locks the filter).
    """
    n = len(y)
    out = np.empty(n, dtype=np.float64)
    a = float(y[0])
    out[0] = a
    rej = 0
    thr = k * scale
    for t in range(1, n):
        out[t] = a                       # prediction for y[t] made before seeing y[t]
        v = float(y[t])
        if abs(v - a) <= thr:
            a = v
            rej = 0
        else:
            rej += 1
            if rej >= release:
                a = v
                rej = 0
    return out


def mse_mae(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> Tuple[float, float]:
    d = y[idx] - p[idx]
    return float(np.mean(d ** 2)), float(np.mean(np.abs(d)))


# ------------------------------------------------------------------------------------------------ repair
def repair_causal(ns, win: np.ndarray, anom_mask: np.ndarray, cfg, severity: np.ndarray) -> Tuple[np.ndarray, int]:
    """DIAGNOSTIC causal repair: capped flagged points are replaced by the last clean value to the left (hold).

    Uses no value to the right of the flagged run.  Flagging itself is still the native whole-window detection.
    A flagged run at the start of the window (no left clean value) keeps its raw values.
    """
    mask = ns._cap_repair_mask(np.asarray(anom_mask, dtype=bool), severity, cfg.max_repair_ratio)
    out = np.asarray(win, dtype=np.float64).copy()
    last: Optional[float] = None
    for i in range(len(out)):
        if mask[i]:
            if last is not None:
                out[i] = last
        elif np.isfinite(win[i]):
            last = float(win[i])
    return out, int(mask.sum())


SCALE_GUARD_FLOOR = 0.1  # a-priori: 10 % of the integer quantisation step of the target


def guarded_robust_fit_transform(series_1d, floor: float = SCALE_GUARD_FLOOR):
    """Notebook _robust_fit_transform with a higher degenerate-scale floor (MAD <= floor -> std; std <= floor -> 1.0).

    Bit-identical to the notebook function whenever MAD > floor (all non-degenerate windows).
    """
    arr = np.asarray(series_1d, dtype=np.float64).ravel()
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64), 0.0, 1.0
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    std_fb = float(np.std(arr))
    scale = mad if mad > floor else (std_fb if std_fb > floor else 1.0)
    return (arr - med) / scale, med, scale


# ------------------------------------------------------------------------------------------- prediction
def predict_full(ns, cfg, win_input: np.ndarray, model_sd, scale_ref: Optional[np.ndarray], model) -> np.ndarray:
    """Same arithmetic as notebook lstm_window_predict_and_metrics, but scaling may be fitted on `scale_ref`.

    With scale_ref=None (or scale_ref == win_input) the result is bit-identical to the notebook's ``full_pred``.
    """
    import torch
    w_len = len(win_input)
    full_pred = np.asarray(win_input, dtype=np.float64).copy()
    seq = cfg.lstm_seq_len
    if w_len - seq <= 0:
        return full_pred
    ref = win_input if scale_ref is None else scale_ref
    _, med_s, scale_s = ns._robust_fit_transform(ref)
    arr = np.asarray(win_input, dtype=np.float64).ravel()
    x_win, _ = ns._build_seq_tensors((arr - med_s) / scale_s, seq_len=seq)
    model.load_state_dict(model_sd)
    model.eval()
    bs = max(1, int(cfg.batch_eval))
    out = []
    with torch.no_grad():
        for b in range(0, len(x_win), bs):
            with ns._amp_context(cfg):
                out.append(model(x_win[b:b + bs].to(ns.DEVICE)).float().cpu().numpy().ravel())
    full_pred[seq:] = np.concatenate(out) * scale_s + med_s
    return full_pred


# ---------------------------------------------------------------------------------------------- the loop
def run_variant(ns, cfg, signals: List[np.ndarray], voltages: List[np.ndarray], mode: str, factors: Factors,
                n_windows: Optional[int] = None, variant: str = "", keep_predictions: bool = True):
    """Run one (mode, seed) with `factors`; returns (records, preds).

    records: list of dicts, one per (fl_step, client).  preds: dict of arrays shaped (steps, clients, W).
    `cfg` is the NATIVE config for this seed (not mutated; epochs=fixed uses a copy with early stopping off).
    """
    import torch
    label_mode = mode
    native_mode = "fedprox_inv_loss" if mode == "fedprox_std" else mode
    fedprox_std = (mode == "fedprox_std") or (factors.aggregation == "fedprox_std")
    if fedprox_std:
        if native_mode != "fedprox_inv_loss":
            raise ValueError("aggregation=fedprox_std is defined for the fedprox mode only")
        label_mode = "fedprox_std"
    if factors.epochs == "fixed":
        cfg = dataclasses.replace(cfg, early_stop_patience=NO_EARLY_STOP)

    W, seq = int(cfg.window_size), int(cfg.lstm_seq_len)
    n_cl = len(signals)
    n_total = len(signals[0])
    steps_total = n_total // W
    if n_windows is not None:
        steps_total = min(steps_total, int(n_windows))
    exchange = ns.mode_exchanges_params(native_mode)
    active = ns.get_active_methods(cfg)
    assert cfg.step_size == W, "variants runner assumes non-overlapping windows (native config)"

    orig_smooth = ns._apply_boundary_smoothing
    orig_avg = ns._state_dict_weighted_avg
    orig_fit = ns._robust_fit_transform
    if factors.scale_guard == "floor01":
        ns._robust_fit_transform = guarded_robust_fit_transform
    if factors.repair == "no_smoothing":
        ns._apply_boundary_smoothing = lambda original_series, repaired_series, anom_mask, taper_len: \
            np.asarray(repaired_series).copy()
    if fedprox_std:
        n_c_weight = float(W - seq)  # = n_samples per client window (identical for all clients)

        def _std_avg(weighted_items):
            return orig_avg([(sd, n_c_weight) for sd, _ in weighted_items])

        ns._state_dict_weighted_avg = _std_avg

    records: List[Dict[str, Any]] = []
    P = {k: np.zeros((steps_total, n_cl, W)) for k in ("win", "rep_win", "pred_raw", "pred_rep_rawin", "pred_rep_repin")}
    P["clean_mask"] = np.zeros((steps_total, n_cl, W), dtype=bool)
    P["capped_mask"] = np.zeros((steps_total, n_cl, W), dtype=bool)
    try:
        shared_model = ns._build_forecast_model(cfg)
        torch.manual_seed(cfg.seed)
        raw_sd = ns._clone_state_dict_cpu(ns._build_forecast_model(cfg).state_dict())
        if factors.init == "paired":
            torch.manual_seed(cfg.seed)
            rep_sd = ns._clone_state_dict_cpu(ns._build_forecast_model(cfg).state_dict())
        else:
            torch.manual_seed(cfg.seed + 1000)
            rep_sd = ns._clone_state_dict_cpu(ns._build_forecast_model(cfg).state_dict())
        raw_local = [ns._clone_state_dict_cpu(raw_sd) for _ in range(n_cl)]
        rep_local = [ns._clone_state_dict_cpu(rep_sd) for _ in range(n_cl)]
        cal_errs: List[Optional[np.ndarray]] = [None] * n_cl
        rm_state = [cfg.rm_init_thresh] * n_cl
        aci_state = [cfg.aci_base_alpha] * n_cl
        prev_win: List[Optional[np.ndarray]] = [None] * n_cl
        prev_rep: List[Optional[np.ndarray]] = [None] * n_cl
        rep_offset = 0 if factors.batches == "paired" else 5000

        for step in range(1, steps_total + 1):
            lo = (step - 1) * W
            wins = [np.asarray(signals[c][lo:lo + W], dtype=np.float64).copy() for c in range(n_cl)]
            volt_wins = [np.asarray(voltages[c][lo:lo + W], dtype=np.float64).copy() if c < len(voltages) else None
                         for c in range(n_cl)]
            step_rep: List[np.ndarray] = []
            step_n_rep: List[int] = []
            step_info: List[Dict[str, Any]] = []
            for c in range(n_cl):
                win = wins[c]
                cur_raw = raw_local[c] if not exchange else raw_sd
                cur_rep = rep_local[c] if not exchange else rep_sd
                pre_err, pre_pred, _ = ns.lstm_window_predict_and_metrics(
                    win, cur_raw, cfg, eval_target=win, reusable_model=shared_model)
                det_map, nxt_rm, nxt_aci = ns.detect_enabled_methods(
                    win, pre_err, cfg, cal_errs[c], rm_state_thresh=rm_state[c], aci_state_alpha=aci_state[c],
                    volt_win=volt_wins[c])
                rm_state[c], aci_state[c] = nxt_rm, nxt_aci
                if cfg.repair_method_source in det_map:
                    _, src_sc, _ = det_map[cfg.repair_method_source]
                    anom = src_sc > 0.0
                    sev = src_sc
                else:
                    anom = np.zeros(W, dtype=bool)
                    sev = np.zeros(W, dtype=np.float64)
                    for m_name, (_, sc_arr, _) in det_map.items():
                        if m_name != ns.CONSENSUS_METHOD_NAME:
                            anom |= sc_arr > 0.0
                            sev += (sc_arr > 0.0).astype(np.float64)
                if factors.repair == "none":
                    rep_w, n_rep = win.copy(), 0
                elif factors.repair == "causal":
                    rep_w, n_rep = repair_causal(ns, win, anom, cfg, sev)
                else:  # native | no_smoothing (smoothing switched off through the namespace patch above)
                    rep_w, n_rep = ns.repair_window_hybrid(win, anom, cfg, lstm_pred_series=pre_pred, severity_scores=sev)
                capped = ns._cap_repair_mask(anom, sev, cfg.max_repair_ratio) if factors.repair != "none" else np.zeros(W, dtype=bool)
                clean = ns._build_shared_clean_eval_mask(W, seq, det_map, cfg.clean_eval_guard_radius)
                step_rep.append(rep_w)
                step_n_rep.append(n_rep)

                # ---- evaluation (pre-update states = prequential)
                if factors.scaling == "window":
                    p_raw = pre_pred  # identical call (raw net, raw window, window scaling) already made above
                    p_rep_rawin = ns.lstm_window_predict_and_metrics(win, cur_rep, cfg, eval_target=win, reusable_model=shared_model)[1]
                    p_rep_repin = ns.lstm_window_predict_and_metrics(rep_w, cur_rep, cfg, eval_target=win, reusable_model=shared_model)[1]
                    pv = win if prev_win[c] is None else prev_win[c]
                else:
                    ref_raw = win if prev_win[c] is None else prev_win[c]
                    ref_rep = rep_w if prev_rep[c] is None else prev_rep[c]
                    p_raw = predict_full(ns, cfg, win, cur_raw, ref_raw, shared_model)
                    p_rep_rawin = predict_full(ns, cfg, win, cur_rep, ref_raw, shared_model)
                    p_rep_repin = predict_full(ns, cfg, rep_w, cur_rep, ref_rep, shared_model)
                    pv = ref_raw
                preds = {"raw": p_raw, "rep_rawin": p_rep_rawin, "rep_repin": p_rep_repin,
                         "persist": persistence_pred(win), "med5": median5_pred(win),
                         "rangef": rangefilter_pred(win, _diff_scale(pv))}
                idx_all = np.arange(seq, W)
                idx_clean = np.where(clean & (np.arange(W) >= seq))[0]
                if len(idx_clean) == 0:
                    idx_clean = idx_all
                rec: Dict[str, Any] = {
                    "variant": variant, "mode": label_mode, "seed": int(cfg.seed), "fl_step": step, "client": c + 1,
                    "win_start": lo, "is_oos": step > 1, "n_all": int(len(idx_all)), "n_clean": int(len(idx_clean)),
                    "repaired_points": int(n_rep), "n_changed": int((rep_w != win).sum()),
                    "n_changed_not_flagged": int(((rep_w != win) & ~capped).sum()), "n_capped": int(capped.sum()),
                }
                for rs, idx in (("all", idx_all), ("clean", idx_clean)):
                    for pn, p in preds.items():
                        mse, mae = mse_mae(win, p, idx)
                        rec[f"{rs}__{pn}__mse"] = mse
                        rec[f"{rs}__{pn}__mae"] = mae
                step_info.append(rec)
                if keep_predictions:
                    P["win"][step - 1, c] = win
                    P["rep_win"][step - 1, c] = rep_w
                    P["pred_raw"][step - 1, c] = p_raw
                    P["pred_rep_rawin"][step - 1, c] = p_rep_rawin
                    P["pred_rep_repin"][step - 1, c] = p_rep_repin
                    P["clean_mask"][step - 1, c] = clean
                    P["capped_mask"][step - 1, c] = capped
                if cal_errs[c] is None:
                    cal_errs[c] = pre_err[clean] if np.any(clean) else pre_err
                else:
                    new_cal = pre_err[clean] if np.any(clean) else pre_err
                    cal_errs[c] = np.concatenate([cal_errs[c], new_cal])[-W * 2:]

            epochs_cur = cfg.warmup_epochs if step == 1 else cfg.oos_epochs
            raw_sd, raw_losses, raw_ep, _ = ns.federated_lstm_step(
                global_sd=raw_sd, client_windows=wins, mode=native_mode, cfg=cfg, epochs_to_run=epochs_cur,
                seed_offset=0, reusable_model=shared_model, local_models_sd=raw_local if not exchange else None)
            rep_sd, rep_losses, rep_ep, _ = ns.federated_lstm_step(
                global_sd=rep_sd, client_windows=step_rep, mode=native_mode, cfg=cfg, epochs_to_run=epochs_cur,
                seed_offset=rep_offset, reusable_model=shared_model, local_models_sd=rep_local if not exchange else None)
            for c in range(n_cl):
                r = step_info[c]
                r.update({"epochs_net1": int(raw_ep[c]), "epochs_net2": int(rep_ep[c]),
                          "loss_raw": float(raw_losses[c]), "loss_rep": float(rep_losses[c])})
                records.append(r)
                prev_win[c] = wins[c]
                prev_rep[c] = step_rep[c]
    finally:
        ns._apply_boundary_smoothing = orig_smooth
        ns._state_dict_weighted_avg = orig_avg
        ns._robust_fit_transform = orig_fit
    return records, (P if keep_predictions else {})


# ------------------------------------------------------------------------- equivalence (native vs variants)
def native_equivalence_table(records: List[Dict[str, Any]], native_pw, mode: str, seed: int) -> "Any":
    """Compare run_variant(native) records with the stored native per_window.parquet; returns a DataFrame."""
    import pandas as pd
    rec = pd.DataFrame(records)
    nat = native_pw[(native_pw["fl_mode"] == mode) & (native_pw["seed"] == seed)]
    m = rec.merge(nat[["fl_step", "client", "raw_net_mse", "rep_net_mse", "raw_net_mae", "rep_net_mae",
                       "epochs_net1", "epochs_net2", "repaired_points", "n_changed_not_flagged"]],
                  on=["fl_step", "client"], suffixes=("", "_nat"))
    out = pd.DataFrame({
        "mode": mode, "seed": seed, "fl_step": m["fl_step"], "client": m["client"],
        "raw_net_mse_native": m["raw_net_mse"], "raw_net_mse_variant": m["clean__raw__mse"],
        "rep_net_mse_native": m["rep_net_mse"], "rep_net_mse_variant": m["clean__rep_repin__mse"],
        "raw_net_mae_native": m["raw_net_mae"], "rep_net_mae_native": m["rep_net_mae"],
        "raw_net_mae_variant": m["clean__raw__mae"], "rep_net_mae_variant": m["clean__rep_repin__mae"],
        "epochs_match": (m["epochs_net1"] == m["epochs_net1_nat"]) & (m["epochs_net2"] == m["epochs_net2_nat"]),
        "repaired_points_match": m["repaired_points"] == m["repaired_points_nat"],
        "changed_not_flagged_match": m["n_changed_not_flagged"] == m["n_changed_not_flagged_nat"],
    })
    out["abs_diff_raw_mse"] = (out["raw_net_mse_native"] - out["raw_net_mse_variant"]).abs()
    out["abs_diff_rep_mse"] = (out["rep_net_mse_native"] - out["rep_net_mse_variant"]).abs()
    out["abs_diff_raw_mae"] = (out["raw_net_mae_native"] - out["raw_net_mae_variant"]).abs()
    out["abs_diff_rep_mae"] = (out["rep_net_mae_native"] - out["rep_net_mae_variant"]).abs()
    return out


# ------------------------------------------------------------------------------------------ run + driver
def _now() -> str:
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def run_one(run_root, variant: str, mode: str, seed: int, threads: int = 3, force: bool = False,
            n_windows: Optional[int] = None, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run + persist one (variant, mode, seed). Resumable: skipped when COMPLETE with identical config/factors."""
    import pandas as pd
    from agv_fl_security.injection import native_loader as nl

    run_root = Path(run_root)
    factors = VARIANTS[variant]
    out = Path(out_dir) if out_dir else variant_dir(run_root, variant, mode, seed)
    status_path = out / "status.json"
    ns = nl.load_native(run_root=run_root, threads=threads)
    cfg_dir = run_root / "raw_replication" / "corrected" / "_cfg_results"
    base_mode = "fedprox_inv_loss" if mode == "fedprox_std" else mode
    cfg = nl.make_config(ns, run_root, mode=base_mode, seed=seed, results_dir=cfg_dir)
    chash = nl.config_hash(cfg)
    spec = {"variant": variant, "mode": mode, "seed": seed, "factors": factors.as_dict(), "config_sha256": chash,
            "code_version": CODE_VERSION, "n_windows": n_windows}
    if status_path.exists() and not force:
        try:
            prev = json.loads(status_path.read_text())
            if prev.get("state") == "COMPLETE" and all(prev.get(k) == v for k, v in spec.items()):
                return prev
        except Exception:
            pass
    out.mkdir(parents=True, exist_ok=True)
    status = dict(spec, state="RUNNING", start_utc=_now(), threads=threads, exception=None)
    status_path.write_text(json.dumps(status, indent=2, default=str))
    t0 = time.time()
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, signals, voltages, _, _, _ = ns.load_and_prepare_clients(cfg)
        records, P = run_variant(ns, cfg, signals, voltages, mode, factors, n_windows=n_windows, variant=variant)
        pd.DataFrame(records).to_parquet(out / "records.parquet", index=False)
        np.savez_compressed(out / "predictions.npz", **P)
        status["state"] = "COMPLETE"
        status["n_records"] = len(records)
    except BaseException as e:  # noqa: BLE001 - failures are recorded, never dropped
        status["state"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e), "traceback": traceback.format_exc()}
    finally:
        status["end_utc"] = _now()
        status["runtime_s"] = time.time() - t0
        status_path.write_text(json.dumps(status, indent=2, default=str))
    return status


def _worker(args):
    run_root, variant, mode, seed, threads = args
    try:
        st = run_one(run_root, variant, mode, seed, threads=threads)
        return (variant, mode, seed, st.get("state"), st.get("runtime_s"))
    except BaseException as e:  # noqa: BLE001
        return (variant, mode, seed, "FAILED", f"{type(e).__name__}: {e}")


def task_list(variants, modes=None, seeds=(42, 1042, 2042)):
    tasks = []
    for v in variants:
        for m in (modes or variant_modes(v)):
            if m not in variant_modes(v):
                continue
            for s in seeds:
                tasks.append((v, m, s))
    return tasks


def run_batch(run_root, variants, modes=None, seeds=(42, 1042, 2042), workers: int = 3, threads: int = 3,
              max_seconds: float = 470.0):
    """Run missing tasks with up to `workers` processes; stop launching after `max_seconds` (resumable)."""
    import concurrent.futures as cf
    import multiprocessing as mp
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(threads)
    t0 = time.time()
    todo = []
    for (v, m, s) in task_list(variants, modes, seeds):
        sp = variant_dir(run_root, v, m, s) / "status.json"
        done = False
        if sp.exists():
            try:
                done = json.loads(sp.read_text()).get("state") == "COMPLETE"
            except Exception:
                done = False
        if not done:
            todo.append((v, m, s))
    print(f"[batch] {len(todo)} tasks to run", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        pending = {}
        it = iter(todo)
        exhausted = False
        while True:
            while not exhausted and len(pending) < workers and (time.time() - t0) < max_seconds:
                try:
                    v, m, s = next(it)
                except StopIteration:
                    exhausted = True
                    break
                fut = ex.submit(_worker, (str(run_root), v, m, s, threads))
                pending[fut] = (v, m, s)
            if not pending:
                break
            done, _ = cf.wait(list(pending), return_when=cf.FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut)
                r = fut.result()
                results.append(r)
                print(f"[batch] {time.time() - t0:6.0f}s {r}", flush=True)
            if (time.time() - t0) >= max_seconds and not pending:
                break
    left = len(todo) - len(results)
    print(f"[batch] finished {len(results)} tasks, {left} left", flush=True)
    return results, left


def main(argv=None):
    import argparse
    from agv_fl_security.injection import native_loader as nl
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(nl.DEFAULT_RUN_ROOT))
    ap.add_argument("--variants", required=True, help="comma list of variant names")
    ap.add_argument("--modes", default=None)
    ap.add_argument("--seeds", default="42,1042,2042")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=470.0)
    a = ap.parse_args(argv)
    run_batch(a.run_root, a.variants.split(","), a.modes.split(",") if a.modes else None,
              tuple(int(x) for x in a.seeds.split(",")), a.workers, a.threads, a.max_seconds)


if __name__ == "__main__":
    sys.exit(main())
