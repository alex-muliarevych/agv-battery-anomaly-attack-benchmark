"""Pass-through recording wrappers for the verbatim notebook namespace.

Wrappers REPLACE names in the exec'd namespace, call the original with the exact
same arguments and return the original result object untouched.  They only COPY
data for recording.  They never touch RNG state (state hashing, numpy recomputation
of per-index thresholds and wall-clock timing are all RNG-free).

Recorded per (fl_step, client) during run_streaming_fl_and_detection:
  window arrays, pre-update raw/repaired predictions and errors, per-method
  (level, score, scalar threshold, per-index threshold), repair masks, repaired window,
  shared clean mask, metric dicts.  Per federated call (raw net / repaired net):
  state hashes before/after, per-client loss, true epochs run, reported epochs,
  update L2 norm (pre/post clamp for local_only), aggregation weights.
"""
from __future__ import annotations

import hashlib
import inspect
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Native-unit thresholds per detector: how the notebook decides, and whether the
# decision boundary changes inside a window (inspected line by line in cell0_source.py).
THRESHOLD_KINDS: Dict[str, str] = {
    "Median / MAD": "window-constant: level>mad_k",
    "Robust Z-Score": "window-constant: level>rzscore_thresh",
    "AR": "window-constant: level>ar_thresh",
    "Huber Regression": "window-constant: level>huber_thresh",
    "Static Conformal Prediction": "window-constant: level>1 (err>conformal quantile of carried calibration errors)",
    "Quantile Thresholding": "window-constant: level>0 (outside window q05/q95)",
    "CUSUM": "window-constant: level>cusum_h (stateful inside window)",
    "NMS": "window-constant threshold (0.93 quantile of window peak_src) PLUS radius-10 non-max suppression",
    "Robust Dyn-Dur": "window-constant: level>peak_thr (window-derived)",
    "Robbins-Monro Adaptive": "TIME-VARYING inside window: z>tau_i, tau_i recursive (carried state across windows)",
    "Adaptive Conformal (ACI)": "TIME-VARYING inside window: err>q_{1-alpha_i}(cal_errs)+1e-4, alpha_i recursive (carried state)",
    "EWMA Adaptive Threshold": "time-varying curve (disabled by default)",
    "Adaptive Trend-Deriv-Var": "window-constant: level>thr PLUS radius-2 non-max suppression",
    "Diff Corridor Hybrid": "window-constant corridor in diff space: level>0 (corridor med_d+-k*scale_d); native thr scalar is k, NOT the level threshold",
    "Isolation Forest": "not a threshold: IsolationForest contamination label (preds==-1); native thr = min flagged level",
    "Local-Vol Corridor Consensus": "TIME-VARYING per index: level>=eff_thr_i=base*regime_gate_i AND stage1 votes AND stage2 (corridor/LSTM)",
}


def sd_hash(sd: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().float().contiguous().numpy()
        h.update(k.encode())
        h.update(t.tobytes())
    return h.hexdigest()


def sd_l2_diff(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    s = 0.0
    for k in a:
        d = a[k].detach().cpu().double() - b[k].detach().cpu().double()
        s += float((d * d).sum().item())
    return float(np.sqrt(s))


def _cp(x):
    return None if x is None else np.array(x, copy=True)


class _TorchProxy:
    """Delegating proxy for the name `torch` inside the notebook namespace.

    It only counts torch.manual_seed / torch.randperm calls while a federated step
    is active (true epochs per client) and forwards every call unchanged.
    """

    def __init__(self, real, rec: "Recorder"):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)

    def manual_seed(self, *a, **k):
        out = self._real.manual_seed(*a, **k)
        self._rec._on_seed()
        return out

    def randperm(self, *a, **k):
        self._rec._on_randperm()
        return self._real.randperm(*a, **k)


class Recorder:
    def __init__(self, ns: types.ModuleType):
        self.ns = ns
        self.ctx = "idle"
        self.orig: Dict[str, Any] = {}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.client_recs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.fed_calls: List[Dict[str, Any]] = []
        self.fl_rounds: List[Dict[str, Any]] = []
        self.step_end_times: List[float] = []
        self.stream_t0: Optional[float] = None
        self.stream_meta: Dict[str, Any] = {}
        self.control_calls = {"detect": 0, "lstm": 0, "repair": 0}
        self._det_calls = 0
        self._pending_pre: Optional[Dict[str, Any]] = None
        self._cur: Optional[Dict[str, Any]] = None
        self._fed: Optional[Dict[str, Any]] = None
        self._net_in_step: Dict[int, int] = {}

    # ---------------------------------------------------------------- proxies
    def _on_seed(self):
        if self._fed is not None:
            self._fed["ep_counts"].append(0)

    def _on_randperm(self):
        if self._fed is not None and self._fed["ep_counts"]:
            self._fed["ep_counts"][-1] += 1

    # ------------------------------------------------------- threshold helper
    def per_index_thresholds(self, det_map, win, lstm_errs, cfg, cal_errs, rm_state, aci_state, volt_win):
        ns = self.ns
        n = len(win)
        out: Dict[str, Dict[str, Any]] = {}
        checks: Dict[str, bool] = {}
        for m, (lvl, sc, thr) in det_map.items():
            const = lambda v: np.full(n, float(v), dtype=np.float64)  # noqa: E731
            thr_level: np.ndarray
            aux = None
            state = None
            if m == "Median / MAD":
                thr_level = const(cfg.mad_k)
            elif m == "Robust Z-Score":
                thr_level = const(cfg.rzscore_thresh)
            elif m == "AR":
                thr_level = const(cfg.ar_thresh)
            elif m == "Huber Regression":
                thr_level = const(cfg.huber_thresh)
            elif m == "Static Conformal Prediction":
                ref = cal_errs if (cal_errs is not None and len(cal_errs) > 0) else lstm_errs
                q_conf = min(1.0, (1.0 - cfg.conformal_alpha) * (1.0 + 1.0 / max(1, len(ref))))
                thr_level = const(1.0)
                aux = const(float(np.quantile(ref, q_conf)) + 1e-4)  # error-unit boundary
            elif m == "Quantile Thresholding":
                thr_level = const(0.0)
            elif m == "CUSUM":
                thr_level = const(cfg.cusum_h)
            elif m == "Robbins-Monro Adaptive":
                init = cfg.rm_init_thresh if rm_state is None else rm_state
                tau_series, rm_sc, _ = ns.detect_robbins_monro_adaptive(np.asarray(lvl), cfg, init)
                thr_level = np.asarray(tau_series, dtype=np.float64)
                checks[m] = bool(np.array_equal(rm_sc > 0, np.asarray(sc) > 0))
            elif m == "Adaptive Conformal (ACI)":
                a_lo, a_hi = cfg.aci_alpha_bounds
                init = cfg.aci_base_alpha if aci_state is None else aci_state
                alpha_t = float(np.clip(init, a_lo, a_hi))
                ref = cal_errs if (cal_errs is not None and len(cal_errs) > 0) else lstm_errs
                thr_i = np.zeros(n)
                alpha_i = np.zeros(n)
                flag = np.zeros(n, dtype=bool)
                for i in range(n):
                    alpha_i[i] = alpha_t
                    q_level = float(np.clip(1.0 - alpha_t, 0.05, 0.995))
                    thr_i[i] = float(np.quantile(ref, q_level)) + 1e-4
                    ef = 1.0 if lstm_errs[i] > thr_i[i] else 0.0
                    flag[i] = ef > 0
                    alpha_t = float(np.clip(alpha_t + cfg.aci_gamma * (cfg.aci_base_alpha - ef), a_lo, a_hi))
                thr_level = const(1.0)
                aux = thr_i
                state = alpha_i
                checks[m] = bool(np.array_equal(flag, np.asarray(sc) > 0))
            elif m == "Local-Vol Corridor Consensus":
                instab = ns._estimate_window_instability(win, vol_win=cfg.corridor_vol_win)
                instab_mult = 1.0 + float(cfg.consensus_instab_slope) * max(0.0, instab - 1.0)
                base = float(cfg.consensus_level_thresh) * instab_mult
                gate = ns._compute_regime_change_gate(win, volt_win, cfg)
                thr_level = base * gate
                checks[m] = bool(abs(float(np.mean(thr_level)) - float(thr)) < 1e-9)
                state = gate
            else:  # NMS, Dyn-Dur, TDV, Corr, IF, EWMA: scalar boundary reported by the native function
                if m == "Diff Corridor Hybrid":
                    thr_level = const(0.0)
                    aux = const(float(thr))  # best_k
                else:
                    thr_level = const(float(thr))
            out[m] = {
                "thr_level_idx": np.asarray(thr_level, dtype=np.float64),
                "thr_aux_idx": None if aux is None else np.asarray(aux, dtype=np.float64),
                "state_idx": None if state is None else np.asarray(state, dtype=np.float64),
                "kind": THRESHOLD_KINDS.get(m, "?"),
                "varies_in_window": bool(np.ptp(thr_level) > 1e-12 or (aux is not None and np.ptp(aux) > 1e-12)),
            }
        return out, checks

    # --------------------------------------------------------------- install
    def install(self) -> "Recorder":
        ns = self.ns
        g = ns.__dict__
        rec = self
        names = [
            "run_streaming_fl_and_detection", "run_controlled_anomaly_validation",
            "detect_enabled_methods", "repair_window_hybrid", "federated_lstm_step",
            "lstm_window_predict_and_metrics", "_build_shared_clean_eval_mask",
            "_clamp_local_update", "_state_dict_weighted_avg",
        ]
        for nm in names:
            self.orig[nm] = g[nm]
        self.orig["torch"] = g["torch"]
        sigs = {nm: inspect.signature(self.orig[nm]) for nm in names}

        # -- stream / control context
        def w_stream(*a, **k):
            rec.reset()
            b = sigs["run_streaming_fl_and_detection"].bind(*a, **k)
            rec.stream_meta = {"mode": b.arguments["mode"], "seed": int(b.arguments["cfg"].seed),
                               "n_total": int(len(b.arguments["client_signals"][0])),
                               "n_clients": int(len(b.arguments["client_signals"]))}
            rec.stream_t0 = time.perf_counter()
            rec.ctx = "stream"
            try:
                return rec.orig["run_streaming_fl_and_detection"](*a, **k)
            finally:
                rec.ctx = "idle"

        def w_control(*a, **k):
            rec.ctx = "control"
            try:
                return rec.orig["run_controlled_anomaly_validation"](*a, **k)
            finally:
                rec.ctx = "idle"

        # -- lstm predict
        def w_lstm(*a, **k):
            out = rec.orig["lstm_window_predict_and_metrics"](*a, **k)
            if rec.ctx == "control":
                rec.control_calls["lstm"] += 1
            elif rec.ctx == "stream":
                b = sigs["lstm_window_predict_and_metrics"].bind(*a, **k)
                ar = b.arguments
                errs, pred, stats = out
                item = {"err": _cp(errs), "pred": _cp(pred), "stats": dict(stats), "state_hash": sd_hash(ar["model_sd"]),
                        "input": _cp(ar["win_input"])}
                if ar.get("clean_eval_mask") is None:
                    rec._pending_pre = item
                elif rec._cur is not None:
                    rec._cur.setdefault("masked_evals", []).append(item)
            return out

        # -- detection
        def w_detect(*a, **k):
            out = rec.orig["detect_enabled_methods"](*a, **k)
            if rec.ctx == "control":
                rec.control_calls["detect"] += 1
            elif rec.ctx == "stream":
                b = sigs["detect_enabled_methods"].bind(*a, **k)
                b.apply_defaults()
                ar = b.arguments
                ncl = rec.stream_meta["n_clients"]
                step = rec._det_calls // ncl + 1
                client = rec._det_calls % ncl  # 0-based
                rec._det_calls += 1
                det_map, next_rm, next_aci = out
                win = np.asarray(ar["win"], dtype=np.float64)
                thr_idx, checks = rec.per_index_thresholds(
                    det_map, win, np.asarray(ar["lstm_errs"], dtype=np.float64), ar["cfg"],
                    ar["cal_errs"], ar["rm_state_thresh"], ar["aci_state_alpha"], ar["volt_win"])
                cur = {
                    "step": step, "client": client, "t_detect": time.perf_counter(),
                    "win": _cp(win), "volt_win": _cp(ar["volt_win"]),
                    "pre": rec._pending_pre, "cal_errs_len": 0 if ar["cal_errs"] is None else int(len(ar["cal_errs"])),
                    "cal_errs": _cp(ar["cal_errs"]),
                    "rm_state_in": None if ar["rm_state_thresh"] is None else float(ar["rm_state_thresh"]),
                    "aci_state_in": None if ar["aci_state_alpha"] is None else float(ar["aci_state_alpha"]),
                    "rm_state_out": float(next_rm), "aci_state_out": float(next_aci),
                    "methods": {m: {"level": _cp(v[0]), "score": _cp(v[1]), "thr_scalar": float(v[2]), **thr_idx[m]}
                                for m, v in det_map.items()},
                    "threshold_checks": checks,
                }
                rec._pending_pre = None
                rec._cur = cur
                rec.client_recs[(step, client)] = cur
            return out

        def w_repair(*a, **k):
            out = rec.orig["repair_window_hybrid"](*a, **k)
            if rec.ctx == "control":
                rec.control_calls["repair"] += 1
            elif rec.ctx == "stream" and rec._cur is not None:
                b = sigs["repair_window_hybrid"].bind(*a, **k)
                b.apply_defaults()
                ar = b.arguments
                rep_w, n_rep = out
                mask = np.asarray(ar["anom_mask"], dtype=bool)
                capped = rec.ns._cap_repair_mask(mask, ar["severity_scores"], ar["cfg"].max_repair_ratio)
                rec._cur["repair"] = {
                    "src_mask": mask.copy(), "severity": _cp(ar["severity_scores"]), "capped_mask": np.asarray(capped, dtype=bool),
                    "rep_win": _cp(rep_w), "n_rep": int(n_rep), "lstm_pred_in": _cp(ar["lstm_pred_series"]),
                }
            return out

        def w_mask(*a, **k):
            out = rec.orig["_build_shared_clean_eval_mask"](*a, **k)
            if rec.ctx == "stream" and rec._cur is not None:
                rec._cur["clean_mask"] = np.asarray(out, dtype=bool).copy()
            return out

        # -- federated pieces
        def w_clamp(base_sd, updated_sd, max_norm):
            out = rec.orig["_clamp_local_update"](base_sd, updated_sd, max_norm)
            if rec._fed is not None:
                sq = 0.0
                for kk in base_sd:
                    d = updated_sd[kk].float() - base_sd[kk].float()
                    sq += float((d ** 2).sum().item())
                pre = float(np.sqrt(sq))
                post = sd_l2_diff(out, base_sd)
                rec._fed["clamps"].append({"pre_clamp_norm": pre, "post_clamp_norm": post,
                                           "clamp_applied": bool(max_norm > 0.0 and pre > max_norm and pre >= 1e-12),
                                           "max_norm": float(max_norm)})
            return out

        def w_avg(weighted_items):
            out = rec.orig["_state_dict_weighted_avg"](weighted_items)
            if rec._fed is not None:
                rec._fed["agg"] = {
                    "weights_raw": [float(w) for _, w in weighted_items],
                    "local_hashes": [sd_hash(sd) for sd, _ in weighted_items],
                    "local_update_l2": [sd_l2_diff(sd, rec._fed["global_start"]) for sd, _ in weighted_items],
                }
            return out

        def w_fed(*a, **k):
            b = sigs["federated_lstm_step"].bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            mode = ar["mode"]
            exchange = mode in ("fedavg", "fedprox_inv_loss")
            n_cl = len(ar["client_windows"])
            net = "raw" if int(ar["seed_offset"]) == 0 else "rep"
            if rec.ctx != "stream":
                return rec.orig["federated_lstm_step"](*a, **k)
            global_start = {kk: v.detach().cpu().clone() for kk, v in ar["global_sd"].items()}
            if exchange:
                pre_hashes = [sd_hash(global_start)] * n_cl
            else:
                pre_hashes = [sd_hash(sd) for sd in ar["local_models_sd"]]
            rec._fed = {"ep_counts": [], "clamps": [], "agg": None, "global_start": global_start}
            try:
                out = rec.orig["federated_lstm_step"](*a, **k)
            finally:
                fed = rec._fed
                rec._fed = None
            new_sd, losses, eps_reported, exchanged = out
            step = len(rec.fed_calls) // 2 + 1
            if exchange:
                post_hashes = [sd_hash(new_sd)] * n_cl
            else:
                post_hashes = [sd_hash(sd) for sd in ar["local_models_sd"]]
            agg = fed["agg"]
            w_raw = agg["weights_raw"] if agg else [float("nan")] * n_cl
            w_sum = (sum(w_raw) + 1e-12) if agg else float("nan")
            pos = [x for x in losses if np.isfinite(x) and x > 0.0]
            loss_floor = float(np.median(pos)) if pos else 1e-3
            for c in range(n_cl):
                row = {
                    "mode": mode, "seed": int(ar["cfg"].seed), "fl_step": step, "net": net, "client": c + 1,
                    "exchange": bool(exchange), "epochs_to_run": int(ar["epochs_to_run"]),
                    "epochs_run_true": int(fed["ep_counts"][c]) if c < len(fed["ep_counts"]) else -1,
                    "epochs_reported": int(eps_reported[c]),
                    "train_loss": float(losses[c]), "loss_floor_median": loss_floor,
                    "hash_start": pre_hashes[c], "hash_after": post_hashes[c],
                    "agg_weight_raw": float(w_raw[c]) if agg else float("nan"),
                    "agg_weight_norm": float(w_raw[c] / w_sum) if agg else float("nan"),
                    "local_hash": agg["local_hashes"][c] if agg else post_hashes[c],
                    "update_l2_vs_global_start": float(agg["local_update_l2"][c]) if agg else float("nan"),
                    "pre_clamp_norm": float("nan"), "post_clamp_norm": float("nan"), "clamp_applied": None,
                }
                if not exchange and c < len(fed["clamps"]):
                    row.update({kk: fed["clamps"][c][kk] for kk in ("pre_clamp_norm", "post_clamp_norm", "clamp_applied")})
                rec.fl_rounds.append(row)
            rec.fed_calls.append({"net": net, "step": step, "t_end": time.perf_counter()})
            if net == "rep":
                rec.step_end_times.append(time.perf_counter())
            return out

        repl = {
            "run_streaming_fl_and_detection": w_stream, "run_controlled_anomaly_validation": w_control,
            "detect_enabled_methods": w_detect, "repair_window_hybrid": w_repair, "federated_lstm_step": w_fed,
            "lstm_window_predict_and_metrics": w_lstm, "_build_shared_clean_eval_mask": w_mask,
            "_clamp_local_update": w_clamp, "_state_dict_weighted_avg": w_avg,
        }
        for nm, fn in repl.items():
            g[nm] = fn
        g["torch"] = _TorchProxy(self.orig["torch"], self)
        return self

    def uninstall(self):
        for nm, fn in self.orig.items():
            self.ns.__dict__[nm] = fn


def install(ns: types.ModuleType) -> Recorder:
    return Recorder(ns).install()
