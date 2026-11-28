"""Pass-through recording wrappers for the verbatim V2 notebook namespace.

Wrappers REPLACE names in the exec'd namespace, call the original with the exact same arguments and
return the original result object untouched.  They only COPY data for recording.  They never touch
RNG state: state hashing, float64 norm recomputation, per-index threshold recomputation and wall-clock
timing are all RNG-free (no numpy/torch random calls, no extra torch ops that consume RNG).

Recorded per (fl_step, client) inside run_streaming_fl_and_detection:
  raw window, voltage window, repaired window, pre-update Net1-on-raw prediction/abs-error,
  every lstm_window_predict_and_metrics call (fixed order per client, verified by input and state
  hashes): [pre, net1_raw, net2_rep, net3_srv, net1_on_rep, net2_on_raw] with prediction, abs error,
  metric dict, hash of the evaluated state; detector (level, score, scalar thr) per method (+ the
  time-varying consensus threshold vector), repair mask before/after cap, clean mask, transition mask,
  persistence metrics.
Recorded per federated call (Net1 = federated_lstm_step seed_offset 0, Net2 = ... 5000,
Net3 = canonical_server_fedavg_step 9000) and per client:
  hash of the state the client LOADED (derived from the inputs and, independently, from the clamp base),
  hash after training (pre-clamp), after clamp, update L2 norm pre/post clamp, whether the clamp bound,
  TRUE epochs run (count of torch.randperm calls between torch.manual_seed calls), REPORTED epochs
  (returned list), last loss, torch seed argument, aggregation weight (raw/normalised) passed to
  _state_dict_weighted_avg, hash of the aggregator inputs, global state hash before/after.
Post-clamp client states and aggregated states are copied into ``Recorder.states`` (deduplicated by hash).
"""
from __future__ import annotations

import inspect
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agv_fl_security.injection.instrument import sd_hash, sd_l2_diff  # notebook independent helpers

EVAL_TAGS = ("net1_raw", "net2_rep", "net3_srv", "net1_on_rep", "net2_on_raw")
NET_BY_OFFSET = {0: "net1_raw", 5000: "net2_rep", 9000: "net3_srv"}
NETS = ("net1_raw", "net2_rep", "net3_srv")


def _cp(x):
    return None if x is None else np.array(x, copy=True)


def _clone_sd(sd: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


class _TorchProxy:
    """Delegating proxy for the name `torch` inside the notebook namespace.

    Counts torch.manual_seed / torch.randperm calls while a federated step is active (true epochs run
    per client; the seed argument per client) and forwards every call unchanged.
    """

    def __init__(self, real, rec: "Recorder"):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)

    def manual_seed(self, *a, **k):
        out = self._real.manual_seed(*a, **k)
        self._rec._on_seed(a[0] if a else k.get("seed"))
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
        self.states: Dict[str, Dict[str, Any]] = {}
        self.state_index: List[Dict[str, Any]] = []
        self._det_calls = 0
        self._pending_pre: Optional[Dict[str, Any]] = None
        self._cur: Optional[Dict[str, Any]] = None
        self._fed: Optional[Dict[str, Any]] = None
        self._net_calls: Dict[str, int] = {n: 0 for n in NETS}

    def store_state(self, sd: Dict[str, Any], kind: str, net: str, step: int, client: int = 0) -> str:
        h = sd_hash(sd)
        if h not in self.states:
            self.states[h] = _clone_sd(sd)
        self.state_index.append({"hash": h, "kind": kind, "net": net, "fl_step": int(step), "client": int(client)})
        return h

    # ---------------------------------------------------------------- proxies
    def _on_seed(self, seed):
        if self._fed is not None:
            self._fed["ep_counts"].append(0)
            self._fed["seeds"].append(None if seed is None else int(seed))

    def _on_randperm(self):
        if self._fed is not None and self._fed["ep_counts"]:
            self._fed["ep_counts"][-1] += 1

    # --------------------------------------------------------------- install
    def install(self) -> "Recorder":
        ns = self.ns
        g = ns.__dict__
        rec = self
        names = [
            "run_streaming_fl_and_detection", "run_controlled_anomaly_validation",
            "detect_enabled_methods", "repair_window_hybrid", "federated_lstm_step", "canonical_server_fedavg_step",
            "lstm_window_predict_and_metrics", "_build_model_agnostic_clean_mask", "_build_step_transition_mask",
            "_compute_persistence_metrics", "_clamp_local_update", "_state_dict_weighted_avg",
        ]
        for nm in names:
            self.orig[nm] = g[nm]
        self.orig["torch"] = g["torch"]
        sigs = {nm: inspect.signature(self.orig[nm]) for nm in names}

        def need_cur(what):
            if rec._cur is None:
                raise RuntimeError(f"instrument: {what} called before detect_enabled_methods for the client")
            return rec._cur

        # -- stream / control context
        def w_stream(*a, **k):
            rec.reset()
            b = sigs["run_streaming_fl_and_detection"].bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            rec.stream_meta = {"mode": ar["mode"], "seed": int(ar["cfg"].seed),
                               "n_total": int(len(ar["client_signals"][0])), "n_clients": int(len(ar["client_signals"]))}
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

        # -- lstm predict + metrics
        def w_lstm(*a, **k):
            out = rec.orig["lstm_window_predict_and_metrics"](*a, **k)
            if rec.ctx == "control":
                rec.control_calls["lstm"] += 1
            elif rec.ctx == "stream":
                ar = sigs["lstm_window_predict_and_metrics"].bind(*a, **k).arguments
                errs, pred, stats = out
                item = {"err": _cp(errs), "pred": _cp(pred), "stats": dict(stats),
                        "state_hash": sd_hash(ar["model_sd"]), "input": _cp(ar["win_input"]),
                        "target": _cp(ar.get("eval_target")),
                        "has_clean_mask": ar.get("clean_eval_mask") is not None,
                        "has_trans_mask": ar.get("transition_mask") is not None}
                if ar.get("clean_eval_mask") is None:
                    rec._pending_pre = item
                else:
                    need_cur("lstm eval").setdefault("evals", []).append(item)
            return out

        # -- consensus time-varying threshold (RNG-free recomputation of notebook formulas)
        def consensus_threshold(win, volt_win, cfg, thr_scalar):
            instab = rec.ns._estimate_window_instability(win, vol_win=cfg.corridor_vol_win)
            mult = 1.0 + float(getattr(cfg, "consensus_instab_slope", 0.25)) * max(0.0, instab - 1.0)
            base = float(getattr(cfg, "consensus_level_thresh", 1.15)) * mult
            gate = rec.ns._compute_regime_change_gate(win, volt_win, cfg)
            thr = base * gate
            return np.asarray(thr, dtype=np.float64), bool(abs(float(np.mean(thr)) - float(thr_scalar)) < 1e-9)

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
                methods = {}
                checks = {}
                for m, v in det_map.items():
                    methods[m] = {"level": _cp(v[0]), "score": _cp(v[1]), "thr_scalar": float(v[2])}
                    if m == rec.ns.CONSENSUS_METHOD_NAME:
                        thr_idx, ok = consensus_threshold(win, ar["volt_win"], ar["cfg"], v[2])
                        methods[m]["thr_level_idx"] = thr_idx
                        checks[m] = ok
                cur = {"step": step, "client": client, "t_detect": time.perf_counter(), "win": _cp(win),
                       "volt_win": _cp(ar["volt_win"]), "pre": rec._pending_pre,
                       "cal_errs_len": 0 if ar["cal_errs"] is None else int(len(ar["cal_errs"])),
                       "methods": methods, "threshold_checks": checks, "evals": []}
                if cur["pre"] is None:
                    raise RuntimeError("instrument: detect_enabled_methods without a preceding pre-update lstm call")
                rec._pending_pre = None
                rec._cur = cur
                rec.client_recs[(step, client)] = cur
            return out

        def w_repair(*a, **k):
            out = rec.orig["repair_window_hybrid"](*a, **k)
            if rec.ctx == "control":
                rec.control_calls["repair"] += 1
            elif rec.ctx == "stream":
                ar = sigs["repair_window_hybrid"].bind(*a, **k)
                ar.apply_defaults()
                ar = ar.arguments
                rep_w, n_rep = out
                mask = np.asarray(ar["anom_mask"], dtype=bool)
                capped = rec.ns._cap_repair_mask(mask, ar["severity_scores"], ar["cfg"].max_repair_ratio)
                need_cur("repair")["repair"] = {
                    "src_mask": mask.copy(), "severity": _cp(ar["severity_scores"]),
                    "capped_mask": np.asarray(capped, dtype=bool), "rep_win": _cp(rep_w), "n_rep": int(n_rep),
                }
            return out

        def w_clean_mask(*a, **k):
            out = rec.orig["_build_model_agnostic_clean_mask"](*a, **k)
            if rec.ctx == "stream":
                need_cur("clean mask")["clean_mask"] = np.asarray(out, dtype=bool).copy()
            return out

        def w_trans_mask(*a, **k):
            out = rec.orig["_build_step_transition_mask"](*a, **k)
            if rec.ctx == "stream":
                need_cur("transition mask")["trans_mask"] = np.asarray(out, dtype=bool).copy()
            return out

        def w_pers(*a, **k):
            out = rec.orig["_compute_persistence_metrics"](*a, **k)
            if rec.ctx == "stream":
                need_cur("persistence")["pers"] = {kk: float(vv) for kk, vv in out.items()}
            return out

        # -- federated pieces
        def w_clamp(base_sd, updated_sd, max_norm):
            out = rec.orig["_clamp_local_update"](base_sd, updated_sd, max_norm)
            if rec._fed is not None:
                sq = 0.0
                for kk in base_sd:  # same float32 accumulation as the notebook's own norm
                    d = updated_sd[kk].float() - base_sd[kk].float()
                    sq += float((d * d).sum().item())
                pre = float(np.sqrt(sq))
                post = sd_l2_diff(out, base_sd)
                step_now = rec._net_calls[rec._fed["net"]] + 1
                cl = len(rec._fed["clamps"]) + 1
                rec._fed["clamps"].append({
                    "loaded_hash_clamp_base": sd_hash(base_sd), "post_train_hash": sd_hash(updated_sd),
                    "post_clamp_hash": rec.store_state(out, "client_post_clamp", rec._fed["net"], step_now, cl),
                    "pre_clamp_norm": pre, "post_clamp_norm": post, "clamp_max_norm": float(max_norm),
                    "clamp_applied": bool(max_norm > 0.0 and pre > max_norm and pre >= 1e-12),
                })
            return out

        def w_avg(weighted_items):
            out = rec.orig["_state_dict_weighted_avg"](weighted_items)
            if rec._fed is not None:
                rec._fed["agg"] = {
                    "weights_raw": [float(w) for _, w in weighted_items],
                    "in_hashes": [sd_hash(sd) for sd, _ in weighted_items],
                    "out_hash": sd_hash(out),
                }
            return out

        def fed_common(kind, orig, a, k, global_sd, exchange, outer_mode, cfg, epochs_to_run, local_sds, n_cl):
            """Run `orig` with recording; return its untouched result."""
            net = kind
            step = rec._net_calls[net] + 1
            global_before = sd_hash(global_sd)
            if step == 1:
                rec.store_state(global_sd, "global_before", net, 1)
            if exchange:
                loaded_expected = [global_before] * n_cl
            else:
                loaded_expected = [sd_hash(sd) for sd in local_sds]
                if step == 1:
                    for c, sd in enumerate(local_sds):
                        rec.store_state(sd, "local_before", net, 1, c + 1)
            rec._fed = {"net": net, "ep_counts": [], "seeds": [], "clamps": [], "agg": None}
            try:
                out = orig(*a, **k)
            finally:
                fed = rec._fed
                rec._fed = None
            new_sd, losses, eps_reported = out[0], out[1], out[2]
            global_after = sd_hash(new_sd)
            if exchange:
                rec.store_state(new_sd, "global_after", net, step)
                local_after = [global_after] * n_cl
            else:
                local_after = [rec.store_state(sd, "local_after", net, step, c + 1) for c, sd in enumerate(local_sds)]
            agg = fed["agg"]
            w_raw = agg["weights_raw"] if agg else [float("nan")] * n_cl
            w_sum = (sum(w_raw) + 1e-12) if agg else float("nan")
            clamp_ok = len(fed["clamps"]) == n_cl
            for c in range(n_cl):
                cl = fed["clamps"][c] if clamp_ok else {}
                rec.fl_rounds.append({
                    "mode": outer_mode, "seed": int(cfg.seed), "fl_step": step, "net": net, "client": c + 1,
                    "exchange": bool(exchange), "epochs_to_run": int(epochs_to_run),
                    "torch_seed_set": fed["seeds"][c] if c < len(fed["seeds"]) else -1,
                    "epochs_true": int(fed["ep_counts"][c]) if c < len(fed["ep_counts"]) else -1,
                    "epochs_reported": int(eps_reported[c]), "train_loss": float(losses[c]),
                    "loaded_hash_expected": loaded_expected[c],
                    "loaded_hash_clamp_base": cl.get("loaded_hash_clamp_base"),
                    "post_train_hash": cl.get("post_train_hash"), "post_clamp_hash": cl.get("post_clamp_hash"),
                    "pre_clamp_norm": cl.get("pre_clamp_norm", float("nan")),
                    "post_clamp_norm": cl.get("post_clamp_norm", float("nan")),
                    "clamp_max_norm": cl.get("clamp_max_norm", float("nan")),
                    "clamp_applied": cl.get("clamp_applied"),
                    "agg_weight_raw": float(w_raw[c]) if agg else float("nan"),
                    "agg_weight_norm": float(w_raw[c] / w_sum) if agg else float("nan"),
                    "agg_in_hash": agg["in_hashes"][c] if agg else None,
                    "global_hash_before": global_before, "global_hash_after": global_after,
                    "local_hash_after": local_after[c], "clamp_calls_ok": bool(clamp_ok),
                    "n_agg_calls_ok": bool(agg is not None) == bool(exchange),
                })
            rec._net_calls[net] = step
            rec.fed_calls.append({"net": net, "step": step, "t_end": time.perf_counter()})
            if net == "net3_srv":
                rec.step_end_times.append(time.perf_counter())
            return out

        def w_fed(*a, **k):
            if rec.ctx != "stream":
                return rec.orig["federated_lstm_step"](*a, **k)
            b = sigs["federated_lstm_step"].bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            mode = ar["mode"]
            exchange = mode in ("fedavg", "fedprox_inv_loss")
            net = NET_BY_OFFSET.get(int(ar["seed_offset"]))
            if net not in ("net1_raw", "net2_rep"):
                raise RuntimeError(f"instrument: unexpected federated_lstm_step seed_offset {ar['seed_offset']}")
            n_cl = len(ar["client_windows"])
            local_sds = None if exchange else ar["local_models_sd"]
            return fed_common(net, rec.orig["federated_lstm_step"], a, k, ar["global_sd"], exchange, mode,
                              ar["cfg"], ar["epochs_to_run"], local_sds, n_cl)

        def w_canon(*a, **k):
            if rec.ctx != "stream":
                return rec.orig["canonical_server_fedavg_step"](*a, **k)
            ar = sigs["canonical_server_fedavg_step"].bind(*a, **k)
            ar.apply_defaults()
            ar = ar.arguments
            if int(ar["seed_offset"]) != 9000:
                raise RuntimeError(f"instrument: unexpected canonical seed_offset {ar['seed_offset']}")
            return fed_common("net3_srv", rec.orig["canonical_server_fedavg_step"], a, k, ar["server_global_sd"],
                              True, rec.stream_meta["mode"], ar["cfg"], ar["epochs_to_run"], None,
                              len(ar["client_windows"]))

        repl = {
            "run_streaming_fl_and_detection": w_stream, "run_controlled_anomaly_validation": w_control,
            "detect_enabled_methods": w_detect, "repair_window_hybrid": w_repair, "federated_lstm_step": w_fed,
            "canonical_server_fedavg_step": w_canon, "lstm_window_predict_and_metrics": w_lstm,
            "_build_model_agnostic_clean_mask": w_clean_mask, "_build_step_transition_mask": w_trans_mask,
            "_compute_persistence_metrics": w_pers, "_clamp_local_update": w_clamp,
            "_state_dict_weighted_avg": w_avg,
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
