"""CLI: replicate what the V2 notebook's main() does for ONE (mode, seed), with recording.

    PYTHONPATH=src python -m agv_fl_security.detection.runner_native \
        --mode fedavg --seed 42 [--run-root C30] [--threads 3] [--skip-control] [--force]

Native semantics reproduced from main(): load_and_prepare_clients -> run_streaming_fl_and_detection
(write_logs only for the primary seed 42) -> compute_wilcoxon_summary -> run_controlled_anomaly_validation;
for the primary seed also the per-mode native plotting calls (plot_two_fl_networks_comparison,
plot_per_method_levels, plot_repair_zoom_example, plot_stitched_series_all_anomalies); its returned counts
are saved as stream_counts.json (main() feeds them to build_methods_effectiveness_matrix).
The notebook source is executed verbatim (see native_loader).  Outputs: <C30>/native_v2/runs/<mode>/seed<seed>/.
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv):
    n = 3
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
        elif a.startswith("--threads="):
            n = int(a.split("=", 1)[1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(_THREADS))  # before numpy/torch import (recorded in status.json)
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.detection import instrument as ins  # noqa: E402
from agv_fl_security.detection import native_loader as nl  # noqa: E402

STATUS_VERSION = 1


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _versions():
    import scipy
    import sklearn
    import torch
    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__}


def _read_status(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _write_status(path: Path, d: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, default=str))
    tmp.replace(path)


def resume_decision(prev: Optional[dict], *, config_sha256: str, cell_sha256: str, notebook_sha256: str,
                    data_sha256: Dict[str, str], options: dict, threads: int) -> Tuple[bool, str]:
    """True (skip) only for a COMPLETE run whose config hash, cell hash, notebook hash, data hashes,
    options and torch thread count all match the current request."""
    if not prev:
        return False, "no previous status"
    if prev.get("status") != "COMPLETE":
        return False, f"previous status {prev.get('status')}"
    want = {"config_sha256": config_sha256, "cell_sha256": cell_sha256, "notebook_sha256": notebook_sha256,
            "data_sha256": data_sha256, "options": options, "torch_threads": threads}
    for k, v in want.items():
        if prev.get(k) != v:
            return False, f"{k} differs"
    return True, "COMPLETE with identical hashes/options"


# ------------------------------------------------------------------------------------ artifact writers
def _stack(rec, steps, ncl, fn):
    return np.stack([np.stack([fn(rec.client_recs[(s, c)]) for c in range(ncl)]) for s in steps])


def write_artifacts(out_dir: Path, ns, cfg, rec, outputs, signals, voltages, mode: str, seed: int) -> dict:
    import torch
    (masks, levels, thresh_mean, rep_signals, lstm_recs, ckpts, final_raw, final_rep) = outputs
    W = cfg.window_size
    ncl = len(signals)
    active = ns.get_active_methods(cfg)
    steps = sorted({s for (s, _) in rec.client_recs})
    n_steps = len(steps)
    info: dict = {"n_steps": n_steps, "n_clients": ncl}

    fl_df = pd.DataFrame(rec.fl_rounds)
    rec_df = pd.DataFrame(lstm_recs)

    # ---- structural sanity (all must be True; failures raise, never silently pass)
    chk = {"windows_equal_source_slices": True, "eval_inputs_match_tags": True, "eval_state_hashes_match_fl_loaded": True,
           "net1_state_shared_by_raw_and_n1_on_rep": True, "net2_state_shared_by_rep_and_n2_on_raw": True,
           "recorded_stats_equal_native_records": True, "five_evals_per_client_step": True,
           "threshold_recompute_checks_all_true": all(all(r["threshold_checks"].values()) for r in rec.client_recs.values())}
    loaded = {(int(r.fl_step), int(r.client), r.net): r.loaded_hash_expected for r in fl_df.itertuples()}
    stat_map = {"net1_raw": ("raw_net_mse", "raw_net_r2", "raw_all_valid_mse", "raw_transition_mse"),
                "net2_rep": ("rep_net_mse", "rep_net_r2", "rep_all_valid_mse", "rep_transition_mse"),
                "net3_srv": ("fedavg_net3_mse", "fedavg_net3_r2", "fedavg_net3_all_valid_mse", "fedavg_net3_transition_mse")}
    stat_key = ("mse", "r2", "all_valid_mse", "transition_mse")
    for (s, c), r in rec.client_recs.items():
        lo = (s - 1) * cfg.step_size
        if not np.array_equal(r["win"], signals[c][lo:lo + W]):
            chk["windows_equal_source_slices"] = False
        ev = r["evals"]
        if len(ev) != 5:
            chk["five_evals_per_client_step"] = False
            continue
        rep = r["repair"]["rep_win"]
        exp_in = [r["win"], rep, rep, rep, r["win"]]
        for i, (it, e_in) in enumerate(zip(ev, exp_in)):
            if not np.array_equal(it["input"], e_in) or not np.array_equal(it["target"], r["win"]):
                chk["eval_inputs_match_tags"] = False
            if bool(it["has_clean_mask"]) is not True or bool(it["has_trans_mask"]) is not (i < 3):
                chk["eval_inputs_match_tags"] = False
        if not np.array_equal(r["pre"]["input"], r["win"]):
            chk["eval_inputs_match_tags"] = False
        for tag, it in zip(ins.EVAL_TAGS[:3], ev[:3]):
            if it["state_hash"] != loaded[(s, c + 1, tag)]:
                chk["eval_state_hashes_match_fl_loaded"] = False
        if ev[0]["state_hash"] != ev[3]["state_hash"] or r["pre"]["state_hash"] != ev[0]["state_hash"]:
            chk["net1_state_shared_by_raw_and_n1_on_rep"] = False
        if ev[1]["state_hash"] != ev[4]["state_hash"]:
            chk["net2_state_shared_by_rep_and_n2_on_raw"] = False
        row = rec_df[(rec_df.fl_step == s) & (rec_df.client == c + 1)].iloc[0]
        for tag, it in zip(ins.EVAL_TAGS[:3], ev[:3]):
            for col, key in zip(stat_map[tag], stat_key):
                a, b = float(row[col]), float(it["stats"][key])
                if not (a == b or (np.isnan(a) and np.isnan(b))):
                    chk["recorded_stats_equal_native_records"] = False
        for col, it in (("net1_on_rep_mse", ev[3]), ("net2_on_raw_mse", ev[4])):
            a, b = float(row[col]), float(it["stats"]["mse"])
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                chk["recorded_stats_equal_native_records"] = False
    info["checks"] = chk
    bad = [k for k, v in chk.items() if v is not True]
    if bad:
        raise RuntimeError(f"instrumentation sanity checks failed: {bad}")

    # ---- per_window.parquet (every notebook record field + full metric dicts of every evaluation)
    t_prev = rec.stream_t0
    step_time = {}
    for i, te in enumerate(rec.step_end_times, start=1):
        step_time[i] = te - t_prev
        t_prev = te
    fl_idx = fl_df.set_index(["fl_step", "client", "net"])
    rows = []
    for _, r0 in rec_df.iterrows():
        s, c = int(r0.fl_step), int(r0.client) - 1
        cr = rec.client_recs[(s, c)]
        rp = cr["repair"]
        row = r0.to_dict()
        changed = rp["rep_win"] != cr["win"]
        row.update({
            "t_step_s": step_time.get(s, float("nan")),
            "n_src_mask": int(rp["src_mask"].sum()), "n_capped_mask": int(rp["capped_mask"].sum()),
            "n_changed": int(changed.sum()), "n_changed_not_flagged": int((changed & ~rp["capped_mask"]).sum()),
            "n_clean_mask_valid": int(cr["clean_mask"].sum()), "n_trans_mask": int(cr["trans_mask"].sum()),
            "pers_all_valid_mae": cr["pers"]["pers_all_valid_mae"], "cal_errs_len_in": cr["cal_errs_len"],
        })
        for tag, it in zip(ins.EVAL_TAGS, cr["evals"]):
            for k, v in it["stats"].items():
                row[f"ev_{tag}__{k}"] = v
            row[f"hash_state_{tag}"] = it["state_hash"]
        for k, v in cr["pre"]["stats"].items():
            row[f"ev_pre_net1_raw__{k}"] = v
        for net in ins.NETS:
            fr = fl_idx.loc[(s, c + 1, net)]
            short = {"net1_raw": "net1", "net2_rep": "net2", "net3_srv": "net3"}[net]
            row[f"epochs_true_{short}"] = int(fr.epochs_true)
            row[f"epochs_reported_{short}"] = int(fr.epochs_reported)
            row[f"train_loss_{short}"] = float(fr.train_loss)
            row[f"pre_clamp_norm_{short}"] = float(fr.pre_clamp_norm)
            row[f"clamp_applied_{short}"] = bool(fr.clamp_applied)
        for m in active:
            row["nflag__" + slug(m)] = int((cr["methods"][m]["score"] > 0).sum())
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out_dir / "per_window.parquet", index=False)

    # ---- predictions.npz / windows.npz  (axes: [step, client, point]; see 'steps' and 'clients')
    pred: Dict[str, np.ndarray] = {"steps": np.array(steps), "clients": np.arange(1, ncl + 1),
                                   "target_raw_window": _stack(rec, steps, ncl, lambda r: r["win"]),
                                   "pre_pred_net1_raw": _stack(rec, steps, ncl, lambda r: r["pre"]["pred"]),
                                   "pre_abs_err_net1_raw": _stack(rec, steps, ncl, lambda r: r["pre"]["err"])}
    for i, tag in enumerate(ins.EVAL_TAGS):
        pred[f"pred_{tag}"] = _stack(rec, steps, ncl, lambda r, i=i: r["evals"][i]["pred"])
        pred[f"abs_err_{tag}"] = _stack(rec, steps, ncl, lambda r, i=i: r["evals"][i]["err"])
    np.savez_compressed(out_dir / "predictions.npz", **pred)
    np.savez_compressed(
        out_dir / "windows.npz", steps=np.array(steps), clients=np.arange(1, ncl + 1),
        raw=pred["target_raw_window"], voltage=_stack(rec, steps, ncl, lambda r: r["volt_win"]),
        repaired=_stack(rec, steps, ncl, lambda r: r["repair"]["rep_win"]),
        repair_mask_before_cap=_stack(rec, steps, ncl, lambda r: r["repair"]["src_mask"]),
        repair_mask_after_cap=_stack(rec, steps, ncl, lambda r: r["repair"]["capped_mask"]),
        repair_severity=_stack(rec, steps, ncl, lambda r: r["repair"]["severity"]),
        clean_mask=_stack(rec, steps, ncl, lambda r: r["clean_mask"]),
        transition_mask=_stack(rec, steps, ncl, lambda r: r["trans_mask"]))

    # ---- per_method detector arrays
    pm_dir = out_dir / "per_method"
    pm_dir.mkdir(exist_ok=True)
    for m in active:
        d = {"steps": np.array(steps), "clients": np.arange(1, ncl + 1),
             "level": _stack(rec, steps, ncl, lambda r, m=m: r["methods"][m]["level"]),
             "score": _stack(rec, steps, ncl, lambda r, m=m: r["methods"][m]["score"]),
             "thr_scalar": np.array([[rec.client_recs[(s, c)]["methods"][m]["thr_scalar"] for c in range(ncl)] for s in steps]),
             "final_mask_stitched": np.stack([masks[c][m] for c in range(ncl)]),
             "final_level_stitched": np.stack([levels[c][m] for c in range(ncl)]),
             "thr_stitched_mean": np.array([thresh_mean[c][m] for c in range(ncl)])}
        if "thr_level_idx" in rec.client_recs[(steps[0], 0)]["methods"][m]:
            d["thr_level_idx"] = _stack(rec, steps, ncl, lambda r, m=m: r["methods"][m]["thr_level_idx"])
        np.savez_compressed(pm_dir / f"{slug(m)}.npz", **d)

    # ---- stitched signals
    stitched = {"idx": np.arange(len(signals[0]))}
    for c in range(ncl):
        stitched[f"client{c + 1}_raw"] = signals[c]
        stitched[f"client{c + 1}_voltage"] = voltages[c]
        stitched[f"client{c + 1}_repaired_stitched"] = rep_signals[c]
    pd.DataFrame(stitched).to_parquet(out_dir / "stitched_signals.parquet", index=False)

    # ---- repairs.parquet (only points that were flagged or changed)
    rr = []
    for (s, c), cr in sorted(rec.client_recs.items()):
        rp = cr["repair"]
        raw, repw = cr["win"], rp["rep_win"]
        changed = repw != raw
        sel = np.where(changed | rp["src_mask"] | rp["capped_mask"])[0]
        lo = (s - 1) * cfg.step_size
        rr.append(pd.DataFrame({"fl_step": s, "client": c + 1, "idx": lo + sel, "local_idx": sel, "raw": raw[sel],
                                "repaired": repw[sel], "delta": repw[sel] - raw[sel], "in_src_mask": rp["src_mask"][sel],
                                "in_capped_mask": rp["capped_mask"][sel], "changed": changed[sel],
                                "changed_not_flagged": (changed & ~rp["capped_mask"])[sel]}))
    pd.concat(rr, ignore_index=True).to_parquet(out_dir / "repairs.parquet", index=False)

    # ---- fl_rounds + checkpoints
    fl_df.to_parquet(out_dir / "fl_rounds.parquet", index=False)
    index = list(rec.state_index)
    states = rec.states
    for c, cmap in enumerate(ckpts):
        for start, (rsd, psd) in cmap.items():
            for net, sd in (("net1_raw", rsd), ("net2_rep", psd)):
                h = ins.sd_hash(sd)
                states.setdefault(h, {k: v.clone() for k, v in sd.items()})
                index.append({"hash": h, "kind": "notebook_checkpoint_pre_update", "net": net,
                              "fl_step": int(start // cfg.step_size + 1), "client": c + 1})
    for net, lst in (("net1_raw", final_raw), ("net2_rep", final_rep)):
        for c, sd in enumerate(lst):
            h = ins.sd_hash(sd)
            states.setdefault(h, {k: v.clone() for k, v in sd.items()})
            index.append({"hash": h, "kind": "final_after_last_update", "net": net, "fl_step": n_steps, "client": c + 1})
    torch.save({"states": states, "index": index}, out_dir / "checkpoints.pt")
    pd.DataFrame(index).to_parquet(out_dir / "checkpoint_index.parquet", index=False)
    info["n_unique_checkpoint_states"] = len(states)
    return info


def summary_metrics(lstm_recs) -> dict:
    df = pd.DataFrame(lstm_recs)
    oos = df[df["is_prequential_oos"] == True]  # noqa: E712
    cols = ["pers_clean_mse", "raw_net_mse", "rep_net_mse", "fedavg_net3_mse", "raw_all_valid_mse", "rep_all_valid_mse",
            "fedavg_net3_all_valid_mse", "raw_transition_mse", "rep_transition_mse", "fedavg_net3_transition_mse",
            "raw_net_r2", "rep_net_r2", "fedavg_net3_r2", "target_var", "net1_on_rep_mse", "net2_on_raw_mse"]
    out = {"n_records": int(len(df)), "n_oos_records": int(len(oos)), "n_steps": int(df.fl_step.max()),
           "n_nonfinite_metric_cells_oos": int((~np.isfinite(oos[[c for c in cols if c != "raw_transition_mse"
                                                                  and "transition" not in c]].to_numpy(dtype=float))).sum())}
    for c in cols:
        out["oos_mean__" + c] = float(np.nanmean(oos[c]))
    return out


def run_one(mode, seed, c30_root, threads=3, skip_control=False, write_logs=None, skip_plots=False,
            instrument=True, force=False, results_dir=None, data_dir=nl.DATA_DIR):
    c30_root = Path(c30_root)
    out_dir = nl.results_dir_for(c30_root, mode, seed) if results_dir is None else Path(results_dir)
    native_out = out_dir / "native_outputs"
    primary_seed = nl.SEEDS[0]
    is_primary = seed == primary_seed
    if write_logs is None:
        write_logs = is_primary  # main(): write_logs=is_primary (first seed of Config.seeds)
    status_path = out_dir / "status.json"
    options = {"skip_control": bool(skip_control), "write_logs": bool(write_logs), "skip_plots": bool(skip_plots),
               "instrument": bool(instrument)}

    inputs = nl.verify_inputs(c30_root, data_dir)  # hash-verify BEFORE exec/run
    ns = nl.load_native(c30_root=c30_root, threads=threads)
    cfg = nl.make_config(ns, c30_root, mode=mode, seed=seed, results_dir=native_out, data_dir=data_dir,
                         **({"run_control_validation": False} if skip_control else {}))
    if cfg.save_per_method_plots_only_primary_seed and not is_primary:  # exactly what main() does for non-primary seeds
        cfg.save_per_method_plots = False
    chash = nl.config_hash(cfg)
    data_hashes = {k: v for k, v in inputs.items() if k not in (nl.CELL_NAME, nl.NOTEBOOK_NAME)}
    prev = _read_status(status_path)
    skip, why = resume_decision(prev, config_sha256=chash, cell_sha256=nl.CELL_SHA256, notebook_sha256=nl.NOTEBOOK_SHA256,
                                data_sha256=data_hashes, options=options, threads=int(ns._loader_info["torch_threads_final"]))
    if skip and not force:
        print(f"[skip] {mode} seed{seed}: {why}")
        return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    native_out.mkdir(parents=True, exist_ok=True)
    status: Dict[str, Any] = {
        "status_version": STATUS_VERSION, "status": "RUNNING", "experiment_id": f"{nl.EXPERIMENT_PREFIX}/{mode}/seed{seed}",
        "mode": mode, "seed": seed, "start_utc": _now(), "config_sha256": chash, "config_hash": chash,
        "config": nl.config_dump(cfg),
        "options": options, "cell_sha256": nl.CELL_SHA256, "notebook_sha256": nl.NOTEBOOK_SHA256,
        "data_sha256": data_hashes, "inputs_sha256": inputs, "versions": _versions(),
        "torch_threads": int(ns._loader_info["torch_threads_final"]), "loader": ns._loader_info,
        "env_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "exception": None, "primary_seed": is_primary,
    }
    _write_status(status_path, status)
    t0 = time.time()
    recorder = ins.install(ns) if instrument else None
    stdout_f = open(out_dir / "stdout.log", "w", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, stdout_f)):
            base_dir_, results_dir_, _trunc, signals, voltages, voltage_col, target_col, usable_len = ns.load_and_prepare_clients(cfg)
            status.update({"usable_len": int(usable_len), "voltage_col": voltage_col, "target_col": target_col,
                           "resolved_base_dir": str(base_dir_)})
            active = ns.get_active_methods(cfg)
            print(f"Active methods ({len(active)}): {active}")
            print(f"Voltage (gate-only): {voltage_col} | Target (LSTM): {target_col} | Usable length: {usable_len}")
            print(f"--- Mode: {mode} | seed={seed} | write_logs={write_logs} | torch threads={status['torch_threads']}")

            txt_f = csv_f = csv_writer = None
            if write_logs:
                txt_f = open(native_out / cfg.log_txt_name, "w", encoding="utf-8")
                csv_f = open(native_out / cfg.log_csv_name, "w", newline="", encoding="utf-8")
                txt_f.write(f"=== native replication log | mode={mode} seed={seed} | {_now()} ===\n")
                csv_writer = csv.writer(csv_f)
                csv_writer.writerow(nl.csv_header_from_source(c30_root))
            try:
                t_stream = time.time()
                outputs = ns.run_streaming_fl_and_detection(
                    signals, voltage_signals=voltages, mode=mode, cfg=cfg, txt_log_file=txt_f, csv_writer=csv_writer,
                    write_logs=write_logs)
                status["runtime_stream_s"] = time.time() - t_stream
            finally:
                for f in (txt_f, csv_f):
                    if f is not None:
                        f.close()
            masks, levels, thresh_mean, rep_signals, lstm_recs, ckpts, final_raw, final_rep = outputs

            w_df = ns.compute_wilcoxon_summary(lstm_recs, mode=mode)
            if not w_df.empty:
                w_df.to_csv(out_dir / "wilcoxon.csv", index=False)
                w_df.to_csv(native_out / cfg.wilcoxon_csv_name, index=False)
            hi_df = ns.summarize_high_anomaly_oos(lstm_recs, mode=mode)
            if not hi_df.empty:
                hi_df.to_csv(out_dir / "hi_anomaly_oos.csv", index=False)

            if cfg.run_control_validation:
                t_c = time.time()
                ctrl_df = ns.run_controlled_anomaly_validation(
                    raw_signals=signals, voltage_signals=voltages, checkpoints_by_client_and_start=ckpts,
                    fallback_raw_sds=final_raw, fallback_rep_sds=final_rep, cfg=cfg)
                status["runtime_control_s"] = time.time() - t_c
                if not ctrl_df.empty:
                    ctrl_df.insert(0, "fl_mode", mode)
                    ctrl_df.to_csv(out_dir / "control_validation.csv", index=False)
                    ctrl_df.to_csv(native_out / cfg.ctrl_csv_name, index=False)

            if is_primary and not skip_plots:
                import matplotlib.pyplot as plt
                ns.plot_two_fl_networks_comparison(lstm_recs=[r for r in lstm_recs if r["seed"] == primary_seed],
                                                   fl_mode=mode, save_dir=results_dir_, cfg=cfg)
                for c_idx, sig in enumerate(signals):
                    ns.plot_per_method_levels(signal=sig, masks=masks[c_idx], levels=levels[c_idx],
                                              thresholds=thresh_mean[c_idx], active_methods=active, client_idx=c_idx,
                                              fl_mode=mode, save_dir=results_dir_, cfg=cfg)
                ns.plot_repair_zoom_example(
                    signal=signals[0], repaired_signal=rep_signals[0],
                    consensus_mask=masks[0].get(ns.CONSENSUS_METHOD_NAME, np.zeros(usable_len, dtype=bool)),
                    fl_mode=mode, save_dir=results_dir_, fallback_dir=cfg.fallback_results_dir)
                counts = ns.plot_stitched_series_all_anomalies(
                    client_signals=signals, repaired_signals=rep_signals, masks_by_client=masks, active_methods=active,
                    fl_mode=mode, cfg=cfg, save_dir=results_dir_)
                (out_dir / "stream_counts.json").write_text(json.dumps({str(k): v for k, v in counts.items()}, indent=2))
                plt.close("all")

        status["summary"] = summary_metrics(lstm_recs)
        if recorder is not None:
            status["artifacts"] = write_artifacts(out_dir, ns, cfg, recorder, outputs, signals, voltages, mode, seed)
            status["control_call_counts"] = recorder.control_calls
        status["outputs"] = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file()
                                   and p.name != "status.json" and "per_method" not in p.parts)
        status["status"] = "COMPLETE"
    except BaseException as e:  # noqa: BLE001 - store failed runs with status
        status["status"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e), "traceback": traceback.format_exc()}
        raise
    finally:
        status["end_utc"] = _now()
        status["wall_seconds"] = time.time() - t0
        stdout_f.close()
        _write_status(status_path, status)
        if recorder is not None:
            recorder.uninstall()
        nl.unload(ns.__name__)
    return status


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(nl.MODES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default=str(nl.DEFAULT_C30_ROOT))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--write-logs", dest="write_logs", action="store_true", default=None,
                    help="force notebook logs/CSV (default: only seed 42, like main())")
    ap.add_argument("--no-write-logs", dest="write_logs", action="store_false")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--no-instrument", action="store_true", help="plain native run (no wrappers)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--results-dir", default=None, help="override per-run output dir (smoke/parity tests)")
    a = ap.parse_args(argv)
    st = run_one(a.mode, a.seed, a.run_root, threads=a.threads, skip_control=a.skip_control, write_logs=a.write_logs,
                 skip_plots=a.skip_plots, instrument=not a.no_instrument, force=a.force, results_dir=a.results_dir)
    print(json.dumps({k: st.get(k) for k in ("status", "mode", "seed", "usable_len", "wall_seconds")}, default=str))


if __name__ == "__main__":
    main()
