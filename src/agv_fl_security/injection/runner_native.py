"""CLI: replicate what notebook main() does for ONE (mode, seed), with recording.

    PYTHONPATH=src python -m agv_fl_security.injection.runner_native \
        --mode local_only --seed 42 --run-root $RUN [--threads 3] [--skip-control] [--write-logs]

Native semantics reproduced from main(): load_and_prepare_clients -> run_streaming_fl_and_detection
(write_logs only for the primary seed 42) -> compute_wilcoxon_summary -> run_controlled_anomaly_validation
-> native plots (primary seed only).  The notebook source is executed verbatim (see native_loader).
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
    os.environ[_v] = str(_THREADS)  # set before numpy/torch import (recorded in status.json)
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import instrument as ins  # noqa: E402
from agv_fl_security.injection import native_loader as nl  # noqa: E402

STATUS_VERSION = 1
CSV_HEADER = [
    "fl_mode", "fl_exchange", "chunk_idx", "fl_step_idx", "is_prequential_oos", "client_id", "win_start", "win_end",
    "repaired_points", "epochs_net1", "epochs_net2", "train_loss_net1_anom", "train_loss_net2_repaired",
    "net1_anom_forecast_points", "net1_anom_clean_mse", "net1_anom_clean_rmse", "net1_anom_clean_mae",
    "net1_anom_clean_r2", "net2_rep_forecast_points", "net2_rep_clean_mse", "net2_rep_clean_rmse",
    "net2_rep_clean_mae", "net2_rep_clean_r2", "method", "threshold", "step_anomalies_count", "global_anomaly_indices",
]  # identical to main() (notebook l.2832-2860)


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


# ------------------------------------------------------------------------------------ artifact writers
def write_artifacts(out_dir: Path, ns, cfg, rec, outputs, signals, voltages, mode: str, seed: int, ckpt_policy: str):
    (masks, levels, thresh_mean, rep_signals, lstm_recs, ckpts, final_raw, final_rep) = outputs
    W = cfg.window_size
    ncl = len(signals)
    active = ns.get_active_methods(cfg)
    steps = sorted({s for (s, _) in rec.client_recs})
    n_steps = len(steps)
    info: dict = {"n_steps": n_steps}

    # ---- sanity: recorded windows equal source slices; recorded stats equal native records
    win_ok = True
    stats_ok = True
    rec_df = pd.DataFrame(lstm_recs)
    for (s, c), r in rec.client_recs.items():
        lo = (s - 1) * cfg.step_size
        if not np.array_equal(r["win"], signals[c][lo:lo + W]):
            win_ok = False
        row = rec_df[(rec_df.fl_step == s) & (rec_df.client == c + 1)].iloc[0]
        me = r.get("masked_evals", [])
        if len(me) == 2:
            for key, item in (("raw_net_mse", me[0]), ("rep_net_mse", me[1])):
                a, b = float(row[key]), float(item["stats"]["mse"])
                if not (a == b or (np.isnan(a) and np.isnan(b))):
                    stats_ok = False
        else:
            stats_ok = False
    info["recorded_windows_equal_source_slices"] = win_ok
    info["recorded_mse_equal_native_records"] = stats_ok
    info["threshold_recompute_checks_all_true"] = all(all(r["threshold_checks"].values()) for r in rec.client_recs.values())

    # ---- per_window.parquet
    t_prev = rec.stream_t0
    step_time = {}
    for i, te in enumerate(rec.step_end_times, start=1):
        step_time[i] = te - t_prev
        t_prev = te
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
            "n_clean_mask_valid": int(cr["clean_mask"].sum()),
            "hash_raw_state_used": cr["masked_evals"][0]["state_hash"], "hash_rep_state_used": cr["masked_evals"][1]["state_hash"],
            "cal_errs_len_in": cr["cal_errs_len"], "rm_state_in": cr["rm_state_in"], "rm_state_out": cr["rm_state_out"],
            "aci_state_in": cr["aci_state_in"], "aci_state_out": cr["aci_state_out"],
        })
        for m in active:
            row["nflag__" + slug(m)] = int((cr["methods"][m]["score"] > 0).sum())
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out_dir / "per_window.parquet", index=False)

    # ---- per_method
    final_equals_window = True
    pm_dir = out_dir / "per_method"
    for c in range(ncl):
        for m in active:
            d = pm_dir / f"client{c + 1}" / slug(m)
            d.mkdir(parents=True, exist_ok=True)
            frames_s, frames_m, frames_t = [], [], []
            for s in steps:
                cr = rec.client_recs[(s, c)]
                mm = cr["methods"][m]
                lo = (s - 1) * cfg.step_size
                idx = lo + np.arange(W)
                frames_s.append(pd.DataFrame({"idx": idx, "window_id": s, "local_idx": np.arange(W),
                                              "level": mm["level"], "score": mm["score"]}))
                frames_m.append(pd.DataFrame({"idx": idx, "window_id": s, "window_mask": mm["score"] > 0}))
                t = {"idx": idx, "window_id": s, "thr_scalar_native": mm["thr_scalar"], "thr_level_idx": mm["thr_level_idx"],
                     "thr_aux_idx": mm["thr_aux_idx"] if mm["thr_aux_idx"] is not None else np.nan,
                     "state_idx": mm["state_idx"] if mm["state_idx"] is not None else np.nan,
                     "kind": mm["kind"], "varies_in_window": mm["varies_in_window"]}
                frames_t.append(pd.DataFrame(t))
            sc = pd.concat(frames_s, ignore_index=True)
            ms = pd.concat(frames_m, ignore_index=True)
            th = pd.concat(frames_t, ignore_index=True)
            n_tot = len(sc)
            fm = np.zeros(len(signals[c]), dtype=bool)
            fm[:] = masks[c][m]
            ms["final_mask"] = fm[ms["idx"].to_numpy()]
            sc["final_level"] = levels[c][m][sc["idx"].to_numpy()]
            final_equals_window &= bool(np.array_equal(ms["final_mask"].to_numpy(), ms["window_mask"].to_numpy()))
            th["thr_stitched_mean"] = float(thresh_mean[c][m])
            sc.to_parquet(d / "scores.parquet", index=False)
            ms.to_parquet(d / "masks.parquet", index=False)
            th.to_parquet(d / "thresholds.parquet", index=False)
    info["final_mask_equals_concatenated_window_flags"] = final_equals_window

    # ---- repairs.parquet
    rr = []
    for (s, c), cr in sorted(rec.client_recs.items()):
        rp = cr["repair"]
        raw, rep = cr["win"], rp["rep_win"]
        changed = rep != raw
        sel = np.where(changed | rp["src_mask"] | rp["capped_mask"])[0]
        lo = (s - 1) * cfg.step_size
        rr.append(pd.DataFrame({
            "fl_step": s, "client": c + 1, "idx": lo + sel, "local_idx": sel, "raw": raw[sel], "repaired": rep[sel],
            "delta": rep[sel] - raw[sel], "in_src_mask": rp["src_mask"][sel], "in_capped_mask": rp["capped_mask"][sel],
            "changed": changed[sel], "changed_not_flagged": (changed & ~rp["capped_mask"])[sel],
            "severity": rp["severity"][sel] if rp["severity"] is not None else np.nan,
        }))
    pd.concat(rr, ignore_index=True).to_parquet(out_dir / "repairs.parquet", index=False)

    # ---- predictions.npz
    def stack(fn):
        return np.stack([np.stack([fn(rec.client_recs[(s, c)]) for c in range(ncl)]) for s in steps])
    np.savez_compressed(
        out_dir / "predictions.npz",
        win=stack(lambda r: r["win"]), volt=stack(lambda r: r["volt_win"]),
        pre_err_raw=stack(lambda r: r["pre"]["err"]), pred_raw=stack(lambda r: r["masked_evals"][0]["pred"]),
        pred_rep=stack(lambda r: r["masked_evals"][1]["pred"]), err_rep_vs_raw_target=stack(lambda r: r["masked_evals"][1]["err"]),
        rep_win=stack(lambda r: r["repair"]["rep_win"]), clean_mask=stack(lambda r: r["clean_mask"]),
        src_mask=stack(lambda r: r["repair"]["src_mask"]), capped_mask=stack(lambda r: r["repair"]["capped_mask"]),
        steps=np.array(steps),
    )
    stitched = {"idx": np.arange(len(signals[0]))}
    for c in range(ncl):
        stitched[f"client{c + 1}_raw"] = signals[c]
        stitched[f"client{c + 1}_voltage"] = voltages[c]
        stitched[f"client{c + 1}_repaired_stitched"] = rep_signals[c]
    pd.DataFrame(stitched).to_parquet(out_dir / "stitched_signals.parquet", index=False)

    # ---- fl_rounds
    pd.DataFrame(rec.fl_rounds).to_parquet(out_dir / "fl_rounds.parquet", index=False)

    # ---- checkpoints (deduplicated by hash)
    import torch
    states, index = {}, []
    if ckpt_policy == "full":
        for c, cmap in enumerate(ckpts):
            for start, (rsd, psd) in cmap.items():
                for net, sd in (("raw", rsd), ("rep", psd)):
                    h = ins.sd_hash(sd)
                    states.setdefault(h, {k: v.clone() for k, v in sd.items()})
                    index.append({"client": c + 1, "win_start": int(start), "net": net, "hash": h, "kind": "pre_update_used_for_prediction"})
        for net, lst in (("raw", final_raw), ("rep", final_rep)):
            for c, sd in enumerate(lst):
                h = ins.sd_hash(sd)
                states.setdefault(h, {k: v.clone() for k, v in sd.items()})
                index.append({"client": c + 1, "win_start": -1, "net": net, "hash": h, "kind": "final_after_last_update"})
        torch.save({"states": states, "index": index}, out_dir / "checkpoints.pt")
    else:
        for c, cmap in enumerate(ckpts):
            for start, (rsd, psd) in cmap.items():
                for net, sd in (("raw", rsd), ("rep", psd)):
                    index.append({"client": c + 1, "win_start": int(start), "net": net, "hash": ins.sd_hash(sd), "kind": "pre_update_used_for_prediction"})
    pd.DataFrame(index).to_parquet(out_dir / "checkpoint_index.parquet", index=False)
    info["n_unique_checkpoint_states"] = len({r["hash"] for r in index})
    return info


def run_one(mode, seed, run_root, threads=3, skip_control=False, write_logs=None, skip_plots=False,
            instrument=True, ckpt_policy="full", force=False, results_dir=None, data_dir=nl.DATA_DIR):
    run_root = Path(run_root)
    base_dir = nl.results_dir_for(run_root, mode, seed) if results_dir is None else Path(results_dir)
    out_dir = base_dir
    native_out = out_dir / "native_outputs"
    if write_logs is None:
        write_logs = (seed == 42)  # primary-seed semantics of main()
    status_path = out_dir / "status.json"
    options = {"skip_control": bool(skip_control), "write_logs": bool(write_logs), "skip_plots": bool(skip_plots),
               "instrument": bool(instrument), "ckpt_policy": ckpt_policy}

    ns = nl.load_native(run_root=run_root, threads=threads)
    cfg = nl.make_config(ns, run_root, mode=mode, seed=seed, results_dir=native_out, data_dir=data_dir,
                         **({"run_control_validation": False} if skip_control else {}))
    chash = nl.config_hash(cfg)
    prev = _read_status(status_path)
    if prev and prev.get("state") == "COMPLETE" and prev.get("config_sha256") == chash and prev.get("options") == options and not force:
        print(f"[skip] {mode} seed{seed}: COMPLETE with identical config/options")
        return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    native_out.mkdir(parents=True, exist_ok=True)
    status = {
        "status_version": STATUS_VERSION, "state": "RUNNING", "mode": mode, "seed": seed, "start_utc": _now(),
        "config_sha256": chash, "config": nl.config_dump(cfg), "options": options,
        "inputs_sha256": nl.verify_inputs(run_root, data_dir), "versions": _versions(),
        "threads_requested": threads, "loader": ns._loader_info,
        "env_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "exception": None,
    }
    _write_status(status_path, status)
    t0 = time.time()
    recorder = ins.install(ns) if instrument else None
    stdout_f = open(out_dir / "stdout.log", "w", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, stdout_f)):
            base_dir_, results_dir_, clients_trunc, signals, voltages, voltage_col, target_col, usable_len = ns.load_and_prepare_clients(cfg)
            status.update({"usable_len": int(usable_len), "voltage_col": voltage_col, "target_col": target_col})
            active = ns.get_active_methods(cfg)
            print(f"Активні методи ({len(active)}): {active}")
            print(f"Напруга: {voltage_col} | Цільовий параметр: {target_col} | Робоча довжина: {usable_len}")
            print(f"--- Режим: {mode} | seed={seed} | write_logs={write_logs}")

            txt_f = csv_f = csv_writer = None
            if write_logs:
                txt_f = open(native_out / cfg.log_txt_name, "w", encoding="utf-8")
                csv_f = open(native_out / cfg.log_csv_name, "w", newline="", encoding="utf-8")
                txt_f.write(f"=== native replication log | mode={mode} seed={seed} | {_now()} ===\n")
                csv_writer = csv.writer(csv_f)
                csv_writer.writerow(CSV_HEADER)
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

            # ---- Wilcoxon (per OOS window pairs), summaries (main() aggregations for one seed)
            w_df = ns.compute_wilcoxon_summary(lstm_recs, mode=mode)
            if not w_df.empty:
                w_df.to_csv(native_out / cfg.wilcoxon_csv_name, index=False)
            lstm_df = pd.DataFrame(lstm_recs)
            oos_df = lstm_df[lstm_df["is_prequential_oos"] == True]  # noqa: E712
            lstm_summary = oos_df.groupby(["fl_mode", "fl_exchange", "client"], as_index=False).agg(
                n_seeds=("seed", "nunique"), oos_records=("fl_step", "count"), avg_epochs_net1=("epochs_net1", "mean"),
                avg_epochs_net2=("epochs_net2", "mean"), total_repaired_pts=("repaired_points", "sum"),
                net1_clean_pts=("raw_net_pts", "sum"), net1_oos_mse=("raw_net_mse", "mean"), net1_oos_mae=("raw_net_mae", "mean"),
                net1_oos_r2=("raw_net_r2", "mean"), net2_clean_pts=("rep_net_pts", "sum"), net2_oos_mse=("rep_net_mse", "mean"),
                net2_oos_mae=("rep_net_mae", "mean"), net2_oos_r2=("rep_net_r2", "mean"), mean_delta_mse=("delta_mse_rep_minus_raw", "mean"))
            lstm_summary.to_csv(native_out / "oos_summary.csv", index=False)
            print(lstm_summary.to_string(index=False))
            hi_df = ns.summarize_high_anomaly_oos(lstm_recs, mode=mode)
            if not hi_df.empty:
                hi_df.to_csv(native_out / "hi_anomaly_oos_summary.csv", index=False)

            # ---- control validation (per main(): per seed)
            if cfg.run_control_validation:
                t_c = time.time()
                ctrl_df = ns.run_controlled_anomaly_validation(
                    raw_signals=signals, voltage_signals=voltages, checkpoints_by_client_and_start=ckpts,
                    fallback_raw_sds=final_raw, fallback_rep_sds=final_rep, cfg=cfg)
                status["runtime_control_s"] = time.time() - t_c
                if not ctrl_df.empty:
                    ctrl_df.insert(0, "fl_mode", mode)
                    ctrl_df.to_csv(native_out / cfg.ctrl_csv_name, index=False)
                    cs = ns.summarize_control_methods(ctrl_df)
                    if not cs.empty:
                        cs.to_csv(native_out / cfg.ctrl_summary_csv_name, index=False)

            # ---- counts (identical definition to plot_stitched_series_all_anomalies)
            counts = {}
            for c in range(len(signals)):
                counts[c] = {m: int(masks[c][m].sum()) for m in active}
                u = np.zeros(len(signals[c]), dtype=bool)
                for m in active:
                    u |= masks[c][m]
                counts[c]["Усього унікальних точок (хоча б 1 метод)"] = int(u.sum())
            counts_df = pd.DataFrame([{"Режим": mode, "Клієнт": f"Client {c + 1}", **counts[c]} for c in counts])
            counts_df.to_csv(native_out / "anomaly_counts.csv", index=False)
            print(counts_df.to_string(index=False))

            # ---- native plots (primary seed only; as main())
            if write_logs and not skip_plots:
                import matplotlib.pyplot as plt
                ns.plot_two_fl_networks_comparison(lstm_recs=[r for r in lstm_recs if r["seed"] == seed], fl_mode=mode,
                                                   save_dir=results_dir_, fallback_dir=cfg.fallback_results_dir)
                for c_idx, sig in enumerate(signals):
                    ns.plot_per_method_levels(signal=sig, masks=masks[c_idx], levels=levels[c_idx], thresholds=thresh_mean[c_idx],
                                              active_methods=active, client_idx=c_idx, fl_mode=mode, save_dir=results_dir_, cfg=cfg)
                cs_plot = ns.plot_stitched_series_all_anomalies(
                    client_signals=signals, repaired_signals=rep_signals, masks_by_client=masks, active_methods=active,
                    fl_mode=mode, cfg=cfg, save_dir=results_dir_)
                status["plot_counts_equal_mask_counts"] = bool(cs_plot == counts)
                plt.close("all")

        # ---- recorded artifacts
        if recorder is not None:
            status["artifacts"] = write_artifacts(out_dir, ns, cfg, recorder, outputs, signals, voltages, mode, seed, ckpt_policy)
            status["control_call_counts"] = recorder.control_calls
        status["state"] = "COMPLETE"
    except BaseException as e:  # noqa: BLE001 - store failed runs with status
        status["state"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e), "traceback": traceback.format_exc()}
        raise
    finally:
        status["end_utc"] = _now()
        status["runtime_total_s"] = time.time() - t0
        stdout_f.close()
        _write_status(status_path, status)
    return status


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["local_only", "fedavg", "fedprox_inv_loss"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default=str(nl.DEFAULT_RUN_ROOT))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--write-logs", dest="write_logs", action="store_true", default=None,
                    help="force notebook logs/CSV/plots (default: only seed 42, like main())")
    ap.add_argument("--no-write-logs", dest="write_logs", action="store_false")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--no-instrument", action="store_true", help="plain native run (no wrappers)")
    ap.add_argument("--ckpt-policy", choices=["full", "hashes"], default="full")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--results-dir", default=None, help="override per-run output dir (smoke/parity tests)")
    a = ap.parse_args(argv)
    st = run_one(a.mode, a.seed, a.run_root, threads=a.threads, skip_control=a.skip_control, write_logs=a.write_logs,
                 skip_plots=a.skip_plots, instrument=not a.no_instrument, ckpt_policy=a.ckpt_policy, force=a.force,
                 results_dir=a.results_dir)
    print(json.dumps({k: st.get(k) for k in ("state", "mode", "seed", "usable_len", "runtime_total_s")}, default=str))


if __name__ == "__main__":
    main()
