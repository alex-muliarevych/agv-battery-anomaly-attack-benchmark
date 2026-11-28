"""Aggregate the 9 instrumented (mode, seed) runs and check them against the notebook's own main().

Outputs (under <C30>/native_v2/):
  native_run_matrix.csv         one row per run (status, wall time, hashes, steps, mean OOS metrics incl. R2 and target variance)
  per_window_metrics.parquet    every per-window record of every run (mode, seed columns present)
  main_vs_instrumented_parity.csv   instrumented per_window -> the notebook's OWN aggregation functions, compared column by
                                    column with the CSVs written by the verbatim main() run (max abs diff per column)
  plain_vs_instrumented_bitwise.csv bitwise comparison of the 46 notebook record fields, masks, levels and final states of the
                                    plain (uninstrumented) stream outputs cached by main_verbatim vs the instrumented run
  native_post_processing.json   the numbers main() prints (fl_modes_comparison_summary rows, QSS table) as parsed from CSV
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agv_fl_security.injection.instrument import sd_hash
from agv_fl_security.detection import native_loader as nl

MODES, SEEDS = nl.MODES, nl.SEEDS
MEAN_COLS = [
    ("pers_clean_mse", "pers_clean_mse"), ("pers_all_valid_mse", "pers_all_valid_mse"),
    ("net1_mse", "raw_net_mse"), ("net2_mse", "rep_net_mse"), ("net3_mse", "fedavg_net3_mse"),
    ("net1_all_valid_mse", "raw_all_valid_mse"), ("net2_all_valid_mse", "rep_all_valid_mse"),
    ("net3_all_valid_mse", "fedavg_net3_all_valid_mse"),
    ("net1_transition_mse", "raw_transition_mse"), ("net2_transition_mse", "rep_transition_mse"),
    ("net3_transition_mse", "fedavg_net3_transition_mse"),
    ("net1_r2", "raw_net_r2"), ("net2_r2", "rep_net_r2"), ("net3_r2", "fedavg_net3_r2"),
    ("net1_on_rep_mse", "net1_on_rep_mse"), ("net2_on_raw_mse", "net2_on_raw_mse"),
    ("target_var", "target_var"), ("repaired_points", "repaired_points"),
    ("epochs_net1", "epochs_net1"), ("epochs_net2", "epochs_net2"), ("epochs_net3", "epochs_net3_fedavg"),
]


def run_dirs(c30: Path):
    for m in MODES:
        for s in SEEDS:
            yield m, s, nl.results_dir_for(c30, m, s)


def run_matrix(c30: Path) -> pd.DataFrame:
    rows = []
    for m, s, rd in run_dirs(c30):
        sp = rd / "status.json"
        if not sp.exists():
            rows.append({"mode": m, "seed": s, "status": "MISSING"})
            continue
        st = json.loads(sp.read_text())
        row = {"experiment_id": st.get("experiment_id"), "mode": m, "seed": s, "status": st.get("status"),
               "wall_seconds": st.get("wall_seconds"), "runtime_stream_s": st.get("runtime_stream_s"),
               "runtime_control_s": st.get("runtime_control_s"), "torch_threads": st.get("torch_threads"),
               "start_utc": st.get("start_utc"), "end_utc": st.get("end_utc"), "config_sha256": st.get("config_sha256"),
               "cell_sha256": st.get("cell_sha256"), "notebook_sha256": st.get("notebook_sha256"),
               **{f"sha256_{k}": v for k, v in (st.get("data_sha256") or {}).items()}}
        if st.get("status") == "COMPLETE":
            pw = pd.read_parquet(rd / "per_window.parquet")
            oos = pw[pw["is_prequential_oos"] == True]  # noqa: E712
            row.update({"n_steps": int(pw.fl_step.max()), "n_records": int(len(pw)), "n_oos_records": int(len(oos)),
                        "usable_len": st.get("usable_len")})
            for name, col in MEAN_COLS:
                row[f"oos_mean_{name}"] = float(np.nanmean(oos[col]))
            for c in (1, 2, 3):
                o = oos[oos.client == c]
                for name, col in (("net1_mse", "raw_net_mse"), ("net2_mse", "rep_net_mse"), ("net3_mse", "fedavg_net3_mse"),
                                  ("net1_r2", "raw_net_r2"), ("net2_r2", "rep_net_r2"), ("net3_r2", "fedavg_net3_r2")):
                    row[f"oos_mean_c{c}_{name}"] = float(np.nanmean(o[col]))
                row[f"oos_mean_c{c}_target_var"] = float(np.nanmean(o["target_var"]))
            sc = rd / "smoke_checks.json"
            row["smoke_checks_ALL_OK"] = json.loads(sc.read_text())["ALL_OK"] if sc.exists() else None
        rows.append(row)
    return pd.DataFrame(rows)


def all_per_window(c30: Path) -> pd.DataFrame:
    frames = []
    for m, s, rd in run_dirs(c30):
        p = rd / "per_window.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df.insert(0, "mode", m)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _cmp_frames(name: str, ours: pd.DataFrame, theirs: pd.DataFrame, key_cols: List[str] = None) -> List[Dict]:
    out = []
    if key_cols:
        ours = ours.sort_values(key_cols).reset_index(drop=True)
        theirs = theirs.sort_values(key_cols).reset_index(drop=True)
    shape_ok = ours.shape == theirs.shape
    cols = [c for c in theirs.columns if c in ours.columns]
    for c in theirs.columns:
        if c not in ours.columns:
            out.append({"table": name, "column": c, "kind": "missing_in_instrumented", "n_rows": len(theirs),
                        "max_abs_diff": np.nan, "max_rel_diff": np.nan, "n_mismatch": len(theirs), "shape_equal": shape_ok})
    for c in cols:
        a, b = ours[c], theirs[c]
        if len(a) != len(b):
            out.append({"table": name, "column": c, "kind": "length_mismatch", "n_rows": len(b), "max_abs_diff": np.nan,
                        "max_rel_diff": np.nan, "n_mismatch": abs(len(a) - len(b)), "shape_equal": shape_ok})
            continue
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.where(both_nan, 0.0, np.abs(x - y))
            rel = np.where(both_nan, 0.0, d / np.maximum(np.abs(y), 1e-12))
            out.append({"table": name, "column": c, "kind": "numeric", "n_rows": len(b), "max_abs_diff": float(np.nanmax(d)),
                        "max_rel_diff": float(np.nanmax(rel)), "n_mismatch": int((d > 0).sum()), "shape_equal": shape_ok})
        else:
            mism = int((a.astype(str).to_numpy() != b.astype(str).to_numpy()).sum())
            out.append({"table": name, "column": c, "kind": "string/bool", "n_rows": len(b), "max_abs_diff": np.nan,
                        "max_rel_diff": np.nan, "n_mismatch": mism, "shape_equal": shape_ok})
    return out


def parity_vs_main(c30: Path, ns) -> pd.DataFrame:
    """Recompute main()'s tables from the instrumented runs with the notebook's own functions; compare with main()'s CSVs."""
    res_dir = c30 / "native_v2" / "main_verbatim" / "sandbox" / "DATA" / "Results"
    cfg = ns.Config()
    pw_all = all_per_window(c30)
    rows: List[Dict] = []
    oos_frames, hi_frames, wil_frames, ctrl_frames, counts_rows = [], [], [], [], []
    for m in MODES:
        mode_recs = []
        for s in SEEDS:
            rd = nl.results_dir_for(c30, m, s)
            df = pd.read_parquet(rd / "per_window.parquet")
            mode_recs.extend(df.to_dict("records"))
            w = pd.read_csv(rd / "wilcoxon.csv")
            wil_frames.append(w)
            ctrl_frames.append(pd.read_csv(rd / "control_validation.csv"))
        lstm_df = pd.DataFrame(mode_recs)
        oos_frames.append(lstm_df[lstm_df["is_prequential_oos"] == True])  # noqa: E712
        hi = ns.summarize_high_anomaly_oos(mode_recs, mode=m)
        if not hi.empty:
            hi_frames.append(hi)
        counts = json.loads((nl.results_dir_for(c30, m, SEEDS[0]) / "stream_counts.json").read_text())
        for c_idx, m_dict in counts.items():
            counts_rows.append({"fl_mode": m, "client": f"Client {int(c_idx) + 1}", **m_dict})
    w_cat = pd.concat(wil_frames, ignore_index=True)
    w_ms = ns.summarize_multiseed_wilcoxon(w_cat)
    ctrl_cat = pd.concat(ctrl_frames, ignore_index=True)
    ctrl_sum = ns.summarize_control_methods(ctrl_cat)
    n_total = int(json.loads((nl.results_dir_for(c30, MODES[0], SEEDS[0]) / "status.json").read_text())["usable_len"])
    eff = ns.build_methods_effectiveness_matrix(ctrl_sum, counts_rows, n_total)
    kept, qss = ns.filter_methods_mathematically(eff, cfg)
    excl = ns.build_excluded_methods_report(cfg, qss)
    fl_comp = ns.build_fl_modes_comparison_summary(oos_frames, hi_frames, w_ms)

    def rd_csv(name):
        return pd.read_csv(res_dir / name)

    # Tables written by main() as CSV round-trip through to_csv; round-trip ours the same way before comparing.
    def rt(df):
        import io
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return pd.read_csv(buf)

    rows += _cmp_frames("fl_modes_comparison_summary.csv", rt(fl_comp), rd_csv("fl_modes_comparison_summary.csv"))
    rows += _cmp_frames("methods_effectiveness_matrix.csv", rt(eff), rd_csv("methods_effectiveness_matrix.csv"))
    rows += _cmp_frames("excluded_noisy_methods_report.csv", rt(excl), rd_csv("excluded_noisy_methods_report.csv"))
    rows += _cmp_frames("control_methods_summary.csv", rt(ctrl_sum), rd_csv("control_methods_summary.csv"))
    rows += _cmp_frames("control_anomalies_validation.csv", rt(ctrl_cat), rd_csv("control_anomalies_validation.csv"))
    rows += _cmp_frames("wilcoxon_stats_summary.csv", rt(w_cat), rd_csv("wilcoxon_stats_summary.csv"))
    # step log: main() writes the three primary-seed logs into one CSV in mode order; ours are one file per mode
    ours_log = pd.concat([pd.read_csv(nl.results_dir_for(c30, m, SEEDS[0]) / "native_outputs" / "fl_anomalies_step_log.csv")
                          for m in MODES], ignore_index=True)
    rows += _cmp_frames("fl_anomalies_step_log.csv", ours_log, rd_csv("fl_anomalies_step_log.csv"))
    out = pd.DataFrame(rows)
    json.dump({"fl_modes_comparison_summary": fl_comp.to_dict("records"), "qss_table": qss.to_dict("records"),
               "kept_by_qss": kept, "methods_effectiveness_matrix": eff.to_dict("records")},
              open(c30 / "native_v2" / "native_post_processing.json", "w"), indent=1, default=str)
    return out


def plain_vs_instrumented(c30: Path) -> pd.DataFrame:
    """Bitwise: plain stream outputs cached by main_verbatim vs the instrumented run of the same (mode, seed)."""
    cache = c30 / "native_v2" / "main_verbatim" / "cache"
    rows = []
    for m, s, rd in run_dirs(c30):
        d = pickle.loads((cache / f"{m}_seed{s}.stream.pkl").read_bytes())
        masks, levels, thr, rep_sigs, recs, ckpts, f_raw, f_rep = d["outputs"]
        pw = pd.read_parquet(rd / "per_window.parquet")
        row = {"mode": m, "seed": s, "n_records_plain": len(recs), "n_records_instrumented": len(pw)}
        nmis, nfields, maxd = 0, 0, 0.0
        for i, r in enumerate(recs):
            for k, v in r.items():
                nfields += 1
                w = pw.iloc[i][k]
                if isinstance(v, (float, np.floating)):
                    same = (float(v) == float(w)) or (np.isnan(v) and np.isnan(float(w)))
                    if not np.isnan(v) and not np.isnan(float(w)):
                        maxd = max(maxd, abs(float(v) - float(w)))
                else:
                    same = bool(v == w)
                nmis += int(not same)
        row.update({"n_fields_compared": nfields, "n_field_mismatch": nmis, "max_abs_numeric_diff": maxd})
        pm = {p.stem: np.load(p) for p in (rd / "per_method").glob("*.npz")}
        mism_mask = mism_level = 0
        for c in masks:
            for name, arr in masks[c].items():
                key = __import__("re").sub(r"[^\w]+", "_", name.lower()).strip("_")
                mism_mask += int(not np.array_equal(arr, pm[key]["final_mask_stitched"][c]))
                mism_level += int(not np.array_equal(levels[c][name], pm[key]["final_level_stitched"][c]))
        row.update({"n_mask_arrays_mismatch": mism_mask, "n_level_arrays_mismatch": mism_level})
        sp = pd.read_parquet(rd / "stitched_signals.parquet")
        row["n_repaired_signal_mismatch"] = int(sum(not np.array_equal(rep_sigs[c], sp[f"client{c + 1}_repaired_stitched"].to_numpy())
                                                    for c in range(len(rep_sigs))))
        import torch
        ck = torch.load(rd / "checkpoints.pt", weights_only=True)
        hashes = set(ck["states"])
        row["n_final_state_not_in_instrumented"] = int(sum(sd_hash(sd) not in hashes for sd in f_raw + f_rep))
        n_ck = 0
        for c, cmap in enumerate(ckpts):
            for _, (rsd, psd) in cmap.items():
                n_ck += int(sd_hash(rsd) not in hashes) + int(sd_hash(psd) not in hashes)
        row["n_notebook_ckpt_not_in_instrumented"] = n_ck
        cd = pickle.loads((cache / f"{m}_seed{s}.ctrl.pkl").read_bytes())["df"]
        ci = pd.read_csv(rd / "control_validation.csv")
        cd2 = cd.copy()
        cd2.insert(0, "fl_mode", m)
        row["control_df_equal"] = bool(np.allclose(cd2.select_dtypes("number").to_numpy(float), ci.select_dtypes("number").to_numpy(float),
                                                   rtol=0, atol=1e-12, equal_nan=True))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(nl.DEFAULT_C30_ROOT))
    a = ap.parse_args(argv)
    c30 = Path(a.run_root)
    out = c30 / "native_v2"
    mat = run_matrix(c30)
    mat.to_csv(out / "native_run_matrix.csv", index=False)
    pw = all_per_window(c30)
    pw.to_parquet(out / "per_window_metrics.parquet", index=False)
    print(mat[["mode", "seed", "status", "wall_seconds", "n_steps"]].to_string(index=False))
    if (out / "main_verbatim" / "sandbox" / "DATA" / "Results" / "fl_modes_comparison_summary.csv").exists():
        ns = nl.load_native(c30, threads=3, module_name="olena_nb_v2_summary")
        try:
            par = parity_vs_main(c30, ns)
        finally:
            nl.unload(ns.__name__)
        par.to_csv(out / "main_vs_instrumented_parity.csv", index=False)
        pb = plain_vs_instrumented(c30)
        pb.to_csv(out / "plain_vs_instrumented_bitwise.csv", index=False)
        num = par[par.kind == "numeric"]
        print("parity: n columns", len(par), "| numeric max abs diff", float(num.max_abs_diff.max()),
              "| columns with mismatches", int((par.n_mismatch > 0).sum()))
        print(pb.to_string(index=False))


if __name__ == "__main__":
    main()
