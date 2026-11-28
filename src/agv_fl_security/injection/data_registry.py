"""Build the Change 29 data registry (data-registry.json + timestamp_map.parquet) from raw inputs.

Uses the notebook's own loader functions (verbatim namespace) and re-derives every statistic from raw CSVs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agv_fl_security.injection import native_loader as nl


def build(run_root: Path = nl.DEFAULT_RUN_ROOT):
    ns = nl.load_native(run_root=run_root, threads=2)
    cfg = nl.make_config(ns, run_root, mode="local_only", seed=42, results_dir=Path(run_root) / "data_registry" / "_scratch")
    base, varlist = ns._resolve_base_and_varlist(cfg)
    cols = ns.build_col_names(varlist)
    name_lines = [x.strip() for x in open(varlist, encoding="utf-8") if x.strip()]
    skipped = [x for x in name_lines if "[TMP]" in x or "Scanner Warning Zone Active" in x]
    tcol, vcol = cfg.target_col, cfg.voltage_col
    reg = {
        "files": nl.verify_inputs(run_root),
        "var_list_lines": len(name_lines), "var_list_lines_skipped_TMP_or_ScannerWarning": len(skipped),
        "columns_built": len(cols),
        "column_construction": {
            "function": "build_col_names (notebook l.~245)", "first_col": "timestamp",
            "names": "f'{clean(x)}_{i}' with i=enumerate(kept_names,1) (index counts ONLY kept lines)",
            "insert_at_34": [f"unlisted_fh_id_6000_{i}" for i in range(35, 40)],
            "insert_at_174": [f"unlisted_navigation_command_{i}" for i in range(175, 186)],
            "assert_in_load_client": "len(cols) == number of CSV columns of each file",
        },
        "target_col": tcol, "voltage_col": vcol,
        "target_col_index_in_cols": cols.index(tcol), "voltage_col_index_in_cols": cols.index(vcol),
        "target_var_list_line_guess": None,
        "pipeline": ["pd.read_csv(header=None,names=cols)", "to_datetime(errors='coerce') -> dropna(timestamp) -> set_index -> sort_index",
                     "select_dtypes('number')", f"trim first {cfg.trim_head_points} rows (iloc[1000:])",
                     "min_len across clients; usable_len = window_size + floor((min_len-window_size)/step)*step",
                     "truncate each client to usable_len; THEN ffill().bfill().fillna(0.0) (after truncation)",
                     "signals_1d/voltages_1d = plain float64 arrays (timestamp index discarded)"],
    }
    # idx of target in var_list for the reader
    kept = [x for x in name_lines if "[TMP]" not in x and "Scanner Warning Zone Active" not in x]
    reg["target_name_in_var_list"] = [x for x in kept if "Battery value" in x or "battery value" in x.lower()][:3]
    reg["voltage_name_in_var_list"] = [x for x in kept if "oltage" in x][:6]

    per_client = {}
    ts_frames = []
    sig_stats = {}
    for c in (1, 2, 3):
        path = Path(base) / f"out_client{c}.csv"
        raw = pd.read_csv(path, header=None, names=cols)
        n_raw = len(raw)
        ts = pd.to_datetime(raw["timestamp"], errors="coerce")
        n_bad_ts = int(ts.isna().sum())
        raw["timestamp"] = ts
        d = raw.dropna(subset=["timestamp"])
        n_after_dropna = len(d)
        d_sorted = d.set_index("timestamp").sort_index()
        was_sorted = bool(d["timestamp"].is_monotonic_increasing)
        dup_ts = int(d_sorted.index.duplicated().sum())
        num = d_sorted.select_dtypes(include="number")
        trimmed = num.iloc[cfg.trim_head_points:]
        used = trimmed.iloc[:15000]
        # pre-fill NaN counts in used range for target/voltage
        used_raw_tv = used[[tcol, vcol]]
        nan_t, nan_v = int(used_raw_tv[tcol].isna().sum()), int(used_raw_tv[vcol].isna().sum())
        idx = used.index
        dt_s = np.r_[np.nan, np.diff(idx.values).astype("timedelta64[ms]").astype(float) / 1000.0]
        ts_frames.append(pd.DataFrame({"client": c, "idx": np.arange(len(idx)), "timestamp": idx, "dt_s": dt_s}))
        gaps = np.where(dt_s > 2.0)[0]
        filled = used[[tcol, vcol]].ffill().bfill().fillna(0.0)
        t = filled[tcol].to_numpy(float)
        v = filled[vcol].to_numpy(float)
        sig_stats[c] = {"target": t, "voltage": v}
        d_t = np.diff(t)
        # end-of-discharge: first idx where voltage drops sharply / target falls
        v_med = float(np.median(v))
        per_client[str(c)] = {
            "rows_raw": n_raw, "bad_timestamp_rows": n_bad_ts, "rows_after_dropna_ts": n_after_dropna,
            "timestamps_already_sorted": was_sorted, "duplicate_timestamps_after_sort": dup_ts,
            "numeric_columns_after_select": int(num.shape[1]),
            "rows_after_trim_1000": len(trimmed), "rows_used": len(used),
            "first_ts_used": str(idx[0]), "last_ts_used": str(idx[-1]),
            "median_dt_s": float(np.nanmedian(dt_s)), "min_dt_s": float(np.nanmin(dt_s)), "max_dt_s": float(np.nanmax(dt_s)),
            "n_gaps_gt_2s": int(len(gaps)),
            "gaps_gt_2s": [{"idx": int(i), "dt_s": float(dt_s[i]), "prev_ts": str(idx[i - 1]), "ts": str(idx[i])} for i in gaps[:50]],
            "gap_index_note": "a gap at idx i means rows i-1 and i are dt_s apart; windows (600-row blocks) treat them as adjacent",
            "target_nan_in_used_before_fill": nan_t, "voltage_nan_in_used_before_fill": nan_v,
            "target": _stats(t), "voltage": _stats(v),
            "target_unique_values": int(len(np.unique(t))), "target_all_integer": bool(np.all(t == np.round(t))),
            "target_abs_diff_max": float(np.max(np.abs(d_t))), "target_frac_diff_zero": float(np.mean(d_t == 0)),
            "voltage_all_integer": bool(np.all(v == np.round(v))),
        }
    min_len = min(per_client[k]["rows_after_trim_1000"] for k in per_client)
    reg["min_len_after_trim"] = int(min_len)
    reg["usable_len_formula_result"] = int(cfg.window_size + ((min_len - cfg.window_size) // cfg.step_size) * cfg.step_size)
    reg["n_windows"] = reg["usable_len_formula_result"] // cfg.window_size
    reg["truncation_note"] = "after trim, usable_len = min(min_len, 600 + (n_steps-1)*600): inspect reg['usable_len_formula_result']"

    # end-of-discharge on client 2 (embedded step-17 failure window 9600:10200)
    t2, v2 = sig_stats[2]["target"], sig_stats[2]["voltage"]
    eod = {}
    for c in (1, 2, 3):
        t, v = sig_stats[c]["target"], sig_stats[c]["voltage"]
        w_min = [(w, float(t[w * 600:(w + 1) * 600].min()), float(t[w * 600:(w + 1) * 600].max()),
                  float(v[w * 600:(w + 1) * 600].min()), float(v[w * 600:(w + 1) * 600].max())) for w in range(25)]
        eod[str(c)] = {"per_window_target_min_max_voltage_min_max": [dict(zip(("window_id", "t_min", "t_max", "v_min", "v_max"), r)) for r in w_min],
                       "idx_target_min": int(np.argmin(t)), "idx_voltage_min": int(np.argmin(v)),
                       "target_first_idx_le_5": (int(np.argmax(t <= 5)) if np.any(t <= 5) else None),
                       "max_single_step_target_drop": float(np.min(np.diff(t))), "idx_of_max_drop": int(np.argmin(np.diff(t))) + 1,
                       "max_single_step_voltage_drop": float(np.min(np.diff(v))), "idx_of_max_voltage_drop": int(np.argmin(np.diff(v))) + 1}
    reg["per_client"] = per_client
    reg["window_level_ranges"] = eod
    out = Path(run_root) / "data_registry"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(ts_frames, ignore_index=True).to_parquet(out / "timestamp_map.parquet", index=False)
    (Path(run_root) / "protocols").mkdir(exist_ok=True)
    (Path(run_root) / "protocols" / "data-registry.json").write_text(json.dumps(reg, indent=2, default=str, ensure_ascii=False))
    return reg


def _stats(a):
    return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "std": float(a.std()),
            "median": float(np.median(a)), "p01": float(np.quantile(a, 0.01)), "p99": float(np.quantile(a, 0.99))}


if __name__ == "__main__":
    r = build()
    print(json.dumps({k: r[k] for k in ("columns_built", "min_len_after_trim", "usable_len_formula_result", "n_windows")}))
