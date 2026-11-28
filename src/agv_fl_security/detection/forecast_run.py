"""Change 30 / A2-A3 driver (resumable stages).  ``python -m agv_fl_security.detection.forecast_run <stage> [--force]``.

stages: table | spikes | causal | all
Every stage skips work whose output file already exists unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import native_loader as nl

CELLS = fa.CLEAN_DIR / "forecast_cells_long"
WINS = fa.CLEAN_DIR / "forecast_windows"


def stage_table(force: bool = False) -> None:
    if force or not (CELLS.with_suffix(".parquet")).exists():
        long, win = fa.build_cells()
        fa.save_table(long, CELLS)
        fa.save_table(win, WINS)
    long = pd.read_parquet(str(CELLS) + ".parquet")
    win = pd.read_parquet(str(WINS) + ".parquet")
    chk = pd.concat([fa.check_against_recorded(fa.load_v2_run(m, s)) for m in fa.MODES for s in fa.SEEDS], ignore_index=True)
    fa.save_table(chk, fa.CLEAN_DIR / "forecast_native_recompute_check", parquet=False)
    fa.save_table(fa.summary_table(long), fa.STAT_DIR / "forecast_summary_vs_persistence", parquet=False)
    fa.save_table(fa.knee_table(long, win), fa.STAT_DIR / "forecast_knee_windows", parquet=False)
    fa.save_table(fa.strata_table(long, win), fa.STAT_DIR / "forecast_repair_strata", parquet=False)
    fa.save_table(fa.persistence_zero_audit(long, win), fa.STAT_DIR / "forecast_persistence_zero_audit", parquet=False)


def stage_spikes(force: bool = False) -> None:
    from agv_fl_security.detection import forecast_spikes as fs
    long = pd.read_parquet(str(CELLS) + ".parquet")
    win = pd.read_parquet(str(WINS) + ".parquet")
    sc = fs.Scalers()
    hist = fs.case_history(sc)
    fa.save_table(hist, fa.FC_DIR / "historical_cases_history", parquet=False)
    cls = fs.classify_all(hist, long)
    fa.save_table(cls, fa.FC_DIR / "historical_cases_classification", parquet=False)
    scan = fs.scale_scan(sc)
    fa.save_table(scan, fa.FC_DIR / "scale_exposure_scan", parquet=False)
    flagged, all_nets = fs.flag_spikes(long)
    fa.save_table(all_nets, fa.FC_DIR / "spike_criteria_all_windows", parquet=True)
    fa.save_table(fa.spike_frequency_table(all_nets), fa.STAT_DIR / "forecast_spike_frequency", parquet=False)
    res = fs.analyse_flagged(flagged, long, win, fa.FC_DIR / "spike_cases", ts_by_client=fa.read_timestamps())
    fa.save_table(res, fa.FC_DIR / "spikes_v2", parquet=False)


def stage_causal(force: bool = False) -> None:
    from agv_fl_security.detection import causal_eval as ce
    out = fa.FC_DIR / "causal_cells"
    long = pd.read_parquet(str(CELLS) + ".parquet")
    if force or not out.with_suffix(".parquet").exists():
        ns = nl.load_native(threads=3)
        cfg = nl.make_config(ns, mode="local_only", seed=42)
        model = ce.build_model(ns, cfg)
        r0 = fa.load_v2_run("local_only", 42)
        streams = {c: r0.z["target_raw_window"][:, c - 1, :].reshape(-1) for c in fa.CLIENTS}
        for m in fa.MODES:
            for s in fa.SEEDS:
                r = fa.load_v2_run(m, s)
                for c in fa.CLIENTS:      # the raw stream must be identical in every run
                    assert np.array_equal(r.z["target_raw_window"][:, c - 1, :].reshape(-1), streams[c])
        stats = {c: ce.client_trailing_stats(ns, cfg, streams[c], cache=ce.CAUSAL_DIR / f"trailing_stats_client{c}.npz") for c in fa.CLIENTS}
        parts = []
        for m in fa.MODES:
            for s in fa.SEEDS:
                p = ce.CAUSAL_DIR / f"cells_{m}_seed{s}.parquet"
                if p.exists() and not force:
                    parts.append(pd.read_parquet(p))
                    continue
                t = time.time()
                df = ce.evaluate_run(ns, cfg, model, m, s, stats)
                df.to_parquet(p, index=False)
                parts.append(df)
                print(f"causal {m} seed{s} {time.time() - t:.1f}s", flush=True)
        fa.save_table(pd.concat(parts, ignore_index=True), out)
    cells = pd.read_parquet(str(out) + ".parquet")
    cl = ce.causal_to_long(cells, long)
    fa.save_table(ce.retro_vs_causal_table(cl), fa.STAT_DIR / "forecast_retro_vs_causal", parquet=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["table", "spikes", "causal", "all"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.stage in ("table", "all"):
        stage_table(a.force)
    if a.stage in ("spikes", "all"):
        stage_spikes(a.force)
    if a.stage in ("causal", "all"):
        stage_causal(a.force)


if __name__ == "__main__":
    main()
