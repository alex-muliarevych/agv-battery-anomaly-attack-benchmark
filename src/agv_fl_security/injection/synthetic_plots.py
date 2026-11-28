"""Synthetic-benchmark visualisation (Change 29, phase 2): data regeneration + verification, figures, manifests.

NOTHING is invented here: every plotted array is (a) read from stored outputs of the synthetic stage or (b) regenerated
deterministically through the SAME code path that produced the stored results and VERIFIED against them
(``audits/synthetic_plot_regen_check.csv``, ``audits/fl_prediction_capture_check.csv``).

Data stages (CLI)::

    python -m agv_fl_security.injection.synthetic_plots regen   [--only sid ...]   # per-row detector data + repairs + check
    python -m agv_fl_security.injection.synthetic_plots capture --key K --mode M --seed 42   # FL run with prediction capture
    python -m agv_fl_security.injection.synthetic_plots capture-batch [--workers 5]
    python -m agv_fl_security.injection.synthetic_plots figures [--only groups] [--workers 6]
    python -m agv_fl_security.injection.synthetic_plots gallery

Palette (shared with ``plots.py``): raw/corrupted blue, detections red, score orange, threshold black,
repaired green, synthetic TRUTH purple, clean reference grey.
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv):
    n = 3
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(_THREADS))
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import textwrap  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from agv_fl_security.injection import gallery as gl  # noqa: E402
from agv_fl_security.injection import plots as pl  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.injection.native_loader import DEFAULT_RUN_ROOT  # noqa: E402

RUN = DEFAULT_RUN_ROOT
WIN = syn.WINDOW
N_WIN = syn.N_WINDOWS
TEST_WINDOWS = syn.TEST_WINDOWS
C = pl.C
SHORTLIST = ["Robust Dyn-Dur", "NMS", "Local-Vol Corridor Consensus", "Median / MAD", "Quantile Thresholding", "AR",
             "Isolation Forest"]
FAMILY_KEYS = [s.key for s in syn.SPECS]
FL_FAMILIES = ("spike_a8", "stuck_300", "dropout_0", "noise_sd2", "drift_p4")
FL_MODES_CAPTURE = ("local_only", "fedavg")
UPDATE_ATTACKS = ("signflip", "scaling", "inradius_bias")
EXCHANGE = ("fedavg", "fedprox_inv_loss")
GROUP_LABEL_UK = {"G1": "G1 чесна несправність датчика", "G2": "G2 атака на дані датчика",
                  "G3": "G3 атака на оновлення моделі", "knee": "контроль: природний злам розряду"}
FAMILY_UK = {
    "spike": "поодинокі викиди", "step": "ступінь (зсув рівня)", "stuck": "залипання", "dropout": "випадіння в 0",
    "missing": "пропуски (NaN → ffill)", "noise": "шум", "osc": "осциляція", "offset": "постійний зсув",
    "drift": "повільний дрейф", "replay": "повтор старого сегмента", "voltspike": "викиди каналу напруги",
}
PURPLE = C["truth"]
GREY = "#9a9a9a"


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


SHORT_SLUGS = [slug(m) for m in SHORTLIST]
SLUG_TO_NAME = {slug(m): m for m in SHORTLIST}


def rel(run: Path, p: Path) -> str:
    return Path(p).resolve().relative_to(Path(run).resolve()).as_posix()


def test_scenarios(run: Path = RUN) -> List[str]:
    idx = pd.read_csv(Path(run) / "synthetic_overlays" / "index.csv")
    return list(idx[idx["set"] == "test"].scenario_id)


def synth_dir(run: Path, sid: str) -> Path:
    return Path(run) / "figure_data" / "synthetic" / sid


# =============================================================================================== TASK 1: regen
CHECK_COLS = ["n_eff", "tp", "fp", "fn", "tn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events",
              "n_pred_events_true", "delay_sum", "n_delay", "n_flag_total", "n_untouched", "n_flag_untouched",
              "n_flag_untouched_clean_twin", "tp_clean_twin", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin"]
REPAIR_CHECK_COLS = ["n_masked", "n_eff", "mae_on_corrupted", "rmse_on_corrupted", "mae_before_on_corrupted", "sse_on_corrupted",
                     "n_on_corrupted", "mae_on_untouched", "sse_on_untouched", "n_on_untouched", "n_changed", "n_false_repair",
                     "n_damaging", "n_damaging_on_corrupted", "n_jump_gt2_after", "n_jump_gt2_clean", "n_jump_gt2_corrupted"]


def _repair_row_metrics(rep: np.ndarray, nrep: int, cor: np.ndarray, clean: np.ndarray, eff: np.ndarray, seq_len: int) -> Dict[str, float]:
    """Same formulas as ``screen.scenario_rows`` (re-implemented so that the equality check is a real cross-check)."""
    valid = np.arange(WIN) >= seq_len
    on = eff & valid
    off = (~eff) & valid
    e0 = cor - clean
    err = rep - clean
    changed = rep != cor
    return {
        "n_masked": int(nrep), "n_eff": int(eff.sum()),
        "mae_on_corrupted": float(np.abs(err[on]).mean()) if on.any() else float("nan"),
        "rmse_on_corrupted": float(np.sqrt((err[on] ** 2).mean())) if on.any() else float("nan"),
        "mae_before_on_corrupted": float(np.abs(e0[on]).mean()) if on.any() else float("nan"),
        "sse_on_corrupted": float((err[on] ** 2).sum()), "n_on_corrupted": int(on.sum()),
        "mae_on_untouched": float(np.abs(err[off]).mean()), "sse_on_untouched": float((err[off] ** 2).sum()),
        "n_on_untouched": int(off.sum()), "n_changed": int(changed.sum()), "n_false_repair": int((changed & ~eff).sum()),
        "n_damaging": int((np.abs(err) > np.abs(e0))[valid].sum()),
        "n_damaging_on_corrupted": int(((np.abs(err) > np.abs(e0)) & on).sum()),
        "n_jump_gt2_after": int((np.abs(np.diff(rep)) > 2).sum()), "n_jump_gt2_clean": int((np.abs(np.diff(clean)) > 2).sum()),
        "n_jump_gt2_corrupted": int((np.abs(np.diff(cor)) > 2).sum()),
    }


def regen(run: Path = RUN, only: Optional[List[str]] = None, threads: int = 3) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Regenerate per-row detector data (all 13 detectors verified, 7 shortlisted written) + repair arrays for TEST scenarios."""
    from agv_fl_security.injection import instrument as ins
    from agv_fl_security.injection import screen as sc

    run = Path(run)
    t0 = time.time()
    eng = sc.Engine(run, threads)
    eng.replay_clean()
    rec = ins.Recorder(eng.ns)            # only used for its per_index_thresholds() helper (nothing is patched)
    stored_det = pd.read_csv(run / "sensor_fault_results" / "test_detection_perwindow.csv")
    stored_rep = pd.read_csv(run / "sensor_fault_results" / "test_repair_perwindow.csv")
    shortlist = json.loads((run / "sensor_fault_results" / "shortlist.json").read_text())["shortlist"]
    assert shortlist == SHORTLIST, shortlist
    sids = [s for s in test_scenarios(run) if not only or s in only]
    check_rows: List[Dict[str, Any]] = []
    repair_check: List[Dict[str, Any]] = []
    seq = eng.cfg.lstm_seq_len
    print(f"[regen] engine ready {time.time() - t0:.1f}s; {len(sids)} scenarios")
    for sid in sids:
        ts = time.time()
        ov = syn.load_overlay(run, sid)
        meta = ov["meta"]
        c1 = meta["client"]
        c = c1 - 1
        wins = sorted(meta["windows"])
        tgt, vol = ov["target"], ov["voltage"]
        st = eng.initial_state()
        outs: Dict[int, Dict[str, Any]] = {}
        thr_by_w: Dict[int, Dict[str, Any]] = {}
        for w in range(1, N_WIN + 1):
            lo = (w - 1) * WIN
            win, vwin = tgt[lo:lo + WIN], vol[lo:lo + WIN]
            st_in = st
            out, st = eng.step(c, w, win, vwin, st_in)
            outs[w] = out
            thr, checks = rec.per_index_thresholds(out["det_map"], win, out["pre_err"], eng.cfg, st_in.cal, st_in.rm,
                                                   st_in.aci, vwin)
            thr_by_w[w] = {"thr": thr, "checks": checks}
            if w < wins[0]:   # carried state sanity: windows before the first injection reproduce the clean replay
                for m in eng.active:
                    assert np.array_equal(out["det_map"][m][1] > 0, eng.clean_cache[(c, w)]["det_map"][m][1] > 0), (sid, w, m)
        d = synth_dir(run, sid)
        d.mkdir(parents=True, exist_ok=True)
        base = pd.DataFrame({
            "idx": np.arange(syn.N_ROWS), "window_id": np.arange(syn.N_ROWS) // WIN + 1,
            "injected_window": np.isin(np.arange(syn.N_ROWS) // WIN + 1, wins),
            "corrupted": tgt, "clean": ov["clean_target"], "voltage": vol, "voltage_clean": ov["clean_voltage"],
            "mask_eff": ov["mask_effective"], "mask_nominal": ov["mask_nominal"],
            "mask_voltage_eff": ov["mask_voltage_effective"],
        })
        for m in eng.active:
            sl = slug(m)
            keep_file = m in SHORTLIST
            cols = {k: [] for k in ("level", "score", "thr_level", "thr_aux", "thr_scalar", "flag_clean_twin", "level_clean_twin")}
            for w in range(1, N_WIN + 1):
                o = outs[w]["det_map"][m]
                cl = eng.clean_cache[(c, w)]["det_map"][m]
                cols["level"].append(np.asarray(o[0], float))
                cols["score"].append(np.asarray(o[1], float))
                t = thr_by_w[w]["thr"][m]
                cols["thr_level"].append(t["thr_level_idx"])
                cols["thr_aux"].append(t["thr_aux_idx"] if t["thr_aux_idx"] is not None else np.full(WIN, np.nan))
                cols["thr_scalar"].append(np.full(WIN, float(o[2])))
                cols["flag_clean_twin"].append(np.asarray(cl[1]) > 0)
                cols["level_clean_twin"].append(np.asarray(cl[0], float))
            cat = {k: np.concatenate(v) for k, v in cols.items()}
            flag = cat["score"] > 0
            # ---- verification against the stored per-window detection counts (ALL 13 detectors, injected windows)
            for w in wins:
                lo = (w - 1) * WIN
                sl_ = slice(lo, lo + WIN)
                eff = ov["mask_effective"][sl_]
                row = sc.window_metrics(flag[sl_], eff, cat["level"][sl_], cat["flag_clean_twin"][sl_])
                row["n_flag_clean_twin_window"] = int(cat["flag_clean_twin"][sl_].sum())
                row["flag_changed_vs_clean_twin"] = int((flag[sl_] != cat["flag_clean_twin"][sl_]).sum())
                s = stored_det[(stored_det.scenario_id == sid) & (stored_det.window == w) & (stored_det.method == m)]
                assert len(s) == 1, (sid, w, m, len(s))
                s = s.iloc[0]
                diffs = {k: abs(float(row[k]) - float(s[k])) for k in CHECK_COLS}
                check_rows.append({"scenario_id": sid, "window": w, "method": m, "tp_regen": row["tp"], "fp_regen": row["fp"],
                                   "fn_regen": row["fn"], "tp_stored": int(s.tp), "fp_stored": int(s.fp), "fn_stored": int(s.fn),
                                   "tp_fp_fn_equal": bool(row["tp"] == s.tp and row["fp"] == s.fp and row["fn"] == s.fn),
                                   "all_columns_equal": bool(max(diffs.values()) == 0.0), "max_abs_diff": max(diffs.values()),
                                   "n_flag_regen": row["n_flag_total"], "n_flag_stored": int(s.n_flag_total),
                                   "threshold_check": thr_by_w[w]["checks"].get(m, None)})
            if keep_file:
                df = base.copy()
                for k, v in cat.items():
                    df[k] = v
                df["flag"] = flag
                df.to_parquet(d / f"{sl}.parquet", index=False)
        # ---- repair arrays (native Consensus-mask repair, capped; oracle truth-mask repair capped / uncapped)
        rep_rows = []
        for w in wins:
            lo = (w - 1) * WIN
            sl_ = slice(lo, lo + WIN)
            out = outs[w]
            cor, clean, eff = tgt[sl_], ov["clean_target"][sl_], ov["mask_effective"][sl_]
            nat, nn = eng.repair(cor, out)
            sev_or = np.abs(cor - clean)
            if eff.any():
                orc, no_ = eng.repair(cor, out, mask_override=eff.copy(), severity=sev_or)
                orn, nn_ = eng.repair(cor, out, mask_override=eff.copy(), severity=sev_or, cap=False)
            else:
                orc, no_, orn, nn_ = cor.copy(), 0, cor.copy(), 0
            _, src_sc, _ = out["det_map"][eng.cfg.repair_method_source]
            nat_mask = np.asarray(eng.ns._cap_repair_mask(src_sc > 0.0, src_sc, eng.cfg.max_repair_ratio), dtype=bool)
            orc_mask = (np.asarray(eng.ns._cap_repair_mask(eff.copy(), sev_or, eng.cfg.max_repair_ratio), dtype=bool)
                        if eff.any() else np.zeros(WIN, bool))
            rep_rows.append(pd.DataFrame({
                "idx": np.arange(lo, lo + WIN), "window_id": w, "corrupted": cor, "clean": clean, "mask_eff": eff,
                "native_repaired": nat, "native_mask_src": src_sc > 0.0, "native_mask_capped": nat_mask,
                "oracle_repaired_capped": orc, "oracle_mask_capped": orc_mask, "oracle_repaired_uncapped": orn,
                "lstm_pred": np.asarray(out["pre_pred"], float)}))
            for vname, (rr, nr) in {"native": (nat, nn), "oracle_capped": (orc, no_), "oracle_uncapped": (orn, nn_)}.items():
                mine = _repair_row_metrics(rr, nr, cor, clean, eff, seq)
                s = stored_rep[(stored_rep.scenario_id == sid) & (stored_rep.window == w) & (stored_rep.variant == vname)]
                assert len(s) == 1, (sid, w, vname)
                s = s.iloc[0]
                diffs = {k: (0.0 if (np.isnan(mine[k]) and np.isnan(s[k])) else abs(float(mine[k]) - float(s[k])))
                         for k in REPAIR_CHECK_COLS}
                int_cols = [k for k in REPAIR_CHECK_COLS if k.startswith("n_")]
                flt_cols = [k for k in REPAIR_CHECK_COLS if not k.startswith("n_")]
                int_eq = all(diffs[k] == 0.0 for k in int_cols)
                # float metrics: numpy's SIMD reductions may differ by 1 ulp with memory alignment -> tolerance 1e-12
                flt_eq = all(diffs[k] <= 1e-12 * (1.0 + abs(float(s[k])) if np.isfinite(float(s[k])) else 1.0) for k in flt_cols)
                repair_check.append({"scenario_id": sid, "window": w, "variant": vname,
                                     "n_masked_regen": mine["n_masked"], "n_masked_stored": int(s.n_masked),
                                     "n_changed_regen": mine["n_changed"], "n_changed_stored": int(s.n_changed),
                                     "integer_columns_exactly_equal": bool(int_eq),
                                     "float_columns_equal_tol1e-12": bool(flt_eq),
                                     "all_columns_equal": bool(int_eq and flt_eq),
                                     "max_abs_diff_float": max(diffs[k] for k in flt_cols),
                                     "max_abs_diff_int": max(diffs[k] for k in int_cols)})
        pd.concat(rep_rows, ignore_index=True).to_parquet(d / "repair.parquet", index=False)
        print(f"[regen] {sid} {time.time() - ts:.1f}s")
    chk = pd.DataFrame(check_rows)
    rchk = pd.DataFrame(repair_check)
    return chk, rchk


def write_regen_check(chk: pd.DataFrame, rchk: pd.DataFrame, run: Path = RUN) -> None:
    out = Path(run) / "audits"
    out.mkdir(exist_ok=True)
    chk.to_csv(out / "synthetic_plot_regen_check.csv", index=False)
    rchk.to_csv(out / "synthetic_plot_regen_repair_check.csv", index=False)
    print(f"[regen-check] detection rows {len(chk)}: tp/fp/fn equal {int(chk.tp_fp_fn_equal.sum())}/{len(chk)}, "
          f"all columns equal {int(chk.all_columns_equal.sum())}/{len(chk)}; repair rows {len(rchk)}: "
          f"all columns equal {int(rchk.all_columns_equal.sum())}/{len(rchk)}")


# ======================================================================================= TASK 1b: FL capture
def capture_dir(run: Path, key: str, mode: str, seed: int) -> Path:
    return Path(run) / "sensor_fault_results" / "fl_impact_predictions" / syn.scenario_id(key, "test", 1) / mode / f"seed{seed}"


def capture_one(key: str, mode: str, seed: int = 42, threads: int = 3, force: bool = False) -> Dict[str, Any]:
    """Re-run the native pipeline (same code path as attack_runner.run_one kind=fl) with the pass-through recorder and keep the
    per-row predictions; verify per-window MSEs bit-identical to the stored FL-impact per_window.parquet."""
    from agv_fl_security.injection import attack_runner as ar
    from agv_fl_security.injection import instrument as ins
    from agv_fl_security.injection import native_loader as nl

    run = RUN
    out_dir = capture_dir(run, key, mode, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "capture_check.json"
    if done.exists() and not force and json.loads(done.read_text()).get("state") == "COMPLETE":
        print(f"[skip] {key} {mode} seed{seed}")
        return json.loads(done.read_text())
    ref = syn.load_clean_reference(run, threads=threads)
    sigs = [ref["signals"][c].copy() for c in range(3)]
    vols = [ref["voltages"][c].copy() for c in range(3)]
    sid = syn.scenario_id(key, "test", 1)
    ov = syn.load_overlay(run, sid)
    sigs[0], vols[0] = ov["target"].copy(), ov["voltage"].copy()
    eff0 = ov["mask_effective"]
    ns = nl.load_native(run_root=run, threads=threads)
    cfg = nl.make_config(ns, run, results_dir=out_dir / "native_outputs", seed=seed, run_control_validation=False)
    rec = ins.install(ns)
    t0 = time.time()
    outputs = ns.run_streaming_fl_and_detection(sigs, voltage_signals=vols, mode=mode, cfg=cfg, txt_log_file=None,
                                                csv_writer=None, write_logs=False)
    (_masks, _levels, _thr, rep_signals, lstm_recs, _ckpts, _fr, _fp) = outputs
    active = ns.get_active_methods(cfg)
    pw = ar.build_per_window(rec, lstm_recs, ref["signals"], {0: eff0}, active)
    stored = pd.read_parquet(ar.fl_dir(key, mode, seed) / "per_window.parquet")
    steps = sorted({s for (s, _c) in rec.client_recs})
    ncl = 3

    def stack(fn):
        return np.stack([np.stack([fn(rec.client_recs[(s, c)]) for c in range(ncl)]) for s in steps])
    np.savez_compressed(out_dir / "predictions.npz", win=stack(lambda r: r["win"]),
                        rep_win=stack(lambda r: r["repair"]["rep_win"]),
                        pred_raw=stack(lambda r: r["masked_evals"][0]["pred"]),
                        pred_rep=stack(lambda r: r["masked_evals"][1]["pred"]),
                        capped_mask=stack(lambda r: r["repair"]["capped_mask"]),
                        src_mask=stack(lambda r: r["repair"]["src_mask"]),
                        consensus_flag=stack(lambda r: r["methods"]["Local-Vol Corridor Consensus"]["score"] > 0),
                        steps=np.array(steps))
    # ---- verification: bit-identical per-window metrics
    cols = [c for c in stored.columns if stored[c].dtype.kind in "fiub" and c in pw.columns]
    m = stored.merge(pw, on=["fl_step", "client"], suffixes=("_stored", "_new"))
    diffs = {}
    for c in cols:
        if c in ("fl_step", "client"):
            continue
        a, b = m[c + "_stored"].to_numpy(float), m[c + "_new"].to_numpy(float)
        diffs[c] = float(np.nanmax(np.abs(a - b))) if len(a) else float("nan")
        diffs[c] = 0.0 if np.array_equal(a, b, equal_nan=True) else diffs[c]
    identical = all(v == 0.0 for v in diffs.values())
    res = {"state": "COMPLETE", "key": key, "mode": mode, "seed": seed, "n_rows_stored": int(len(stored)), "n_rows_new": int(len(pw)),
           "n_columns_compared": len(diffs), "bit_identical": bool(identical),
           "max_abs_diff_by_column": {k: v for k, v in diffs.items() if v != 0.0}, "runtime_s": time.time() - t0,
           "mse_raw_all_identical": bool(np.array_equal(m["mse_raw_all_stored"], m["mse_raw_all_new"])),
           "mse_rep_all_identical": bool(np.array_equal(m["mse_rep_all_stored"], m["mse_rep_all_new"])),
           "native_raw_net_mse_identical": bool(np.array_equal(m["native_raw_net_mse_stored"], m["native_raw_net_mse_new"])),
           "native_rep_net_mse_identical": bool(np.array_equal(m["native_rep_net_mse_stored"], m["native_rep_net_mse_new"]))}
    done.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("key", "mode", "bit_identical", "runtime_s")}))
    return res


def capture_batch(workers: int = 5, threads: int = 3, budget_s: float = 540) -> None:
    jobs = [(k, m) for k in FL_FAMILIES for m in FL_MODES_CAPTURE
            if not (capture_dir(RUN, k, m, 42) / "capture_check.json").exists()]
    print(f"[capture-batch] {len(jobs)} runs pending")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    t0 = time.time()
    running: List[Tuple[subprocess.Popen, Tuple[str, str]]] = []
    queue = list(jobs)
    while queue or running:
        running = [(p, j) for (p, j) in running if p.poll() is None]
        while queue and len(running) < workers and time.time() - t0 < budget_s:
            k, m = queue.pop(0)
            d = capture_dir(RUN, k, m, 42)
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "capture.log", "w")
            cmd = [sys.executable, "-m", "agv_fl_security.injection.synthetic_plots", "capture", "--key", k, "--mode", m,
                   "--seed", "42", "--threads", str(threads)]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), (k, m)))
            print(f"[capture-batch] start {k} {m} t={time.time() - t0:.0f}s")
        if not queue and not running:
            break
        if time.time() - t0 >= budget_s and not running:
            break
        time.sleep(2.0)
    print(f"[capture-batch] finished in {time.time() - t0:.0f}s; not started: {len(queue)}")


def write_capture_check(run: Path = RUN) -> pd.DataFrame:
    rows = []
    for k in FL_FAMILIES:
        for m in FL_MODES_CAPTURE:
            f = capture_dir(run, k, m, 42) / "capture_check.json"
            if not f.exists():
                rows.append({"key": k, "mode": m, "seed": 42, "state": "NOT RUN"})
                continue
            r = json.loads(f.read_text())
            rows.append({"key": k, "mode": m, "seed": 42, "state": r["state"], "bit_identical": r["bit_identical"],
                         "n_columns_compared": r["n_columns_compared"], "mse_raw_all_identical": r["mse_raw_all_identical"],
                         "mse_rep_all_identical": r["mse_rep_all_identical"],
                         "native_raw_net_mse_identical": r["native_raw_net_mse_identical"],
                         "native_rep_net_mse_identical": r["native_rep_net_mse_identical"],
                         "max_abs_diff_by_column": json.dumps(r["max_abs_diff_by_column"]), "runtime_s": r["runtime_s"]})
    df = pd.DataFrame(rows)
    (Path(run) / "audits").mkdir(exist_ok=True)
    df.to_csv(Path(run) / "audits" / "fl_prediction_capture_check.csv", index=False)
    return df


# ================================================================================ plotting primitives
def partition(flag: np.ndarray, eff: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TP / FP / FN row masks of a detector flag against the (evaluation-only) EFFECTIVE truth mask.

    TP = flag & truth, FP = flag & ~truth, FN = ~flag & truth; the three are disjoint and TP|FN == truth, TP|FP == flag."""
    flag, eff = np.asarray(flag, bool), np.asarray(eff, bool)
    return flag & eff, flag & ~eff, ~flag & eff


def thr_kind(mslug: str, thr: np.ndarray, wid: np.ndarray) -> str:
    if mslug == "isolation_forest":
        return "label_based"
    per_win = pd.Series(thr).groupby(wid).nunique().max()
    if per_win and per_win > 1:
        return "per_index"
    return "per_window" if np.ptp(thr) > 1e-12 else "constant"


def load_synth(run: Path, sid: str, mslug: str) -> pd.DataFrame:
    return pd.read_parquet(synth_dir(run, sid) / f"{mslug}.parquet")


def pooled_stats(df: pd.DataFrame, wins: Sequence[int]) -> Dict[str, Any]:
    """Pool the per-window counts (same ``screen.window_metrics`` code that produced the stored tables) over `wins`."""
    from agv_fl_security.injection import screen as sc

    rows = []
    for w in wins:
        d = df[df.window_id == w]
        rows.append(sc.window_metrics(d["flag"].to_numpy(bool), d["mask_eff"].to_numpy(bool), d["level"].to_numpy(float),
                                      d["flag_clean_twin"].to_numpy(bool)))
    t = pd.DataFrame(rows).sum(numeric_only=True)
    tp, fp, fn = int(t.tp), int(t.fp), int(t.fn)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1p = sc.f1(0.0 if np.isnan(p) else p, 0.0 if np.isnan(r) else r) if tp + fn else float("nan")
    ev_r = t.n_events_hit / t.n_true_events if t.n_true_events else float("nan")
    ev_p = t.n_pred_events_true / t.n_pred_events if t.n_pred_events else float("nan")
    ev_f = (sc.f1(0.0 if np.isnan(ev_p) else ev_p, 0.0 if np.isnan(ev_r) else ev_r)) if t.n_true_events else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, n_eff=int(t.n_eff), n_flag=int(t.n_flag_total), point_precision=p, point_recall=r,
                point_f1=f1p, n_true_events=int(t.n_true_events), n_events_hit=int(t.n_events_hit),
                n_pred_events=int(t.n_pred_events), n_pred_events_true=int(t.n_pred_events_true), event_recall=ev_r,
                event_precision=ev_p, event_f1=ev_f, n_flag_untouched=int(t.n_flag_untouched), n_untouched=int(t.n_untouched),
                n_flag_clean_twin_total=int(df[df.window_id.isin(list(wins))]["flag_clean_twin"].sum()),
                n_flag_changed_vs_twin=int((df[df.window_id.isin(list(wins))]["flag"] !=
                                            df[df.window_id.isin(list(wins))]["flag_clean_twin"]).sum()))


def _f(v: float, nd: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def _ylim_pad(vals: Sequence[np.ndarray], pad: float = 0.07, min_span: float = 1.0) -> Tuple[float, float]:
    v = np.concatenate([np.asarray(x, float)[np.isfinite(x)] for x in vals])
    lo, hi = float(v.min()), float(v.max())
    span = max(hi - lo, min_span)
    return lo - pad * span, hi + pad * span


def _marker_handles(volt: bool = False) -> List[Any]:
    h = [Line2D([], [], color=C["raw"], lw=1.2, label="спотворений сигнал (вхід детектора)"),
         Line2D([], [], color=GREY, lw=1.0, label="чиста референція (лише оцінювання)"),
         Line2D([], [], marker="o", ls="", mfc="none", mec=PURPLE, ms=6, label="істинна маска спотворення (ефективна)")]
    if volt:
        h += [Line2D([], [], marker="x", ls="", color=C["anom"], ms=6, label="позначка метода (ціль не змінена: усі — не TP)"),
              Line2D([], [], marker="D", ls="", mfc="none", mec=C["changed_unflagged"], ms=6,
                     label="позначка відмінна від чистої двійні (спричинена напругою)")]
    else:
        h += [Line2D([], [], marker="o", ls="", color=C["anom"], ms=5, label="TP: позначено і спотворено"),
              Line2D([], [], marker="x", ls="", color=C["anom"], ms=6, label="FP: позначено, але не спотворено"),
              Line2D([], [], marker="^", ls="", color=PURPLE, ms=6, label="FN: спотворено, але не позначено")]
    return h


def _lower_handles() -> List[Any]:
    return [Line2D([], [], color=C["score"], lw=1.2, label="оцінка аномальності (level)"),
            Line2D([], [], color=C["thr"], lw=1.6, label="актуальний поріг рішення"),
            Line2D([], [], marker="o", ls="", color=C["anom"], ms=5, label="оцінки позначених точок"),
            Line2D([], [], marker="|", ls="", color=PURPLE, ms=8, label="рядки істини (риски унизу)")]


def _draw_upper(ax, x, cor, clean, eff, flag, *, big: bool, volt_family: bool, flag_twin: Optional[np.ndarray] = None):
    """Upper panel. Everything drawn comes straight from the arrays passed in (asserted at the end)."""
    ras = bool(big)
    ax.plot(x, clean, color=GREY, lw=0.8, zorder=1, rasterized=ras)
    ax.plot(x, cor, color=C["raw"], lw=0.9, zorder=2, rasterized=ras)
    tp, fp, fn = partition(flag, eff)
    sz = (9, 10, 11) if big else (30, 22, 28)
    arts = {}
    if eff.any():
        arts["truth"] = ax.scatter(x[eff], cor[eff], s=sz[0] * (1.0 if big else 1.0), marker="o", facecolors="none",
                                   edgecolors=PURPLE, linewidths=0.7 if big else 0.9, zorder=3, rasterized=ras)
    if volt_family:
        if fp.any():
            arts["fp"] = ax.scatter(x[fp], cor[fp], s=sz[1] + 6, marker="x", color=C["anom"], linewidths=0.9, zorder=5,
                                    rasterized=ras)
        if flag_twin is not None:
            ch = flag & ~flag_twin
            if ch.any():
                arts["changed"] = ax.scatter(x[ch], cor[ch], s=sz[1] + 22, marker="D", facecolors="none",
                                             edgecolors=C["changed_unflagged"], linewidths=0.9, zorder=6, rasterized=ras)
    else:
        if fn.any():
            arts["fn"] = ax.scatter(x[fn], cor[fn], s=sz[2], marker="^", color=PURPLE, linewidths=0, zorder=4, rasterized=ras)
        if tp.any():
            arts["tp"] = ax.scatter(x[tp], cor[tp], s=sz[1], marker="o", color=C["anom"], linewidths=0, zorder=5, rasterized=ras)
        if fp.any():
            arts["fp"] = ax.scatter(x[fp], cor[fp], s=sz[1] + 6, marker="x", color=C["anom"], linewidths=0.9, zorder=5,
                                    rasterized=ras)
    # ---- what is drawn equals the partition (the figure CANNOT disagree with the data)
    for k, m in (("truth", eff), ("tp", tp), ("fp", fp), ("fn", fn)):
        if k in arts:
            assert np.array_equal(np.asarray(arts[k].get_offsets())[:, 0], x[m]), f"{k} marker x mismatch"
            assert np.array_equal(np.asarray(arts[k].get_offsets())[:, 1], cor[m]), f"{k} marker y mismatch"
    return dict(tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()))


def _draw_lower(ax, x, level, thr, wid, flag, eff, *, mslug: str, big: bool):
    ras = bool(big)
    ax.plot(x, level, color=C["score"], lw=0.6 if big else 0.9, alpha=0.85, zorder=2, rasterized=ras)
    if big:
        tx, ty = pl._step_with_breaks(x, thr, wid)
    else:
        tx, ty = x.astype(float), thr
    ax.plot(tx, ty, color=C["thr"], lw=1.2 if big else 1.4, zorder=5)
    fi = np.flatnonzero(flag)
    if fi.size:
        sc_ = ax.scatter(x[fi], level[fi], s=8 if big else 18, color=C["anom"], linewidths=0, zorder=6, rasterized=ras)
        assert np.array_equal(np.asarray(sc_.get_offsets())[:, 0], x[fi]) and np.array_equal(np.asarray(sc_.get_offsets())[:, 1], level[fi])
    if eff.any():
        ax.scatter(x[eff], np.zeros(int(eff.sum())), transform=ax.get_xaxis_transform(), marker="|", s=40 if not big else 14,
                   color=PURPLE, linewidths=0.8, zorder=4, rasterized=ras, clip_on=False)
    sl = pl._maybe_symlog(ax, [level], thr)
    if not sl:   # a threshold sitting on the bottom axis (e.g. Quantile: level > 0) must stay visible
        lo, hi = ax.get_ylim()
        tmin = float(np.min(thr))
        if tmin <= lo + 1e-9:
            ax.set_ylim(tmin - 0.05 * max(hi - tmin, 1e-6), hi)
    return sl


def _fig_grid(nrows: int, ncols: int, figsize: Tuple[float, float], height_ratios: Sequence[float], bottom: float = 0.085,
              legend_h: float = 0.2):
    """Grid of axes + a thin legend row on top (a real axes, so legends never collide with the suptitle or the data)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom), w_pad=0.03, h_pad=0.04, wspace=0.03)
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[legend_h] + list(height_ratios))
    lax = fig.add_subplot(gs[0, :])
    lax.axis("off")
    axes = np.array([[fig.add_subplot(gs[r + 1, c]) for c in range(ncols)] for r in range(nrows)])
    return fig, axes, lax


def _legend_row(lax, handles, ncol: int = 6, fontsize: float = 7.8):
    lax.legend(handles=handles, loc="center", ncol=ncol, frameon=False, fontsize=fontsize, handlelength=1.6,
               columnspacing=1.2, borderaxespad=0.0)


def _caption_stats(st: Dict[str, Any], volt: bool) -> str:
    if volt:
        return (f"позначок усього {st['n_flag']} (з них відмінних від чистої двійні: {st['n_flag_changed_vs_twin']}; "
                f"у чистій двійні тих самих вікон: {st['n_flag_clean_twin_total']}); істина на каналі цілі порожня, тому TP/FN не визначені")
    return (f"TP={st['tp']}, FP={st['fp']}, FN={st['fn']}; точкові P={_f(st['point_precision'])}, R={_f(st['point_recall'])}, "
            f"F1={_f(st['point_f1'])}; подієвий recall={st['n_events_hit']}/{st['n_true_events']}={_f(st['event_recall'])}, "
            f"подієва F1={_f(st['event_f1'])}")


def _sid_meta(run: Path, sid: str) -> Dict[str, Any]:
    return json.loads((Path(run) / "synthetic_overlays" / sid / "meta.json").read_text())


def _scenario_title(meta: Dict[str, Any], meth_name: str) -> str:
    fam = meta["family"]
    return (f"Клієнт {meta['client']} | сценарій {meta['key']} ({FAMILY_UK[fam]}; {meta['group']}) | метод: {meth_name} | "
            f"тест-вікна {', '.join(map(str, meta['windows']))}")


# ---------------------------------------------------------------------------------------- 2.1 two-panel
def make_synth_twopanel(run: Path, sid: str, mslug: str, view: str = "zoom") -> Dict[str, Any]:
    """view='zoom': 5 columns = the 5 injected TEST windows (upper: signal + truth + TP/FP/FN, lower: score/threshold);
    view='overview': the full 15000-row series (client 1 overview)."""
    run = Path(run)
    meth = pl.METHOD_BY_SLUG[mslug]
    meta = _sid_meta(run, sid)
    wins = sorted(meta["windows"])
    volt_family = meta["channel"] == "voltage"
    df = load_synth(run, sid, mslug)
    n = len(df)
    assert n == syn.N_ROWS and np.array_equal(df["idx"].to_numpy(), np.arange(n))
    flag = df["flag"].to_numpy(bool)
    assert np.array_equal(flag, df["score"].to_numpy() > 0)
    eff = df["mask_eff"].to_numpy(bool)
    cor, clean = df["corrupted"].to_numpy(float), df["clean"].to_numpy(float)
    level, thr = df["level"].to_numpy(float), df["thr_level"].to_numpy(float)
    twin = df["flag_clean_twin"].to_numpy(bool)
    wid = df["window_id"].to_numpy()
    st = pooled_stats(df, wins)
    kind = thr_kind(mslug, thr, wid)
    ts = pl.load_timestamps(str(run))[meta["client"]]
    nrows = 3 if volt_family else 2
    fam_uk = FAMILY_UK[meta["family"]]
    if view == "zoom":
        ncol = len(wins)
        fig, axes, lax = _fig_grid(nrows, ncol, (18.0, 7.4 if nrows == 2 else 9.8), (1.0, 0.8, 1.0) if nrows == 3 else (1.0, 1.0))
        axes_cols = []
        for j, w in enumerate(wins):
            lo, hi = (w - 1) * WIN, w * WIN
            x = np.arange(lo, hi)
            sl = slice(lo, hi)
            a_top = axes[0, j]
            cnt = _draw_upper(a_top, x, cor[sl], clean[sl], eff[sl], flag[sl], big=False, volt_family=volt_family,
                              flag_twin=twin[sl])
            a_top.set_ylim(*_ylim_pad([cor[sl], clean[sl]], min_span=2.0))
            a_top.set_title(f"вікно {w} (idx {lo}–{hi - 1})\n"
                            + (f"позначок {int(flag[sl].sum())}" if volt_family else f"TP {cnt['tp']} · FP {cnt['fp']} · FN {cnt['fn']}"),
                            fontsize=8.8)
            if volt_family:
                a_v = axes[1, j]
                vcor, vcl = df["voltage"].to_numpy(float)[sl], df["voltage_clean"].to_numpy(float)[sl]
                veff = df["mask_voltage_eff"].to_numpy(bool)[sl]
                a_v.plot(x, vcl, color=GREY, lw=0.8)
                a_v.plot(x, vcor, color=C["raw"], lw=0.9)
                a_v.scatter(x[veff], vcor[veff], s=30, marker="o", facecolors="none", edgecolors=PURPLE, linewidths=0.9, zorder=3)
                a_v.set_ylim(*_ylim_pad([vcor, vcl], min_span=100.0))
                if j == 0:
                    a_v.set_ylabel("Канал напруги cell_voltage\n(mV, припущення)")
                a_low = axes[2, j]
            else:
                a_low = axes[1, j]
            sl_flag = _draw_lower(a_low, x, level[sl], thr[sl], wid[sl], flag[sl], eff[sl], mslug=mslug, big=False)
            a_low.set_xlim(lo, hi - 1)
            for r in range(nrows - 1):
                axes[r, j].tick_params(labelbottom=False)
            a_low.set_xlabel(f"індекс точки · {ts[lo]:%H:%M:%S}–{ts[hi - 1]:%H:%M:%S}", fontsize=8)
            if j == 0:
                axes[0, 0].set_ylabel("Сигнал battery_value\n(рівні, одиниця не задокументована)")
                a_low.set_ylabel("Оцінка / поріг" + ("\n(симлог)" if sl_flag else ""))
            elif sl_flag:
                a_low.set_ylabel("(симлог)", fontsize=7)
        _legend_row(lax, _marker_handles(volt_family) + _lower_handles(), ncol=5)
        fig.suptitle(_scenario_title(meta, meth.name), fontsize=11.5, fontweight="bold")
        base = run / "figures" / "synthetic" / "twopanel" / meta["family"] / f"{sid}__{mslug}"
    else:
        fig, axes, lax = _fig_grid(nrows, 1, (16.0, 7.3 if nrows == 2 else 9.0), (1.0, 0.7, 1.0) if nrows == 3 else (1.0, 1.0))
        x = np.arange(n)
        a_top = axes[0, 0]
        cnt = _draw_upper(a_top, x, cor, clean, eff, flag, big=True, volt_family=volt_family, flag_twin=twin)
        a_top.set_ylim(*_ylim_pad([cor, clean], min_span=2.0))
        a_top.set_ylabel("Сигнал battery_value\n(рівні, одиниця не задокументована)")
        for w in wins:
            for a in axes[:, 0]:
                a.axvspan((w - 1) * WIN, w * WIN, color=PURPLE, alpha=0.07, lw=0, zorder=0)
        if volt_family:
            a_v = axes[1, 0]
            vcor, vcl = df["voltage"].to_numpy(float), df["voltage_clean"].to_numpy(float)
            veff = df["mask_voltage_eff"].to_numpy(bool)
            a_v.plot(x, vcl, color=GREY, lw=0.8, rasterized=True)
            a_v.plot(x, vcor, color=C["raw"], lw=0.8, rasterized=True)
            a_v.scatter(x[veff], vcor[veff], s=14, marker="o", facecolors="none", edgecolors=PURPLE, linewidths=0.7, zorder=3,
                        rasterized=True)
            a_v.set_ylabel("Канал напруги\n(mV, припущення)")
            a_v.set_ylim(*_ylim_pad([vcor, vcl], min_span=100.0))
        a_low = axes[nrows - 1, 0]
        sl_flag = _draw_lower(a_low, x, level, thr, wid, flag, eff, mslug=mslug, big=True)
        a_low.set_ylabel("Оцінка / поріг" + ("\n(симлог)" if sl_flag else ""))
        a_low.set_xlabel(f"Індекс точки 0…{n - 1}; вікна по {WIN}; фіолетова смуга = ін’єктовані тест-вікна {wins}")
        for a in axes[:, 0]:
            a.set_xlim(-n * 0.004, n * 1.004)
        for a in axes[:, 0]:
            pl._window_marks(a, n, WIN, numbers=(a is a_top))
        pl._time_axis(a_top, ts)
        _legend_row(lax, _marker_handles(volt_family) + _lower_handles(), ncol=5)
        fig.suptitle(_scenario_title(meta, meth.name) + " | огляд усього ряду", fontsize=11.5, fontweight="bold")
        base = run / "figures" / "synthetic" / "twopanel_overview" / meta["family"] / f"{sid}__{mslug}"
    notes_thr = {"constant": "стала межа", "per_window": "східчастий по вікнах", "per_index": "часозмінний по індексах",
                 "label_based": "мітка, не поріг"}[kind]
    foot = (f"{_caption_stats(st, volt_family)}. Поріг: {notes_thr} ({meth.rule_uk}). Істина (фіолетова) — лише для оцінювання, детектор її не бачить. "
            f"Дані: figure_data/synthetic/{sid}/{mslug}.parquet, детерміновано відтворено тим самим кодом, що дав test_detection_perwindow.csv "
            f"(TP/FP/FN збігаються у 5×13 вікнах сценарію; audits/synthetic_plot_regen_check.csv)."
            + (" Канал напруги читає лише Consensus; інші методи його не використовують, тож їхні позначки на цілі збігаються з чистою двійнею."
               if volt_family else ""))
    full_extra = ""
    if view == "overview":
        n_flag_full, n_fp_full = int(flag.sum()), int((flag & ~eff).sum())
        full_extra = (f" Підрахунок TP/FP/FN — лише в п’яти ін’єктованих тест-вікнах (смуги); на всьому ряді (25 вікон) позначок {n_flag_full}, "
                      f"із них поза істиною (×) {n_fp_full}.")
        foot += full_extra
    pl._footer(fig, pl._wrap(foot, 215))
    pl._save(fig, base)
    cap = (f"Клієнт {meta['client']}, сценарій {meta['key']} ({fam_uk}), метод {meth.name}, "
           f"{'збільшення на п’ять ін’єктованих тест-вікон' if view == 'zoom' else 'огляд усього ряду'}. {_caption_stats(st, volt_family)}.{full_extra}")
    if volt_family:
        cap += " Сімейство пошкоджує лише канал напруги; читає його тільки Consensus."
    dpath = synth_dir(run, sid) / f"{mslug}.parquet"
    return gl.make_entry(
        id=gl.safe_id(f"synth_{'twopanel' if view == 'zoom' else 'overview'}__{sid}__{mslug}"),
        type="synth_twopanel" if view == "zoom" else "synth_overview", client=meta["client"], mode="", method=mslug,
        seed="all", scenario=meta["key"], family=meta["family"], group=meta["group"], png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath), caption_uk=cap, threshold_kind=kind,
        method_label=meth.name,
        notes=[meth.rule_uk, "Істина — ефективна маска (значення справді змінилось); детектор її не бачить."]
        + (["Канал цілі не змінено; позначки відносно цілі не є TP."] if volt_family else []),
        counts={**{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in st.items()},
                "scenario_id": sid, "view": view, "test_windows": wins,
                **({"n_flag_full_series": int(flag.sum()), "n_fp_full_series": int((flag & ~eff).sum())} if view == "overview" else {})})


# ----------------------------------------------------------------------------------- 2.2 repair triptych
def _spans(mask: np.ndarray) -> List[Tuple[int, int]]:
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _shade_truth(ax, x, eff):
    for (a, b) in _spans(eff):
        ax.axvspan(x[a] - 0.5, x[b - 1] + 0.5, color=PURPLE, alpha=0.13, lw=0, zorder=0)


def _err_ylim(ax, after: Sequence[np.ndarray], before: np.ndarray, min_span: float = 2.0) -> None:
    """y-limits from the AFTER-repair errors; the (often huge) BEFORE error is clipped and its range is annotated."""
    lo, hi = _ylim_pad(list(after), min_span=min_span)
    lo, hi = min(lo, -0.15 * min_span), max(hi, 0.15 * min_span)
    ax.set_ylim(lo, hi)
    b0, b1 = float(np.min(before)), float(np.max(before))
    if b0 < lo or b1 > hi:
        ax.text(0.99, 0.97, f"до відновлення: {b0:.0f}…{b1:.0f} (поза шкалою)", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.8, color=C["raw"])


def _repair_handles() -> List[Any]:
    return [Line2D([], [], color=GREY, lw=1.2, label="чиста референція (істина значення)"),
            Line2D([], [], color=C["raw"], lw=1.2, label="спотворений сигнал (вхід)"),
            Line2D([], [], color=C["repaired"], lw=1.6, label="відновлений нативно (Consensus-маска, ліміт 20 %)"),
            Line2D([], [], color="#1b5e20", lw=1.4, ls="--", label="відновлений за маскою істини (оракул, довідково)"),
            Line2D([], [], marker="o", ls="", mfc="none", mec=PURPLE, ms=6, label="істинна маска"),
            Line2D([], [], marker="s", ls="", color=PURPLE, alpha=0.3, ms=7, label="смуга істини (тло)"),
            Line2D([], [], marker="o", ls="", color=C["anom"], ms=5, label="TP (маска Consensus)"),
            Line2D([], [], marker="x", ls="", color=C["anom"], ms=6, label="FP"),
            Line2D([], [], marker="^", ls="", color=PURPLE, ms=6, label="FN"),
            Line2D([], [], marker="o", ls="", color=C["changed_unflagged"], ms=4, label="змінено, але не позначено")]


def _repair_pooled(r: pd.DataFrame, seq: int = 30) -> Dict[str, Any]:
    loc = (r["idx"].to_numpy() % WIN)
    valid = loc >= seq
    eff = r["mask_eff"].to_numpy(bool)
    on = eff & valid
    cor, clean = r["corrupted"].to_numpy(float), r["clean"].to_numpy(float)
    nat, orc = r["native_repaired"].to_numpy(float), r["oracle_repaired_capped"].to_numpy(float)
    changed = nat != cor
    out = dict(n_truth_rows=int(eff.sum()), n_truth_rows_scored=int(on.sum()), n_masked_native=int(r["native_mask_capped"].sum()),
               n_masked_src_native=int(r["native_mask_src"].sum()), n_changed_native=int(changed.sum()),
               n_false_repair_native=int((changed & ~eff).sum()),
               n_changed_unflagged_native=int((changed & ~r["native_mask_capped"].to_numpy(bool)).sum()))
    if on.any():
        out.update(mae_before=float(np.abs(cor - clean)[on].mean()), mae_native=float(np.abs(nat - clean)[on].mean()),
                   mae_oracle=float(np.abs(orc - clean)[on].mean()))
    else:
        out.update(mae_before=float("nan"), mae_native=float("nan"), mae_oracle=float("nan"))
    out["mae_untouched_native"] = float(np.abs(nat - clean)[(~eff) & valid].mean())
    return out


def make_synth_repair(run: Path, key: str, client: int = 1) -> Dict[str, Any]:
    """BEFORE/AFTER triptych per family: corrupted | native repaired | clean truth (+ oracle repaired, differences)."""
    run = Path(run)
    sid = syn.scenario_id(key, "test", client)
    meta = _sid_meta(run, sid)
    wins = sorted(meta["windows"])
    r = pd.read_parquet(synth_dir(run, sid) / "repair.parquet")
    volt_family = meta["channel"] == "voltage"
    fig, axes, lax = _fig_grid(5, len(wins), (18.0, 13.4), (1.0, 0.95, 0.95, 0.8, 0.8))
    pool = _repair_pooled(r)
    for j, w in enumerate(wins):
        d = r[r.window_id == w]
        x = d["idx"].to_numpy()
        cor, clean = d["corrupted"].to_numpy(float), d["clean"].to_numpy(float)
        eff = d["mask_eff"].to_numpy(bool)
        nat, orc = d["native_repaired"].to_numpy(float), d["oracle_repaired_capped"].to_numpy(float)
        cmask = d["native_mask_capped"].to_numpy(bool)
        flag_src = d["native_mask_src"].to_numpy(bool)
        yl = _ylim_pad([cor, clean, nat, orc], min_span=2.0)
        # row 0: corrupted + truth + native mask (TP/FP/FN of the Consensus flags)
        a0 = axes[0, j]
        cnt = _draw_upper(a0, x, cor, clean, eff, flag_src, big=False, volt_family=volt_family)
        a0.set_ylim(*yl)
        a0.set_title(f"вікно {w} (idx {x[0]}–{x[-1]})\nмаска Consensus: TP {cnt['tp']} · FP {cnt['fp']} · FN {cnt['fn']}", fontsize=8.8)
        # row 1: native repaired
        a1 = axes[1, j]
        a1.plot(x, clean, color=GREY, lw=1.6, zorder=1)
        a1.plot(x, cor, color=C["raw"], lw=0.8, alpha=0.35, zorder=2)
        a1.plot(x, nat, color=C["repaired"], lw=1.2, zorder=3)
        a1.set_ylim(*yl)
        # row 2: oracle repaired
        a2 = axes[2, j]
        a2.plot(x, clean, color=GREY, lw=1.6, zorder=1)
        a2.plot(x, cor, color=C["raw"], lw=0.8, alpha=0.35, zorder=2)
        a2.plot(x, orc, color="#1b5e20", lw=1.2, ls="--", zorder=3)
        a2.set_ylim(*yl)
        # row 3: error vs clean
        a3 = axes[3, j]
        _shade_truth(a3, x, eff)
        a3.plot(x, cor - clean, color=C["raw"], lw=0.7, alpha=0.45, zorder=2)
        a3.plot(x, nat - clean, color=C["repaired"], lw=1.1, zorder=4)
        a3.plot(x, orc - clean, color="#1b5e20", lw=0.9, ls="--", zorder=3)
        a3.axhline(0, color="#555555", lw=0.5)
        _err_ylim(a3, [nat - clean, orc - clean], cor - clean)
        if eff.any():
            a3.scatter(x[eff], np.zeros(int(eff.sum())), transform=a3.get_xaxis_transform(), marker="|", s=40, color=PURPLE,
                       linewidths=0.8, clip_on=False, zorder=1)
        # row 4: RAW - repaired (what the native repair changed)
        a4 = axes[4, j]
        delta = cor - nat
        ch = nat != cor
        a4.plot(x, delta, color=C["repaired"], lw=0.8, zorder=2)
        ff = ch & cmask
        fu = ch & ~cmask
        if ff.any():
            a4.scatter(x[ff], delta[ff], s=14, color=C["anom"], linewidths=0, zorder=4)
        if fu.any():
            a4.scatter(x[fu], delta[fu], s=14, color=C["changed_unflagged"], linewidths=0, zorder=3)
        a4.axhline(0, color="#555555", lw=0.5)
        a4.set_xlabel("індекс точки", fontsize=8)
        for rr in range(4):
            axes[rr, j].tick_params(labelbottom=False)
        for rr in range(5):
            axes[rr, j].set_xlim(x[0], x[-1])
    labs = ["Спотворений сигнал,\nістина і маска Consensus\n(рівні)", "ПІСЛЯ: нативне відновлення\n(рівні)",
            "Довідково: відновлення\nза маскою істини (рівні)", "Похибка відносно чистого\n(відновлений − чистий, рівні)",
            "Що змінило відновлення\n(спотворений − відновлений)"]
    for rr, t in enumerate(labs):
        axes[rr, 0].set_ylabel(t, fontsize=8.2)
    _legend_row(lax, _repair_handles(), ncol=5, fontsize=7.4)
    fig.suptitle(f"Клієнт {client} | {meta['key']} ({FAMILY_UK[meta['family']]}; {meta['group']}) | ДО/ПІСЛЯ відновлення (нативне Consensus-відновлення) | "
                 f"тест-вікна {', '.join(map(str, wins))}", fontsize=11.5, fontweight="bold")
    if volt_family:
        stat = (f"канал цілі не змінено (істина порожня): нативне відновлення змінило {pool['n_changed_native']} рядків усього, усі вони — хибні "
                f"відновлення (n_false_repair={pool['n_false_repair_native']}); MAE відновленого відносно чистого на всіх рядках = {_f(pool['mae_untouched_native'], 3)}")
    else:
        stat = (f"на рядках істини (n={pool['n_truth_rows_scored']}) MAE відносно чистого: спотворений {_f(pool['mae_before'], 3)} → нативно "
                f"{_f(pool['mae_native'], 3)} → оракул {_f(pool['mae_oracle'], 3)}; маска Consensus після ліміту: {pool['n_masked_native']} рядків "
                f"(до ліміту {pool['n_masked_src_native']}); змінено рядків {pool['n_changed_native']}, із них поза істиною (хибне відновлення) "
                f"{pool['n_false_repair_native']}, змінено без позначки {pool['n_changed_unflagged_native']}")
    foot = (f"{stat}. Масиви відновлення відтворено детерміновано нативною repair_window_hybrid (n_masked/n_changed/MAE збігаються з test_repair_perwindow.csv "
            f"у 15/15 вікнах; audits/synthetic_plot_regen_repair_check.csv). Чистий сигнал і істина — лише для оцінювання.")
    pl._footer(fig, pl._wrap(foot, 215))
    base = run / "figures" / "synthetic" / "repair" / f"{sid}"
    pl._save(fig, base)
    dpath = synth_dir(run, sid) / "repair.parquet"
    cap = (f"Клієнт {client}, {meta['key']} ({FAMILY_UK[meta['family']]}): ДО/ПІСЛЯ нативного відновлення. " + stat + ".")
    return gl.make_entry(
        id=gl.safe_id(f"synth_repair__{sid}"), type="synth_repair", client=client, mode="", method="local_vol_corridor_consensus",
        seed="all", scenario=meta["key"], family=meta["family"], group=meta["group"], png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath), caption_uk=cap, threshold_kind="per_index",
        method_label="Consensus-відновлення (нативне)",
        notes=["Оракул-відновлення (за маскою істини) — лише довідково, детектор істини не бачить.",
               "Ліміт ноутбука max_repair_ratio = 0.2 обмежує кількість відновлюваних точок у вікні."],
        counts={**{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in pool.items()}, "scenario_id": sid,
                "test_windows": wins})


def make_synth_repair_zoom(run: Path, key: str, client: int = 1, window: int = 5, pad: int = 45) -> Dict[str, Any]:
    """Detailed zoom around the first injected event of `window`: signal + truth + flags of the 7 shortlisted detectors
    (rug), native vs oracle repair vs clean, repaired − clean."""
    run = Path(run)
    sid = syn.scenario_id(key, "test", client)
    meta = _sid_meta(run, sid)
    r = pd.read_parquet(synth_dir(run, sid) / "repair.parquet")
    d = r[r.window_id == window].reset_index(drop=True)
    eff = d["mask_eff"].to_numpy(bool)
    sp = _spans(eff)
    if sp:
        a, b = sp[0]
        if key.startswith("stuck") or key in ("noise_sd1", "noise_sd2"):
            b = min(b, a + 420)
        lo_l, hi_l = max(0, a - pad), min(WIN, b + pad)
    else:
        lo_l, hi_l = 0, WIN
    sl = slice(lo_l, hi_l)
    x = d["idx"].to_numpy()[sl]
    cor, clean = d["corrupted"].to_numpy(float)[sl], d["clean"].to_numpy(float)[sl]
    nat, orc = d["native_repaired"].to_numpy(float)[sl], d["oracle_repaired_capped"].to_numpy(float)[sl]
    e = eff[sl]
    cm = d["native_mask_capped"].to_numpy(bool)[sl]
    fsrc = d["native_mask_src"].to_numpy(bool)[sl]
    methods = [load_synth(run, sid, ms) for ms in SHORT_SLUGS]
    fig, axes, lax = _fig_grid(4, 1, (13.5, 10.6), (1.5, 0.9, 1.3, 1.0), legend_h=0.28)
    a0, a1, a2, a3 = axes[:, 0]
    cnt = _draw_upper(a0, x, cor, clean, e, fsrc, big=False, volt_family=False)
    a0.set_ylim(*_ylim_pad([cor, clean, nat], min_span=2.0))
    a0.set_ylabel("Сигнал (рівні)\n+ істина + маска Consensus")
    # detector rug
    for k, (ms, dm) in enumerate(zip(SHORT_SLUGS, methods)):
        fl = dm["flag"].to_numpy(bool)[(window - 1) * WIN:window * WIN][sl]
        tp, fp, fn = partition(fl, e)
        yk = len(SHORT_SLUGS) - 1 - k
        if tp.any():
            a1.scatter(x[tp], np.full(int(tp.sum()), yk), marker="|", s=170, color=C["anom"], linewidths=1.6)
        if fp.any():
            a1.scatter(x[fp], np.full(int(fp.sum()), yk), marker="x", s=24, color=C["anom"], linewidths=0.9)
        if fn.any():
            a1.scatter(x[fn], np.full(int(fn.sum()), yk), marker="^", s=14, color=PURPLE, linewidths=0)
    a1.set_yticks(range(len(SHORT_SLUGS)))
    a1.set_yticklabels([pl.METHOD_BY_SLUG[ms].name for ms in reversed(SHORT_SLUGS)], fontsize=7.6)
    a1.set_ylim(-0.7, len(SHORT_SLUGS) - 0.3)
    _shade_truth(a1, x, e)
    a1.set_ylabel("Позначки 7 детекторів")
    a2.plot(x, clean, color=GREY, lw=2.0, zorder=1)
    a2.plot(x, cor, color=C["raw"], lw=0.9, alpha=0.5, zorder=2)
    a2.plot(x, nat, color=C["repaired"], lw=1.6, zorder=4)
    a2.plot(x, orc, color="#1b5e20", lw=1.3, ls="--", zorder=3)
    a2.set_ylim(*_ylim_pad([cor, clean, nat, orc], min_span=2.0))
    a2.set_ylabel("Відновлення (рівні)")
    _shade_truth(a2, x, e)
    ch = nat != cor
    cu = ch & ~cm
    if cu.any():
        a2.scatter(x[cu], nat[cu], s=18, color=C["changed_unflagged"], linewidths=0, zorder=5)
    a3.plot(x, cor - clean, color=C["raw"], lw=0.8, alpha=0.5)
    a3.plot(x, nat - clean, color=C["repaired"], lw=1.3)
    a3.plot(x, orc - clean, color="#1b5e20", lw=1.0, ls="--")
    a3.axhline(0, color="#555555", lw=0.5)
    _err_ylim(a3, [nat - clean, orc - clean], cor - clean)
    _shade_truth(a3, x, e)
    a3.set_ylabel("відновлений − чистий")
    a3.set_xlabel(f"Індекс точки (вікно {window}, idx {x[0]}–{x[-1]})")
    for a in axes[:, 0]:
        a.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    for a in axes[:3, 0]:
        a.tick_params(labelbottom=False)
    _legend_row(lax, _repair_handles(), ncol=4, fontsize=7.4)
    fig.suptitle(f"Клієнт {client} | {meta['key']} ({FAMILY_UK[meta['family']]}) | детальне збільшення першої події вікна {window}",
                 fontsize=11.5, fontweight="bold")
    n_det = {pl.METHOD_BY_SLUG[ms].name: int(dm["flag"].to_numpy(bool)[(window - 1) * WIN:window * WIN][sl].sum())
             for ms, dm in zip(SHORT_SLUGS, methods)}
    foot = (f"Показано {len(x)} рядків (idx {x[0]}–{x[-1]}); істинних рядків у збільшенні: {int(e.sum())}; позначок детекторів у збільшенні: "
            + ", ".join(f"{k}={v}" for k, v in n_det.items())
            + ". Фіолетове тло = істина; червоні риски = TP, × = FP, ▲ = FN (відносно істини). Дані: figure_data/synthetic/"
            f"{sid}/repair.parquet та <метод>.parquet (відтворено детерміновано, звірено).")
    pl._footer(fig, pl._wrap(foot, 190))
    base = run / "figures" / "synthetic" / "repair_zoom" / f"{sid}_w{window}"
    pl._save(fig, base)
    dpath = synth_dir(run, sid) / "repair.parquet"
    return gl.make_entry(
        id=gl.safe_id(f"synth_repair_zoom__{sid}__w{window}"), type="synth_repair_zoom", client=client, mode="", method="",
        seed="all", scenario=meta["key"], family=meta["family"], group=meta["group"], png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=(f"Клієнт {client}, {meta['key']} ({FAMILY_UK[meta['family']]}): збільшення першої події вікна {window} — істина, позначки "
                    f"7 детекторів, нативне відновлення, оракул і похибка відносно чистого."),
        threshold_kind="none", notes=["Збільшення: див. загальний тріптих для всіх 5 вікон."],
        counts=dict(n_rows=int(len(x)), n_truth_rows=int(e.sum()), scenario_id=sid, window=window))


# ---------------------------------------------------------------------------------------- 2.2b natural knee
def make_knee_zoom(run: Path, mode: str = "local_only", seed: int = 42, client: int = 2, w0: int = 21, w1: int = 25) -> Dict[str, Any]:
    """Client 2 windows 21-25 (natural end-of-discharge knee): raw signal and the STORED native flags/levels/thresholds of the
    7 shortlisted detectors.  No truth exists: flags are false-alarm candidates, not accuracy."""
    run = Path(run)
    lo, hi = (w0 - 1) * WIN, w1 * WIN
    sig = pl.load_signals(str(run), mode, seed)[f"client{client}_raw"].to_numpy(float)[lo:hi]
    x = np.arange(lo, hi)
    ts = pl.load_timestamps(str(run))[client]
    n_m = len(SHORT_SLUGS)
    fig, axes, lax = _fig_grid(1 + n_m, 1, (15.0, 15.2), [1.5] + [0.8] * n_m, legend_h=0.15)
    a0 = axes[0, 0]
    a0.plot(x, sig, color=C["raw"], lw=0.9)
    a0.set_ylabel("Сирий сигнал\nbattery_value (рівні)")
    for b in range(lo + WIN, hi, WIN):
        for a in axes[:, 0]:
            a.axvline(b, color="#999999", lw=0.5, ls=":")
    for w in range(w0, w1 + 1):
        a0.text((w - 0.5) * WIN, 0.97, f"вікно {w}", transform=a0.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#777777")
    tab = {"idx": x, "raw": sig}
    counts = {}
    for k, ms in enumerate(SHORT_SLUGS):
        df = pl.load_method(run, mode, seed, client, ms)
        lvl = df["level"].to_numpy(float)[lo:hi]
        fl = df["final_mask"].to_numpy(bool)[lo:hi]
        assert np.array_equal(fl, df["score"].to_numpy()[lo:hi] > 0)
        thr = df["thr_level_idx"].to_numpy(float)[lo:hi]
        wid = df["window_id"].to_numpy()[lo:hi]
        ax = axes[k + 1, 0]
        ax.plot(x, lvl, color=C["score"], lw=0.5, alpha=0.85, rasterized=True)
        tx, ty = pl._step_with_breaks(x, thr, wid)
        ax.plot(tx, ty, color=C["thr"], lw=1.1, zorder=5)
        fi = np.flatnonzero(fl)
        if fi.size:
            ax.scatter(x[fi], lvl[fi], s=5, color=C["anom"], linewidths=0, zorder=6, rasterized=True)
        pl._maybe_symlog(ax, [lvl], thr)
        ax.set_ylabel(f"{pl.METHOD_BY_SLUG[ms].name}\nпозначено {int(fl.sum())} із {len(fl)} ({100 * fl.mean():.1f} %)", fontsize=7.4,
                      rotation=0, ha="right", va="center", labelpad=6)
        tab[f"{ms}_level"], tab[f"{ms}_thr"], tab[f"{ms}_flag"] = lvl, thr, fl
        counts[ms] = int(fl.sum())
    axes[-1, 0].set_xlabel(f"Індекс точки (клієнт {client}, вікна {w0}–{w1}: idx {lo}–{hi - 1}, {ts[lo]:%H:%M:%S}–{ts[hi - 1]:%H:%M:%S})")
    for a in axes[:, 0]:
        a.set_xlim(lo, hi - 1)
    for a in axes[:-1, 0]:
        a.tick_params(labelbottom=False)
    _legend_row(lax, [Line2D([], [], color=C["raw"], lw=1.2, label="сирий сигнал"),
                      Line2D([], [], color=C["score"], lw=1.2, label="оцінка (level)"),
                      Line2D([], [], color=C["thr"], lw=1.6, label="актуальний поріг"),
                      Line2D([], [], marker="o", ls="", color=C["anom"], ms=5, label="позначені точки (хибні тривоги-кандидати)")], ncol=4)
    fig.suptitle(f"Природний злам розряду: клієнт {client}, вікна {w0}–{w1} | режим {mode}, seed {seed}",
                 fontsize=11.5, fontweight="bold")
    foot = ("природний злам розряду: позначки = хибні тривоги-кандидати, а не точність (розмітки аномалій немає; істини немає). "
            "Дані — збережені нативні per_method scores/masks/thresholds того ж прогону (без перерахунку). Для порівняння частка позначених у вікнах 2–20 "
            "наведена в tables/knee_control_compact.csv.")
    pl._footer(fig, pl._wrap(foot, 190))
    base = run / "figures" / "synthetic" / "knee" / f"client{client}_w{w0}_{w1}_{mode}_seed{seed}"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "knee" / f"client{client}_w{w0}_{w1}_{mode}_seed{seed}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tab).to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"knee_zoom__{mode}__c{client}__s{seed}"), type="knee_zoom", client=client, mode=mode, method="", seed=seed,
        scenario="natural_knee", family="knee", group="knee", png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")),
        data=rel(run, dpath),
        caption_uk=("природний злам розряду: позначки = хибні тривоги-кандидати, а не точність. Клієнт 2, вікна 21–25, 7 детекторів зі шорт-листа: "
                    "сигнал, оцінка, актуальний поріг, позначені точки."),
        threshold_kind="per_index", notes=["Істини немає; ін’єкцій немає (дані реальні)."], counts={"n_flag_" + k: v for k, v in counts.items()})


# ----------------------------------------------------------------------------- 2.3 forecasts under faults
FORECAST_SEQ = 30


def _clean_native_arrays(run: Path, mode: str, seed: int) -> Dict[str, np.ndarray]:
    z = np.load(Path(run) / "raw_replication" / "native" / mode / f"seed{seed}" / "predictions.npz")
    return {k: z[k] for k in z.files}


def _fc_metrics(clean: np.ndarray, pred: np.ndarray) -> float:
    v = np.arange(WIN) >= FORECAST_SEQ
    return float(np.mean((pred[v] - clean[v]) ** 2))


def make_fault_forecast(run: Path, key: str, mode: str, seed: int = 42) -> Dict[str, Any]:
    """Predictions before/after repair under a sensor fault (client 1 test placement): raw-net (on the corrupted window) and
    repaired-net (on the repaired window) one-step forecasts vs the CLEAN target and vs the corrupted input."""
    run = Path(run)
    sid = syn.scenario_id(key, "test", 1)
    meta = _sid_meta(run, sid)
    wins = sorted(meta["windows"])
    cap = np.load(capture_dir(run, key, mode, seed) / "predictions.npz")
    steps = list(cap["steps"])
    ref = syn.load_clean_reference(run)
    cl = _clean_native_arrays(run, mode, seed)
    ov = syn.load_overlay(run, sid)
    eff_all = ov["mask_effective"]
    fig, axes, lax = _fig_grid(3, len(wins), (18.0, 10.4), (1.25, 0.9, 0.9), legend_h=0.22)
    tab = []
    mse = {"raw": [], "rep": [], "raw_clean_run": [], "rep_clean_run": []}
    for j, w in enumerate(wins):
        si = steps.index(w)
        lo = (w - 1) * WIN
        x = np.arange(lo, lo + WIN)
        clean = ref["signals"][0][lo:lo + WIN]
        cor = cap["win"][si, 0]
        assert np.array_equal(cor, ov["target"][lo:lo + WIN]), "captured corrupted window != overlay"
        rep_in = cap["rep_win"][si, 0]
        p_raw, p_rep = cap["pred_raw"][si, 0], cap["pred_rep"][si, 0]
        assert np.array_equal(cl["win"][list(cl["steps"]).index(w), 0], clean)
        c_raw, c_rep = cl["pred_raw"][list(cl["steps"]).index(w), 0], cl["pred_rep"][list(cl["steps"]).index(w), 0]
        eff = eff_all[lo:lo + WIN]
        valid = np.arange(WIN) >= FORECAST_SEQ
        mk = lambda a: np.where(valid, a, np.nan)  # noqa: E731
        a0, a1, a2 = axes[:, j]
        a0.plot(x, clean, color=GREY, lw=1.6, zorder=1)
        a0.plot(x, cor, color=C["raw"], lw=0.8, alpha=0.8, zorder=2)
        a0.plot(x, mk(c_raw), color="#222222", lw=0.8, ls=":", zorder=3)
        a0.plot(x, mk(p_raw), color=C["net_raw"], lw=1.0, zorder=4)
        a0.plot(x, mk(p_rep), color=C["net_rep"], lw=1.0, zorder=4)
        a0.plot(x, rep_in, color=C["repaired"], lw=0.6, ls="--", alpha=0.6, zorder=2)
        _shade_truth(a0, x, eff)
        a0.set_ylim(*_ylim_pad([clean, cor, p_raw[valid], p_rep[valid]], min_span=2.0))
        a0.set_title(f"вікно {w} (idx {lo}–{lo + WIN - 1})\nMSE: raw {_fc_metrics(clean, p_raw):.3g} · rep {_fc_metrics(clean, p_rep):.3g} · "
                     f"чист. {_fc_metrics(clean, c_raw):.3g}", fontsize=8.2)
        a1.plot(x, mk(c_raw - clean), color="#222222", lw=0.7, ls=":", zorder=2)
        a1.plot(x, mk(p_raw - clean), color=C["net_raw"], lw=0.9, zorder=3)
        a1.plot(x, mk(p_rep - clean), color=C["net_rep"], lw=0.9, zorder=3)
        a1.axhline(0, color="#555555", lw=0.5)
        _shade_truth(a1, x, eff)
        a2.plot(x, mk(p_raw - cor), color=C["net_raw"], lw=0.9, zorder=3)
        a2.plot(x, mk(p_rep - rep_in), color=C["net_rep"], lw=0.9, zorder=3)
        a2.axhline(0, color="#555555", lw=0.5)
        _shade_truth(a2, x, eff)
        a2.set_xlabel("індекс точки", fontsize=8)
        for rr in (0, 1):
            axes[rr, j].tick_params(labelbottom=False)
        for rr in range(3):
            axes[rr, j].set_xlim(lo, lo + WIN - 1)
        mse["raw"].append(_fc_metrics(clean, p_raw))
        mse["rep"].append(_fc_metrics(clean, p_rep))
        mse["raw_clean_run"].append(_fc_metrics(clean, c_raw))
        mse["rep_clean_run"].append(_fc_metrics(clean, c_rep))
        tab.append(pd.DataFrame({"window": w, "idx": x, "clean": clean, "corrupted": cor, "repaired_input": rep_in, "mask_eff": eff,
                                 "pred_raw_net": p_raw, "pred_rep_net": p_rep, "pred_raw_net_clean_run": c_raw,
                                 "pred_rep_net_clean_run": c_rep, "valid_row": valid}))
    axes[0, 0].set_ylabel("Сигнал і прогнози\n(рівні)")
    axes[1, 0].set_ylabel("Похибка прогнозу\nпрогноз − ЧИСТА ціль")
    axes[2, 0].set_ylabel("Похибка проти ВХОДУ\nпрогноз − спотворений вхід\n(rep: − відновлений вхід)")
    _legend_row(lax, [Line2D([], [], color=GREY, lw=1.8, label="чиста ціль"), Line2D([], [], color=C["raw"], lw=1.2, label="спотворений вхід"),
                      Line2D([], [], color=C["repaired"], lw=1.2, ls="--", label="відновлений вхід rep-мережі"),
                      Line2D([], [], color=C["net_raw"], lw=1.4, label="прогноз raw-мережі (на спотвореному вході)"),
                      Line2D([], [], color=C["net_rep"], lw=1.4, label="прогноз rep-мережі (на відновленому вході)"),
                      Line2D([], [], color="#222222", lw=1.0, ls=":", label="raw-мережа у ЧИСТОМУ нативному прогоні (той самий режим/seed)"),
                      Line2D([], [], marker="s", ls="", color=PURPLE, alpha=0.3, ms=7, label="рядки істини (тло)")], ncol=4, fontsize=7.6)
    fig.suptitle(f"Прогноз під несправністю | клієнт 1 | {meta['key']} ({FAMILY_UK[meta['family']]}) | режим {mode} | seed {seed}",
                 fontsize=11.5, fontweight="bold")
    m = {k: float(np.mean(v)) for k, v in mse.items()}
    foot = (f"Середній MSE відносно ЧИСТОЇ цілі по 5 ін’єктованих вікнах (рядки ≥ {FORECAST_SEQ}): raw-мережа {m['raw']:.4g} (чистий прогін {m['raw_clean_run']:.4g}), "
            f"rep-мережа {m['rep']:.4g} (чистий прогін {m['rep_clean_run']:.4g}). Прогнози — одно-кроковий прогноз LSTM x[i] за 30 попередніми входами; "
            f"масиви відтворено повторним нативним прогоном із записом прогнозів; MSE по вікнах збігається бітово зі збереженим fl_impact (audits/fl_prediction_capture_check.csv).")
    pl._footer(fig, pl._wrap(foot, 215))
    base = run / "figures" / "synthetic" / "fault_forecast" / mode / f"{sid}_seed{seed}"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "fault_forecast" / mode / f"{sid}_seed{seed}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tab, ignore_index=True).to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"fault_forecast__{sid}__{mode}__s{seed}"), type="fault_forecast", client=1, mode=mode, method="", seed=seed,
        scenario=meta["key"], family=meta["family"], group=meta["group"], png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=(f"Клієнт 1, {meta['key']}, режим {mode}: прогнози raw-/rep-мережі проти ЧИСТОЇ цілі та проти спотвореного входу; середній MSE "
                    f"відносно чистого: raw {m['raw']:.3g} (чистий прогін {m['raw_clean_run']:.3g}), rep {m['rep']:.3g} ({m['rep_clean_run']:.3g})."),
        threshold_kind="none", notes=["Прогнози зберігалися лише для 5 родин × 2 режими × seed 42 (повторний прогін, перевірено бітово)."],
        counts={"mse_raw_net_mean": m["raw"], "mse_rep_net_mean": m["rep"], "mse_raw_net_clean_run_mean": m["raw_clean_run"],
                "mse_rep_net_clean_run_mean": m["rep_clean_run"], "scenario_id": sid, "test_windows": wins})


def make_fault_mse(run: Path, key: str, mode: str, seed: int = 42) -> Dict[str, Any]:
    """Per-window MSE (vs the CLEAN target) of the raw- and repaired-net for the 3 clients vs the clean native run."""
    run = Path(run)
    from agv_fl_security.injection import attack_runner as ar

    sid = syn.scenario_id(key, "test", 1)
    meta = _sid_meta(run, sid)
    wins = sorted(meta["windows"])
    ref = syn.load_clean_reference(run)
    ov = syn.load_overlay(run, sid)
    stored = pd.read_parquet(Path(run) / "sensor_fault_results" / "fl_impact" / sid / mode / f"seed{seed}" / "per_window.parquet")
    ar.RUN_ROOT = Path(run)
    clean_pw = ar.native_clean_per_window(mode, seed, {0: ov["mask_effective"]}, ref["signals"])
    fig, axes, lax = _fig_grid(1, 3, (17.0, 5.2), (1.0,), legend_h=0.16)
    rows = []
    for c in (1, 2, 3):
        a = axes[0, c - 1]
        s_ = stored[stored.client == c].sort_values("fl_step")
        k_ = clean_pw[clean_pw.client == c].sort_values("fl_step")
        for w in wins:
            a.axvspan(w - 0.5, w + 0.5, color=PURPLE, alpha=0.1, lw=0) if c == 1 else None
        a.plot(k_.fl_step, k_.mse_raw_all, color=C["net_raw"], lw=1.0, ls=":", marker="", zorder=2)
        a.plot(k_.fl_step, k_.mse_rep_all, color=C["net_rep"], lw=1.0, ls=":", zorder=2)
        a.plot(s_.fl_step, s_.mse_raw_all, color=C["net_raw"], lw=1.4, marker="o", ms=3, zorder=3)
        a.plot(s_.fl_step, s_.mse_rep_all, color=C["net_rep"], lw=1.4, marker="s", ms=3, zorder=3)
        a.set_yscale("log")
        a.set_xlabel("fl_step (вікно)")
        a.set_title(("клієнт 1 — ПОШКОДЖЕНИЙ" if c == 1 else f"клієнт {c} — доброякісний"), fontsize=9.5)
        a.set_xlim(0.5, 25.5)
        if c == 1:
            a.set_ylabel("MSE відносно ЧИСТОЇ цілі\n(лог-шкала)")
        for st_, (sr, sp_, cr, cp_) in zip(s_.fl_step, zip(s_.mse_raw_all, s_.mse_rep_all, k_.mse_raw_all, k_.mse_rep_all)):
            rows.append({"client": c, "fl_step": int(st_), "injected_window": bool(st_ in wins and c == 1), "mse_raw_net_run": sr,
                         "mse_rep_net_run": sp_, "mse_raw_net_clean_run": cr, "mse_rep_net_clean_run": cp_})
    D = pd.DataFrame(rows)
    inj = D[(D.client == 1) & D.injected_window]
    oos = D[(D.fl_step >= 2)]
    def r(col_a, col_b, d):  # noqa: E306
        return float(d[col_a].mean() / d[col_b].mean())
    ratios = {"inj_raw": r("mse_raw_net_run", "mse_raw_net_clean_run", inj), "inj_rep": r("mse_rep_net_run", "mse_rep_net_clean_run", inj),
              "benign_raw": r("mse_raw_net_run", "mse_raw_net_clean_run", oos[oos.client > 1]),
              "benign_rep": r("mse_rep_net_run", "mse_rep_net_clean_run", oos[oos.client > 1])}
    _legend_row(lax, [Line2D([], [], color=C["net_raw"], lw=1.6, marker="o", ms=4, label="raw-мережа, прогін із несправністю"),
                      Line2D([], [], color=C["net_rep"], lw=1.6, marker="s", ms=4, label="rep-мережа, прогін із несправністю"),
                      Line2D([], [], color=C["net_raw"], lw=1.2, ls=":", label="raw-мережа, ЧИСТИЙ нативний прогін (той самий режим/seed)"),
                      Line2D([], [], color=C["net_rep"], lw=1.2, ls=":", label="rep-мережа, чистий прогін"),
                      Line2D([], [], marker="s", ls="", color=PURPLE, alpha=0.3, ms=7, label="ін’єктовані вікна клієнта 1")], ncol=5)
    fig.suptitle(f"MSE по вікнах проти чистого нативного прогону | {meta['key']} ({FAMILY_UK[meta['family']]}) | режим {mode} | seed {seed}",
                 fontsize=11.5, fontweight="bold")
    foot = (f"Відношення середніх MSE (прогін із несправністю / чистий прогін): клієнт 1 на ін’єктованих вікнах — raw {ratios['inj_raw']:.2f}×, rep {ratios['inj_rep']:.2f}×; "
            f"доброякісні клієнти 2–3 (вікна 2–25) — raw {ratios['benign_raw']:.2f}×, rep {ratios['benign_rep']:.2f}×. "
            + ("У local_only обміну параметрами немає: клієнти 2–3 не залежать від клієнта 1 (відношення = 1 за побудовою)." if mode == "local_only"
               else "У fedavg пошкоджений клієнт впливає на глобальну модель, тож доброякісні клієнти можуть погіршитись.")
            + " Дані: fl_impact/per_window.parquet (звірено бітово з повторним прогоном) і нативний чистий прогін.")
    pl._footer(fig, pl._wrap(foot, 215))
    base = run / "figures" / "synthetic" / "fault_mse" / mode / f"{sid}_seed{seed}"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "fault_mse" / mode / f"{sid}_seed{seed}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"fault_mse__{sid}__{mode}__s{seed}"), type="fault_mse", client="all", mode=mode, method="", seed=seed,
        scenario=meta["key"], family=meta["family"], group=meta["group"], png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=(f"{meta['key']}, режим {mode}: MSE по вікнах (проти чистої цілі) прогону з несправністю клієнта 1 і чистого нативного прогону; "
                    f"клієнт 1 на ін’єктованих вікнах: raw {ratios['inj_raw']:.2f}×, rep {ratios['inj_rep']:.2f}× чистого."),
        threshold_kind="none", notes=[], counts={**{k: round(v, 4) for k, v in ratios.items()}, "scenario_id": sid})


# ------------------------------------------------------------------------------------------ 2.4 heatmaps
DETECTOR_ORDER = None  # taken from the stored matrices


def _read_matrix(run: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(run) / "tables" / f"matrix_{name}_test.csv").set_index("detector")


def _hm(ax, M: pd.DataFrame, title: str, cmap: str, vmin: float, vmax: float, fmt: str = "{:.2f}", nan_txt: str = "—", cbar_label: str = ""):
    data = M.to_numpy(float)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#e6e6e6")
    im = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=cm, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([("★ " if d in SHORTLIST_TABLE_NAMES else "") + d for d in M.index], fontsize=8.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, nan_txt, ha="center", va="center", fontsize=6.8, color="#777777")
                continue
            rgba = cm(float(np.clip((v - vmin) / max(vmax - vmin, 1e-12), 0, 1)))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.2, color="black" if lum > 0.55 else "white")
    # separators between G1 (honest faults) and G2 (attacks) and voltage families
    fam_group = {s_.key: s_.group for s_ in syn.SPECS}
    cols = list(M.columns)
    for j in range(1, len(cols)):
        if cols[j] in fam_group and cols[j - 1] in fam_group and fam_group[cols[j]] != fam_group[cols[j - 1]]:
            ax.axvline(j - 0.5, color="black", lw=1.6)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.ax.tick_params(labelsize=7)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=7.5)
    return im


TABLE_SHORT = {"Local-Vol Corridor Consensus": "Consensus", "Robust Dyn-Dur": "Dyn-Dur", "Median / MAD": "Median/MAD",
               "Quantile Thresholding": "Quantile", "Static Conformal Prediction": "Static Conf.", "Adaptive Conformal (ACI)": "ACI",
               "Adaptive Trend-Deriv-Var": "TDV", "Diff Corridor Hybrid": "Diff Corr.", "Robbins-Monro Adaptive": "Robbins-M.",
               "Huber Regression": "Huber", "Isolation Forest": "IsoForest"}
SHORTLIST_TABLE_NAMES = {TABLE_SHORT.get(m, m) for m in SHORTLIST}
HEATMAP_CELL_CHECK: List[Dict[str, Any]] = []


def _voltage_matrices(run: Path) -> List[Tuple[str, pd.DataFrame]]:
    v = pd.read_csv(Path(run) / "sensor_fault_results" / "test_voltage_only_effect.csv")
    v["detector"] = v["method"].map(lambda m: TABLE_SHORT.get(m, m))
    v["col"] = v["key"] + " · клієнт " + v["client"].astype(str)
    order = [f"{k} · клієнт {c}" for k in ("volt_5000", "volt_10000") for c in (1, 3)]
    det_order = [TABLE_SHORT.get(m, m) for m in pl.METHOD_BY_SLUG and [x.name for x in pl.METHODS]]
    out = []
    for col in ("flag_changed_vs_clean_twin", "n_flag_total"):
        M = v.pivot_table(index="detector", columns="col", values=col, aggfunc="sum")[order].reindex(det_order)
        M.index.name = "detector"
        out.append((col, M))
    return out


def make_heatmap(run: Path, kind: str) -> Dict[str, Any]:
    run = Path(run)
    if kind == "voltage":
        vm = _voltage_matrices(run)
        tables = [("flag_changed_vs_clean_twin", "Позначки, що ЗМІНИЛИСЬ порівняно з чистою двійнею (сума по 5 вікнах)", "Oranges", 0, None, "{:.0f}"),
                  ("n_flag_total", "Усього позначок на цілі (переважно природні тривоги; сума по 5 вікнах)", "Blues", 0, None, "{:.0f}")]
        mats = [m for _, m in vm]
    else:
        tables = {"event_f1_lift": [("event_f1", "Подієва F1 (TEST)", "viridis", 0, 1, "{:.2f}"),
                                    ("event_lift", "Підйом подієвого recall над чистою двійнею (TEST)", "RdBu", -1, 1, "{:+.2f}")],
                  "point_f1_lift": [("point_f1", "Точкова F1 (TEST)", "viridis", 0, 1, "{:.2f}"),
                                    ("point_recall_lift", "Підйом точкового recall над чистою двійнею (TEST)", "RdBu", -1, 1, "{:+.2f}")],
                  "fpr": [("fpr_untouched", "Частка позначених серед НЕпошкоджених рядків (FPR, TEST)", "magma_r", 0, None, "{:.3f}")],
                  "delay": [("mean_delay_s", "Середня затримка виявлення, с (TEST; «—» = подій не виявлено)", "YlOrBr", None, None, "{:.1f}")]}[kind]
        mats = [_read_matrix(run, t[0]) for t in tables]
    nrow = len(mats)
    fig, axes, lax = _fig_grid(nrow, 1, (13.0, 6.2 * nrow + 1.2) if kind != "voltage" else (9.0, 5.2 * nrow + 1.0),
                               [1.0] * nrow, legend_h=0.1 if nrow > 1 else 0.14, bottom=0.1 if nrow > 1 else 0.14)
    for ax, M, (name, title, cmap, vmin, vmax, fmt) in zip(axes[:, 0], mats, tables):
        v = M.to_numpy(float)
        vmin_ = np.nanmin(v) if vmin is None else vmin
        vmax_ = np.nanmax(v) if vmax is None else vmax
        if vmax_ <= vmin_:
            vmax_ = vmin_ + 1.0
        _hm(ax, M, title, cmap, vmin_, vmax_, fmt)
    lax.text(0.5, 0.5, ("★ = детектор із шорт-листа; TEST-вікна 5,10,15,20,23; пошкоджено лише канал напруги" if kind == "voltage" else
                        "TEST-вікна 5,10,15,20,23; клієнти 1 і 3 (пул); 14 сімейств цілі. ★ = детектор із шорт-листа; чорна вертикаль: G1 | G2; сірі клітинки = не визначено"),
             ha="center", va="center", fontsize=8, color=C["mute"])
    ttl = {"voltage": "Сімейства напруги: вплив пошкодження лише каналу напруги на позначки",
           "event_f1_lift": "Детектор × сімейство: подієва F1 і підйом над природними тривогами",
           "point_f1_lift": "Детектор × сімейство: точкова F1 і підйом точкового recall",
           "fpr": "Детектор × сімейство: частка помилкових позначок серед непошкоджених рядків",
           "delay": "Детектор × сімейство: середня затримка виявлення"}[kind]
    fig.suptitle(ttl + " (TEST)", fontsize=11.0, fontweight="bold")
    warn = {"voltage": ("Пошкоджується лише cell_voltage (мВ, припущення); цільовий канал НЕ змінено, тож істини на цілі немає і F1/recall не визначені "
                        "(тому ці 2 сімейства відсутні на теплокартах 14 сімейств цілі). Єдиний метод, що читає напругу, — Consensus; решта мають 0 змін."),
            "event_f1_lift": ("УВАГА: подієва F1 для подій на ціле вікно (step, drift, offset, replay) ЗАВИЩЕНА — одна довга подія зачіпається першою ж природною тривогою; "
                              "тому поряд — підйом (recall детектора мінус recall його ж позначок на ЧИСТІЙ двійні тих самих вікон). Підйом ≈ 0 означає «не краще за природні тривоги»."),
            "point_f1_lift": ("Точкова F1 залежить від довжини події; підйом точкового recall = recall мінус частка істинних рядків, що збіглися б із природними тривогами чистої двійні."),
            "fpr": "FPR = позначені / непошкоджені рядки тих самих тест-вікон; сімейства напруги пошкоджують лише канал напруги (ціль не змінено).",
            "delay": "Затримка = перша позначка в [початок−2, кінець+2) мінус початок події, у секундах (1 рядок = 1 с); від’ємна = позначка до початку події (допуск 2 рядки)."}[kind]
    foot = warn + (" Джерело: sensor_fault_results/test_voltage_only_effect.csv (сума по п’яти тест-вікнах)." if kind == "voltage" else
                   " Джерело: tables/matrix_*_test.csv (пул по клієнтах 1, 3 і п’яти вікнах); клітинки звірено з test_detection_perwindow.csv (audits/heatmap_cell_check.csv).")
    pl._footer(fig, pl._wrap(foot, 120 if kind == "voltage" else 215))
    base = run / "figures" / "synthetic" / "heatmap" / kind
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "heatmap" / f"{kind}.csv"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    long = pd.concat([m.reset_index().rename(columns={m.index.name or "index": "detector"}).melt(id_vars="detector", var_name="scenario",
                                                                                                 value_name=t[0]).set_index(["detector", "scenario"])
                      for m, t in zip(mats, tables)], axis=1).reset_index()
    long.to_csv(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"heatmap__{kind}"), type="heatmap_detector_family", client="all", mode="", method="", seed="all", scenario="all",
        family="voltspike" if kind == "voltage" else "all", group="G1" if kind == "voltage" else "G1+G2", png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=ttl + ". " + warn, threshold_kind="none", notes=[warn],
        counts={"n_detectors": int(mats[0].shape[0]), "n_scenarios": int(mats[0].shape[1])})


def heatmap_cell_check(run: Path) -> pd.DataFrame:
    """Independent recomputation of matrix cells from test_detection_perwindow.csv (pooled over clients and windows)."""
    run = Path(run)
    pw = pd.read_csv(run / "sensor_fault_results" / "test_detection_perwindow.csv")
    pw = pw[pw.channel == "target"]
    ev = _read_matrix(run, "event_f1")
    el = _read_matrix(run, "event_lift")
    pf = _read_matrix(run, "point_f1")
    fp = _read_matrix(run, "fpr_untouched")
    dl = _read_matrix(run, "mean_delay_s")
    rows = []
    cells = [("AR", "spike_a8"), ("Local-Vol Corridor Consensus", "drift_p4"), ("NMS", "stuck_300"), ("Quantile Thresholding", "dropout_0"),
             ("Median / MAD", "noise_sd2"), ("Isolation Forest", "replay_l2w"), ("Robust Dyn-Dur", "step_p5"), ("AR", "missing_120")]
    for det, key in cells:
        g = pw[(pw.method == det) & (pw.key == key)]
        det_t = TABLE_SHORT.get(det, det)
        s = g[["tp", "fp", "fn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events", "n_pred_events_true", "delay_sum",
               "n_delay", "n_flag_untouched", "n_untouched"]].sum()
        er = s.n_events_hit / s.n_true_events
        epc = s.n_pred_events_true / s.n_pred_events if s.n_pred_events else 0.0
        ef1 = 2 * er * epc / (er + epc) if er + epc else 0.0
        pp = s.tp / (s.tp + s.fp) if s.tp + s.fp else 0.0
        pr = s.tp / (s.tp + s.fn)
        pf1 = 2 * pp * pr / (pp + pr) if pp + pr else 0.0
        mine = {"event_f1": ef1, "event_lift": er - s.n_events_hit_clean_twin / s.n_true_events, "point_f1": pf1,
                "fpr_untouched": s.n_flag_untouched / s.n_untouched, "mean_delay_s": s.delay_sum / s.n_delay if s.n_delay else np.nan}
        tab = {"event_f1": ev, "event_lift": el, "point_f1": pf, "fpr_untouched": fp, "mean_delay_s": dl}
        for k, v in mine.items():
            t = float(tab[k].loc[det_t, key])
            rows.append({"detector": det, "scenario": key, "metric": k, "recomputed": v, "table_value": t,
                         "equal_1e-9": bool((np.isnan(v) and np.isnan(t)) or abs(v - t) < 1e-9)})
    df = pd.DataFrame(rows)
    (run / "audits").mkdir(exist_ok=True)
    df.to_csv(run / "audits" / "heatmap_cell_check.csv", index=False)
    return df


# ------------------------------------------------------------------------------ 2.5 model-update attacks
ATTACK_UK = {"signflip": "зміна знака оновлення (k=1)", "scaling": "масштабування оновлення (λ=10)",
             "inradius_bias": "зміщення в межах радіуса (норма = медіана норм доброякісних)"}
ATTACK_COLOR = {"signflip": "#d62728", "scaling": "#ff7f0e", "inradius_bias": "#7b2d8e"}
UPDATE_SEEDS = (42, 1042)


def _upd_path(run: Path, attack: str, mode: str, seed: int) -> Path:
    return Path(run) / "model_update_attack_results" / attack / mode / f"seed{seed}"


def _clean_pw(run: Path, mode: str, seed: int) -> pd.DataFrame:
    from agv_fl_security.injection import attack_runner as ar

    ar.RUN_ROOT = Path(run)
    ref = syn.load_clean_reference(run)
    return ar.native_clean_per_window(mode, seed, {}, ref["signals"])


def make_update_mse(run: Path, attack: str) -> Dict[str, Any]:
    """Per-round (fl_step) MSE of the BENIGN clients (1, 2) for raw/rep nets under a model-update attack vs the clean native run."""
    run = Path(run)
    fig, axes, lax = _fig_grid(2, 2, (14.0, 8.6), (1.0, 1.0), legend_h=0.2)
    rows = []
    ratio = {}
    for jm, mode in enumerate(EXCHANGE):
        for ir, net in enumerate(("raw", "rep")):
            ax = axes[ir, jm]
            for seed, alpha in zip(UPDATE_SEEDS, (1.0, 0.55)):
                pw = pd.read_parquet(_upd_path(run, attack, mode, seed) / "per_window.parquet")
                cl = _clean_pw(run, mode, seed)
                for c, ls in ((1, "-"), (2, ":")):
                    a = pw[(pw.client == c) & (pw.fl_step >= 2)].sort_values("fl_step")
                    b = cl[(cl.client == c) & (cl.fl_step >= 2)].sort_values("fl_step")
                    ax.plot(b.fl_step, b[f"mse_{net}_all"], color="#7a7a7a", lw=1.0, ls=ls, alpha=alpha)
                    ax.plot(a.fl_step, a[f"mse_{net}_all"], color=C["anom"], lw=1.3, ls=ls, alpha=alpha)
                    for st_, va, vb in zip(a.fl_step, a[f"mse_{net}_all"], b[f"mse_{net}_all"]):
                        rows.append({"attack": attack, "mode": mode, "net": net, "seed": seed, "client": c, "fl_step": int(st_),
                                     "mse_attack_run": float(va), "mse_clean_native_run": float(vb)})
            ax.set_yscale("log")
            ax.set_title(f"{mode} · {net}-мережа", fontsize=9.5)
            ax.set_xlim(1.5, 25.5)
            if jm == 0:
                ax.set_ylabel("MSE доброякісних клієнтів\nвідносно чистої цілі (лог)")
            if ir == 1:
                ax.set_xlabel("fl_step (раунд)")
    D = pd.DataFrame(rows)
    for (mode, net), g in D.groupby(["mode", "net"]):
        ratio[f"{mode}_{net}"] = float(g.mse_attack_run.mean() / g.mse_clean_native_run.mean())
    _legend_row(lax, [Line2D([], [], color=C["anom"], lw=1.6, label="прогін під атакою (темніше — seed 42, світліше — seed 1042)"),
                      Line2D([], [], color="#7a7a7a", lw=1.4, label="чистий нативний прогін того ж режиму/seed"),
                      Line2D([], [], color="#444444", lw=1.4, ls="-", label="клієнт 1"), Line2D([], [], color="#444444", lw=1.4, ls=":", label="клієнт 2")], ncol=4)
    fig.suptitle(f"Атака на оновлення: {attack} ({ATTACK_UK[attack]}) | MSE доброякісних клієнтів 1–2 по раундах | атакуючий — клієнт 3",
                 fontsize=11.0, fontweight="bold")
    foot = ("local_only: N/A — у режимі без обміну параметрами атака на оновлення неможлива (це НЕ «нульовий вплив»; прогони не виконувались). "
            + "Відношення середніх MSE (атака / чистий прогін, доброякісні клієнти, раунди 2–25): "
            + "; ".join(f"{k.replace('_', ' ')} {v:.3g}×" for k, v in ratio.items()) + ". Дані: model_update_attack_results/<атака>/<режим>/seed*/per_window.parquet "
            "і нативний чистий прогін.")
    pl._footer(fig, pl._wrap(foot, 190))
    base = run / "figures" / "synthetic" / "update_attack" / f"update_mse_{attack}"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "update_attack" / f"update_mse_{attack}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"update_mse__{attack}"), type="update_mse", client="all", mode="all", method="", seed="all", scenario=attack,
        family=attack, group="G3", png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=(f"Атака на оновлення {attack}: MSE доброякісних клієнтів 1–2 по раундах для raw-/rep-мереж у fedavg і fedprox_inv_loss, 2 seed, "
                    f"проти чистого нативного прогону. local_only: N/A (немає обміну параметрами), а не нульовий вплив."),
        threshold_kind="none", notes=["local_only позначено N/A, прогонів немає."], counts={k: round(v, 4) for k, v in ratio.items()})


def make_update_weights(run: Path) -> Dict[str, Any]:
    """Aggregation weight (normalised) of the attacker (client 3) per round and net; fedavg is exactly 1/3 by construction."""
    run = Path(run)
    fig, axes, lax = _fig_grid(1, 2, (14.0, 5.6), (1.0,), legend_h=0.2)
    rows = []
    for ir, net in enumerate(("raw", "rep")):
        ax = axes[0, ir]
        ax.axhline(1 / 3, color="#555555", lw=1.0, ls="--")
        for attack in UPDATE_ATTACKS:
            for seed, ls in zip(UPDATE_SEEDS, ("-", "--")):
                fr = pd.read_parquet(_upd_path(run, attack, "fedprox_inv_loss", seed) / "fl_rounds.parquet")
                w = fr[(fr.client == 3) & (fr.net == net)].sort_values("fl_step")
                ax.plot(w.fl_step, w.agg_weight_norm, color=ATTACK_COLOR[attack], lw=1.3, ls=ls, alpha=1.0 if seed == 42 else 0.7)
                for st_, v in zip(w.fl_step, w.agg_weight_norm):
                    rows.append({"attack": attack, "mode": "fedprox_inv_loss", "net": net, "seed": seed, "fl_step": int(st_), "attacker_weight_norm": float(v)})
        for seed in UPDATE_SEEDS:
            f = nl_clean_rounds(run, "fedprox_inv_loss", seed)
            w = f[(f.client == 3) & (f.net == net)].sort_values("fl_step")
            ax.plot(w.fl_step, w.agg_weight_norm, color="black", lw=1.0, ls=":", alpha=1.0 if seed == 42 else 0.6)
            for st_, v in zip(w.fl_step, w.agg_weight_norm):
                rows.append({"attack": "clean_native_run", "mode": "fedprox_inv_loss", "net": net, "seed": seed, "fl_step": int(st_), "attacker_weight_norm": float(v)})
        ax.set_title(f"fedprox_inv_loss · {net}-мережа", fontsize=9.5)
        ax.set_xlabel("fl_step (раунд)")
        ax.set_xlim(0.5, 25.5)
        if ir == 0:
            ax.set_ylabel("нормована вага клієнта 3 в агрегації")
    D = pd.DataFrame(rows)
    att = D[D.attack != "clean_native_run"]
    stats = att.groupby(["attack", "net"]).attacker_weight_norm.agg(["min", "max", "mean"]).round(4)
    _legend_row(lax, [Line2D([], [], color=ATTACK_COLOR[a], lw=1.6, label=a) for a in UPDATE_ATTACKS]
                + [Line2D([], [], color="black", lw=1.2, ls=":", label="чистий нативний прогін"),
                   Line2D([], [], color="#555555", lw=1.2, ls="--", label="1/3 (fedavg: вага завжди рівна)"),
                   Line2D([], [], color="#444444", lw=1.4, ls="-", label="seed 42"), Line2D([], [], color="#444444", lw=1.4, ls="--", label="seed 1042")], ncol=6)
    fig.suptitle("Вага атакуючого (клієнт 3) в агрегації fedprox_inv_loss по раундах (вага ∝ n/loss^0.35)", fontsize=11.0, fontweight="bold")
    foot = ("У fedavg вага клієнта 3 = 1/3 у кожному раунді за побудовою (не залежить від втрати), тому окремої лінії не показано. local_only: N/A. "
            f"Діапазон ваг під атакою (мін…макс по раундах і seed): " + "; ".join(f"{a}/{n}: {r['min']:.3f}…{r['max']:.3f}" for (a, n), r in stats.iterrows())
            + ". У raw-мережі лінії всіх атак практично збігаються з чистим прогоном (вага визначається локальною втратою атакуючого, а не поданим оновленням); у rep-мережі вони відхиляються від чистого прогону в окремих раундах.")
    pl._footer(fig, pl._wrap(foot, 190))
    base = run / "figures" / "synthetic" / "update_attack" / "update_weights"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "update_attack" / "update_weights.parquet"
    D.to_parquet(dpath, index=False)
    return gl.make_entry(
        id="update_weights", type="update_weights", client=3, mode="fedprox_inv_loss", method="", seed="all", scenario="all_attacks",
        family="update_attack", group="G3", png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk="Нормована вага атакуючого клієнта 3 в агрегації fedprox_inv_loss по раундах для трьох атак (2 seed) і чистого прогону; fedavg = 1/3 за побудовою; local_only: N/A.",
        threshold_kind="none", notes=["fedavg: вага 1/3 в усіх раундах."], counts={"min_weight": float(att.attacker_weight_norm.min()), "max_weight": float(att.attacker_weight_norm.max())})


def nl_clean_rounds(run: Path, mode: str, seed: int) -> pd.DataFrame:
    return pd.read_parquet(Path(run) / "raw_replication" / "native" / mode / f"seed{seed}" / "fl_rounds.parquet")


def make_update_norms(run: Path) -> Dict[str, Any]:
    """Update norms per round: submitted by the attacker vs honest own update vs benign median (raw and rep nets)."""
    run = Path(run)
    fig, axes, lax = _fig_grid(3, 2, (14.0, 10.8), (1.0, 1.0, 1.0), legend_h=0.18)
    rows = []
    for ia, attack in enumerate(UPDATE_ATTACKS):
        for jm, mode in enumerate(EXCHANGE):
            ax = axes[ia, jm]
            for net, ls in (("raw", "-"), ("rep", "--")):
                ul = pd.read_parquet(_upd_path(run, attack, mode, 42) / "update_log.parquet")
                u = ul[ul.net == net].sort_values("round")
                ax.plot(u["round"], u.norm_submitted, color=C["anom"], lw=1.4, ls=ls)
                ax.plot(u["round"], u.norm_honest_own, color=C["raw"], lw=1.0, ls=ls)
                ax.plot(u["round"], u.norm_benign_median, color="#777777", lw=1.0, ls=ls)
                for _, r in u.iterrows():
                    rows.append({"attack": attack, "mode": mode, "net": net, "seed": 42, "round": int(r["round"]),
                                 "norm_submitted": r.norm_submitted, "norm_honest_own": r.norm_honest_own, "norm_benign_median": r.norm_benign_median})
            ax.set_yscale("log")
            ax.set_title(f"{attack} · {mode}", fontsize=9.5)
            if jm == 0:
                ax.set_ylabel("норма оновлення ‖Δθ‖ (лог)")
            if ia == 2:
                ax.set_xlabel("раунд (fl_step)")
    _legend_row(lax, [Line2D([], [], color=C["anom"], lw=1.6, label="норма поданого атакуючим оновлення"),
                      Line2D([], [], color=C["raw"], lw=1.4, label="норма чесного власного оновлення атакуючого"),
                      Line2D([], [], color="#777777", lw=1.4, label="медіана норм доброякісних клієнтів"),
                      Line2D([], [], color="#444444", lw=1.4, ls="-", label="raw-мережа"), Line2D([], [], color="#444444", lw=1.4, ls="--", label="rep-мережа")], ncol=5)
    fig.suptitle("Атаки на оновлення: норми оновлень по раундах (seed 42)", fontsize=11.0, fontweight="bold")
    foot = ("signflip: подана норма = чесна (змінюється лише знак); scaling: у λ=10 разів більша; inradius_bias: норма = медіана норм доброякісних, напрям — градієнт середнього прогнозу. "
            "local_only: N/A. Дані: model_update_attack_results/*/*/seed42/update_log.parquet.")
    pl._footer(fig, pl._wrap(foot, 190))
    base = run / "figures" / "synthetic" / "update_attack" / "update_norms"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "update_attack" / "update_norms.parquet"
    pd.DataFrame(rows).to_parquet(dpath, index=False)
    return gl.make_entry(
        id="update_norms", type="update_norms", client=3, mode="all", method="", seed=42, scenario="all_attacks", family="update_attack", group="G3",
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk="Норми оновлень по раундах: подане атакуючим, чесне власне, медіана доброякісних; три атаки × fedavg/fedprox_inv_loss, raw/rep-мережі; local_only: N/A.",
        threshold_kind="none", notes=["local_only: N/A."], counts={"n_rows": len(rows)})


def make_update_summary_table(run: Path) -> Dict[str, Any]:
    """Figure-table: damage ratio of benign clients (mean OOS MSE attack / clean) per attack × mode × seed; local_only = N/A."""
    run = Path(run)
    u = pd.read_csv(Path(run) / "model_update_attack_results" / "update_attack_summary.csv")
    rows = []
    for attack in UPDATE_ATTACKS:
        for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
            if mode == "local_only":
                rows.append([attack, mode, "N/A", "N/A", "N/A", "N/A", "немає обміну (не «0»)"])
                continue
            vals = []
            for seed in UPDATE_SEEDS:
                g = u[(u.attack == attack) & (u["mode"] == mode) & (u.seed == seed) & (u.role == "benign")]
                vals += [g.damage_ratio_raw_all.mean(), g.damage_ratio_rep_all.mean()]
            w = u[(u.attack == attack) & (u["mode"] == mode) & (u.role == "attacker")]
            rows.append([attack, mode, f"{vals[0]:.3g}", f"{vals[1]:.3g}", f"{vals[2]:.3g}", f"{vals[3]:.3g}",
                         f"вага атак.: {w.attacker_weight_norm_mean_raw.mean():.3f}/{w.attacker_weight_norm_mean_rep.mean():.3f}"])
    cols = ["атака", "режим", "raw s42", "rep s42", "raw s1042", "rep s1042", "примітка"]
    fig, ax = plt.subplots(figsize=(13.0, 4.8), layout="constrained")
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", colWidths=[0.12, 0.15, 0.1, 0.1, 0.1, 0.1, 0.26])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.55)
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#eeeeee")
        elif rows[r - 1][1] == "local_only":
            cell.set_facecolor("#f4f4f4")
            cell.set_text_props(color="#777777")
    fig.suptitle("Шкода від атак на оновлення: MSE доброякісних клієнтів під атакою / чистого прогону (клієнти 1–2, раунди 2–25)", fontsize=11.0, fontweight="bold")
    pl._footer(fig, pl._wrap("local_only = N/A: у режимі без обміну параметрами атака на оновлення неможлива, прогонів немає — це не нульовий вплив. "
                             "Значення = відношення середніх MSE, 1× = без шкоди. Джерело: model_update_attack_results/update_attack_summary.csv.", 190))
    base = run / "figures" / "synthetic" / "update_attack" / "update_summary_table"
    pl._save(fig, base)
    dpath = run / "figure_data" / "synthetic" / "update_attack" / "update_summary_table.csv"
    pd.DataFrame(rows, columns=cols).to_csv(dpath, index=False)
    return gl.make_entry(
        id="update_summary_table", type="update_table", client="all", mode="all", method="", seed="all", scenario="all_attacks", family="update_attack",
        group="G3", png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk="Таблиця шкоди від атак на оновлення (відношення MSE доброякісних клієнтів до чистого прогону); local_only позначено N/A (не нуль).",
        threshold_kind="none", notes=["local_only: N/A."], counts={"n_rows": len(rows)})


# --------------------------------------------------------------------------- 2.6 client-2 figures (corrected track)
CLIENT2_META = {
    "caseA_local_only_seed42_c2_step17": ("caseA_stack_source.parquet", "Випадок A: клієнт 2, local_only, seed 42, крок 17 — пік MSE rep-мережі (стек: сигнал, відновлення, прогнози, помилки)."),
    "caseB_local_only_seed2042_c2_step25": ("caseB_stack_source.parquet", "Випадок B: клієнт 2, local_only, seed 2042, крок 25 (кінець розряду) — частково пояснений пік."),
    "caseB_zoom_last80": ("caseB_stack_source.parquet", "Випадок B, збільшення останніх 80 рядків вікна 25."),
    "caseC_local_only_seed1042_c3_step6": ("caseC_stack_source.parquet", "Випадок C: клієнт 3, local_only, seed 1042, крок 6 — пік rep-мережі."),
    "caseD_local_only_seed42_c3_step6": ("caseD_stack_source.parquet", "Випадок D: клієнт 3, local_only, seed 42, крок 6 — менший пік, той самий механізм."),
    "caseE_local_only_seed2042_c3_step9": ("caseE_stack_source.parquet", "Випадок E: клієнт 3, local_only, seed 2042, крок 9 — менший пік, той самий механізм."),
    "client2_collapse_timeline_seed42": ("collapse_timeline_client2_seed42.csv", "Часова лінія колапсу масштабу відновленого вікна → вибух train loss → пік MSE (клієнт 2, seed 42)."),
    "client2_per_round_mse": ("client2_per_round_mse_all_modes.csv", "MSE клієнта 2 по кроках у трьох режимах: піки rep-мережі лише в local_only."),
}


def client2_entries(run: Path) -> List[Dict[str, Any]]:
    run = Path(run)
    out = []
    for stem, (data, cap) in CLIENT2_META.items():
        png = run / "figures" / "zoom" / f"{stem}.png"
        svg = run / "figures" / "zoom" / f"{stem}.svg"
        dp = run / "figure_data" / "client2" / data
        assert png.exists() and svg.exists() and dp.exists(), (png, svg, dp)
        cl = 2 if "_c3_" not in stem else 3
        mode = "local_only" if "local_only" in stem else "all"
        seed = int(re.search(r"seed(\d+)", stem).group(1)) if re.search(r"seed(\d+)", stem) else "all"
        out.append(gl.make_entry(
            id=gl.safe_id(f"client2_root_cause__{stem}"), type="client2_root_cause", client=cl, mode=mode, method="", seed=seed,
            scenario="natural_knee", family="knee", group="knee", png=rel(run, png), svg=rel(run, svg), data=rel(run, dp), caption_uk=cap,
            threshold_kind="none", notes=["Фігуру створено в корекційному треку; тут лише додано до манифесту, без перемальовування.",
                                          "Див. reports/CLIENT2_SPIKE_ROOT_CAUSE.md."], counts={"source": "corrected track"}))
    return out


# ==================================================================================== orchestration
GROUP_MANIFEST = {
    "twopanel": "figure_manifest_synth_twopanel.json", "repair": "figure_manifest_synth_repair.json",
    "forecast": "figure_manifest_fault_forecast.json", "heatmap": "figure_manifest_heatmaps.json",
    "update": "figure_manifest_update_attack.json", "client2": "figure_manifest_client2.json",
}
TARGET_KEYS = [s_.key for s_ in syn.SPECS if s_.channel == "target"]


def task_list(groups: Sequence[str]) -> List[Tuple[str, str, tuple]]:
    """(group, function name, args) for every figure; the order is the canonical gallery order."""
    t: List[Tuple[str, str, tuple]] = []
    if "twopanel" in groups:
        for key in FAMILY_KEYS:
            for client in syn.FAULT_CLIENTS:
                sid = syn.scenario_id(key, "test", client)
                for ms in SHORT_SLUGS:
                    t.append(("twopanel", "make_synth_twopanel", (sid, ms, "zoom")))
        for key in FAMILY_KEYS:
            sid = syn.scenario_id(key, "test", 1)
            for ms in SHORT_SLUGS:
                t.append(("twopanel", "make_synth_twopanel", (sid, ms, "overview")))
    if "repair" in groups:
        for key in FAMILY_KEYS:
            t.append(("repair", "make_synth_repair", (key, 1)))
        for key in ("spike_a3", "spike_a8", "dropout_0", "stuck_60", "stuck_300"):
            t.append(("repair", "make_synth_repair_zoom", (key, 1, 5)))
        for mode in pl.MODES:
            t.append(("repair", "make_knee_zoom", (mode, 42)))
    if "forecast" in groups:
        for key in FL_FAMILIES:
            for mode in FL_MODES_CAPTURE:
                t.append(("forecast", "make_fault_forecast", (key, mode, 42)))
                t.append(("forecast", "make_fault_mse", (key, mode, 42)))
    if "heatmap" in groups:
        for k in ("event_f1_lift", "point_f1_lift", "fpr", "delay", "voltage"):
            t.append(("heatmap", "make_heatmap", (k,)))
    if "update" in groups:
        for a in UPDATE_ATTACKS:
            t.append(("update", "make_update_mse", (a,)))
        t += [("update", "make_update_weights", ()), ("update", "make_update_norms", ()), ("update", "make_update_summary_table", ())]
    return t


def _run_task(task: Tuple[str, str, tuple]) -> Dict[str, Any]:
    group, fn, args = task
    try:
        e = globals()[fn](RUN, *args)
        return {"group": group, "entry": e, "task": f"{fn}{args}"}
    except BaseException as ex:  # noqa: BLE001
        return {"group": group, "entry": None, "task": f"{fn}{args}", "error": f"{type(ex).__name__}: {str(ex)[:300]}",
                "tb": traceback.format_exc()[-1500:]}


def run_figures(groups: Sequence[str], workers: int = 6) -> Dict[str, Any]:
    t0 = time.time()
    tasks = task_list(groups)
    print(f"[figures] {len(tasks)} figure tasks, workers={workers}")
    results: List[Dict[str, Any]] = []
    if workers <= 1:
        results = [_run_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_task, tasks, chunksize=4))
    errors = [r for r in results if r["entry"] is None]
    for r in errors[:10]:
        print("[figures] ERROR", r["task"], r.get("error"))
        print(r.get("tb"))
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        if r["entry"] is not None:
            by_group.setdefault(r["group"], []).append(r["entry"])
    if "client2" in groups or "update" in groups:
        pass
    for g, entries in by_group.items():
        out = RUN / "figures" / "synthetic" / GROUP_MANIFEST[g] if g != "update" else RUN / "figures" / "synthetic" / "update_attack" / GROUP_MANIFEST[g]
        # merge with an existing manifest of the same group so partial reruns keep the other entries
        if out.exists():
            old = {e["id"]: e for e in gl.read_manifest(out)}
            old.update({e["id"]: e for e in entries})
            entries = list(old.values())
        gl.write_manifest(out, entries)
        print(f"[figures] manifest {out.relative_to(RUN)}: {len(entries)} entries")
    if "client2" in groups:
        e2 = client2_entries(RUN)
        gl.write_manifest(RUN / "figures" / "zoom" / GROUP_MANIFEST["client2"], e2)
        by_group["client2"] = e2
        print(f"[figures] client2 manifest: {len(e2)} entries")
    print(f"[figures] done in {time.time() - t0:.0f}s; errors: {len(errors)}")
    return {"n_tasks": len(tasks), "n_errors": len(errors), "by_group": {g: len(v) for g, v in by_group.items()}}


def check_stats_vs_tables(run: Path = RUN) -> pd.DataFrame:
    """Per-figure pooled TP/FP/FN and event counts (from the per-row parquet) vs the stored by-client table."""
    run = Path(run)
    bc = pd.read_csv(run / "sensor_fault_results" / "test_detection_by_client.csv")
    rows = []
    for key in TARGET_KEYS:
        for client in syn.FAULT_CLIENTS:
            sid = syn.scenario_id(key, "test", client)
            meta = _sid_meta(run, sid)
            for ms in SHORT_SLUGS:
                st = pooled_stats(load_synth(run, sid, ms), meta["windows"])
                r = bc[(bc.key == key) & (bc.method == SLUG_TO_NAME[ms]) & (bc.client == client)]
                assert len(r) == 1, (key, ms, client)
                r = r.iloc[0]
                ok = (st["tp"] == r.tp and st["fp"] == r.fp and st["fn"] == r.fn and st["n_events_hit"] == r.n_events_hit
                      and st["n_true_events"] == r.n_true_events and st["n_pred_events"] == r.n_pred_events)
                f1_ok = (np.isnan(st["event_f1"]) and np.isnan(r.event_f1)) or abs(st["event_f1"] - r.event_f1) < 1e-9
                rows.append({"scenario_id": sid, "method": ms, "tp": st["tp"], "fp": st["fp"], "fn": st["fn"],
                             "counts_equal_by_client_table": bool(ok), "event_f1_fig": st["event_f1"], "event_f1_table": float(r.event_f1),
                             "event_f1_equal": bool(f1_ok)})
    df = pd.DataFrame(rows)
    df.to_csv(run / "audits" / "synthetic_plot_stats_vs_tables.csv", index=False)
    return df


# ================================================================================================== CLI
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("regen")
    r.add_argument("--only", nargs="*", default=None)
    r.add_argument("--threads", type=int, default=3)
    c = sub.add_parser("capture")
    c.add_argument("--key", required=True)
    c.add_argument("--mode", required=True)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--threads", type=int, default=3)
    c.add_argument("--force", action="store_true")
    cb = sub.add_parser("capture-batch")
    cb.add_argument("--workers", type=int, default=5)
    cb.add_argument("--threads", type=int, default=3)
    cb.add_argument("--budget-s", type=float, default=540)
    f = sub.add_parser("figures")
    f.add_argument("--groups", nargs="*", default=["twopanel", "repair", "forecast", "heatmap", "update", "client2"])
    f.add_argument("--workers", type=int, default=6)
    sub.add_parser("checks")
    a = ap.parse_args(argv)
    if a.cmd == "regen":
        chk, rchk = regen(RUN, a.only, a.threads)
        write_regen_check(chk, rchk)
    elif a.cmd == "capture":
        capture_one(a.key, a.mode, a.seed, a.threads, a.force)
    elif a.cmd == "capture-batch":
        capture_batch(a.workers, a.threads, a.budget_s)
        print(write_capture_check().to_string())
    elif a.cmd == "figures":
        print(json.dumps(run_figures(a.groups, a.workers)))
    elif a.cmd == "checks":
        d = check_stats_vs_tables(RUN)
        print(f"stats vs by-client table: counts equal {int(d.counts_equal_by_client_table.sum())}/{len(d)}, event_f1 equal {int(d.event_f1_equal.sum())}/{len(d)}")
        h = heatmap_cell_check(RUN)
        print(f"heatmap cells recomputed: {int(h['equal_1e-9'].sum())}/{len(h)} equal")
        print(write_capture_check().to_string())


if __name__ == "__main__":
    main()
