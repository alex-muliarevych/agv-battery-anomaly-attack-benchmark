"""Detection-only replay of the notebook's per-window detection + repair on synthetic overlays (Change 29).

REPLAY CHOICE (documented, a cheap faithful proxy of the full pipeline): for every window the notebook's own
``ns.lstm_window_predict_and_metrics`` is applied to the (possibly CORRUPTED) window with the NATIVE raw-net
checkpoint of that window (local_only, seed 42, per client; the net was trained on the CLEAN history), then the
notebook's own ``ns.detect_enabled_methods`` is called with the carried RM / ACI / calibration states, then the
shared clean mask / calibration update exactly as ``run_streaming_fl_and_detection`` does it.  Detection results of
the replay on CLEAN windows are verified to equal the native per-window flag counts (audits/screen_clean_equivalence.csv).
For scenario replays the states entering the first injected window equal the clean-replay states (windows before it
are unchanged), so the replay starts there with the cached clean state (exact) and stops after the last injected window.

Stages:  python -m agv_fl_security.injection.screen --stage clean|dev|test [--threads 3]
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
    os.environ[_v] = str(_THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from agv_fl_security.injection import native_loader as nl  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402

WIN = syn.WINDOW
CKPT_MODE, CKPT_SEED = "local_only", 42


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


def make_safe_huber(ns):
    """Replacement for the notebook-namespace name ``HuberRegressor`` (the notebook source is NOT edited).

    The native pipeline has no handler for sklearn's ``ValueError: HuberRegressor convergence failed: l-BFGS-b solver
    terminated with ABNORMAL`` (raised on near-constant windows where the 1e-5 MAD floor blows the scaled features up);
    in the native pipeline that exception aborts the whole run.  The safe variant records the failure and falls back to a
    ridge least-squares fit on the same scaled features, so the replay can continue; every affected window is flagged in
    the results (``huber_failed``)."""
    from sklearn.linear_model import HuberRegressor, Ridge
    from sklearn.base import BaseEstimator

    class SafeHuber(HuberRegressor):
        failures: List[str] = []

        def fit(self, X, y, sample_weight=None):
            try:
                return super().fit(X, y, sample_weight=sample_weight)
            except ValueError as e:  # native would abort here
                SafeHuber.failures.append(str(e)[:80])
                r = Ridge(alpha=1.0).fit(X, y)
                self.coef_ = np.asarray(r.coef_, dtype=np.float64)
                self.intercept_ = float(r.intercept_)
                self.scale_ = 1.0
                self.n_iter_ = 0
                self.outliers_ = np.zeros(len(y), dtype=bool)
                self.n_features_in_ = X.shape[1]
                return self

    ns.HuberRegressor = SafeHuber
    return SafeHuber


@dataclasses.dataclass
class State:
    rm: float
    aci: float
    cal: Optional[np.ndarray]

    def copy(self) -> "State":
        return State(self.rm, self.aci, None if self.cal is None else self.cal.copy())


class Engine:
    """Holds the verbatim notebook namespace, the native raw-net checkpoints and the clean-replay cache."""

    def __init__(self, run_root: Path = nl.DEFAULT_RUN_ROOT, threads: int = _THREADS):
        import torch
        self.run_root = Path(run_root)
        self.ns = nl.load_native(run_root=self.run_root, threads=threads)
        scratch = self.run_root / "synthetic_overlays" / "_loader_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.cfg = nl.make_config(self.ns, self.run_root, results_dir=scratch, seed=CKPT_SEED)
        self.model = self.ns._build_forecast_model(self.cfg)
        self.active: List[str] = self.ns.get_active_methods(self.cfg)
        d = nl.results_dir_for(self.run_root, CKPT_MODE, CKPT_SEED)
        ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)
        self.sd: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for r in ck["index"]:
            if r["net"] == "raw" and r["kind"] == "pre_update_used_for_prediction":
                self.sd[(int(r["client"]) - 1, int(r["win_start"]))] = ck["states"][r["hash"]]
        assert len(self.sd) == 75, len(self.sd)
        self.native_pw = pd.read_parquet(d / "per_window.parquet")
        self.ref = syn.load_clean_reference(self.run_root, threads=threads)
        self.clean_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.state_in: Dict[Tuple[int, int], State] = {}
        self.cfg_nocap = dataclasses.replace(self.cfg, max_repair_ratio=1.0)
        self.safe_huber = make_safe_huber(self.ns)

    # --------------------------------------------------------------------------- one window
    def step(self, c: int, w: int, win: np.ndarray, vwin: np.ndarray, st: State) -> Tuple[Dict[str, Any], State]:
        ns, cfg = self.ns, self.cfg
        sd = self.sd[(c, (w - 1) * WIN)]
        n_fail0 = len(self.safe_huber.failures)
        pre_err, pre_pred, _ = ns.lstm_window_predict_and_metrics(win, sd, cfg, eval_target=win, reusable_model=self.model)
        det_map, rm, aci = ns.detect_enabled_methods(win, pre_err, cfg, st.cal, rm_state_thresh=st.rm,
                                                     aci_state_alpha=st.aci, volt_win=vwin)
        mask = ns._build_shared_clean_eval_mask(WIN, cfg.lstm_seq_len, det_map, cfg.clean_eval_guard_radius)
        new_cal = pre_err[mask] if np.any(mask) else pre_err
        cal = new_cal if st.cal is None else np.concatenate([st.cal, new_cal])[-cfg.window_size * 2:]
        out = {"det_map": det_map, "pre_err": pre_err, "pre_pred": pre_pred, "clean_mask": mask,
               "huber_failed": len(self.safe_huber.failures) > n_fail0}
        return out, State(float(rm), float(aci), cal)

    def initial_state(self) -> State:
        return State(self.cfg.rm_init_thresh, self.cfg.aci_base_alpha, None)

    # ----------------------------------------------------------------------------- replays
    def replay_clean(self) -> None:
        """Replay all 3 clients x 25 windows on the CLEAN signals; cache results and entering states."""
        for c in range(3):
            st = self.initial_state()
            for w in range(1, syn.N_WINDOWS + 1):
                lo = (w - 1) * WIN
                self.state_in[(c, w)] = st.copy()
                out, st = self.step(c, w, self.ref["signals"][c][lo:lo + WIN], self.ref["voltages"][c][lo:lo + WIN], st)
                self.clean_cache[(c, w)] = out

    def replay_scenario(self, ov: Dict[str, Any], client_1b: int) -> Dict[int, Dict[str, Any]]:
        """Replay ALL 25 windows sequentially (carried RM/ACI/calibration states) on one overlay (client 1-based).

        Returns {window: out} for the injected windows; windows before the first injection are asserted to reproduce the
        clean replay exactly (sanity check of the carried state)."""
        c = client_1b - 1
        wins = sorted(ov["meta"]["windows"]) if "meta" in ov else sorted(ov["windows"])
        tgt, vol = ov["target"], ov["voltage"]
        st = self.initial_state()
        res: Dict[int, Dict[str, Any]] = {}
        for w in range(1, syn.N_WINDOWS + 1):
            lo = (w - 1) * WIN
            out, st = self.step(c, w, tgt[lo:lo + WIN], vol[lo:lo + WIN], st)
            if w in wins:
                res[w] = out
            elif w < wins[0]:
                for m in self.active:
                    assert np.array_equal(out["det_map"][m][1] > 0, self.clean_cache[(c, w)]["det_map"][m][1] > 0), (w, m)
        return res

    # --------------------------------------------------------------------------- repair
    def repair(self, win: np.ndarray, out: Dict[str, Any], mask_override: Optional[np.ndarray] = None,
               severity: Optional[np.ndarray] = None, cap: bool = True) -> Tuple[np.ndarray, int]:
        cfg = self.cfg if cap else self.cfg_nocap
        det_map = out["det_map"]
        if mask_override is None:
            _, src_sc, _ = det_map[cfg.repair_method_source]
            mask, sev = src_sc > 0.0, src_sc
        else:
            mask, sev = mask_override, severity
        return self.ns.repair_window_hybrid(win, mask, cfg, lstm_pred_series=out["pre_pred"], severity_scores=sev)


# ---------------------------------------------------------------------------------------- clean equivalence
def clean_equivalence(eng: Engine, out_path: Path) -> pd.DataFrame:
    pw = eng.native_pw
    rows = []
    for c in range(3):
        for w in range(1, syn.N_WINDOWS + 1):
            sel = pw[(pw.client == c + 1) & (pw.fl_step == w)].iloc[0]
            det = eng.clean_cache[(c, w)]["det_map"]
            for m in eng.active:
                n_rep = int((det[m][1] > 0).sum())
                n_nat = int(sel["nflag__" + slug(m)])
                rows.append({"client": c + 1, "window": w, "method": m, "n_flag_replay": n_rep, "n_flag_native": n_nat,
                             "equal": n_rep == n_nat})
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


# ------------------------------------------------------------------------------------------- metrics
def window_metrics(flag: np.ndarray, eff: np.ndarray, level: np.ndarray, clean_flag: np.ndarray) -> Dict[str, Any]:
    """All inputs are length-600 arrays for ONE window; eff = EFFECTIVE truth mask in that window.

    ``clean_flag`` = the same detector's flags on the CLEAN twin of the window (natural alarms).  The ``*_clean_twin``
    counts use exactly the same rows/events, so (value - clean_twin value) is the lift over natural alarms."""
    n = len(flag)
    tp = int((flag & eff).sum())
    fp = int((flag & ~eff).sum())
    fn = int((~flag & eff).sum())
    tn = int((~flag & ~eff).sum())
    true_ev = syn.effective_events(eff, 2)
    pred_ev = syn.effective_events(flag, 2)
    d_eff = np.zeros(n, dtype=bool)
    for (ts, te) in true_ev:
        d_eff[max(0, ts - 2):min(n, te + 2)] = True
    hit = hit_twin = 0
    delays: List[int] = []
    for (s, e) in true_ev:
        a, b = max(0, s - 2), min(n, e + 2)
        fl = np.flatnonzero(flag[a:b])
        if len(fl):
            hit += 1
            delays.append(int(a + fl[0] - s))
        if clean_flag[a:b].any():
            hit_twin += 1
    pred_true = sum(1 for (s, e) in pred_ev if d_eff[s:e].any())
    unt = ~eff
    return {
        "n_eff": int(eff.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_true_events": len(true_ev),
        "n_events_hit": hit, "n_events_hit_clean_twin": hit_twin, "n_pred_events": len(pred_ev),
        "n_pred_events_true": pred_true,
        "delay_sum": float(np.sum(delays)) if delays else 0.0, "n_delay": len(delays),
        "n_flag_total": int(flag.sum()), "n_untouched": int(unt.sum()), "n_flag_untouched": int((flag & unt).sum()),
        "n_flag_untouched_clean_twin": int((clean_flag & unt).sum()), "tp_clean_twin": int((clean_flag & eff).sum()),
    }


def level_rank_metrics(levels: np.ndarray, eff: np.ndarray) -> Tuple[float, float]:
    if eff.sum() == 0 or eff.all() or np.ptp(levels) == 0:
        return float("nan"), float("nan")
    try:
        return float(roc_auc_score(eff, levels)), float(average_precision_score(eff, levels))
    except ValueError:
        return float("nan"), float("nan")


def f1(p: float, r: float) -> float:
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def aggregate_counts(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Pool per-window counts over `keys` groups and derive point/event metrics."""
    sum_cols = ["n_eff", "tp", "fp", "fn", "tn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events",
                "n_pred_events_true", "delay_sum", "n_delay", "n_flag_total", "n_untouched", "n_flag_untouched",
                "n_flag_untouched_clean_twin", "tp_clean_twin"]
    g = df.groupby(keys, as_index=False)[sum_cols].sum()
    g["n_windows"] = df.groupby(keys).size().values
    g["point_precision"] = g.tp / (g.tp + g.fp).replace(0, np.nan)
    g["point_recall"] = g.tp / (g.tp + g.fn).replace(0, np.nan)
    g["point_f1"] = [f1(0 if np.isnan(p) else p, 0 if np.isnan(r) else r) if (g.tp[i] + g.fn[i]) > 0 else np.nan
                     for i, (p, r) in enumerate(zip(g.point_precision, g.point_recall))]
    g["fpr_untouched"] = g.n_flag_untouched / g.n_untouched.replace(0, np.nan)
    g["fpr_untouched_clean_twin"] = g.n_flag_untouched_clean_twin / g.n_untouched.replace(0, np.nan)
    g["event_recall"] = g.n_events_hit / g.n_true_events.replace(0, np.nan)
    g["event_precision"] = g.n_pred_events_true / g.n_pred_events.replace(0, np.nan)
    g["event_f1"] = [f1(0 if np.isnan(p) else p, 0 if np.isnan(r) else r) if g.n_true_events[i] > 0 else np.nan
                     for i, (p, r) in enumerate(zip(g.event_precision, g.event_recall))]
    g["mean_delay_s"] = g.delay_sum / g.n_delay.replace(0, np.nan)
    g["event_recall_clean_twin"] = g.n_events_hit_clean_twin / g.n_true_events.replace(0, np.nan)
    g["event_lift"] = g.event_recall - g.event_recall_clean_twin
    g["point_recall_clean_twin"] = g.tp_clean_twin / g.n_eff.replace(0, np.nan)
    g["point_recall_lift"] = g.point_recall - g.point_recall_clean_twin
    return g


# ------------------------------------------------------------------------------------------- stages
def scenario_rows(eng: Engine, sid: str, shortlist: Optional[List[str]] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns (detection rows, repair rows, level-rank rows) for a scenario (all detectors, all injected windows)."""
    ov = syn.load_overlay(eng.run_root, sid)
    meta = ov["meta"]
    c1 = meta["client"]
    c = c1 - 1
    res = eng.replay_scenario(ov, c1)
    det_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    lvl_rows: List[Dict[str, Any]] = []
    for w, out in res.items():
        lo = (w - 1) * WIN
        eff = ov["mask_effective"][lo:lo + WIN]
        clean_out = eng.clean_cache[(c, w)]
        base = {"scenario_id": sid, "key": meta["key"], "family": meta["family"], "group": meta["group"],
                "channel": meta["channel"], "set": meta["set"], "client": c1, "window": w}
        for m in eng.active:
            flag = out["det_map"][m][1] > 0
            cflag = clean_out["det_map"][m][1] > 0
            row = window_metrics(flag, eff, out["det_map"][m][0], cflag)   # voltage-only: eff empty (target untouched)
            row.update(base)
            row["huber_failed"] = bool(out["huber_failed"])
            row["method"] = m
            row["n_flag_clean_twin_window"] = int(cflag.sum())
            row["flag_changed_vs_clean_twin"] = int((flag != cflag).sum())
            det_rows.append(row)
            auc, ap = level_rank_metrics(out["det_map"][m][0], eff)
            lvl_rows.append({**base, "method": m, "auroc_level": auc, "auprc_level": ap, "n_eff": int(eff.sum())})
        clean_win = ov["clean_target"][lo:lo + WIN]
        cor_win = ov["target"][lo:lo + WIN]          # voltage-only scenarios: target == clean (false-repair probe)
        variants: Dict[str, Tuple[np.ndarray, int]] = {}
        variants["native"] = eng.repair(cor_win, out)                       # Consensus mask, notebook cap 20 %
        sev_or = np.abs(cor_win - clean_win)
        if eff.any():
            variants["oracle_capped"] = eng.repair(cor_win, out, mask_override=eff.copy(), severity=sev_or)
            variants["oracle_uncapped"] = eng.repair(cor_win, out, mask_override=eff.copy(), severity=sev_or, cap=False)
        else:
            variants["oracle_capped"] = (cor_win.copy(), 0)
            variants["oracle_uncapped"] = (cor_win.copy(), 0)
        variants["no_repair"] = (cor_win.copy(), 0)
        for dname in shortlist or []:
            sc = out["det_map"][dname][1]
            variants["mask_" + slug(dname)] = eng.repair(cor_win, out, mask_override=sc > 0.0, severity=sc)
        valid = np.arange(WIN) >= eng.cfg.lstm_seq_len
        on = eff & valid
        off = (~eff) & valid
        e0 = cor_win - clean_win
        for vname, (rep, nrep) in variants.items():
            err = rep - clean_win
            changed = rep != cor_win
            rep_rows.append({
                **base, "variant": vname, "n_masked": int(nrep), "n_eff": int(eff.sum()),
                "mae_on_corrupted": float(np.abs(err[on]).mean()) if on.any() else float("nan"),
                "rmse_on_corrupted": float(np.sqrt((err[on] ** 2).mean())) if on.any() else float("nan"),
                "mae_before_on_corrupted": float(np.abs(e0[on]).mean()) if on.any() else float("nan"),
                "sse_on_corrupted": float((err[on] ** 2).sum()), "n_on_corrupted": int(on.sum()),
                "mae_on_untouched": float(np.abs(err[off]).mean()),
                "sse_on_untouched": float((err[off] ** 2).sum()), "n_on_untouched": int(off.sum()),
                "n_changed": int(changed.sum()),
                "n_false_repair": int((changed & ~eff).sum()),      # changed rows that were clean
                "n_damaging": int((np.abs(err) > np.abs(e0))[valid].sum()),
                "n_damaging_on_corrupted": int(((np.abs(err) > np.abs(e0)) & on).sum()),
                "n_jump_gt2_after": int((np.abs(np.diff(rep)) > 2).sum()),
                "n_jump_gt2_clean": int((np.abs(np.diff(clean_win)) > 2).sum()),
                "n_jump_gt2_corrupted": int((np.abs(np.diff(cor_win)) > 2).sum()),
            })
        # natural false-repair baseline: native repair on the CLEAN twin (same window, no injection)
        rep_c, nrep_c = eng.repair(clean_win, clean_out)
        ch_c = rep_c != clean_win
        rep_rows.append({**base, "variant": "native_on_clean_twin", "n_masked": int(nrep_c), "n_eff": 0,
                         "mae_on_untouched": float(np.abs(rep_c - clean_win)[valid].mean()),
                         "sse_on_untouched": float(((rep_c - clean_win)[valid] ** 2).sum()), "n_on_untouched": int(valid.sum()),
                         "n_changed": int(ch_c.sum()), "n_false_repair": int(ch_c.sum()),
                         "n_jump_gt2_after": int((np.abs(np.diff(rep_c)) > 2).sum()),
                         "n_jump_gt2_clean": int((np.abs(np.diff(clean_win)) > 2).sum())})
    return det_rows, rep_rows, lvl_rows


def knee_control(eng: Engine, out_path: Path) -> pd.DataFrame:
    """Flag rates of every detector on CLEAN windows (no injection): windows 21-25 vs 2-20 per client."""
    rows = []
    for c in range(3):
        for m in eng.active:
            rate = np.array([float((eng.clean_cache[(c, w)]["det_map"][m][1] > 0).mean()) for w in range(1, syn.N_WINDOWS + 1)])
            rows.append({"client": c + 1, "method": m, "flag_rate_w2_20": float(rate[1:20].mean()),
                         "flag_rate_w21_25": float(rate[20:25].mean()),
                         "ratio_w21_25_over_w2_20": float(rate[20:25].mean() / rate[1:20].mean()) if rate[1:20].mean() > 0 else float("nan"),
                         "flag_rate_w1": float(rate[0]),
                         **{f"w{w}": float(rate[w - 1]) for w in range(1, syn.N_WINDOWS + 1)}})
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def stage_clean(eng: Engine, run_root: Path) -> None:
    t0 = time.time()
    eng.replay_clean()
    print(f"clean replay {time.time() - t0:.1f}s")
    df = clean_equivalence(eng, run_root / "audits" / "screen_clean_equivalence.csv")
    print("clean equivalence: rows", len(df), "equal", int(df.equal.sum()), "not equal", int((~df.equal).sum()))
    knee_control(eng, run_root / "sensor_fault_results" / "knee_control.csv")


def run_stage(stage: str, run_root: Path, threads: int, only: Optional[List[str]] = None, budget_s: float = 1e9) -> None:
    run_root = Path(run_root)
    out_dir = run_root / "sensor_fault_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_root / "audits").mkdir(parents=True, exist_ok=True)
    eng = Engine(run_root, threads)
    stage_clean(eng, run_root)
    if stage == "clean":
        return
    part = out_dir / f"_parts_{stage}"
    part.mkdir(exist_ok=True)
    idx = pd.read_csv(run_root / "synthetic_overlays" / "index.csv")
    idx = idx[idx["set"] == stage]
    shortlist: Optional[List[str]] = None
    if stage == "test":
        sl = out_dir / "shortlist.json"
        if not sl.exists():
            raise SystemExit("shortlist.json missing: run the dev stage and `--stage shortlist` first (no tuning on test)")
        shortlist = json.loads(sl.read_text())["shortlist"]
    t0 = time.time()
    for sid in idx.scenario_id:
        if only and sid not in only:
            continue
        done = part / f"{sid}.json"
        if done.exists():
            continue
        if time.time() - t0 > budget_s:
            print(f"[budget] stopping before {sid}; rerun to resume")
            break
        ts = time.time()
        det, rep, lvl = scenario_rows(eng, sid, shortlist)
        done.write_text(json.dumps({"det": det, "rep": rep, "lvl": lvl, "runtime_s": time.time() - ts}))
        print(f"[{stage}] {sid} done {time.time() - ts:.1f}s")
    assemble(stage, run_root)


def assemble(stage: str, run_root: Path) -> None:
    out_dir = Path(run_root) / "sensor_fault_results"
    part = out_dir / f"_parts_{stage}"
    idx = pd.read_csv(Path(run_root) / "synthetic_overlays" / "index.csv")
    idx = idx[idx["set"] == stage]
    det, rep, lvl, missing = [], [], [], []
    for sid in idx.scenario_id:
        f = part / f"{sid}.json"
        if not f.exists():
            missing.append(sid)
            continue
        d = json.loads(f.read_text())
        det += d["det"]
        rep += d["rep"]
        lvl += d["lvl"]
    if missing:
        print(f"[{stage}] NOT RUN scenarios: {len(missing)}")
    (out_dir / f"{stage}_missing_scenarios.json").write_text(json.dumps(missing))
    if not det:
        return
    D = pd.DataFrame(det)
    D.to_csv(out_dir / f"{stage}_detection_perwindow.csv", index=False)
    L = pd.DataFrame(lvl)
    L.to_csv(out_dir / f"{stage}_levelrank_perwindow.csv", index=False)
    pd.DataFrame(rep).to_csv(out_dir / f"{stage}_repair_perwindow.csv", index=False)
    target = D[D.channel == "target"]
    agg = aggregate_counts(target, ["key", "family", "group", "method"])
    aggc = aggregate_counts(target, ["key", "family", "group", "method", "client"])
    auc = L[L.channel == "target"].groupby(["key", "method"], as_index=False)[["auroc_level", "auprc_level"]].mean()
    agg = agg.merge(auc, on=["key", "method"], how="left")
    agg.to_csv(out_dir / ("dev_screen.csv" if stage == "dev" else "test_detection.csv"), index=False)
    aggc.to_csv(out_dir / f"{stage}_detection_by_client.csv", index=False)
    # per-placement (window) spread of event_f1 / point_f1
    pw = aggregate_counts(target, ["key", "method", "client", "window"])
    pw.to_csv(out_dir / f"{stage}_detection_by_placement.csv", index=False)
    vol = D[D.channel == "voltage"]
    if len(vol):
        v = vol.groupby(["key", "method", "client"], as_index=False)[
            ["n_flag_total", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin"]].sum()
        v.to_csv(out_dir / f"{stage}_voltage_only_effect.csv", index=False)


MANDATORY = ["Robust Dyn-Dur", "NMS", "Local-Vol Corridor Consensus", "Median / MAD", "Quantile Thresholding"]


def make_shortlist(run_root: Path) -> Dict[str, Any]:
    """Predeclared rule (protocol-synthetic.md): 5 mandatory detectors + top-2 others by DEV mean event-F1 over the
    target-channel dev scenarios with >= 1 true event (pooled over placements and clients); ties: mean point-F1, name."""
    out_dir = Path(run_root) / "sensor_fault_results"
    dev = pd.read_csv(out_dir / "dev_screen.csv")
    dev = dev[dev.n_true_events > 0]
    g = dev.groupby("method").agg(mean_event_f1=("event_f1", "mean"), mean_point_f1=("point_f1", "mean"),
                                  n_scenarios=("key", "nunique")).reset_index()
    others = g[~g.method.isin(MANDATORY)].sort_values(["mean_event_f1", "mean_point_f1", "method"],
                                                     ascending=[False, False, True])
    top2 = others.head(2).method.tolist()
    names = {r.method: r for r in g.itertuples()}
    mand = [m for m in MANDATORY if m in names]
    sl = {"rule": "mandatory(5) + top-2 others by DEV mean event-F1 (tie: mean point-F1, name)",
          "shortlist": MANDATORY + top2, "mandatory": MANDATORY, "top2_others": top2,
          "dev_ranking": g.sort_values("mean_event_f1", ascending=False).to_dict("records")}
    (out_dir / "shortlist.json").write_text(json.dumps(sl, indent=2))
    return sl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["clean", "dev", "shortlist", "test"])
    ap.add_argument("--run-root", default=str(nl.DEFAULT_RUN_ROOT))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--budget-s", type=float, default=1e9)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.stage == "shortlist":
        print(json.dumps(make_shortlist(Path(a.run_root))["shortlist"]))
        return
    run_stage(a.stage, Path(a.run_root), a.threads, a.only, a.budget_s)


if __name__ == "__main__":
    main()
