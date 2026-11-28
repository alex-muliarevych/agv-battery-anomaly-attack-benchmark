"""LVC: level-voltage consistency check (Change 30, NEW method; not RCX / ATX / VG8).  CAUSAL-POINT.

Frozen design: ``protocols/hybrid_predeclare.md`` (written before any evaluation).  The target channel of Olena's task
(`battery_value_64`, integer level) is a near-linear function of the pack voltage (level ~= a V_mV + b).  A target-only
tamper (or a voltage-only tamper) breaks that map; a CAUSAL trailing median of the residual flags the inconsistency.

  residual   r_t = y_t - (a V_t + b)
  score      s_t = | median(r_{t-14..t}) |      (trailing 15 samples; the first 14 samples use the available ones)
  threshold  thr = max(1.0, q0.999 of s on the calibration rows)
  flag       s_t > thr

LVC    (primary, independent of the evaluated client): OLS (a, b) and the q0.999 on the rows of the OTHER two clients'
       evaluation range ([1000, 16000) of each file = 15 000 rows), excluding client-2 rows with V < 38 000 mV
       (documented end-of-discharge knee / stale tail).
LVC-C  (sensitivity): (a, b) and q0.999 on the evaluated client's own windows 0-1 (rows 0-1199 of its range = trusted
       commissioning; never DEV / TEST / CONFIRM windows).

Detection metrics are computed with ``olena29.screen.window_metrics / aggregate_counts / level_rank_metrics`` (one metric
code path for all Change 30 numbers).  Stage CLI:  python -m agv_fl_security.olena30.lvc --stage eval
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

WIN_TRAIL = 15            # trailing median length (samples)
THR_FLOOR = 1.0           # level units
Q_THR = 0.999
KNEE_MV = 38000.0         # client-2 calibration rows below this voltage are excluded (LVC only)
KNEE_CLIENT = 1           # 0-based index of client 2
OWN_ROWS = 1200           # LVC-C: windows 0-1 of the evaluated client's range (2 x 600 rows)
WINDOW = 600
N_WINDOWS = 25

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
C29 = REPO / "research_artifacts" / "olena-new-benchmark" / "r1-20261122"
OUT = C30 / "our_methods" / "lvc"
VARIANTS = ("LVC", "LVC-C")


@dataclasses.dataclass(frozen=True)
class LVCCal:
    a: float
    b: float
    thr: float
    q999: float
    n_rows: int
    n_excluded: int
    source: str
    resid_sd: float = float("nan")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ------------------------------------------------------------------------------------------------ core (causal)
def residual(level: np.ndarray, volt: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.asarray(level, dtype=np.float64) - (a * np.asarray(volt, dtype=np.float64) + b)


def trailing_median(x: np.ndarray, win: int = WIN_TRAIL) -> np.ndarray:
    """Causal trailing median over [t-win+1, t]; the first win-1 samples use the samples available so far."""
    return pd.Series(np.asarray(x, dtype=np.float64)).rolling(win, min_periods=1).median().to_numpy()


def score(level: np.ndarray, volt: np.ndarray, a: float, b: float, win: int = WIN_TRAIL) -> np.ndarray:
    """s_t = |trailing median of the residual|; uses samples <= t only."""
    return np.abs(trailing_median(residual(level, volt, a, b), win))


def fit_ols(level: np.ndarray, volt: np.ndarray) -> Tuple[float, float]:
    A = np.column_stack([np.asarray(volt, dtype=np.float64), np.ones(len(volt))])
    coef = np.linalg.lstsq(A, np.asarray(level, dtype=np.float64), rcond=None)[0]
    return float(coef[0]), float(coef[1])


def flags(level: np.ndarray, volt: np.ndarray, cal: LVCCal) -> Tuple[np.ndarray, np.ndarray]:
    s = score(level, volt, cal.a, cal.b)
    return s > cal.thr, s


# ------------------------------------------------------------------------------------------------ calibration
def calibrate_rows(levels: List[np.ndarray], volts: List[np.ndarray], keep: List[np.ndarray], source: str) -> LVCCal:
    """OLS on the kept rows of all series; thr from the trailing-median score of each series (continuous), kept rows only."""
    lv = np.concatenate([np.asarray(l, dtype=np.float64)[k] for l, k in zip(levels, keep)])
    vv = np.concatenate([np.asarray(v, dtype=np.float64)[k] for v, k in zip(volts, keep)])
    a, b = fit_ols(lv, vv)
    s_all = np.concatenate([score(l, v, a, b)[k] for l, v, k in zip(levels, volts, keep)])
    q = float(np.quantile(s_all, Q_THR))
    n_tot = int(sum(len(l) for l in levels))
    return LVCCal(a=a, b=b, thr=max(THR_FLOOR, q), q999=q, n_rows=int(len(lv)), n_excluded=n_tot - int(len(lv)),
                  source=source, resid_sd=float(np.std(lv - (a * vv + b))))


def calibrate_loso(levels: np.ndarray, volts: np.ndarray, held: int) -> LVCCal:
    """LVC: calibration on the two clients other than ``held`` (0-based); client-2 rows with V < 38 000 mV excluded.

    ``levels`` / ``volts`` have shape (3, n).  No row of ``held`` is read."""
    others = [c for c in range(levels.shape[0]) if c != held]
    keep = []
    for c in others:
        k = np.ones(levels.shape[1], dtype=bool)
        if c == KNEE_CLIENT:
            k &= np.asarray(volts[c], dtype=np.float64) >= KNEE_MV
        keep.append(k)
    return calibrate_rows([levels[c] for c in others], [volts[c] for c in others], keep,
                          source=f"LOSO: clients {[c + 1 for c in others]} full evaluation range, client-2 V<{KNEE_MV:.0f} excluded")


def calibrate_own(level: np.ndarray, volt: np.ndarray, rows: int = OWN_ROWS) -> LVCCal:
    """LVC-C: calibration on the evaluated client's own windows 0-1 (rows 0..rows-1 of its evaluation range)."""
    l, v = np.asarray(level)[:rows], np.asarray(volt)[:rows]
    return calibrate_rows([l], [v], [np.ones(len(l), dtype=bool)], source=f"own windows 0-1 (rows 0-{rows - 1})")


def calibrations(levels: np.ndarray, volts: np.ndarray) -> Dict[str, List[LVCCal]]:
    return {"LVC": [calibrate_loso(levels, volts, c) for c in range(3)],
            "LVC-C": [calibrate_own(levels[c], volts[c]) for c in range(3)]}


# ------------------------------------------------------------------------------------------------ evaluation
def _load_clean(c29_root: Path = C29) -> Tuple[np.ndarray, np.ndarray]:
    z = np.load(Path(c29_root) / "synthetic_overlays" / "_clean_reference.npz", allow_pickle=False)
    return z["signals"].astype(np.float64), z["voltages"].astype(np.float64)


def natural_tables(levels, volts, cals) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean-data flags: per (variant, client, window) and the summary with flags per 1000 rows and the knee ratio."""
    rows, summ = [], []
    for var in VARIANTS:
        for c in range(3):
            f, s = flags(levels[c], volts[c], cals[var][c])
            rate = np.array([f[w * WINDOW:(w + 1) * WINDOW].mean() for w in range(N_WINDOWS)])
            for w in range(N_WINDOWS):
                rows.append({"variant": var, "client": c + 1, "window": w + 1, "n_flag": int(f[w * WINDOW:(w + 1) * WINDOW].sum()),
                             "flag_rate": float(rate[w]), "mean_score": float(s[w * WINDOW:(w + 1) * WINDOW].mean())})
            den = float(rate[1:20].mean())
            summ.append({"variant": var, "client": c + 1, "n_rows": int(len(f)), "n_flag": int(f.sum()),
                         "flags_per_1000_rows": float(1000 * f.mean()),
                         "flags_per_1000_rows_w1_20": float(1000 * rate[:20].mean()),
                         "flag_rate_w2_20": den, "flag_rate_w21_25": float(rate[20:25].mean()),
                         "ratio_w21_25_over_w2_20": float(rate[20:25].mean() / den) if den > 0 else float("nan"),
                         "flag_rate_w1": float(rate[0]), "max_score": float(s.max()), "q999_score": float(np.quantile(s, 0.999)),
                         "thr": float(cals[var][c].thr),
                         "n_flag_rows_with_V_lt_38000": int((f & (volts[c] < KNEE_MV)).sum()),
                         "n_rows_with_V_lt_38000": int((volts[c] < KNEE_MV).sum())})
    return pd.DataFrame(rows), pd.DataFrame(summ)


def eval_overlays(levels, volts, cals, c29_root: Path = C29, sets=("dev", "test")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from agv_fl_security.olena29 import screen as scr
    from agv_fl_security.olena29 import synthetic as syn
    idx = pd.read_csv(Path(c29_root) / "synthetic_overlays" / "index.csv")
    idx = idx[idx["set"].isin(sets)]
    clean_flags = {(v, c): flags(levels[c], volts[c], cals[v][c]) for v in VARIANTS for c in range(3)}
    det, lvl = [], []
    for r in idx.itertuples():
        ov = syn.load_overlay(c29_root, r.scenario_id)
        meta = ov["meta"]
        c = int(meta["client"]) - 1
        for var in VARIANTS:
            f, s = flags(ov["target"], ov["voltage"], cals[var][c])
            cf, _ = clean_flags[(var, c)]
            for w in meta["windows"]:
                lo = (w - 1) * WINDOW
                sl = slice(lo, lo + WINDOW)
                for truth, eff in (("target", ov["mask_effective"][sl]), ("voltage", ov["mask_voltage_effective"][sl])):
                    row = scr.window_metrics(f[sl], eff, s[sl], cf[sl])
                    row.update({"scenario_id": r.scenario_id, "key": r.key, "family": r.family, "group": r.group, "channel": r.channel,
                                "set": r.set, "client": c + 1, "window": int(w), "method": var, "truth": truth,
                                "n_flag_clean_twin_window": int(cf[sl].sum()), "flag_changed_vs_clean_twin": int((f[sl] != cf[sl]).sum())})
                    det.append(row)
                    auc, ap = scr.level_rank_metrics(s[sl], eff)
                    lvl.append({"scenario_id": r.scenario_id, "key": r.key, "family": r.family, "group": r.group, "channel": r.channel,
                                "set": r.set, "client": c + 1, "window": int(w), "method": var, "truth": truth,
                                "auroc_level": auc, "auprc_level": ap, "n_eff": int(eff.sum())})
    return pd.DataFrame(det), pd.DataFrame(lvl)


def aggregate(det: pd.DataFrame, lvl: pd.DataFrame, out: Path) -> Dict[str, pd.DataFrame]:
    from agv_fl_security.olena29 import screen as scr
    res = {}
    # target-channel families judged on the target mask; voltage-only controls judged on the voltage mask
    tg = det[(det.channel == "target") & (det.truth == "target")]
    vo = det[(det.channel == "voltage") & (det.truth == "voltage")]
    use = pd.concat([tg, vo], ignore_index=True)
    ul = lvl.merge(use[["scenario_id", "window", "method", "truth"]].drop_duplicates(), on=["scenario_id", "window", "method", "truth"])
    auc = ul.groupby(["key", "set", "method"], as_index=False)[["auroc_level", "auprc_level"]].mean()
    by_fam = scr.aggregate_counts(use, ["key", "family", "group", "channel", "set", "method"]).merge(auc, on=["key", "set", "method"], how="left")
    by_cli = scr.aggregate_counts(use, ["key", "family", "group", "channel", "set", "method", "client"])
    by_pl = scr.aggregate_counts(use, ["key", "set", "method", "client", "window"])
    # voltage-only control families on the TARGET mask (empty): flags are all 'false alarms' on a clean target
    vo_t = det[(det.channel == "voltage") & (det.truth == "target")]
    vt = vo_t.groupby(["key", "set", "method", "client"], as_index=False)[["n_flag_total", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin", "n_untouched"]].sum()
    # pooled over target families (all-family macro) and over all families, per set
    macro = by_fam[by_fam.channel == "target"].groupby(["set", "method"], as_index=False).agg(
        mean_event_recall=("event_recall", "mean"), mean_event_lift=("event_lift", "mean"), mean_point_f1=("point_f1", "mean"),
        mean_fpr_untouched=("fpr_untouched", "mean"), n_families=("key", "nunique"))
    res = {"by_family": by_fam, "by_client": by_cli, "by_placement": by_pl, "voltage_only_on_target_mask": vt, "macro": macro}
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(out / "lvc_detection_perwindow.csv", index=False)
    lvl.to_csv(out / "lvc_levelrank_perwindow.csv", index=False)
    by_fam.to_csv(out / "lvc_detection_by_family.csv", index=False)
    by_cli.to_csv(out / "lvc_detection_by_client.csv", index=False)
    by_pl.to_csv(out / "lvc_detection_by_placement.csv", index=False)
    vt.to_csv(out / "lvc_voltage_only_on_target_mask.csv", index=False)
    macro.to_csv(out / "lvc_macro_by_set.csv", index=False)
    return res


def run_eval(out: Path = OUT, c29_root: Path = C29) -> Dict[str, object]:
    t0 = time.time()
    levels, volts = _load_clean(c29_root)
    cals = calibrations(levels, volts)
    out.mkdir(parents=True, exist_ok=True)
    cal_rows = []
    for var in VARIANTS:
        for c in range(3):
            d = cals[var][c].to_dict()
            d.update({"variant": var, "client": c + 1})
            cal_rows.append(d)
    pd.DataFrame(cal_rows).to_csv(out / "calibration.csv", index=False)
    (out / "calibration.json").write_text(json.dumps(cal_rows, indent=1))
    per_win, summ = natural_tables(levels, volts, cals)
    per_win.to_csv(out / "natural_clean_perwindow.csv", index=False)
    summ.to_csv(out / "natural_clean_summary.csv", index=False)
    t1 = time.time()
    det, lvl = eval_overlays(levels, volts, cals, c29_root)
    t2 = time.time()
    res = aggregate(det, lvl, out)
    # runtime: flags on the full clean series, repeated
    tt = time.time()
    for _ in range(5):
        for c in range(3):
            flags(levels[c], volts[c], cals["LVC"][c])
    run_s_per_1000 = (time.time() - tt) / 5 / (3 * levels.shape[1] / 1000.0)
    (out / "runtime.json").write_text(json.dumps({"flags_s_per_1000_rows": run_s_per_1000, "eval_overlays_s": t2 - t1,
                                                  "total_s": time.time() - t0}, indent=1))
    return {"cals": cals, "natural": summ, **res}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="eval", choices=["eval"])
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    r = run_eval()
    print(pd.DataFrame([c.to_dict() for v in VARIANTS for c in r["cals"][v]]).to_string())
    print(r["natural"].to_string())


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
