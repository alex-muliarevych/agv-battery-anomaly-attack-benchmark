"""Change 30 / A2-A3: tables feeding reports 04 (native V2 reproduction), 05 (spikes) and 06 (clean forecasting)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa

V2_RUNS = fa.C30 / "native_v2"


def build_c29_cells() -> pd.DataFrame:
    """Net1 / Net2 / persistence per window of the Change 29 native runs on the COMMON all-valid rows (30..599, raw target)."""
    rows = []
    for mode in fa.MODES:
        for seed in fa.SEEDS:
            run = fa.load_c29_run(mode, seed)
            z = dict(np.load(fa.C29_NATIVE / mode / f"seed{seed}" / "predictions.npz"))
            for step in fa.OOS_STEPS:
                for client in fa.CLIENTS:
                    k, c = step - 1, client - 1
                    y = run.w["raw"][k, c]
                    sets = fa.row_sets(z["clean_mask"][k, c], np.zeros(fa.WLEN, dtype=bool), run.w["voltage"][k, c])
                    for name, p in (("net1", z["pred_raw"][k, c]), ("net2", z["pred_rep"][k, c]), ("persist", fa.persistence_pred(y))):
                        rows.append(dict(mode=mode, seed=seed, client=client, step=step, predictor=name,
                                         mse_all=fa._mse(p[fa.ALL_ROWS] - y[fa.ALL_ROWS]), mse_clean=fa._mse(p[sets["clean"]] - y[sets["clean"]])))
    return pd.DataFrame(rows)


def c29_vs_v2_net1(long_v2: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Persistence identity (same rows) and Net1 all-valid MSE of V2 against C29, per cell with paired hierarchical CI."""
    c29 = build_c29_cells()
    v2 = long_v2[long_v2.step >= 2]
    merged = c29.merge(v2[["mode", "seed", "client", "step", "predictor", "mse_all"]].rename(columns={"mse_all": "mse_all_v2"}),
                       on=["mode", "seed", "client", "step", "predictor"], how="inner")
    pers = merged[merged.predictor == "persist"]
    pers_check = dict(n_windows=int(len(pers)), max_abs_diff=float((pers.mse_all - pers.mse_all_v2).abs().max()),
                      n_not_equal=int((pers.mse_all != pers.mse_all_v2).sum()))
    # paired difference V2 - C29 for Net1 and Net2 (all-valid), per mode x client and pooled over clients
    stack = []
    for pred in ("net1", "net2"):
        a = merged[merged.predictor == pred]
        stack.append(a.assign(predictor=f"{pred}_v2", mse_all=a.mse_all_v2))
        stack.append(a.assign(predictor=f"{pred}_c29"))
    stack.append(pers.assign(predictor="persist"))
    both = pd.concat(stack, ignore_index=True)
    rows = []
    for mode, c in fa.SCOPES:
        for pred in ("net1", "net2"):
            r = fa.paired_vs_reference(both, f"{pred}_v2", f"{pred}_c29", "mse_all", mode, fa._scope_clients(c))
            r29 = fa.paired_vs_reference(both, f"{pred}_c29", "persist", "mse_all", mode, fa._scope_clients(c))
            rows.append(dict(mode=mode, client=str(c), net=pred, v2_mean=r["mean"], c29_mean=r["ref_mean"], diff_v2_minus_c29=r["diff"],
                             diff_lo=r["diff_lo"], diff_hi=r["diff_hi"], ratio=r["ratio"], ratio_lo=r["ratio_lo"], ratio_hi=r["ratio_hi"],
                             c29_over_persist=r29["ratio"], c29_over_persist_lo=r29["ratio_lo"], c29_over_persist_hi=r29["ratio_hi"],
                             persist_mean=r29["ref_mean"]))
    return {"pers_check": pd.DataFrame([pers_check]), "net_comparison": pd.DataFrame(rows)}


def lookahead_diagnostic(trail: int = 600) -> pd.DataFrame:
    """How much of the one-step change y[t]-y[t-1] is predictable from the offset of y[t-1] to (a) the window median that contains
    the future (RETRO-WINDOW scaling reference) and (b) the trailing median of the previous 600 samples (CAUSAL reference)?

    Reports corr(dy, offset) and the R^2 of the least-squares line on the 570 rows of every OOS window, averaged per client.
    A negative correlation means mean reversion towards the reference level.
    """
    run = fa.load_v2_run("local_only", 42)
    rows = []
    for client in fa.CLIENTS:
        stream = run.z["target_raw_window"][:, client - 1, :].reshape(-1)
        for step in fa.OOS_STEPS:
            lo = (step - 1) * fa.WLEN
            y = stream[lo:lo + fa.WLEN]
            t = fa.ALL_ROWS
            dy = y[t] - y[t - 1]
            off_w = y[t - 1] - np.median(y)
            med_trail = np.array([np.median(stream[max(0, lo + tt - trail):lo + tt]) for tt in t])
            off_c = y[t - 1] - med_trail
            for ref, off in (("window_median_incl_future", off_w), ("trailing_median_600_past", off_c)):
                if np.std(off) > 0 and np.std(dy) > 0:
                    r = float(np.corrcoef(off, dy)[0, 1])
                else:
                    r = float("nan")
                rows.append(dict(client=client, step=step, reference=ref, corr=r, r2=r * r if np.isfinite(r) else float("nan"),
                                 slope=float(np.polyfit(off, dy, 1)[0]) if np.std(off) > 0 else float("nan")))
    d = pd.DataFrame(rows)
    return d


METHOD_FILES = {"median_mad": "Median / MAD", "ar": "AR", "quantile_thresholding": "Quantile Thresholding", "nms": "NMS",
                "robust_dyn_dur": "Robust Dyn-Dur", "adaptive_trend_deriv_var": "Adaptive Trend-Deriv-Var",
                "isolation_forest": "Isolation Forest", "local_vol_corridor_consensus": "Local-Vol Corridor Consensus"}


def flag_counts() -> pd.DataFrame:
    """Stitched final-mask flagged-point counts per method (of 15000 points per client) for all nine runs.

    Read from ``per_method/<method>.npz::final_mask_stitched`` (``stream_counts.json`` exists only for the seed-42 runs).
    """
    rows = []
    for mode in fa.MODES:
        for seed in fa.SEEDS:
            for f, name in METHOD_FILES.items():
                z = np.load(fa.run_dir(mode, seed) / "per_method" / f"{f}.npz")
                cnt = z["final_mask_stitched"].sum(axis=-1)
                for ci, n in enumerate(cnt):
                    rows.append(dict(mode=mode, seed=seed, client=ci + 1, method=name, n_flagged=int(n), of=int(z["final_mask_stitched"].shape[-1])))
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}", index: bool = False, max_rows: int = 200) -> str:
    d = df.copy()
    if index:
        d = d.reset_index()
    cols = list(d.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.head(max_rows).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("nan" if np.isnan(v) else (floatfmt.format(v) if (abs(v) >= 1e-3 or v == 0) else f"{v:.3e}"))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
