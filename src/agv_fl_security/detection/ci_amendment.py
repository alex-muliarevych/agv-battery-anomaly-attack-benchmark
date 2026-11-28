"""Change 30, protocol amendment A30-1: every Phase A CI recomputed with ``stats_blocks.block_boot_ci``.

Finding B1 (Gate A review): the earlier nested bootstrap resampled windows independently within each seed although the
seeds are replicates on the SAME windows.  Replacement: seeds with replacement; for each client independently ONE circular
moving-block draw (L = 3) of that client's windows shared by all drawn seeds; ratios as ratio of means.

The old (nested) intervals are kept in ``*_naive`` columns.  Point estimates are asserted to be unchanged (<= 1e-9 relative).
Nothing is retrained; only saved per-window cells are re-aggregated.

CLI: ``python -m agv_fl_security.detection.ci_amendment <stage>`` with stage in
summary | knee | strata | rvc | c29 | fl | g3 | figures | all
(stages are independent and idempotent; a stage reads the originals from ``*/_pre_A30-1/`` backups when present).
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import stats_blocks as sb

C30 = fa.C30
STAT = fa.STAT_DIR
SA = C30 / "sensor_attacks"
UA = C30 / "update_attacks"
NAIVE = "_naive"
RTOL = 1e-9


# ------------------------------------------------------------------------------------------------ helpers
def _assert_close(new: float, old: float, what: str) -> None:
    if not (np.isfinite(new) or np.isfinite(old)):
        return
    if not np.isclose(new, old, rtol=RTOL, atol=1e-12, equal_nan=True):
        raise AssertionError(f"point estimate moved: {what}: new {new!r} old {old!r}")


def _nan_ci() -> Dict[str, float]:
    return {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}


def paired_cells(df: pd.DataFrame, predictor: str, reference: str, value: str, mode: str,
                 clients: Sequence[int]) -> pd.DataFrame:
    """(seed, client, window) cells with A = predictor, B = reference, D = A - B and copies Ar / Br for the ratio."""
    sel = (df["mode"] == mode) & df["client"].isin(list(clients))
    a = df[sel & (df["predictor"] == predictor)][["seed", "client", "step", value]].rename(columns={value: "A", "step": "window"})
    b = df[sel & (df["predictor"] == reference)][["seed", "client", "step", value]].rename(columns={value: "B", "step": "window"})
    m = a.merge(b, on=["seed", "client", "window"], how="inner")
    if len(m) != len(a) or len(m) != len(b):
        raise RuntimeError("unpaired cells")
    m["D"] = m["A"] - m["B"]
    m["Ar"], m["Br"] = m["A"], m["B"]
    return m


def paired_block(df: pd.DataFrame, predictor: str, reference: str, value: str, mode: str, clients: Sequence[int],
                 block: int = sb.BLOCK) -> Dict[str, float]:
    """Drop-in replacement of ``forecast_analysis.paired_vs_reference`` (same output keys), crossed block bootstrap."""
    m = paired_cells(df, predictor, reference, value, mode, clients)
    with np.errstate(all="ignore"):
        r = sb.block_boot_ci(m, ["A", "B", "D"], ratio=("Ar", "Br"), block=block)
    mB = r["B"]["est"]
    rr = r["ratio"] if (np.isfinite(mB) and mB != 0) else _nan_ci()
    n_seeds = int(m["seed"].nunique())
    return {"mean": r["A"]["est"], "mean_lo": r["A"]["lo"], "mean_hi": r["A"]["hi"], "ref_mean": mB,
            "diff": r["D"]["est"], "diff_lo": r["D"]["lo"], "diff_hi": r["D"]["hi"],
            "ratio": rr["est"], "ratio_lo": rr["lo"], "ratio_hi": rr["hi"],
            "n_seeds": n_seeds, "n_windows_per_seed": int(len(m) // max(n_seeds, 1))}


def _attach_naive(new: pd.DataFrame, old: pd.DataFrame, keys: List[str], ci_cols: List[str]) -> pd.DataFrame:
    """Merge the old CI columns (suffix ``_naive``) onto the new table; refuse any row mismatch."""
    o = old[keys + ci_cols].rename(columns={c: c + NAIVE for c in ci_cols})
    out = new.merge(o, on=keys, how="left", validate="one_to_one")
    if out[[c + NAIVE for c in ci_cols]].isna().all(axis=1).any() and not old[ci_cols].isna().all(axis=1).any():
        raise RuntimeError("some rows have no naive counterpart")
    return out


def _orig(path: Path) -> Path:
    """Path of the pre-amendment version of ``path`` (backup folder) when it exists."""
    b = path.parent / "_pre_A30-1" / path.name
    return b if b.exists() else path


# ================================================================================================ forecast: summary
SUMMARY_CI = ["mean_lo", "mean_hi", "diff_lo", "diff_hi", "ratio_lo", "ratio_hi"]
SUMMARY_PT = ["mean", "ref_mean", "diff", "ratio"]


def stage_summary(long: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    long = long if long is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    d = long[long.step >= 2]
    rows = []
    for mode, c in fa.SCOPES:
        cl = fa._scope_clients(c)
        for metric in fa.SUMMARY_METRICS:
            for pred in fa.PREDICTORS:
                r = paired_block(d, pred, "persist", metric, mode, cl)
                rows.append(dict(mode=mode, client=str(c), predictor=pred, metric=metric,
                                 label="RETRO-WINDOW (native)" if pred in fa.NETS else "baseline (causal-point)", **r))
    new = pd.DataFrame(rows)
    old = pd.read_csv(_orig(STAT / "forecast_summary_vs_persistence.csv"), dtype={"client": str})
    keys = ["mode", "client", "predictor", "metric"]
    out = _attach_naive(new, old, keys, SUMMARY_CI)
    chk = out.merge(old[keys + SUMMARY_PT], on=keys, suffixes=("", "_old"))
    for _, r in chk.iterrows():
        for c in SUMMARY_PT:
            _assert_close(r[c], r[c + "_old"], f"summary {tuple(r[k] for k in keys)} {c}")
    out.to_csv(STAT / "forecast_summary_vs_persistence.csv", index=False, float_format="%.17g")
    return out


# ================================================================================================ forecast: knee
def _knee_defs(d: pd.DataFrame) -> Dict[str, pd.Series]:
    return {"V<38000 mV in window (forecasting definition, secondary)": d["knee_window"],
            "C29 definition: windows 21-25 vs 2-20 (primary)": d["step"] >= 21}


def knee_table_block(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    d = long[(long.client == 2) & (long.step >= 2)].merge(
        win[["mode", "seed", "client", "step", "knee_window", "min_voltage"]], on=["mode", "seed", "client", "step"])
    rows = []
    for dname, flag in _knee_defs(d).items():
        dd = d.assign(_k=flag)
        for mode in fa.MODES:
            for knee in (True, False):
                sub = dd[(dd["mode"] == mode) & (dd["_k"] == knee)]
                ref = sub[sub.predictor == "persist"]
                for pred in fa.PREDICTORS:
                    s = sub[sub.predictor == pred]
                    cells = s[["seed", "client", "step", "mse_all"]].rename(columns={"mse_all": "A", "step": "window"}).merge(
                        ref[["seed", "client", "step", "mse_all"]].rename(columns={"mse_all": "B", "step": "window"}),
                        on=["seed", "client", "window"])
                    cells["D"] = cells.A - cells.B
                    r = sb.block_boot_ci(cells, ["A", "D"])
                    r1 = sb.block_boot_ci(cells, ["A", "D"], block=1)       # sensitivity: i.i.d. windows (L = 1)
                    rows.append(dict(
                        definition=dname, mode=mode, knee_window=knee, predictor=pred,
                        n_windows_per_seed=int(s.groupby("seed").size().iloc[0]),
                        steps=str(sorted(sub.step.unique().tolist())) if knee else "",
                        mean_mse_all=float(s["mse_all"].mean()), lo=r["A"]["lo"], hi=r["A"]["hi"],
                        diff_vs_persist=r["D"]["est"], diff_lo=r["D"]["lo"], diff_hi=r["D"]["hi"],
                        ci_degenerate=bool(int(s.groupby("seed").size().iloc[0]) <= sb.BLOCK),
                        lo_L1=r1["A"]["lo"], hi_L1=r1["A"]["hi"], diff_lo_L1=r1["D"]["lo"], diff_hi_L1=r1["D"]["hi"],
                        mean_mse_knee_rows=float(s["mse_knee"].mean()), n_knee_rows_per_window=float(s["n_knee"].mean())))
    return pd.DataFrame(rows)


def _naive_knee(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """The old (nested ragged) knee intervals for both definitions (copy of ``forecast_analysis.knee_table`` logic)."""
    d = long[(long.client == 2) & (long.step >= 2)].merge(
        win[["mode", "seed", "client", "step", "knee_window", "min_voltage"]], on=["mode", "seed", "client", "step"])
    rows = []
    for dname, flag in _knee_defs(d).items():
        dd = d.assign(_k=flag)
        for mode in fa.MODES:
            for knee in (True, False):
                sub = dd[(dd["mode"] == mode) & (dd["_k"] == knee)]
                ref = sub[sub.predictor == "persist"]
                for pred in fa.PREDICTORS:
                    s = sub[sub.predictor == pred]
                    vals = [g["mse_all"].to_numpy() for _, g in s.groupby("seed")]
                    ci = fa.ci_row(float(s["mse_all"].mean()), fa.boot_ragged(vals))
                    dif = [(g["mse_all"].to_numpy() - r["mse_all"].to_numpy()) for (_, g), (_, r) in zip(s.groupby("seed"), ref.groupby("seed"))]
                    cd = fa.ci_row(float(np.mean(np.concatenate(dif))), fa.boot_ragged(dif))
                    rows.append(dict(definition=dname, mode=mode, knee_window=knee, predictor=pred, lo_naive=ci["lo"], hi_naive=ci["hi"],
                                     diff_lo_naive=cd["lo"], diff_hi_naive=cd["hi"], _mean=ci["est"], _diff=cd["est"]))
    return pd.DataFrame(rows)


def stage_knee(long: Optional[pd.DataFrame] = None, win: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    long = long if long is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    win = win if win is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_windows") + ".parquet")
    new = knee_table_block(long, win)
    nv = _naive_knee(long, win)
    keys = ["definition", "mode", "knee_window", "predictor"]
    out = new.merge(nv, on=keys, validate="one_to_one")
    _assert_close_series(out["mean_mse_all"], out["_mean"], "knee mean")
    _assert_close_series(out["diff_vs_persist"], out["_diff"], "knee diff")
    out = out.drop(columns=["_mean", "_diff"])
    # the original (V<38000) table must be reproduced point-for-point
    old = pd.read_csv(_orig(STAT / "forecast_knee_windows.csv"))
    ko = out[out.definition.str.startswith("V<38000")].merge(old, on=["mode", "knee_window", "predictor"], suffixes=("", "_old"))
    _assert_close_series(ko["mean_mse_all"], ko["mean_mse_all_old"], "knee vs old mean")
    _assert_close_series(ko["diff_vs_persist"], ko["diff_vs_persist_old"], "knee vs old diff")
    _assert_close_series(ko["lo_naive"], ko["lo_old"], "knee naive lo reproduces old lo")
    out.to_csv(STAT / "forecast_knee_windows.csv", index=False, float_format="%.17g")
    return out


def _assert_close_series(a: pd.Series, b: pd.Series, what: str) -> None:
    for i, (x, y) in enumerate(zip(a.to_numpy(dtype=float), b.to_numpy(dtype=float))):
        _assert_close(x, y, f"{what} [{i}]")


# ================================================================================================ forecast: strata
def strata_table_block(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    w = win.copy()
    out = []
    piv = long[long.step >= 2].pivot_table(index=["mode", "seed", "client", "step"], columns="predictor", values="mse_all").reset_index()
    w = w.merge(piv, on=["mode", "seed", "client", "step"])
    for var in ("repaired_points", "repaired_points_prev"):
        q1, q2 = np.quantile(w[var], [1 / 3, 2 / 3])
        w[f"{var}_stratum"] = np.where(w[var] <= q1, "low", np.where(w[var] <= q2, "mid", "high"))
        for mode in fa.MODES:
            for strat in ("low", "mid", "high", "all"):
                sub = w[(w["mode"] == mode)] if strat == "all" else w[(w["mode"] == mode) & (w[f"{var}_stratum"] == strat)]
                if len(sub) == 0:
                    continue
                for label, a, b in (("net2-net1", "net2", "net1"), ("net2-persist", "net2", "persist"), ("net1-persist", "net1", "persist"),
                                    ("net3-persist", "net3", "persist"), ("net3-net2", "net3", "net2")):
                    cells = sub[["seed", "client", "step"]].rename(columns={"step": "window"}).copy()
                    cells["D"] = (sub[a] - sub[b]).to_numpy()
                    r = sb.block_boot_ci(cells, ["D"])["D"]
                    out.append(dict(mode=mode, stratify_by=var, stratum=strat, edges=f"<= {q1:.1f} | <= {q2:.1f}", n_windows=int(len(sub)),
                                    mean_repaired_points=float(sub[var].mean()), contrast=label, diff=r["est"], lo=r["lo"], hi=r["hi"],
                                    mean_net1=float(sub["net1"].mean()), mean_net2=float(sub["net2"].mean()),
                                    mean_net3=float(sub["net3"].mean()), mean_persist=float(sub["persist"].mean())))
    return pd.DataFrame(out)


def stage_strata(long: Optional[pd.DataFrame] = None, win: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    long = long if long is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    win = win if win is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_windows") + ".parquet")
    new = strata_table_block(long, win)
    old = pd.read_csv(_orig(STAT / "forecast_repair_strata.csv"))
    keys = ["mode", "stratify_by", "stratum", "contrast"]
    o = old[keys + ["diff", "lo", "hi"]].rename(columns={"lo": "lo_naive", "hi": "hi_naive", "diff": "diff_old"})
    out = new.merge(o, on=keys, validate="one_to_one")
    _assert_close_series(out["diff"], out["diff_old"], "strata diff")
    out = out.drop(columns=["diff_old"])
    out.to_csv(STAT / "forecast_repair_strata.csv", index=False, float_format="%.17g")
    return out


# ================================================================================================ forecast: retro vs causal
def stage_rvc(long: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    from agv_fl_security.detection import causal_eval as ce
    long = long if long is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    cells = pd.read_parquet(str(fa.FC_DIR / "causal_cells") + ".parquet")
    cl = ce.causal_to_long(cells, long)
    rows = []
    metrics = ("mse_all", "mse_plateau", "mse_trans", "bias_all")
    for mode, c in fa.SCOPES:
        cc = fa._scope_clients(c)
        for metric in metrics:
            for net in fa.NETS:
                for var in ("retro", "rawin", "causal"):
                    r = paired_block(cl, f"{net}_{var}", "persist", metric, mode, cc)
                    rows.append(dict(mode=mode, client=str(c), net=net, variant=var, metric=metric, contrast="vs_persist", **r))
                for var, ref in (("causal", "retro"), ("causal", "rawin"), ("rawin", "retro")):
                    r = paired_block(cl, f"{net}_{var}", f"{net}_{ref}", metric, mode, cc)
                    rows.append(dict(mode=mode, client=str(c), net=net, variant=var, metric=metric, contrast=f"vs_{ref}", **r))
    new = pd.DataFrame(rows)
    old = pd.read_csv(_orig(STAT / "forecast_retro_vs_causal.csv"), dtype={"client": str})
    keys = ["mode", "client", "net", "variant", "metric", "contrast"]
    out = _attach_naive(new, old, keys, SUMMARY_CI)
    chk = out.merge(old[keys + SUMMARY_PT], on=keys, suffixes=("", "_old"))
    for c in SUMMARY_PT:
        _assert_close_series(chk[c], chk[c + "_old"], f"rvc {c}")
    out.to_csv(STAT / "forecast_retro_vs_causal.csv", index=False, float_format="%.17g")
    return out


# ================================================================================================ report 04: C29 vs V2
def stage_c29(long: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    from agv_fl_security.detection import forecast_reports as fr
    long = long if long is not None else pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    c29 = fr.build_c29_cells()
    v2 = long[long.step >= 2]
    merged = c29.merge(v2[["mode", "seed", "client", "step", "predictor", "mse_all"]].rename(columns={"mse_all": "mse_all_v2"}),
                       on=["mode", "seed", "client", "step", "predictor"], how="inner")
    pers = merged[merged.predictor == "persist"]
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
            r = paired_block(both, f"{pred}_v2", f"{pred}_c29", "mse_all", mode, fa._scope_clients(c))
            r29 = paired_block(both, f"{pred}_c29", "persist", "mse_all", mode, fa._scope_clients(c))
            rows.append(dict(mode=mode, client=str(c), net=pred, v2_mean=r["mean"], c29_mean=r["ref_mean"], diff_v2_minus_c29=r["diff"],
                             diff_lo=r["diff_lo"], diff_hi=r["diff_hi"], ratio=r["ratio"], ratio_lo=r["ratio_lo"], ratio_hi=r["ratio_hi"],
                             c29_over_persist=r29["ratio"], c29_over_persist_lo=r29["ratio_lo"], c29_over_persist_hi=r29["ratio_hi"],
                             persist_mean=r29["ref_mean"]))
    new = pd.DataFrame(rows)
    nv = fr.c29_vs_v2_net1(long)["net_comparison"]            # old nested bootstrap (kept as *_naive)
    cic = ["diff_lo", "diff_hi", "ratio_lo", "ratio_hi", "c29_over_persist_lo", "c29_over_persist_hi"]
    keys = ["mode", "client", "net"]
    out = new.merge(nv[keys + cic + ["diff_v2_minus_c29", "c29_over_persist", "v2_mean", "c29_mean", "persist_mean"]]
                    .rename(columns={**{c: c + NAIVE for c in cic}, **{k: k + "_old" for k in
                                     ["diff_v2_minus_c29", "c29_over_persist", "v2_mean", "c29_mean", "persist_mean"]}}),
                    on=keys, validate="one_to_one")
    for c in ["diff_v2_minus_c29", "c29_over_persist", "v2_mean", "c29_mean", "persist_mean"]:
        _assert_close_series(out[c], out[c + "_old"], f"c29 {c}")
    out = out.drop(columns=[c + "_old" for c in ["diff_v2_minus_c29", "c29_over_persist", "v2_mean", "c29_mean", "persist_mean"]])
    out.to_csv(STAT / "c29_vs_v2_net_comparison.csv", index=False, float_format="%.17g")
    return out


# ================================================================================================ A5: FL impact
def stage_fl() -> pd.DataFrame:
    from agv_fl_security.detection import fl_impact_stats as fis
    path = SA / "fl_impact_summary.csv"
    old = pd.read_csv(_orig(path), dtype={"seed": str})
    allp = pd.read_parquet(SA / "fl_impact_per_window.parquet")
    new = old.copy()
    for c in ("ci_lo", "ci_hi", "ci_lo_L1", "ci_hi_L1"):
        new[c] = np.nan
    new["ci_degenerate"] = False
    new = new.set_index(["family", "mode", "seed", "group", "metric", "set"], drop=False)
    t0 = time.time()
    n = 0
    for (fam, mode), q in allp.groupby(["family", "mode"]):
        first_seed = int(q.seed.min())
        inj = sorted(q[(q.seed == first_seed) & (q.client == 1) & q.injected].fl_step.unique().tolist())
        sets = fis.window_sets(inj)
        for gname, clients in fis.FL_GROUPS.items():
            for mname, mcol in fis.FL_METRICS.items():
                for sname, steps in sets.items():
                    if not steps:
                        continue
                    sub = q[q.client.isin(clients) & q.fl_step.isin(steps)]
                    cells = pd.DataFrame({"seed": sub.seed.to_numpy(), "client": sub.client.to_numpy(), "window": sub.fl_step.to_numpy(),
                                          "A": sub[mcol].to_numpy(), "C": sub[mcol + "__clean"].to_numpy()})
                    cells["Ar"], cells["Cr"] = cells.A, cells.C
                    with np.errstate(all="ignore"):
                        r = sb.block_boot_ci(cells, ["A", "C"], ratio=("Ar", "Cr"))
                        r1 = sb.block_boot_ci(cells, ["A", "C"], ratio=("Ar", "Cr"), block=1)
                    key = (fam, mode, "pooled", gname, mname, sname)
                    row = new.loc[key]
                    _assert_close(r["A"]["est"], row.mse_att, f"fl mse_att {key}")
                    _assert_close(r["C"]["est"], row.mse_clean, f"fl mse_clean {key}")
                    _assert_close(r["ratio"]["est"], row.ratio, f"fl ratio {key}")
                    if np.isfinite(r["ratio"]["lo"]) and r["C"]["est"] > 0:
                        new.loc[key, "ci_lo"], new.loc[key, "ci_hi"] = r["ratio"]["lo"], r["ratio"]["hi"]
                        new.loc[key, "ci_lo_L1"], new.loc[key, "ci_hi_L1"] = r1["ratio"]["lo"], r1["ratio"]["hi"]
                        new.loc[key, "ci_degenerate"] = bool(len(steps) <= sb.BLOCK)
                    n += 1
        print(f"  fl {fam} {mode} done ({n} cells, {time.time() - t0:.0f}s)", flush=True)
    new = new.reset_index(drop=True)
    new["ci_lo" + NAIVE], new["ci_hi" + NAIVE] = old["ci_lo"].to_numpy(), old["ci_hi"].to_numpy()
    # rows with an old CI must have a new one and vice versa
    assert (new.ci_lo.notna() == new["ci_lo" + NAIVE].notna()).all(), "CI availability changed"
    new.to_csv(path, index=False)
    return new


# ================================================================================================ B5: G3 update attacks
def stage_g3() -> None:
    from agv_fl_security.detection import fl_impact_stats as fis
    ar = fis._paths()
    paired, _status, _cs = fis.update_paired(C30)
    p_ratio = UA / "update_attack_ratios_long.csv"
    p_sum = UA / "update_attack_summary.csv"
    old_r = pd.read_csv(_orig(p_ratio), dtype={"seed": str})
    old_s = pd.read_csv(_orig(p_sum), dtype={"seed": str})
    new_r = old_r.copy()
    for c in ("ci_lo", "ci_hi", "ci_lo_L1", "ci_hi_L1"):
        new_r[c] = np.nan
    new_r["ci_degenerate"] = False
    new_r = new_r.set_index(["variant", "attack", "mode", "net", "seed", "group", "metric", "set"], drop=False)
    for variant in ("native", "server_clip_diagnostic"):
        for atk in ar.UPDATE_ATTACKS:
            for mode in (ar.MODES if variant == "native" else ("fedavg",)):
                for net in fis.NET_EXCHANGES[mode]:
                    pbs = {sd: paired[(variant, atk, mode, sd)] for sd in ar.FL_SEEDS if (variant, atk, mode, sd) in paired}
                    if len(pbs) < len(ar.FL_SEEDS):
                        continue
                    allq = pd.concat([p.assign(seed=sd) for sd, p in pbs.items()], ignore_index=True)
                    allq = allq[allq.fl_step >= 2]
                    for gname, clients in fis.UPD_GROUPS.items():
                        for sname, steps in fis.G3_SETS.items():
                            sub = allq[allq.client.isin(clients) & allq.fl_step.isin(steps)]
                            cells = pd.DataFrame({"seed": sub.seed.to_numpy(), "client": sub.client.to_numpy(), "window": sub.fl_step.to_numpy(),
                                                  "A": sub[f"mse_{net}"].to_numpy(), "C": sub[f"mse_{net}__clean"].to_numpy()})
                            cells["Ar"], cells["Cr"] = cells.A, cells.C
                            with np.errstate(all="ignore"):
                                r = sb.block_boot_ci(cells, ["A", "C"], ratio=("Ar", "Cr"))
                                r1 = sb.block_boot_ci(cells, ["A", "C"], ratio=("Ar", "Cr"), block=1)
                            key = (variant, atk, mode, net, "pooled", gname, net, sname)
                            row = new_r.loc[key]
                            _assert_close(r["A"]["est"], row.mse_att, f"g3 mse_att {key}")
                            _assert_close(r["ratio"]["est"], row.ratio, f"g3 ratio {key}")
                            if np.isfinite(r["ratio"]["lo"]):
                                new_r.loc[key, "ci_lo"], new_r.loc[key, "ci_hi"] = r["ratio"]["lo"], r["ratio"]["hi"]
                                new_r.loc[key, "ci_lo_L1"], new_r.loc[key, "ci_hi_L1"] = r1["ratio"]["lo"], r1["ratio"]["hi"]
                                new_r.loc[key, "ci_degenerate"] = bool(len(steps) <= sb.BLOCK)
            print(f"  g3 {variant} {atk} done", flush=True)
    new_r = new_r.reset_index(drop=True)
    new_r["ci_lo" + NAIVE], new_r["ci_hi" + NAIVE] = old_r["ci_lo"].to_numpy(), old_r["ci_hi"].to_numpy()
    assert (new_r.ci_lo.notna() == new_r["ci_lo" + NAIVE].notna()).all(), "CI availability changed (ratios_long)"
    new_r.to_csv(p_ratio, index=False)
    # summary: pooled benign CI = benign_c1c2 / ALL
    new_s = old_s.copy()
    new_s["benign_ci_lo"], new_s["benign_ci_hi"] = np.nan, np.nan
    new_s["benign_ci_lo_L1"], new_s["benign_ci_hi_L1"] = np.nan, np.nan
    idx = new_r[(new_r.group == "benign_c1c2") & (new_r.set == "ALL") & (new_r.seed == "pooled")].set_index(["variant", "attack", "mode", "net"])
    for i, r in new_s.iterrows():
        if r.seed == "pooled" and r.status == "COMPLETE":
            q = idx.loc[(r.variant, r.attack, r["mode"], r.net)]
            new_s.loc[i, ["benign_ci_lo", "benign_ci_hi", "benign_ci_lo_L1", "benign_ci_hi_L1"]] = [q.ci_lo, q.ci_hi, q.ci_lo_L1, q.ci_hi_L1]
    new_s["benign_ci_lo" + NAIVE], new_s["benign_ci_hi" + NAIVE] = old_s["benign_ci_lo"].to_numpy(), old_s["benign_ci_hi"].to_numpy()
    assert (new_s.benign_ci_lo.notna() == new_s["benign_ci_lo" + NAIVE].notna()).all(), "CI availability changed (summary)"
    new_s.to_csv(p_sum, index=False)


# ================================================================================================ figures
def stage_figures() -> None:
    from agv_fl_security.detection import fl_impact_stats as fis
    from agv_fl_security.detection import forecast_figs as ff
    summary = pd.read_csv(STAT / "forecast_summary_vs_persistence.csv", dtype={"client": str})
    ff.fig_a(summary)
    c30 = C30
    fig_dir, data_dir = c30 / "figures" / "fl", c30 / "figure_data" / "fl"
    fis.fig_heatmap(pd.read_csv(SA / "fl_impact_summary.csv"), fig_dir, data_dir)
    fis.fig_g3_bars(pd.read_csv(UA / "update_attack_summary.csv"), fig_dir, data_dir)


STAGES = {"summary": stage_summary, "knee": stage_knee, "strata": stage_strata, "rvc": stage_rvc, "c29": stage_c29,
          "fl": stage_fl, "g3": stage_g3, "figures": stage_figures}


def main(argv: Optional[Iterable[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore", RuntimeWarning)
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
    for name in (list(STAGES) if a.stage == "all" else [a.stage]):
        t = time.time()
        STAGES[name]()
        print(f"stage {name} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
