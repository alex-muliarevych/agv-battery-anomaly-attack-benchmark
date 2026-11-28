"""Change 31: DEV routing table (protocol §3 selection rule), regression of Stage A against the saved Change 30 tables, and the
``DEV_CHECK_REPORT.md`` builder.  Reads the Stage A outputs; evaluates nothing itself and freezes nothing (the PI decides).

    python -m agv_fl_security.olena31.dev_report --stage tables|regression|report [--pytest-log FILE] [--runtime-json FILE]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from agv_fl_security.olena29 import screen as scr
from agv_fl_security.olena29 import synthetic as syn
from agv_fl_security.olena31 import overlays31 as ov31

C31 = ov31.C31
C30 = ov31.REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
DEV_DIR = C31 / "dev_check"
SA_DEV = DEV_DIR / "stage_a_dev"
SA_C30 = DEV_DIR / "stage_a_c30confirm"

POL_MAIN = ["RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE"]
POL_ABL = ["LVC_NATIVE", "ORACLE_CAP", "ORACLE_RECON", "C31_V1", "C31_V2", "C31_V3", "C31_NOCAP", "C31_CAPALL", "UNION_RECON"]
POL_ALL = POL_MAIN + POL_ABL
C29_TARGET_KEYS = [s.key for s in syn.SPECS if s.channel == "target"]                      # the 14 target-channel C29 families
MIXED_KEYS = list(ov31.MIXED_COMPONENTS)                                                    # the 2 DEV mixed families
ROUTING_KEYS = C29_TARGET_KEYS + MIXED_KEYS
VOLT_KEYS = [s.key for s in syn.SPECS if s.channel == "voltage"] + list(ov31.VOLT_NEW_KEYS)
PERSISTENT = ["step_p5", "offset_p2", "drift_p4"]
ABRUPT = ["spike_a3", "spike_a8", "dropout_0"]
REL_MARGIN = 0.05


# ================================================================================================= routing table
def pooled(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    g = df.groupby(list(by), as_index=False).agg(sae=("sae_on_corrupted", "sum"), n=("n_on_corrupted", "sum"),
                                                 sae_before=("sae_before_on_corrupted", "sum"), cells=("window", "size"))
    g["mae"] = g.sae / g.n.replace(0, np.nan)
    g["mae_before"] = g.sae_before / g.n.replace(0, np.nan)
    return g


def routing_table(rep: pd.DataFrame, clean_sum: pd.DataFrame) -> Dict[str, Any]:
    """Pooled DEV MAE on effectively corrupted rows over ROUTING_KEYS (row-weighted) per policy + the §3 selection rule, literally."""
    d = rep[rep.key.isin(ROUTING_KEYS)]
    pol = pooled(d, ["policy"]).set_index("policy")
    sub = {}
    for name, keys in (("persistent(step,offset,drift)", PERSISTENT), ("abrupt(spike3,spike8,dropout)", ABRUPT),
                       ("mixed(2)", MIXED_KEYS),
                       ("other target(8)", [k for k in C29_TARGET_KEYS if k not in PERSISTENT + ABRUPT])):
        sub[name] = pooled(d[d.key.isin(keys)], ["policy"]).set_index("policy").mae
    cl = clean_sum[clean_sum.scope == "all_3x25"].set_index("policy")
    rows = []
    for p in POL_ALL:
        r = {"policy": p, "pooled_mae_dev": float(pol.loc[p, "mae"]), "n_rows": int(pol.loc[p, "n"]), "n_cells": int(pol.loc[p, "cells"]),
             "clean_rows_changed": int(cl.loc[p, "n_changed"]), "clean_rows_changed_per_1000": float(cl.loc[p, "rows_changed_per_1000"])}
        for k, s in sub.items():
            r["mae_" + k] = float(s.loc[p])
        rows.append(r)
    tab = pd.DataFrame(rows)
    v1 = tab.set_index("policy").loc["C31_V1"]
    dec: Dict[str, Any] = {"rule": "V1 primary unless V2 or V3 lowers pooled DEV MAE (14 C29 target families + 2 mixed, row-weighted) by > 5 % relative "
                                    "to V1 AND does not increase the number of changed rows on the full clean series; ties keep V1",
                           "mae_V1": float(v1.pooled_mae_dev), "clean_changed_V1": int(v1.clean_rows_changed), "candidates": {}}
    qual = []
    for v in ("C31_V2", "C31_V3"):
        r = tab.set_index("policy").loc[v]
        rel = (float(v1.pooled_mae_dev) - float(r.pooled_mae_dev)) / float(v1.pooled_mae_dev)
        c1, c2 = rel > REL_MARGIN, int(r.clean_rows_changed) <= int(v1.clean_rows_changed)
        dec["candidates"][v] = {"pooled_mae": float(r.pooled_mae_dev), "relative_reduction_vs_V1": rel, "cond_gt_5pct": bool(c1),
                                "clean_rows_changed": int(r.clean_rows_changed), "cond_clean_not_increased": bool(c2), "qualifies": bool(c1 and c2)}
        if c1 and c2:
            qual.append(v)
    if not qual:
        dec["selected"] = "V1"
    elif len(qual) == 1:
        dec["selected"] = qual[0].replace("C31_", "")
    else:
        dec["selected"] = "AMBIGUOUS: both qualify (rule silent); lowest pooled MAE would be " + \
                          min(qual, key=lambda q: dec["candidates"][q]["pooled_mae"]).replace("C31_", "")
    return {"table": tab, "decision": dec}


def family_table(rep: pd.DataFrame) -> pd.DataFrame:
    """Pooled MAE on effective rows per family x policy (row-weighted over DEV windows and clients)."""
    d = rep[rep.channel == "target"]
    p = pooled(d, ["key", "policy"])
    w = p.pivot(index="key", columns="policy", values="mae")
    n = p.groupby("key").n.first()
    w.insert(0, "n_eff_rows", n)
    order = [k for k in C29_TARGET_KEYS + MIXED_KEYS if k in w.index]
    return w.loc[order, ["n_eff_rows"] + POL_ALL]


def volt_table(rep: pd.DataFrame) -> pd.DataFrame:
    """Voltage-only controls: level MAE vs clean over the V-CORRUPTED rows and over ALL valid rows, per policy (target untouched)."""
    d = rep[rep.channel == "voltage"]
    g = d.groupby(["key", "policy"], as_index=False).agg(sae_v=("sae_on_corrupted", "sum"), n_v=("n_on_corrupted", "sum"),
                                                          sae_all=("sae_all_after", "sum"), n_all=("n_valid", "sum"))
    g["mae_on_vcorrupt"] = g.sae_v / g.n_v.replace(0, np.nan)
    g["mae_all_rows"] = g.sae_all / g.n_all
    a = g.pivot(index="key", columns="policy", values="mae_on_vcorrupt")[POL_ALL]
    b = g.pivot(index="key", columns="policy", values="mae_all_rows")[POL_ALL]
    nn = g.groupby("key").n_v.first()
    a.insert(0, "n_v_rows", nn)
    return a.loc[[k for k in VOLT_KEYS if k in a.index]], b.loc[[k for k in VOLT_KEYS if k in b.index]]


def detection_table(det: pd.DataFrame) -> pd.DataFrame:
    d = det[((det.channel == "target") & (det.truth == "target")) | ((det.channel == "voltage") & (det.truth == "voltage"))]
    agg = scr.aggregate_counts(d, ["key", "method"])
    return agg.pivot(index="key", columns="method", values="event_recall")


# ================================================================================================= regression vs C30
SHARED = ["n_masked_after_cap", "n_eff", "n_on_corrupted", "sae_on_corrupted", "sse_on_corrupted", "sae_before_on_corrupted",
          "sse_before_on_corrupted", "n_on_untouched", "sae_on_untouched", "sse_on_untouched", "n_changed", "n_changed_on_corrupted",
          "n_changed_but_uncorrupted", "n_damaging", "n_damaging_on_corrupted", "n_jump_gt2_after", "n_jump_gt2_clean",
          "n_jump_gt2_corrupted"]
C30_MAP = {"no_repair": "RAW", "native": "CONS", "mask_quantile_thresholding": "QUANT", "mask_lvc": "LVC_NATIVE", "mask_h5t": "H5T",
           "lvc_recon": "LVCR", "oracle_capped": "ORACLE_CAP", "oracle_uncapped": "ORACLE"}
DET_COLS = ["n_eff", "tp", "fp", "fn", "tn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events",
            "n_pred_events_true", "delay_sum", "n_delay", "n_flag_total", "n_untouched", "n_flag_untouched",
            "n_flag_untouched_clean_twin", "tp_clean_twin", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin"]


def _cmp(a: pd.DataFrame, cols_a: Sequence[str], cols_b: Sequence[str], group: str, label: str) -> List[Dict[str, Any]]:
    out = []
    for key, g in a.groupby(group):
        for ca, cb in zip(cols_a, cols_b):
            d = (g[ca] - g[cb]).abs()
            out.append({"block": label, group: key, "metric": ca, "vs": cb, "n_cells": int(len(g)), "n_exact": int((d == 0).sum()),
                        "n_within_1e-9": int((d <= 1e-9).sum()), "max_abs_diff": float(d.max())})
    return out


def regression_vs_c30(sa_c30: Path = SA_C30, sa_dev: Path = SA_DEV) -> Dict[str, Any]:
    """Stage A on the C30 CONFIRM overlays (clients 1, 3) vs saved ``hybrids/confirm`` tables, plus the C29 DEV overlays vs the saved
    ``repair/dev_repair_perwindow.csv``.  Exact equality is the criterion; every difference is listed."""
    rows: List[Dict[str, Any]] = []
    # ---- repair, target-channel families, CONFIRM
    a = pd.read_csv(sa_c30 / "repair_perwindow.csv")
    b = pd.read_csv(C30 / "hybrids" / "confirm" / "repair_perwindow.csv")
    b["policy"] = b.variant.map(C30_MAP)
    b = b[b.policy.notna()]
    m = a.merge(b, on=["scenario_id", "window", "policy"], suffixes=("", "_c30"))
    t = m[m.channel == "target"]
    rows += _cmp(t, SHARED, [c + "_c30" for c in SHARED], "policy", "repair CONFIRM (target-channel families)")
    oc = t[t.policy == "ORACLE_CAP"]
    cap_cols = [c for c in SHARED]
    rows += _cmp(oc[oc.n_eff <= 120], cap_cols, [c + "_c30" for c in cap_cols], "policy", "ORACLE_CAP, cap NOT binding (n_eff <= 120)")
    rows += _cmp(oc[oc.n_eff > 120], cap_cols, [c + "_c30" for c in cap_cols], "policy", "ORACLE_CAP, cap binding (n_eff > 120)")
    # ---- repair, voltage-only controls (C30 scored them on the empty TARGET mask: equivalent columns)
    v = m[m.channel == "voltage"].copy()
    v["sae_all_c30"] = v.sae_on_corrupted_c30 + v.sae_on_untouched_c30
    pairs = [("n_changed", "n_changed_c30"), ("n_changed_but_untouched_target", "n_changed_but_uncorrupted_c30"),
             ("n_valid", "n_on_untouched_c30"), ("n_masked_after_cap", "n_masked_after_cap_c30"), ("n_damaging", "n_damaging_c30"),
             ("sae_all_after", "sae_all_c30"), ("n_jump_gt2_after", "n_jump_gt2_after_c30")]
    rows += _cmp(v, [p[0] for p in pairs], [p[1] for p in pairs], "policy", "repair CONFIRM (voltage-only controls, target mask empty)")
    # ---- detection counts QUANT / CONS / LVC / H5T (= union)
    da = pd.read_csv(sa_c30 / "detection_perwindow.csv")
    da["method"] = da.method.replace({"UNION_QL": "H5T"})
    db_ = pd.read_csv(C30 / "hybrids" / "confirm" / "detection_perwindow.csv")
    dm = da.merge(db_, on=["scenario_id", "window", "method", "truth"], suffixes=("", "_c30"))
    rows += _cmp(dm, DET_COLS, [c + "_c30" for c in DET_COLS], "method", "detection counts CONFIRM")
    # ---- clean twin (no fault, all 25 windows x 3 clients)
    cs = pd.read_csv(sa_c30 / "clean_series_perwindow.csv")
    ct = pd.read_csv(C30 / "hybrids" / "confirm" / "repair_clean_twin_perwindow.csv")
    ct["policy"] = ct.variant.map(C30_MAP)
    ct = ct[ct.policy.notna()]
    cm = cs.merge(ct, on=["client", "window", "policy"], suffixes=("", "_c30"))
    rows += _cmp(cm, ["n_changed"], ["n_changed_c30"], "policy", "clean twin (3 clients x 25 windows)")
    # ---- C29 DEV overlays vs the saved C30 DEV repair table (RAW, CONS, QUANT, ORACLE, ORACLE_CAP)
    ad = pd.read_csv(sa_dev / "repair_perwindow.csv")
    bd = pd.read_csv(C30 / "repair" / "dev_repair_perwindow.csv")
    bd["policy"] = bd.variant.map({"no_repair": "RAW", "native": "CONS", "mask_quantile_thresholding": "QUANT",
                                   "oracle_capped": "ORACLE_CAP", "oracle_uncapped": "ORACLE"})
    bd = bd[bd.policy.notna()]
    md = ad.merge(bd, on=["scenario_id", "window", "policy"], suffixes=("", "_c30"))
    md = md[md.channel == "target"]
    rows += _cmp(md, SHARED, [c + "_c30" for c in SHARED], "policy", "repair DEV (C29 overlays vs saved C30 dev table)")
    return {"table": pd.DataFrame(rows)}


def regression_summary(tab: pd.DataFrame) -> pd.DataFrame:
    """Per block and policy/method: metrics compared, cells, whether EVERY metric is exactly equal, worst metric."""
    key = [c for c in tab.columns if c in ("policy", "method")]
    tab = tab.copy()
    tab["grp"] = tab[key].bfill(axis=1).iloc[:, 0]
    tab["exact"] = tab.n_exact == tab.n_cells
    out = []
    for (blk, grp), g in tab.groupby(["block", "grp"], sort=False):
        bad = g[~g.exact]
        out.append({"block": blk, "policy_or_method": grp, "n_metrics": len(g), "n_cells_per_metric": int(g.n_cells.max()),
                    "all_metrics_exactly_equal": bool(g.exact.all()),
                    "n_metrics_with_diff": int((~g.exact).sum()),
                    "max_abs_diff": float(g.max_abs_diff.max()),
                    "differing_metrics": ", ".join(f"{r.metric} ({r.n_cells - r.n_exact}/{r.n_cells} cells, max {r.max_abs_diff:.4g})"
                                                   for r in bad.itertuples())})
    return pd.DataFrame(out)


# ================================================================================================= calibration / guard headroom
def calibration_check() -> pd.DataFrame:
    """Frozen LVC LOSO calibration used by Stage A vs the values saved by Change 30 (our_methods/lvc/calibration.csv)."""
    from agv_fl_security.olena30 import lvc as LV
    lv, vo = LV._load_clean(ov31.C29)
    saved = pd.read_csv(C30 / "our_methods" / "lvc" / "calibration.csv", float_precision="round_trip")
    saved = saved[saved.variant == "LVC"].set_index("client")
    rows = []
    for c in range(3):
        cal = LV.calibrate_loso(lv, vo, c)
        s_ = saved.loc[c + 1]
        rows.append({"client": c + 1, "a": cal.a, "b": cal.b, "thr": cal.thr, "q999": cal.q999, "a_equals_saved": cal.a == s_.a,
                     "b_equals_saved": cal.b == s_.b, "thr_equals_saved": cal.thr == s_.thr,
                     "max_rel_diff_a_b": float(max(abs(cal.a - s_.a) / abs(s_.a), abs(cal.b - s_.b) / abs(s_.b)))})
    return pd.DataFrame(rows)


def guard_headroom(sa_dir: Path = SA_DEV) -> pd.DataFrame:
    """Implied level a v + b of the LVC-flagged rows and of all rows of the injected windows, per overlay channel family: the
    margin to the guard range [-2, 102] and how many rows the guard would exclude."""
    from agv_fl_security.olena30 import lvc as LV
    from agv_fl_security.olena31 import routing as R
    lv, vo = LV._load_clean(ov31.C29)
    cals = [LV.calibrate_loso(lv, vo, c) for c in range(3)]
    rows = []
    for f in sorted((sa_dir / "pointwise").glob("*.npz")):
        sid = f.stem
        key = sid.split("__")[0]
        c0 = int(sid.rsplit("__c", 1)[1]) - 1
        z = np.load(f)
        il = R.implied_level(z["volt"], cals[c0].a, cals[c0].b)
        fl = z["lvc_flag"].astype(bool)
        pl = R.v_plausible(z["volt"], cals[c0].a, cals[c0].b)
        rows.append({"key": key, "n_rows": int(il.size), "n_lvc_flag": int(fl.sum()), "n_implausible_all_rows": int((~pl).sum()),
                     "n_flag_implausible": int((fl & ~pl).sum()),
                     "implied_min_flagged": float(il[fl].min()) if fl.any() else np.nan,
                     "implied_max_flagged": float(il[fl].max()) if fl.any() else np.nan,
                     "implied_min_all": float(il.min()), "implied_max_all": float(il.max())})
    d = pd.DataFrame(rows)
    return d.groupby("key", sort=False).agg(n_rows=("n_rows", "sum"), n_lvc_flag=("n_lvc_flag", "sum"),
                                            n_implausible_all_rows=("n_implausible_all_rows", "sum"),
                                            n_flag_implausible=("n_flag_implausible", "sum"),
                                            implied_min_flagged=("implied_min_flagged", "min"),
                                            implied_max_flagged=("implied_max_flagged", "max"),
                                            implied_min_all=("implied_min_all", "min"), implied_max_all=("implied_max_all", "max"))


# ================================================================================================= markdown helpers
def md(df: pd.DataFrame, fmt: str = "{:.3f}", index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = list(d.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_tables() -> Dict[str, Any]:
    rep = pd.read_csv(SA_DEV / "repair_perwindow.csv")
    clean = pd.read_csv(SA_DEV / "clean_series_summary.csv")
    det = pd.read_csv(SA_DEV / "detection_perwindow.csv")
    rt = routing_table(rep, clean)
    fam = family_table(rep)
    vol_v, vol_all = volt_table(rep)
    dtab = detection_table(det)
    out = DEV_DIR
    rt["table"].to_csv(out / "dev_routing_table.csv", index=False)
    (out / "dev_routing_decision.json").write_text(json.dumps(rt["decision"], indent=1))
    fam.to_csv(out / "dev_family_mae_effective_rows.csv")
    vol_v.to_csv(out / "dev_volt_controls_level_mae_on_vcorrupt.csv")
    vol_all.to_csv(out / "dev_volt_controls_level_mae_all_rows.csv")
    dtab.to_csv(out / "dev_detection_event_recall.csv")
    return {"rep": rep, "clean": clean, "rt": rt, "fam": fam, "vol_v": vol_v, "vol_all": vol_all, "det": dtab}


def build_regression() -> pd.DataFrame:
    tab = regression_vs_c30()["table"]
    tab.to_csv(DEV_DIR / "regression_vs_c30_detail.csv", index=False)
    summ = regression_summary(tab)
    summ.to_csv(DEV_DIR / "regression_vs_c30_summary.csv", index=False)
    return summ


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(ov31.REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_report(pytest_log: Optional[Path] = None, runtime: Optional[Dict[str, Any]] = None) -> Path:
    t = build_tables()
    summ = build_regression()
    rt, dec = t["rt"]["table"], t["rt"]["decision"]
    rep, clean = t["rep"], t["clean"]
    L: List[str] = []
    L.append("# Change 31: DEV check report (Stage A on DEV, routing selection rule, regression vs Change 30)\n")
    L.append(f"Generated by `src/agv_fl_security/olena31/dev_report.py` from `dev_check/stage_a_dev/` and `dev_check/stage_a_c30confirm/`. "
             f"Git HEAD `{git_head()}` (worktree uncommitted). Nothing is frozen here: the PI decides the candidate freeze.\n")
    L.append("Scope: DEV overlays only (C29 `dev` set: windows 3, 8, 13, 18, clients 1 and 3, master 29; DEV-extra set: 5 new families on the same "
             "windows, master 3101). Metrics on rows >= `lstm_seq_len` (30) of each window, as Change 30 (all target-channel effective rows "
             "lie at row >= 40, so this changes nothing for them). DEV results select nothing except the §3 routing rule.\n")
    # --- 1 routing
    L.append("## 1. DEV routing table and selection rule (protocol §3)\n")
    L.append("Pooled MAE vs clean on effectively corrupted rows, row-weighted over the 14 C29 target-channel families plus the 2 mixed families "
             f"({int(rt.set_index('policy').loc['C31_V1', 'n_cells'])} (scenario, window) cells per policy, "
             f"{int(rt.set_index('policy').loc['C31_V1', 'n_rows'])} effective rows). Clean-series columns: rows changed on the full clean series "
             "(3 clients x 25 windows x 600 rows = 45000 rows).\n")
    show = rt.rename(columns={"pooled_mae_dev": "pooled MAE (DEV)", "clean_rows_changed": "clean rows changed",
                              "clean_rows_changed_per_1000": "clean changed /1000"}).drop(columns=["n_rows", "n_cells"])
    L.append(md(show, index=False))
    L.append("\n**Rule outcome (applied literally):**\n")
    L.append("```json\n" + json.dumps(dec, indent=1) + "\n```\n")
    # --- 2 family
    L.append("## 2. Per-family DEV MAE on effective rows, all policies (levels; row-weighted over DEV windows and clients 1, 3)\n")
    fam = t["fam"]
    L.append("Main policies:\n")
    L.append(md(fam[["n_eff_rows"] + POL_MAIN], fmt="{:.3f}"))
    L.append("\nAblations / alternatives (C31_V1 == C31; ORACLE_CAP differs from the Change 30 definition where the 20 % cap binds, see §5):\n")
    L.append(md(fam[POL_ABL], fmt="{:.3f}"))
    L.append("\nVoltage-only controls (target untouched). Level MAE vs clean over the V-CORRUPTED rows (the damage a voltage-trusting policy does):\n")
    L.append(md(t["vol_v"][["n_v_rows"] + POL_ALL], fmt="{:.3f}"))
    L.append("\nSame controls, level MAE vs clean over ALL valid rows of the injected windows:\n")
    L.append(md(t["vol_all"][POL_ALL], fmt="{:.4f}"))
    L.append("\nDetection event recall (DEV, pooled; target families on the target mask, voltage controls on the voltage mask):\n")
    L.append(md(t["det"].loc[[k for k in C29_TARGET_KEYS + MIXED_KEYS + VOLT_KEYS if k in t["det"].index]], fmt="{:.2f}"))
    # --- 3 clean series
    L.append("\n## 3. Clean-series damage per policy (no injection; 3 clients x 25 windows; protocol C2 quantities)\n")
    cs = clean[clean.scope.isin(["all_3x25", "c1", "c2", "c3", "c2_knee_w21_25"])]
    pv = cs.pivot(index="policy", columns="scope", values="rows_changed_per_1000").loc[POL_ALL]
    L.append("Rows changed per 1000:\n")
    L.append(md(pv[["all_3x25", "c1", "c2", "c3", "c2_knee_w21_25"]], fmt="{:.3f}"))
    pm = cs.pivot(index="policy", columns="scope", values="mae_vs_clean_all_rows").loc[POL_ALL]
    L.append("\nMAE vs clean over all rows (levels):\n")
    L.append(md(pm[["all_3x25", "c1", "c2", "c3", "c2_knee_w21_25"]], fmt="{:.5f}"))
    a3 = cs[cs.scope == "all_3x25"].set_index("policy")
    L.append("\nRaw counts (all_3x25): " + "; ".join(f"{p}: changed {int(a3.loc[p, 'n_changed'])}, recon {int(a3.loc[p, 'n_recon'])}, "
                                                    f"native {int(a3.loc[p, 'n_native_repaired'])}" for p in ["QUANT", "C31", "VREC", "LVCR", "CONS", "H5T"]) + ".\n")
    k = cs[cs.scope == "c2_knee_w21_25"].set_index("policy")
    L.append(f"Client-2 knee (windows 21-25, natural): Quantile flags {int(k.loc['QUANT', 'n_q_flag'])}, Consensus flags {int(k.loc['QUANT', 'n_cons_flag'])}, "
             f"LVC flags {int(k.loc['QUANT', 'n_lvc_flag'])} of {int(k.loc['QUANT', 'n_rows'])} rows; C31 changes {int(k.loc['C31', 'n_changed'])} rows "
             f"({k.loc['C31', 'rows_changed_per_1000']:.1f}/1000), of which reconstructed {int(k.loc['C31', 'n_recon'])}.\n")
    # --- 4 guard
    L.append("## 4. Voltage plausibility guard activations\n")
    gs = rep[rep.policy == "C31"].groupby("channel").agg(rows=("n_lvc_implausible_v", "sum"), windows_with=("n_lvc_implausible_v", lambda s: int((s > 0).sum())),
                                                         windows=("window", "size"), lvc_flag_rows=("n_lvc_flag", "sum"))
    L.append("LVC-flagged rows that fail the guard (`n_lvc_implausible_v`), by overlay channel (DEV scenarios, C31 policy):\n")
    L.append(md(gs, fmt="{:.0f}"))
    gc = clean[(clean.scope == "all_3x25") & (clean.policy == "C31")].iloc[0]
    L.append(f"\nFull clean series (3 x 25 windows): LVC flags {int(gc.n_lvc_flag)}, guard activations {int(gc.guard_activations_rows)}.\n")
    cal = calibration_check()
    L.append("\nFrozen LVC LOSO calibration used (recomputed with `olena30.lvc.calibrate_loso` on the C29 clean reference; identical to the "
             "values saved by Change 30):\n")
    L.append(md(cal, fmt="{:.6g}", index=False))
    gh = guard_headroom()
    gh.to_csv(DEV_DIR / "dev_guard_headroom.csv")
    L.append("\nGuard headroom on the DEV windows (implied level a v + b in level units; guard range is [-2, 102]):\n")
    L.append(md(gh, fmt="{:.2f}"))
    vk = rep[(rep.policy == "C31") & (rep.n_lvc_implausible_v > 0)]
    L.append("Scenarios with any activation: " + (", ".join(f"{r.scenario_id} w{r.window} ({r.n_lvc_implausible_v})" for r in vk.itertuples())
                                                     if len(vk) else "none") + ".\n")
    # --- 5 regression
    L.append("## 5. Regression vs Change 30 saved tables (code check: same overlays, same detector arrays, same native repair)\n")
    L.append("C30 names -> C31: no repair -> RAW, CONS native -> CONS, QUANT mask -> QUANT, LVC mask -> LVC_NATIVE, H5T mask -> H5T, "
             "LVC-recon -> LVCR, oracle cap -> ORACLE_CAP, oracle no cap -> ORACLE. Exact equality (`==`) of every count/sum column, per cell.\n")
    L.append(md(summ.drop(columns=["differing_metrics"]), index=False, fmt="{:.4g}"))
    diff = summ[~summ.all_metrics_exactly_equal]
    L.append("\nExplanation of the only differences (ORACLE_CAP, an upper bound): `routing.apply_policy('ORACLE_CAP')` keeps the 20 % cap and "
             "selects the rows to repair with a UNIFORM severity (`truth_mask.astype(float)`; ties are broken by `np.argsort` order), whereas "
             "the Change 30 oracle (`repair_bench.variants_for_window`) used the severity |corrupted - clean|. The two coincide exactly where the "
             "cap does not bind (n_eff <= 120: all metrics equal in every cell) and differ only where it binds (n_eff > 120).\n")
    L.append("\nDifferences:\n")
    L.append("\n".join(f"- {r.block} / {r.policy_or_method}: {r.differing_metrics}" for r in diff.itertuples()) if len(diff) else "- none\n")
    # --- 6 tests/runtime
    if pytest_log is not None and Path(pytest_log).exists():
        L.append("\n## 6. Test results\n")
        L.append("```\n" + Path(pytest_log).read_text().strip()[-3500:] + "\n```\n")
    if runtime:
        L.append("\n## 7. Runtime\n")
        L.append(md(pd.DataFrame([runtime]), index=False, fmt="{:.1f}"))
    p = DEV_DIR / "DEV_CHECK_REPORT.md"
    p.write_text("\n".join(L) + "\n")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tables", "regression", "report"])
    ap.add_argument("--pytest-log", default=None)
    ap.add_argument("--runtime-json", default=None)
    a = ap.parse_args(argv)
    if a.stage == "tables":
        t = build_tables()
        print(t["rt"]["table"].to_string())
        print(json.dumps(t["rt"]["decision"], indent=1))
    elif a.stage == "regression":
        print(build_regression().to_string())
    else:
        rt = json.loads(Path(a.runtime_json).read_text()) if a.runtime_json else None
        print(build_report(Path(a.pytest_log) if a.pytest_log else None, rt))


if __name__ == "__main__":
    main()
