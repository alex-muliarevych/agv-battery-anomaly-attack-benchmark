"""Markdown tables for reports/12_OUR_METHODS_INDEPENDENT.md (Change 30 Phase B2).  python -m agv_fl_security.detection.trackv_report

Writes our_methods/report_tables.md (auto-generated tables only); the narrative of the report is written by hand around them.
"""
from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import pandas as pd

from agv_fl_security.detection import trackv as TV

C30 = TV.C30
LVC = C30 / "our_methods" / "lvc"
TRV = C30 / "our_methods" / "trackv"
SCEN = list(TV.SCEN)
GROUPS = [("G2-oblivious", "(a) oblivious G2 (S1-S9)"), ("G1-honest", "(b) honest G1 (Change 28 closure faults SH2/SH3 + mild H1/H2)"),
          ("G2-adaptive", "(c) ADAPTIVE G2 (Change 24 phase 3 families A-E, white-box vs our LOSO gates)")]


def f(x, d=2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.{d}f}"


def md(df: pd.DataFrame, cols: List[str], heads: List[str]) -> str:
    out = ["| " + " | ".join(heads) + " |", "|" + "|".join(["---"] * len(heads)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def lvc_tables() -> str:
    t = []
    cal = pd.read_csv(LVC / "calibration.csv")
    cal["thr_s"] = cal.thr.map(lambda x: f(x, 3))
    rows = []
    for _, r in cal.iterrows():
        rows.append({"variant": r.variant, "held-out": f"client {int(r.client)}", "a (level/mV)": f"{r.a:.6f}", "b (level)": f"{r.b:.3f}",
                     "q0.999 of s": f(r.q999, 3), "thr = max(1, q)": f(r.thr, 3), "rows used": int(r.n_rows), "rows excluded": int(r.n_excluded),
                     "resid sd": f(r.resid_sd, 3), "calibration rows": r.source})
    t.append("**Table 1.1 - LVC calibration per held-out client**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    nat = pd.read_csv(LVC / "natural_clean_summary.csv")
    rows = []
    for _, r in nat.iterrows():
        rows.append({"variant": r.variant, "client": int(r.client), "flags / 1000 clean rows": f(r.flags_per_1000_rows, 1),
                     "max clean score s": f(r.max_score, 2), "thr": f(r.thr, 2),
                     "flag rate w2-20": f(r.flag_rate_w2_20, 4), "flag rate w21-25": f(r.flag_rate_w21_25, 4),
                     "knee ratio w21-25 / w2-20 (C29 def.)": f(r.ratio_w21_25_over_w2_20, 2) if r.flag_rate_w2_20 > 0 else "n/a (baseline 0)",
                     "knee rows (V<38 V) flagged": f"{int(r.n_flag_rows_with_V_lt_38000)} / {int(r.n_rows_with_V_lt_38000)}"})
    t.append("**Table 1.2 - natural clean false alarms (all 25 windows x 3 clients) and knee control**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    fam = pd.read_csv(LVC / "lvc_detection_by_family.csv")
    fam = fam[fam.method == "LVC"]
    order = fam[fam.set == "dev"].sort_values("event_recall", ascending=False).key.tolist()
    rows = []
    for k in order:
        d = fam[(fam.key == k) & (fam.set == "dev")].iloc[0]
        e = fam[(fam.key == k) & (fam.set == "test")].iloc[0]
        rows.append({"family": k + (" (V-mask)" if d.channel == "voltage" else ""), "group": d.group,
                     "DEV events": int(d.n_true_events), "DEV ev-recall lift": f(d.event_lift), "DEV pt-F1": f(d.point_f1),
                     "DEV FPR*": f(d.fpr_untouched, 3), "DEV delay": f(d.mean_delay_s, 1), "DEV AUROC": f(d.auroc_level),
                     "TEST events": int(e.n_true_events), "TEST ev-recall lift": f(e.event_lift), "TEST pt-F1": f(e.point_f1),
                     "TEST FPR*": f(e.fpr_untouched, 3), "TEST delay": f(e.mean_delay_s, 1), "TEST AUROC": f(e.auroc_level)})
    t.append("**Table 1.3 - LVC per family (Change 29 overlays; pooled over clients 1, 3 and the 4 DEV / 5 TEST windows)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    mac = pd.read_csv(LVC / "lvc_macro_by_set.csv")
    rows = [{"set": r.set.upper(), "variant": r.method, "mean ev-recall": f(r.mean_event_recall), "mean ev-lift": f(r.mean_event_lift),
             "mean pt-F1": f(r.mean_point_f1), "mean FPR*": f(r.mean_fpr_untouched, 3)} for _, r in mac.iterrows()]
    t.append("**Table 1.4 - macro over the 14 target-channel families**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    lc = fam = pd.read_csv(LVC / "lvc_detection_by_family.csv")
    lc = lc[(lc.method == "LVC-C") & (lc.set == "dev")]
    rows = [{"family": r.key, "LVC-C DEV ev-recall": f(r.event_recall), "clean-twin recall": f(r.event_recall_clean_twin), "lift": f(r.event_lift),
             "pt-F1": f(r.point_f1), "FPR*": f(r.fpr_untouched, 3)} for _, r in lc.sort_values("key").iterrows()]
    t.append("**Table 1.5 - LVC-C (own windows 0-1) on DEV: REJECTED on DEV (clean false alarms 601 / 400 flags per 1000 rows on clients 1 / 2)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    return "\n\n".join(t)


def best_olena(P: pd.DataFrame) -> str:
    o = P[(P.method.str.startswith("olena_v2:")) & (P.set == "dev") & (P.truth == "union")]
    return o.groupby("method").event_f1.mean().sort_values(ascending=False).index[0]


def cell(P, sc, st, m, cal, truth="union"):
    r = P[(P.scenario == sc) & (P.set == st) & (P.method == m) & (P.cal == cal) & (P.truth == truth)]
    if not len(r):
        return None
    return r.iloc[0]


def trackv_tables() -> str:
    P = pd.read_csv(TRV / "trackv_detection_pooled.csv")
    best = best_olena(P)
    cols = [("rcx_union", "loso", "RCX8 gates (union) LOSO"), ("rcx_union", "dev", "RCX8 gates DEV-cal"), ("vg8_cs99", "loso", "VG8 gate (cs q99) LOSO"),
            ("vg8_cs99", "dev", "VG8 gate DEV-cal"), (best, "none", f"V2-on-V best-on-DEV ({best.split(':')[1]})"),
            ("olena_v2:Local-Vol Corridor Consensus", "none", "V2-on-V Consensus"), ("lvc_on_V", "loso", "LVC on V (extra)")]
    t = []
    ch = pd.read_csv(TRV / "trackv_effective_changed_rows.csv")
    rows = []
    for sc in SCEN:
        for st in ("dev", "test"):
            c = ch[(ch.scenario == sc) & (ch.set == st)]
            rows.append({"scenario": sc, "set": st, "windows": int(len(c)), **{k: int(c[f"n_changed_{k}"].sum()) for k in "VISW"},
                         "block": ("whole window" if (c.shim_whole_window == True).all() else ("own onset" if c.shim_whole_window.isna().all() or (c.shim_whole_window == False).all() else "mixed"))})  # noqa: E712
    t.append("**Table 2.1 - effective changed rows (rows whose value differs from the clean row), summed over clients 1, 3 and windows**\n\n" + md(pd.DataFrame(rows), ["scenario", "set", "windows", "V", "I", "S", "W", "block"], ["scenario", "set", "windows", "V rows", "I rows", "speed rows", "wheel rows", "placement"]))
    sp = json.load(open(TRV / "adaptive_specs.json"))
    rows = [{"family": k, "EVAL3 mean excess vs RCX8 (mV)": f(v["eval3_mean_excess_rcx8_mv"], 1), "channel": v["spec"]["chan"], "shape": v["spec"]["shape"],
             "amp": f(v["spec"]["amp"], 2), "period s": f(v["spec"]["period"], 1), "h": f(v["spec"]["h"], 3) if v["spec"]["h"] else "none", "target gate": v["spec"]["target"],
             "g": f(v["spec"]["g"], 2), "ramp_in": v["spec"]["ramp_in"], "spec block_s / frac": f"{v['spec']['block_s']:.0f} / {v['spec']['frac']}", "frozen keys listing it": ", ".join(v["frozen_keys"])} for k, v in sp.items()]
    t.append("**Table 2.2 - adaptive attack specs used (highest mean EVAL3 excess MAE of RCX8 over its clean MAE among all 69 frozen specs of the family, 15 cells each)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    gp = json.load(open(TRV / "trackv_gate_parameters.json"))
    rows = []
    for c in ("c1", "c2", "c3"):
        for cal in ("loso", "dev"):
            g = gp["gates"][c][cal]
            rows.append({"client": c[1], "calibration": cal, "R mV/A": f(g["R_mv_per_A"], 1), "sigma_r mV": f(g["sigma_r"], 2), "run_len_v s": f(g["run_len_v_s"], 1),
                         "cs thr q999 (A)": f(g["cs_thr_q999"], 3), "wh thr q999 (m/s)": f(g["wh_thr_q999"], 4), "VG8 thr q99 (A)": f(g["vg8_thr_q99"], 3)})
    t.append("**Table 2.3 - gate parameters (LOSO re-fit reproduces the RCX8 fold exactly: max |beta diff| 0.0, thresholds identical)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    N = pd.read_csv(TRV / "trackv_natural_clean.csv")
    rows = []
    for m, cal, lab in cols[:6] + [cols[6]]:
        d = N[(N.method == m) & (N.cal == cal)].set_index("client")
        rows.append({"method": lab, "flags/1000 clean rows c1 | c2 | c3": " / ".join(f(d.loc[c].flags_per_1000_rows, 1) for c in (1, 2, 3)),
                     "knee ratio c2 (w21-25 / w2-20)": f(d.loc[2].ratio_w21_25_over_w2_20, 2) if d.loc[2].flag_rate_w2_20 > 0 else "n/a (baseline 0)"})
    t.append("**Table 2.4 - natural clean false alarms (25 windows x 600 rows per client, no injection)**\n\n" + md(pd.DataFrame(rows), ["method", "flags/1000 clean rows c1 | c2 | c3", "knee ratio c2 (w21-25 / w2-20)"], ["method", "flags per 1000 clean rows: c1 / c2 / c3", "client-2 knee ratio"]))
    for gk, gl in GROUPS:
        for st in ("dev", "test"):
            rows = []
            for sc in [s for s in SCEN if TV.SCEN[s]["group"] == gk]:
                row = {"scenario": sc}
                for m, cal, lab in cols:
                    r = cell(P, sc, st, m, cal)
                    row[lab] = "n/a" if r is None or pd.isna(r.event_lift) else f"{r.event_lift:+.2f} / {f(r.point_f1)}"
                rows.append(row)
            t.append(f"**Table 2.5{'abc'[[g[0] for g in GROUPS].index(gk)]}-{st.upper()} - {gl}: event-recall lift over the clean twin / point-F1 (truth = union of changed channels), {st.upper()} windows"
                     f"{' (DEV-cal columns are in-sample on DEV)' if st == 'dev' else ''}**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # V-channel truth, V-only scenarios
    rows = []
    for sc in SCEN:
        for st in ("test",):
            row = {"scenario": sc}
            for m, cal, lab in cols:
                r = cell(P, sc, st, m, cal, truth="V")
                row[lab] = "n/a" if r is None or pd.isna(r.event_lift) else f"{r.event_lift:+.2f} / {f(r.point_f1)}"
            rows.append(row)
    t.append("**Table 2.6 - same cells with truth = V-channel changed rows only (TEST; n/a = scenario does not change V)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # FPR / delay / AUROC for the primary methods, DEV+TEST
    rows = []
    for sc in SCEN:
        row = {"scenario": sc}
        for m, cal, lab in cols[:1] + cols[2:3] + cols[4:7]:
            vals = []
            for st in ("dev", "test"):
                r = cell(P, sc, st, m, cal)
                vals.append("n/a" if r is None else f"{f(r.fpr_untouched, 2)} / {f(r.mean_delay_s + 0.0, 0).replace('-0', '0')}")
            row[lab] = " ; ".join(vals)
        rows.append(row)
    t.append("**Table 2.7 - FPR on unchanged rows of the attacked windows* / mean detection delay in rows, DEV ; TEST (union truth)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # all 8 Olena methods TEST lift
    om = [m for m in sorted(P[P.method.str.startswith("olena_v2:")].method.unique())]
    rows = []
    for sc in SCEN:
        row = {"scenario": sc}
        for m in om:
            r = cell(P, sc, "test", m, "none")
            row[m.split(":")[1].replace("Local-Vol Corridor ", "").replace("Adaptive Trend-Deriv-Var", "TDV").replace("Quantile Thresholding", "Quantile").replace("Isolation Forest", "IF").replace("Robust Dyn-Dur", "Dyn-Dur")] = "n/a" if r is None or pd.isna(r.event_lift) else f"{r.event_lift:+.2f}"
        rows.append(row)
    t.append("**Table 2.8 - OLENA-V2-ON-V, all 8 detectors, TEST event-recall lift (union truth)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # DEV-selection table
    o = P[(P.method.str.startswith("olena_v2:")) & (P.set == "dev") & (P.truth == "union")]
    g = o.groupby("method").agg(ef1=("event_f1", "mean"), pf1=("point_f1", "mean"), lift=("event_lift", "mean")).sort_values("ef1", ascending=False).reset_index()
    rows = [{"method": r.method.split(":")[1], "mean DEV event-F1": f(r.ef1, 3), "mean DEV point-F1": f(r.pf1, 3), "mean DEV event lift": f(r.lift, 3)} for _, r in g.iterrows()]
    t.append("**Table 2.9 - DEV selection of the 'best' OLENA-V2-ON-V detector (rule: highest mean DEV event-F1 over all 18 Track V scenarios, union truth)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # group macro
    rows = []
    for gk, gl in GROUPS:
        scs = [x for x in SCEN if TV.SCEN[x]["group"] == gk]
        for st in ("dev", "test"):
            row = {"group": gk, "set": st}
            for m, cal, lab in cols:
                vals = [cell(P, sc, st, m, cal) for sc in scs]
                vals = [v for v in vals if v is not None and v.n_true_events > 0]
                row[lab] = f"{np.mean([v.event_lift for v in vals]):+.2f} / {np.nanmean([v.point_f1 for v in vals]):.2f}" if vals else "n/a"
            rows.append(row)
    t.append("**Table 2.13 - group macro (mean over the scenarios of the group): event-recall lift / point-F1, union truth**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), list(rows[0].keys())))
    # forecasting
    F = pd.read_csv(TRV / "trackv_forecast_summary.csv")
    arms = list(TV.ARMS)
    for gk, gl in GROUPS:
        rows = []
        for sc in [s for s in SCEN if TV.SCEN[s]["group"] == gk]:
            for st in ("dev", "test"):
                r = F[(F.scenario == sc) & (F.set == st)]
                row = {"scenario": sc, "set": st, "rows": int(r.n_rows.iloc[0])}
                for a in arms:
                    x = r[r.arm == a].iloc[0]
                    row[a] = f"{x.mae_attacked:.0f} ({x.excess_mv:+.0f})"
                row["persist."] = f"{r.persistence_mae.iloc[0]:.0f}"
                rows.append(row)
        t.append(f"**Table 2.10{'abc'[[g[0] for g in GROUPS].index(gk)]} - Track V forecasting, {gl}: dV(t+60 s) MAE in mV under attack (excess over the same arm's clean MAE)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), ["scenario", "set", "forecast rows"] + arms + ["persistence dV=0"]))
    rows = []
    for st in ("dev", "test"):
        x = F[(F.scenario == "S1_spike1500") & (F.set == st)]
        row = {"set": st, "rows": int(x.n_rows.iloc[0])}
        for a in arms:
            row[a] = f"{x[x.arm == a].mae_clean.iloc[0]:.1f}"
        row["persist."] = f"{x.persistence_mae.iloc[0]:.1f}"
        rows.append(row)
    t.append("**Table 2.11 - clean MAE on the same rows (no attack)**\n\n" + md(pd.DataFrame(rows), list(rows[0].keys()), ["set", "forecast rows"] + arms + ["persistence dV=0"]))
    rt = json.load(open(TRV / "trackv_runtime_end_to_end.json"))
    rows = [{"method": k, "s / 1000 rows": f"{v['s_per_1000_rows']:.5f}"} for k, v in rt.items()]
    t.append("**Table 2.12 - runtime (single thread, M-series CPU, fitted models, median of 5)**\n\n" + md(pd.DataFrame(rows), ["method", "s / 1000 rows"], ["method", "s per 1000 rows"]))
    return "\n\n".join(t)


def main() -> None:
    txt = "# Auto-generated tables (do not edit)\n\n## Part 1 - LVC\n\n" + lvc_tables() + "\n\n## Part 2 - Track V\n\n" + trackv_tables() + "\n"
    (C30 / "our_methods" / "report_tables.md").write_text(txt)
    print(len(txt), "chars")




# ================================================================================================ report builder
def _tables() -> dict:
    import re
    txt = (C30 / "our_methods" / "report_tables.md").read_text()
    parts = re.split(r"(?=\*\*Table )", txt)
    out = {}
    for p in parts:
        m = re.match(r"\*\*Table ([0-9a-zA-Z.\-]+) ", p)
        if m:
            out[m.group(1)] = p.strip()
    return out


NARR = r"""# 12. Our methods vs Olena's Final V2 - independent (B2) evaluation: LVC on Track T, RCX8 / VG8 / ATX48 on Track V

Change 30, Phase B2. Author: Oleksandr Muliarevych (Phase B), 2026-11-24. Code: `src/agv_fl_security/detection/{lvc,trackv,trackv_assemble,trackv_figs,trackv_report}.py`, tests `tests/test_olena30_lvc.py` (14 tests).
Outputs: `C30/our_methods/lvc/`, `C30/our_methods/trackv/`, figures `C30/figures/our_methods/*.{png,svg}` (+ data `C30/figure_data/our_methods/`), all tables below regenerate from `C30/our_methods/report_tables.md` (`python -m agv_fl_security.detection.trackv_report`).
Design: frozen in `protocols/hybrid_predeclare.md` before any Phase B evaluation; nothing here was selected or tuned on TEST. The single selection (the "best" OLENA-V2-ON-V detector) uses DEV only (Table 2.9).

## 0. How to read this report

- **Not independent validation of RCX8 / ATX48 / VG8.** Every cell of those methods is **"transferred frozen, developed on the same sessions"**: Olena's three clients are three recordings of ONE AGV, the same sessions on which Changes 13-28 designed, tuned and validated them (kappa 8, CS_Q 0.999, ATX grid, VG8 q99, attack grids). LVC is new (no prior use of the target channel) and is independent of the evaluated client by construction (LOSO), but it has never been seen on any other robot either. One AGV, 2 faulty clients x 4 (DEV) / 5 (TEST) windows: **whole-window scenarios have only 8 (DEV) / 10 (TEST) events per cell**, shorter-block scenarios 8-59; no confidence intervals are given here (window-level paired statistics are Phase C).
- **Causality labels.** LVC: `CAUSAL-POINT` (flag at t uses samples <= t). RCX8 gates (v, wh) and VG8 gate: causal residuals; the `cs` evidence of `rcx_evidence` fits its Huber regression on the whole run (offline coefficient, causal residual): `CAUSAL-RESIDUAL / OFFLINE-COEFFICIENT`. Forecasting arms: causal. OLENA-V2-ON-V: `RETRO-WINDOW` (full-window median/MAD, centred rolling windows).
- **Threat models are not pooled.** Track T (target channel, Olena's task) = Part 1; Track V (sensor channels of our task, target untouched) = Part 2; honest G1 / oblivious G2 / adaptive G2 are separate tables.
- **Event metric caveat (important).** The Change 29 event metric counts a flag up to 2 rows after an event as a hit. A detector that misses a slowly evolving fault but flags the step back to normal at the event end therefore scores event recall 1.0 with a delay equal to the event length and point-F1 about 0. This happens for RCX8 gates on S3 (drift), S4 (bump) and ADA_D (see delay, Table 2.7): always read point-F1 and delay next to event lift.
- **FPR\*** = FPR on the unchanged rows of the attacked windows (Change 29 definition). For whole-window events only about 1-5 rows per window are unchanged, so FPR\* is unstable there (0.4-0.5 is 1-2 rows); the stable false-alarm measure is the natural clean flag rate (Tables 1.2, 2.4).

## 1. Summary

1. **LVC** (level-voltage consistency, trailing-15 median of the residual of a LOSO-fitted level = a V + b): fitted a = 0.004365 / 0.004366 / 0.004369 level per mV, b = -132.66 / -132.73 / -132.87 (hold-out client 1 / 2 / 3); thr = 1.0 (the 1-level floor binds, q0.999 of the calibration score is 0.50). **0 natural false alarms in 3 x 15 000 clean rows** (max clean score 0.50-0.51), including the 1397 knee rows of client 2 with V < 38 V (0 flags). Event recall (= lift, the clean twin never alarms) 1.00 on step, offset, drift, oscillation, and 0.89-1.00 on replay; 0.20-0.82 on noise sd 2, missing 120 s, stuck 300 s, dropout; **0.00 on isolated spikes (target +-3 / +-8 levels and voltage +-5 / +-10 V); missing_30 0.25 / 0.00 and stuck_60 0.00 / 0.10 (DEV / TEST)** (predeclared blind spots: the median suppresses short events, minimum detectable run 8 samples). DEV and TEST macro event recall 0.49 / 0.49, point-F1 0.47 / 0.44, FPR\* 0.012 / 0.010. **LVC-C (own windows 0-1) is rejected on DEV**: 601 / 400 false flags per 1000 clean rows on clients 1 / 2 (the first 1200 rows span only 0.5-1.1 V of the 7-17 V range, so the slope is biased: 0.00396 / 0.00413 instead of 0.00437).
2. **Track V detection, TEST, mean over the scenarios of the group (event lift / point-F1, Table 2.13):** RCX8 gates (union, LOSO) oblivious +1.00 / 0.74, honest +0.70 / 0.76, adaptive +0.82 / 0.59; VG8 gate (cs q99, LOSO) +0.33 / 0.33, +0.00 / 0.00, +0.70 / 0.75; OLENA-V2-ON-V (DEV-best AR) +0.07 / 0.15, +0.06 / 0.40, +0.00 / 0.16; Consensus +0.07 / 0.15, -0.19 / 0.02, +0.00 / 0.16. Olena's detectors see only V and alarm on 3-11 % of clean rows, so their clean twin already "hits" nearly every event: lift is about 0 except for isolated spikes and dropouts. RCX8 gates catch V-I decoupled tampering (oscillations, spikes, dropouts, current-only) but not bounded V drifts/bumps during the event (S3 / S4: flagged only at the return step), not 75 %-coupled V/I (ADA_D: delay 97-120 rows) and not stuck-V reliably (TEST lift 0.36-0.44).
3. **Natural false alarms on clean data (flags / 1000 rows, c1 / c2 / c3):** RCX8 gates LOSO 0 / 56.5 / 0 (client 2: the wheel gate, 51 / 1000, with a LOSO threshold from sessions 1 and 3), VG8 gate LOSO 0 / 37.5 / 0, V2-on-V AR 112 / 81 / 100, Consensus 83 / 72 / 78, LVC 0 / 0 / 0. The DEV-only calibration (a few thousand rows) over-alarms: RCX8 34 / 75 / 13, VG8 79 / 164 / 98.
4. **Forecasting (dV(t+60 s) MAE in mV, LOSO as frozen, rows inside attacked windows, TEST; clean MAE: raw 76.6, V-free 79.8, RCX8 76.6, ATX48 83.7, VG8 79.8, persistence 150.7):** RCX8 stays within +7 mV of clean on all V-only oblivious/honest scenarios (raw: +197 on 500 mV oscillation, +1000..+4700 on dropout); under current-bearing attacks S7 / S8 RCX8 98, ATX48 97, VG8 97; under S9 (V+I+speed consistent) the wheel-nav gate drops all three to persistence (150 = persistence 151). **Adaptive (full-window exposure, separate Table 2.10c): families C and E (current + speed + consistent wheels) push every arm above persistence** (TEST ADA_C: VG8 187, ATX48 229, V-free 239, RCX8 257, raw 267 vs persistence 151); VG8 and ATX48 are the least damaged, RCX8 is only marginally better than raw on C / D / E (257 vs 267, 160 vs 163, 276 vs 285) and worse than V-free / ATX48 / VG8. These excess numbers are not comparable with Change 24's headline (30 % exposure over the whole session, 46 mV): here 100 % of the scored rows are attacked.
5. **Extra (not in the brief, conditional):** reading LVC on the V channel of Track V (target assumed NOT to follow tampered V) flags bounded V offsets, drifts, bumps and oscillations (event lift 1.00, point-F1 0.32-0.93) that RCX8 gates miss during the event (S3 point-F1 0.00 vs 0.63); zero natural false alarms. This holds only if the logger's level does not follow the tampered V (the SoC-consistent V+level attack is out of scope and a blind spot of LVC by construction).

## 2. Part 1 - LVC on Track T (Change 29 overlays, target channel corrupted)

LVC definition (frozen): level_t = a V_t + b, OLS on all 15 000 evaluation rows of the OTHER two clients (client-2 rows with V < 38 000 mV excluded); r_t = y_t - (a V_t + b); s_t = |median(r_{t-14..t})| (first 14 samples use the available ones); thr = max(1.0, q0.999 of s on the calibration rows); flag if s_t > thr. Evaluation: C29 DEV (windows 3, 8, 13, 18) and TEST (5, 10, 15, 20, 23) overlays of clients 1 and 3 (`C29/synthetic_overlays`, read-only), V taken from the overlay's raw voltage rows of the same window, 16 families (14 target-channel + 2 voltage-only controls), metrics from `injection.screen.window_metrics / aggregate_counts / level_rank_metrics` (single code path with Change 29), clean twin = LVC on the clean series. Voltage-only controls (V spikes +-5000 / +-10 000 mV, target clean) are scored on the voltage-effective mask; on the (empty) target mask they produce zero false alarms (`lvc_voltage_only_on_target_mask.csv`). Per family / client / window rows: `lvc_detection_by_family.csv`, `lvc_detection_by_client.csv`, `lvc_detection_by_placement.csv`, `lvc_detection_perwindow.csv`.

@T1.1@

@T1.2@

@T1.3@

@T1.4@

Reading (all B2 results; nothing tuned on TEST):
- **What LVC detects**: persistent level/voltage inconsistencies: level step +-5 (delay 7 rows = the 8th sample of the 15-median), offset +2 levels (delay 7, point-F1 0.98), drift 0 -> +4 over 600 s (event recall 1.00, delay 62 / 31 rows DEV / TEST, point-F1 0.92-0.93, AUROC 0.99), replay of the signal from 1200 s earlier (0.89-1.00), oscillation of 2 levels (recall 1.00 but point-F1 0.46-0.47, FPR\* 0.04-0.05: the median passes the zero crossings). Event recall of these 5 persistent families equals the lift because the clean twin never alarms.
- **Blind spots (as predeclared)**: isolated spikes (target +-3 / +-8, 0.00; voltage +-5000 / +-10 000 mV, 0.00 on the voltage mask: a single sample cannot move a 15-sample median), runs shorter than 8 samples (missing_30 TEST 0.00, stuck_60 0.00 / 0.10, dropout runs of 3-10 samples 0.27-0.29), noise sd 1 (0.12 / 0.25), and SoC-consistent attacks (not generated). Stuck_300 / missing_120 are detected only after the held value departs from the voltage map (0.20-0.47).
- **FPR\*** is 0.00-0.05 (rows after an event end stay flagged until the median recovers: 7 rows). **Natural flags 0 / 1000 rows**; the knee of client 2 does not break the linear map (max clean score 0.50 over the whole series, knee rows included), so the C29 knee ratio is undefined (0 / 0): there is no knee false-alarm problem for LVC at thr 1.0, which is **a consequence of the 1-level floor (clean max score is only half the threshold; the same floor makes the detector blind to attacks smaller than about 1 level for a 15-sample duration)**.
- **LVC-C (sensitivity) is rejected on DEV** (selection rule of the pre-declaration: chosen or rejected on DEV only): Table 1.1 shows the narrow-range slope bias, Table 1.2 the 601 / 400 false flags per 1000 clean rows on clients 1 / 2 (client 3 is clean, 0), DEV macro FPR\* 0.268 vs 0.012; full per-family numbers in `lvc_detection_by_family.csv` (method LVC-C) and Table 1.5 in `report_tables.md`.
- Figure: `figures/our_methods/lvc_by_family.{png,svg}`.

Not done here by design: Olena V2 on Track T is W5's job (not duplicated); RCX8 / ATX48 / VG8 on Track T are NOT APPLICABLE (they never observe the target; see section 5).

## 3. Part 2 - Track V (sensor channels of our task; target untouched)

### 3.1 Scenarios and placement

Row alignment: our session row = her row + 1000; `session.v[1000:16000]` equals the C29 clean voltage bit-for-bit for all three clients (`np.array_equal`, test `test_trackv_row_alignment_matches_c29_clean_reference`). Windows: C29 DEV (3, 8, 13, 18) and TEST (5, 10, 15, 20, 23) of clients 1 and 3 (client 2 = natural/knee control only). One attacked session per (client, set): every window gets ONE instance of the scenario, seeded `30000 + 100 client + window`. Generators are imported unchanged: (a) `rcr22/attacks.py::apply` S1-S9 with `rcr22/protocol.py::SCENARIOS`; (b) honest G1: the Change 28 closure faults SH2 (V = 0, 60 s blocks, 20 %) and SH3 (stuck V, 120 s blocks, 30 %) through `qa27/agv.py::heavy`, plus the mild registered H1 (V = 0, 5 s blocks, 2 %) and H2 (stuck 10 s, 10 %) through `unified25/core.py::attack_in_segment`; (c) adaptive G2: `rcr24/attacks3.py::attack3`, families A-E (Table 2.2).

Placement rule (one block per window): the event length is min(spec `block_s`, window span). Shorter blocks (S2 120 s, S3 300 s, S4 120 s, ADA_A 120 s, ADA_D 300 s) keep the generator's own random onset inside the window; blocks as long as the window (S5-S9 600 s, ADA_B / C / E 600-1200 s) cover the whole window ("whole-window shim": the window is handed to the unchanged generator as a stand-alone session starting at t = 0 with `tail_start = n + 60`, one block of the full span, which covers rows 0..n-2). Spikes (S1) keep 1 % of the rows (6 per window); SH2 / SH3 / H1 / H2 use the generators' own block draws inside the window. This replaces the session-level exposure fraction (`frac` 0.3) by "one block per window"; amplitudes, periods, coupling, gate targets, hugging factors h and shapes are the frozen ones. The closed-loop adaptive attacker needs 29 rows of history, so it starts acting 29 rows into the block (its own onset) and its history begins at the window start. Effective masks (rows whose value differs from the clean row, per channel) are in Table 2.1 and `trackv_effective_changed_rows.csv`.

Adaptive spec choice (predeclared): for each family the frozen Change 24 phase 3 spec (all 69 unique specs of `docs/generated/c24/phase3/frozen_attacks.json`) with the highest mean EVAL3 excess MAE of RCX8 over its own clean MAE (`eval_adaptive.jsonl`, 15 cells per spec = 3 held-out sessions x 5 seeds). For families A, C, D, E this is the spec frozen against RCX8 itself (`RCX8|A` etc.); for B it is the spec frozen against ATX48 (and VG98 / VG8 / VG995 / VG999): 18.4 mV vs 17.5 mV for the spec frozen against RCX8 (`RCX8|B`). The attacker is white-box against the LOSO gates (as in Change 24); it is NOT aware of the DEV-only gates, of Olena's detectors or of LVC.

@T2.1@

@T2.2@

### 3.2 Methods, calibration and access

| method | channels it reads | calibration | causality | outputs used here |
|---|---|---|---|---|
| RCX8 gates (`qa27.quality.rcx_evidence`: v = V-I gate kappa 8, cs = current-speed, wh = wheel-nav; union = OR) | V, I, nav speed, wheel L/R, timestamps; never the target | `loso` = `unified25.protoB.fit_gates` on all pre-tail rows of the OTHER two clients = the RCX8 fold exactly (parity asserted, Table 2.3); `dev` = evaluated client's head rows 0-999 + clean rows of its DEV windows 3, 8, 13, 18 | residual causal, cs coefficient whole-run (offline); runs over rows [1000, 16000) from a cold start | row flags |
| VG8 gate (cs q99 = the V-free router's current-speed alarm; variant cs q99 + wheel q999 in `trackv_detection_*.csv` as `vg8_cs99_wh`) | I, nav speed, wheels (never V) | `loso`: `rcr24.joint.jfold().thr_g` (q99 of the training residual); `dev`: lstsq + q99 on the DEV rows | causal | row flags |
| RCX8 / ATX48 / VG8 forecasters | RCX8: V, I, speed, wheels; ATX48 idem with attack-augmented members; VG8: I, speed, wheels | LOSO as frozen (`rcr24.joint.jfold`) | causal | dV(t+60 s) MAE |
| OLENA-V2-ON-V (`detect_enabled_methods` of the verbatim Final V2 cell, `detection.native_loader.load_native`, `make_config` seed 42) | V only, as a univariate 600-sample window in raw mV; `lstm_errs` = 0 (Dyn-Dur without LSTM term, Consensus impulse path); `volt_win` = the same window | none (window statistics) | RETRO-WINDOW | 8 active detectors = 7 base (Median/MAD, AR, Quantile, NMS, Robust Dyn-Dur, TDV, Isolation Forest) + Consensus; row flag = score > 0 |
| LVC on V (extra) | V and the clean target level | LOSO as Part 1 | CAUSAL-POINT | row flags |

Note on "8 methods + Consensus": the Final V2 default configuration enables 8 detectors in total (7 base detectors + the Consensus); no other base detector is enabled, so "all methods" = these 8.

@T2.3@

### 3.3 Natural false alarms on clean data

@T2.4@

Figure: `figures/our_methods/natural_false_alarms.{png,svg}`. Client 2 contains the discharge knee; the RCX8 LOSO union alarm rate on client 2 is flat (knee ratio 1.18), i.e. its 5.6 % comes from the wheel-nav gate (51 / 1000) and the current-speed gate (5 / 1000) with a threshold taken from sessions 1 and 3, not from the knee (the V-I gate alone: 1.1 / 1000). The DEV-only calibrations (about 3400 rows) produce tighter thresholds (cs q999 0.30 A instead of 1.39 A on client 1) that over-alarm on clean rows and in the knee (client-2 knee ratios 144 and 54).

### 3.4 Detection

Event lift = event recall minus the clean twin's event recall on the same events; truth = union of the rows changed in any channel (Table 2.6 repeats the cells with the V-channel mask only). "DEV-cal" columns are in-sample on DEV (calibrated on the clean DEV windows) and held out on TEST. Figure: `figures/our_methods/trackv_detection_lift.{png,svg}`.

@T2.13@

@T2.5a-DEV@

@T2.5a-TEST@

@T2.5b-DEV@

@T2.5b-TEST@

@T2.5c-DEV@

@T2.5c-TEST@

@T2.7@

@T2.8@

@T2.9@

@T2.6@

Reading:
- **Oblivious G2.** RCX8 gates (LOSO) catch every V-I decoupled event (S1, S5, S6, S8, and the V+I coupled S7, S9 whose wheel-nav / current-speed gates fire): lift 1.00, point-F1 0.76-1.00. S2 (offset) point-F1 0.88-0.94. **S3 (drift) and S4 (bump) are not detected during the event**: point-F1 0.00 / 0.24-0.31, delay 298-299 / 62-69 rows (the alpha-beta tracker absorbs the ramp; the flag is the return step), FPR\* 0.19-0.39. The VG8 gate sees only current-bearing events (S7, S8, S9: lift 1.00, point-F1 0.99); it is silent on V-only attacks by design. OLENA-V2-ON-V has event lift 0.00 on all non-spike scenarios (Median/MAD and Quantile reach +0.2..+0.8 on S2-S4, Table 2.8, but alarm on 5-9 % of clean rows) and +0.5..+0.9 (8 detectors) on spikes; the TDV detector shows -1.00 on oscillations (the oscillation removes its natural alarms from the window).
- **Honest G1.** RCX8 gates: V = 0 dropouts (SH2 heavy, H1 mild) lift +1.00 / point-F1 1.00; stuck V (SH3 +0.44 / 0.59, H2 +0.36 / 0.45) is only partly detected (the frozen-run rule needs 174-195 s of constant V, whereas the sample-and-hold of this logger repeats V for up to 116 rows). VG8 gate: 0 (current untouched). V2-on-V: lift about 0 / negative on stuck and dropout (Consensus -0.55 on SH2: the V = 0 block inflates the window scale and suppresses natural alarms), AR point-F1 0.96 on SH2; DEV-best AR +0.55 on H1.
- **Adaptive G2 (white-box against the LOSO gates; separate table).** Even against the RCX8 LOSO gates the hugging attackers are detected on the rows where they act: RCX8 union +0.63..+1.00 (TEST), VG8 gate +0.71..+1.00 on A, C, D, E and 0.00 on B (family B trips the wheel gate instead of the current gate), point-F1 0.56-0.99 except RCX8 on D (0.04) and the VG8 gate on B (0.00). DEV-cal gates (not targeted by the attacker) have point-F1 0.79-0.99 but lower lift because of their high clean alarm rate. ADA_D: RCX8 flags only at the end of the event (point-F1 0.02-0.04, delay about 100 rows), VG8 gate point-F1 0.91. OLENA-V2-ON-V: 0.00 on A, B, C, E (V untouched, it cannot see I / speed / wheels) and lift 0.00 on D for AR / Consensus (Median/MAD +0.50, Quantile +0.70).
- **Calibration sensitivity.** `dev` calibration lowers TEST lift (RCX8 oblivious +0.56 vs +1.00; adaptive +0.52 vs +0.82) because the clean twin alarms often (natural 13-164 / 1000), while raising point-F1 on current-bearing attacks (adaptive 0.96); LOSO as frozen is the better operating point on this data, the DEV-only fit from ~3400 rows is not.

### 3.5 Forecasting under attack (our task, dV(t+60 s) in mV)

Rows scored: decision rows whose 60 s context AND 60 s target lie inside an attacked window (3840 DEV / 4802 TEST rows pooled over clients 1, 3), clean labels, LOSO folds as frozen (`rcr24.joint.jfold`, ATX48 with weight 48), attacked inputs; excess in parentheses = attacked MAE minus the same arm's clean MAE on the same rows. Persistence = dV = 0. Figure: `figures/our_methods/trackv_forecast_mae.{png,svg}`.

@T2.11@

@T2.10a@

@T2.10b@

@T2.10c@

Reading:
- **V-only oblivious and honest faults (S1-S6, SH2, SH3, H1, H2):** RCX8 loses at most +7 mV (S4 bump, TEST), ATX48 at most +1, V-free and VG8 nothing (they never read V); raw ridge loses +96 / +197 mV on 300 / 500 mV oscillation and +1038..+4724 mV on V = 0 dropouts. RCX8 keeps its clean advantage over V-free (76.6 vs 79.8 TEST) and ATX48 keeps its clean tax (83.7, +9 % over RCX8 on these rows).
- **Current-bearing attacks (S7, S8):** RCX8 98 (+21), ATX48 97 (+14), VG8 97 (+17) vs V-free 193 and raw 325 / 185. **S9 (V+I+speed consistent, wheels untouched):** RCX8 / ATX48 / VG8 150 (+66..+73) = persistence 151: the wheel-nav gate zeroes the forecast (denial of skill, no harm beyond persistence); V-free 206 and raw 330 are worse than persistence.
- **Adaptive (full-window exposure):** ADA_A: ATX48 89 / VG8 87 / raw 88 / V-free 91 / RCX8 95 (+18, worst of the ridge arms); ADA_B (trips the wheel gate): RCX8 / ATX48 / VG8 150 (persistence), raw 116 and V-free 125 are better than persistence; **ADA_C and ADA_E: no arm beats persistence (151)**: VG8 187 / 180, ATX48 229 / 239, V-free 239 / 257, RCX8 257 / 276, raw 267 / 285; ADA_D: VG8 93, ATX48 97, V-free 104, RCX8 160, raw 163. VG8 is the least damaged arm on A, C, D, E (raw is the least damaged on B, where the wheel-gate trip drops the three routed arms to persistence), consistent with Change 24's ordering VG8 < ATX48 < RCX8, but here the whole scored span is attacked, so absolute values far exceed the Change 24 worst case (45.8 mV excess at 30 % exposure) and are not comparable with it.
- All of this is "transferred frozen, developed on the same sessions": the arms were tuned against these exact sessions.

## 4. Runtime

@T2.12@

Setup cost (not per row): LVC calibration 3 ms per variant and client (15 ms for all six, measured); `jfold` (RCX8 / VG8 / ATX48 folds plus the reliability calibration) 18-27 s per held-out client in these runs, of which the RCX8 / VG8 part is about 0.2 s (Change 30 audit smoke) and ATX48 about 16 s; OLENA-V2 none (window statistics; Isolation Forest 60 trees refit per window). Olena's V2 per-window cost (0.05 s per 1000 rows, 8 detectors, no LSTM) excludes the LSTM forward pass of the full pipeline.

## 5. Not applicable cells and access differences

- **RCX8 gates / VG8 gate / ATX48 / RCX8 forecaster / VG8 forecaster on Track T: N/A** (they observe V, I, speed, wheels; none of them reads the target channel that the C29 overlays corrupt). Reported as N/A, never as zero detection. LVC is the only method of ours that reads the target.
- **OLENA-V2-ON-V cannot see I / speed / wheel tampering** (ADA_A, B, C, E, S8 have no V change): zero lift there is an access limit, not a detector quality statement; the union-truth cells are therefore the "fair to the system" view, the V-mask cells (Table 2.6) the "fair to the detector" view (n/a where V is untouched).
- **Olena on the target (Track T) is W5's job.** Forecasting arms have no counterpart in Olena's task (her LSTM predicts the target level; our arms predict dV(t+60 s)).
- **ATX48 detection:** ATX48 has the RCX8 gates (same thresholds) with attack-augmented members, so its detection equals RCX8's and is not listed separately.

## 6. Deviations and limitations

1. Placement is "one block per window" with the generators' own onset where the frozen block is shorter than the window (section 3.1); the frozen session-level exposure fractions are not used. Adaptive attackers start 29 rows into the block and their history starts at the window start. Whole-window events exclude the final row of the window.
2. Adaptive attacks are white-box against the LOSO gates only. The DEV-only gates, LVC and Olena are not attacked adaptively (no adaptive attacker against them exists, as stated in the audit).
3. `rcx_evidence` runs on rows [1000, 16000) with a cold start at row 1000; its cs coefficient is fitted on the whole run (offline). The VG8 gate primary is the current-speed q99 alarm; the wheel gate variant is stored.
4. DEV-only calibration is a sensitivity with about 3400 clean rows (head 1000 + 4 DEV windows); on DEV it is in-sample. The detection AUROC of gate methods is computed from the binary alarm, which is not comparable with the continuous scores of LVC / Olena; use event lift, point-F1, delay and natural false-alarm rates.
5. "Best OLENA-V2-ON-V detector" = highest mean DEV event-F1 over the 18 Track V scenarios (AR); all 8 are in Table 2.8 and the CSVs. No per-scenario best-of-8 is reported.
6. LVC on V (Table 2.5, extra) is conditional on the level not following the tampered V (see summary item 5).
7. Whole-window cells have 8 / 10 events (one per attacked window and client); event recall values move in steps of 0.10-0.13. No confidence intervals; one AGV.
8. No LSTM-based method (RCX-L, hybrid 26, S*) was ported; Olena V2 here is the no-LSTM variant by the brief.
9. Part files `trackv/_parts/c{1,2,3}_*.json` hold the raw per-window rows; the assembled CSVs are deterministic (re-running three scenarios reproduced the SHA-256 of the detection and forecast CSVs).

## 7. Files and reproduction

```
PY=python; export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1
$PY -m agv_fl_security.detection.lvc --stage eval                        # Part 1 (2 s)
for c in 1 2 3; do $PY -m agv_fl_security.detection.trackv --stage run --client $c --budget-s 480; done   # resumable, ~45 s each (jfold ~20 s)
$PY -m agv_fl_security.detection.trackv --stage runtime --client 1       # Table 2.12
$PY -m agv_fl_security.detection.trackv_assemble; $PY -m agv_fl_security.detection.trackv_figs; $PY -m agv_fl_security.detection.trackv_report
$PY -m pytest tests/test_olena30_lvc.py -q
```
Key outputs: `our_methods/lvc/{calibration.csv,natural_clean_summary.csv,lvc_detection_by_family.csv,lvc_detection_by_client.csv,lvc_detection_by_placement.csv,lvc_detection_perwindow.csv}`; `our_methods/trackv/{trackv_detection_pooled.csv,trackv_detection_by_client.csv,trackv_detection_by_window.csv,trackv_detection_perwindow.csv,trackv_natural_clean.csv,trackv_forecast_summary.csv,trackv_forecast_instances.csv,trackv_forecast_perwindow.csv,trackv_effective_changed_rows.csv,trackv_gate_parameters.json,adaptive_specs.json,trackv_runtime*.json}`; figures `figures/our_methods/{lvc_by_family,natural_false_alarms,trackv_detection_lift,trackv_forecast_mae}.{png,svg}`; figure data `figure_data/our_methods/*.csv`.
"""


def build_report() -> None:
    import re
    T = _tables()
    txt = NARR
    for m in re.findall(r"@(T[0-9a-zA-Z.\-]+)@", txt):
        key = m[1:]
        if key not in T:
            raise KeyError(key)
        txt = txt.replace(f"@{m}@", T[key])
    (C30 / "reports" / "12_OUR_METHODS_INDEPENDENT.md").write_text(txt)
    print("report", len(txt), "chars")


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
    build_report()
