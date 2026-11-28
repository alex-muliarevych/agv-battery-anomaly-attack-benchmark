"""Aggregated tables for Change 29 (synthetic track): tables/all_cells.csv and report fragments.

    python -m agv_fl_security.injection.tables

Every cell = one method x scenario x client x mode (+seed) with run status (COMPLETE / NOT RUN + reason / N/A),
target variable and unit, baseline description, headline metrics and the artifact path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agv_fl_security.injection import native_loader as nl
from agv_fl_security.injection import synthetic as syn

RUN = nl.DEFAULT_RUN_ROOT
SF = RUN / "sensor_fault_results"
MU = RUN / "model_update_attack_results"
TB = RUN / "tables"
TARGET = "fh6000ens_energy_signalsbattery_value_64"
UNIT = "level units (undocumented; integer staircase)"
VOLT = "fh6000ens_energy_signalsbattery_cell_voltage_63"
DET_MODE = "replay: native raw-net checkpoints of local_only seed 42"
FL_KEYS = ("spike_a8", "stuck_300", "dropout_0", "noise_sd2", "drift_p4")
REPAIR_VARIANTS_ORDER = ["no_repair", "native", "oracle_capped", "oracle_uncapped"]


def _rel(p: Path) -> str:
    return str(Path(p).relative_to(RUN))


def detection_cells(stage: str) -> pd.DataFrame:
    by_client = pd.read_csv(SF / f"{stage}_detection_by_client.csv")
    keep = ["event_f1", "event_recall", "event_precision", "point_f1", "point_precision", "point_recall", "fpr_untouched",
            "event_lift", "point_recall_lift", "mean_delay_s", "event_recall_clean_twin", "point_recall_clean_twin",
            "fpr_untouched_clean_twin", "n_windows", "n_true_events", "n_eff"]
    d = by_client.copy()
    d["scenario_id"] = [syn.scenario_id(k, stage, c) for k, c in zip(d.key, d.client)]
    out = d[["scenario_id", "key", "family", "group", "method", "client"] + keep].copy()
    out.insert(0, "stage", f"detection_{stage}")
    out["track"] = out["group"]
    out["mode"] = DET_MODE
    out["seed"] = 42
    out["status"] = "COMPLETE"
    out["reason"] = ""
    out["target_variable"] = TARGET
    out["unit"] = UNIT
    out["baseline"] = "clean twin windows (same detector, same rows): natural alarm rate; chance event/point recall"
    out["artifact"] = _rel(SF / f"{stage}_detection_by_client.csv")
    out["client_role"] = "fault client (injected)"
    # voltage-only scenarios
    vf = SF / f"{stage}_voltage_only_effect.csv"
    if vf.exists():
        v = pd.read_csv(vf)
        v["scenario_id"] = [syn.scenario_id(k, stage, c) for k, c in zip(v.key, v.client)]
        v["family"] = "voltspike"
        v["group"] = "G1"
        vo = pd.DataFrame({
            "stage": f"detection_{stage}", "scenario_id": v.scenario_id, "key": v.key, "family": "voltspike", "group": "G1",
            "method": v.method, "client": v.client, "track": "G1", "mode": DET_MODE, "seed": 42, "status": "COMPLETE",
            "reason": "voltage-only fault: no target truth; metric = target-row flags changed vs clean twin",
            "target_variable": TARGET + " (target untouched; fault on " + VOLT + ")", "unit": "mV (assumed) on voltage; level units on target",
            "baseline": "clean twin windows", "artifact": _rel(SF / f"{stage}_voltage_only_effect.csv"),
            "client_role": "fault client (voltage only)", "flag_changed_vs_clean_twin": v.flag_changed_vs_clean_twin,
            "n_flag_total": v.n_flag_total, "n_flag_clean_twin_window": v.n_flag_clean_twin_window})
        out = pd.concat([out, vo], ignore_index=True)
    return out


def repair_cells() -> pd.DataFrame:
    r = pd.read_csv(SF / "test_repair_perwindow.csv")
    g = r.groupby(["key", "family", "group", "client", "variant"], as_index=False).agg(
        sse_c=("sse_on_corrupted", "sum"), n_c=("n_on_corrupted", "sum"), sse_u=("sse_on_untouched", "sum"),
        n_u=("n_on_untouched", "sum"), mae_before=("mae_before_on_corrupted", "mean"), changed=("n_changed", "sum"),
        false=("n_false_repair", "sum"), dam=("n_damaging_on_corrupted", "sum"), jump=("n_jump_gt2_after", "sum"),
        jump_cor=("n_jump_gt2_corrupted", "sum"), masked=("n_masked", "sum"), n_eff=("n_eff", "sum"),
        nw=("window", "count"))
    g["rmse_on_corrupted"] = np.sqrt(g.sse_c / g.n_c.replace(0, np.nan))
    g["rmse_on_untouched"] = np.sqrt(g.sse_u / g.n_u.replace(0, np.nan))
    g["false_repair_rows_per_window"] = g.false / g.nw
    g["scenario_id"] = [syn.scenario_id(k, "test", c) for k, c in zip(g.key, g.client)]
    out = pd.DataFrame({
        "stage": "repair_test", "scenario_id": g.scenario_id, "key": g.key, "family": g.family, "group": g.group,
        "method": "repair:" + g.variant, "client": g.client, "track": g.group, "mode": DET_MODE, "seed": 42,
        "status": "COMPLETE", "reason": "", "target_variable": TARGET, "unit": UNIT,
        "baseline": "no_repair (corrupted vs CLEAN window) and native_on_clean_twin (natural false repair)",
        "artifact": _rel(SF / "test_repair_perwindow.csv"), "client_role": "fault client (injected)",
        "repair_rmse_on_corrupted": g.rmse_on_corrupted, "repair_rmse_on_untouched": g.rmse_on_untouched,
        "repair_false_rows_per_window": g.false_repair_rows_per_window, "repair_damaging_rows_on_corrupted": g.dam,
        "repair_jumps_gt2": g.jump, "repair_jumps_gt2_corrupted_input": g.jump_cor, "repair_n_masked": g.masked,
        "n_eff": g.n_eff, "n_windows": g.nw})
    return out


def knee_cells() -> pd.DataFrame:
    k = pd.read_csv(SF / "knee_control.csv")
    return pd.DataFrame({
        "stage": "knee_control_clean", "scenario_id": "knee_control_clean", "key": "knee", "family": "natural_end_of_discharge",
        "group": "CONTROL", "method": k.method, "client": k.client, "track": "CONTROL", "mode": DET_MODE, "seed": 42,
        "status": "COMPLETE", "reason": "no injection; flag RATES only (no accuracy claim)", "target_variable": TARGET,
        "unit": UNIT, "baseline": "windows 2-20 of the same client", "artifact": _rel(SF / "knee_control.csv"),
        "client_role": np.where(k.client == 2, "knee client", "reference client"),
        "flag_rate_w2_20": k.flag_rate_w2_20, "flag_rate_w21_25": k.flag_rate_w21_25,
        "flag_rate_ratio_w21_25_over_w2_20": k.ratio_w21_25_over_w2_20})


def fl_cells() -> pd.DataFrame:
    f = pd.read_csv(SF / "fl_impact_summary.csv")
    rows = []
    for r in f.itertuples():
        if getattr(r, "status") == "NOT RUN":
            rows.append({"stage": "fl_impact", "scenario_id": r.scenario_id, "key": r.key, "method": "fl_impact:raw_net+rep_net",
                         "client": 1, "mode": r.mode, "seed": r.seed, "status": "NOT RUN", "reason": r.reason,
                         "target_variable": TARGET, "unit": UNIT, "artifact": "(none: NOT RUN)"})
            continue
        base = {"stage": "fl_impact", "scenario_id": r.scenario_id, "key": r.key,
                "family": syn.SPEC_BY_KEY[r.key].family, "group": syn.SPEC_BY_KEY[r.key].group,
                "method": "fl_impact:raw_net+rep_net", "client": getattr(r, "client", 1), "mode": r.mode, "seed": r.seed,
                "status": r.status, "reason": getattr(r, "reason", ""), "track": syn.SPEC_BY_KEY[r.key].group,
                "target_variable": TARGET, "unit": UNIT + "; MSE in level^2",
                "baseline": f"native CLEAN run, same mode and seed (raw_replication/native/{r.mode}/seed{r.seed})",
                "artifact": r.artifact, "client_role": getattr(r, "role", "")}
        if r.status == "COMPLETE":
            base.update({"fl_oos_mse_raw_vs_clean": r.oos_mse_raw_all, "fl_clean_run_oos_mse_raw": r.clean_oos_mse_raw_all,
                         "fl_ratio_raw": r.ratio_mse_raw_all, "fl_oos_mse_rep_vs_clean": r.oos_mse_rep_all,
                         "fl_clean_run_oos_mse_rep": r.clean_oos_mse_rep_all, "fl_ratio_rep": r.ratio_mse_rep_all,
                         "fl_persistence_mse": r.oos_mse_persist_all})
        rows.append(base)
    fl = pd.DataFrame(rows)
    # families outside the frozen bounded grid
    extra = []
    for s in syn.SPECS:
        if s.key in FL_KEYS:
            continue
        for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
            for seed in (42, 1042):
                extra.append({"stage": "fl_impact", "scenario_id": syn.scenario_id(s.key, "test", 1), "key": s.key,
                              "family": s.family, "group": s.group, "method": "fl_impact:raw_net+rep_net", "client": 1,
                              "mode": mode, "seed": seed, "track": s.group, "status": "NOT RUN",
                              "reason": "outside the frozen bounded FL grid (5 representative families; compute budget)",
                              "target_variable": TARGET, "unit": UNIT, "client_role": "corrupted",
                              "baseline": f"native CLEAN run, same mode and seed (raw_replication/native/{mode}/seed{seed})",
                              "artifact": "(none: NOT RUN)"})
    return pd.concat([fl, pd.DataFrame(extra)], ignore_index=True)


def update_cells() -> pd.DataFrame:
    u = pd.read_csv(MU / "update_attack_summary.csv", keep_default_na=False, na_values=[""])
    rows = []
    for r in u.itertuples():
        base = {"stage": "update_attack", "scenario_id": f"update_{r.attack}", "key": r.attack, "family": "model_update_poisoning",
                "group": "G3", "track": "G3", "method": f"update_attack:{r.attack}", "mode": r.mode, "seed": r.seed,
                "status": r.status, "reason": getattr(r, "reason", ""), "target_variable": TARGET,
                "unit": UNIT + "; MSE in level^2", "baseline": f"native CLEAN run, same mode and seed (raw_replication/native/{r.mode}/seed{r.seed})"}
        if r.status == "N/A":
            for c in (1, 2, 3):
                rows.append(dict(base, client=c, client_role="attacker" if c == 3 else "benign", artifact="(none: N/A)"))
            continue
        base["artifact"] = getattr(r, "artifact", "")
        if r.status == "COMPLETE":
            base.update({"client": int(r.client), "client_role": r.role, "upd_oos_mse_raw_vs_clean": r.oos_mse_raw_all,
                         "upd_clean_run_oos_mse_raw": r.clean_oos_mse_raw_all, "upd_damage_ratio_raw": r.damage_ratio_raw_all,
                         "upd_oos_mse_rep_vs_clean": r.oos_mse_rep_all, "upd_clean_run_oos_mse_rep": r.clean_oos_mse_rep_all,
                         "upd_damage_ratio_rep": r.damage_ratio_rep_all,
                         "upd_attacker_weight_norm_raw": r.attacker_weight_norm_mean_raw,
                         "upd_attacker_weight_norm_clean_run_raw": r.attacker_weight_norm_mean_clean_run_raw})
        rows.append(base)
    return pd.DataFrame(rows)


def build_all_cells() -> pd.DataFrame:
    TB.mkdir(parents=True, exist_ok=True)
    parts = [detection_cells("dev"), detection_cells("test"), repair_cells(), knee_cells(), fl_cells(), update_cells()]
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "cell_id", [f"C{i:05d}" for i in range(len(df))])
    df.to_csv(TB / "all_cells.csv", index=False)
    return df


# ------------------------------------------------------------------------------------- report tables
def _md(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


SHORT = {"Local-Vol Corridor Consensus": "Consensus", "Robust Dyn-Dur": "Dyn-Dur", "Median / MAD": "Median/MAD",
         "Quantile Thresholding": "Quantile", "Static Conformal Prediction": "Static Conf.",
         "Adaptive Conformal (ACI)": "ACI", "Adaptive Trend-Deriv-Var": "TDV", "Diff Corridor Hybrid": "Diff Corr.",
         "Robbins-Monro Adaptive": "Robbins-M.", "Huber Regression": "Huber", "Isolation Forest": "IsoForest"}
FAMILY_ORDER = ["spike_a3", "spike_a8", "step_p5", "stuck_60", "stuck_300", "dropout_0", "missing_30", "missing_120",
                "noise_sd1", "noise_sd2", "osc_a2p20", "offset_p2", "drift_p4", "replay_l2w"]


def matrix(df: pd.DataFrame, value: str) -> pd.DataFrame:
    p = df.pivot_table(index="method", columns="key", values=value)
    p = p[[k for k in FAMILY_ORDER if k in p.columns]]
    p.index = [SHORT.get(i, i) for i in p.index]
    p.index.name = "detector"
    return p.reset_index()


def best_worst(df: pd.DataFrame, bp: pd.DataFrame) -> pd.DataFrame:
    sd = bp.groupby(["key", "method"]).event_f1.std().rename("sd_event_f1_placements").reset_index()
    rows = []
    for k in FAMILY_ORDER:
        d = df[df.key == k].merge(sd, on=["key", "method"], how="left")
        d = d[d.n_true_events > 0]
        if d.empty:
            continue
        b, w = d.loc[d.event_f1.idxmax()], d.loc[d.event_f1.idxmin()]
        # best by point-level lift (excess recall over natural alarms)
        bl = d.loc[d.point_recall_lift.idxmax()]
        low = d[d.fpr_untouched <= 0.10]          # post-hoc descriptive view (not used for any selection)
        if len(low):
            bf = low.loc[low.event_f1.idxmax()]
            bf_name, bf_val, bf_fpr = SHORT.get(bf.method, bf.method), bf.event_f1, bf.fpr_untouched
        else:
            bf_name, bf_val, bf_fpr = "-", np.nan, np.nan
        rows.append({"key": k, "group": b.group, "n_events": int(b.n_true_events),
                     "best_event_f1": SHORT.get(b.method, b.method), "best_val": b.event_f1, "best_sd_plc": b.sd_event_f1_placements,
                     "best_pt_f1": b.point_f1, "best_fpr": b.fpr_untouched, "best_evt_lift": b.event_lift,
                     "worst_event_f1": SHORT.get(w.method, w.method), "worst_val": w.event_f1, "worst_fpr": w.fpr_untouched,
                     "best_among_fpr<=0.10": bf_name, "bf_event_f1": bf_val, "bf_fpr": bf_fpr,
                     "top_point_lift": SHORT.get(bl.method, bl.method), "top_point_lift_val": bl.point_recall_lift})
    return pd.DataFrame(rows)


def repair_table() -> pd.DataFrame:
    r = pd.read_csv(SF / "test_repair_perwindow.csv")
    g = r.groupby(["key", "variant"], as_index=False).agg(
        sse_c=("sse_on_corrupted", "sum"), n_c=("n_on_corrupted", "sum"), sse_u=("sse_on_untouched", "sum"),
        n_u=("n_on_untouched", "sum"), false=("n_false_repair", "sum"), dam=("n_damaging_on_corrupted", "sum"),
        jump=("n_jump_gt2_after", "sum"), nw=("window", "count"), n_eff=("n_eff", "sum"))
    g["rmse_corrupted"] = np.sqrt(g.sse_c / g.n_c.replace(0, np.nan))
    g["rmse_untouched"] = np.sqrt(g.sse_u / g.n_u.replace(0, np.nan))
    g["false_rows_per_window"] = g.false / g.nw
    g.to_csv(TB / "repair_summary_test.csv", index=False)
    return g


def write_fragments() -> Dict[str, Path]:
    TB.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(SF / "test_detection.csv")
    bp = pd.read_csv(SF / "test_detection_by_placement.csv")
    out: Dict[str, Path] = {}
    for val in ("event_f1", "point_f1", "fpr_untouched", "event_lift", "point_recall_lift", "mean_delay_s"):
        m = matrix(test, val)
        m.to_csv(TB / f"matrix_{val}_test.csv", index=False)
        (TB / f"frag_matrix_{val}.md").write_text(_md(m))
    bw = best_worst(test, bp)
    bw.to_csv(TB / "best_worst_by_family_test.csv", index=False)
    (TB / "frag_best_worst.md").write_text(_md(bw))
    spread = bp.groupby(["key", "method"]).agg(event_f1_mean=("event_f1", "mean"), event_f1_sd=("event_f1", "std"),
                                                event_f1_min=("event_f1", "min"), event_f1_max=("event_f1", "max"),
                                                point_f1_mean=("point_f1", "mean"), point_f1_sd=("point_f1", "std"),
                                                n_placements=("window", "count")).reset_index()
    spread.to_csv(TB / "placement_spread_test.csv", index=False)
    rt = repair_table()
    for val in ("rmse_corrupted", "rmse_untouched", "false_rows_per_window"):
        p = rt.pivot_table(index="key", columns="variant", values=val)
        p.to_csv(TB / f"repair_{val}_test.csv")
    return out


def repair_knee_fragments() -> None:
    rt = pd.read_csv(TB / "repair_summary_test.csv")
    p = rt.pivot_table(index="key", columns="variant", values="rmse_corrupted")
    cols = {"no_repair": "no repair", "native": "native", "oracle_capped": "oracle(cap20%)", "oracle_uncapped": "oracle(no cap)",
            "mask_robust_dyn_dur": "mask:Dyn-Dur", "mask_nms": "mask:NMS", "mask_local_vol_corridor_consensus": "mask:Consensus",
            "mask_median_mad": "mask:Median/MAD", "mask_quantile_thresholding": "mask:Quantile", "mask_ar": "mask:AR",
            "mask_isolation_forest": "mask:IsoForest"}
    p = p[list(cols)].rename(columns=cols).reindex([k for k in FAMILY_ORDER if k in p.index])
    p.index.name = "family"
    p.reset_index().to_csv(TB / "repair_rmse_corrupted_compact.csv", index=False)
    (TB / "frag_repair_rmse.md").write_text(_md(p.reset_index()))
    fr = rt.pivot_table(index="key", columns="variant", values="false_rows_per_window")
    fr = fr[["native", "oracle_capped", "mask_robust_dyn_dur", "mask_nms", "native_on_clean_twin"]].rename(columns={
        "native": "native", "oracle_capped": "oracle(cap20%)", "mask_robust_dyn_dur": "mask:Dyn-Dur", "mask_nms": "mask:NMS",
        "native_on_clean_twin": "native on CLEAN twin (baseline)"})
    fr = fr.reindex([k for k in FAMILY_ORDER if k in fr.index] + ["volt_5000", "volt_10000"])
    fr.index.name = "family"
    (TB / "frag_repair_false_rows.md").write_text(_md(fr.reset_index(), "{:.1f}"))
    t = pd.read_csv(SF / "test_detection.csv")
    c = t[t.method == "Local-Vol Corridor Consensus"].set_index("key").reindex(FAMILY_ORDER)
    cf = pd.DataFrame({"family": c.index, "group": c.group.values, "event_f1": c.event_f1.values, "point_f1": c.point_f1.values,
                       "point_recall": c.point_recall.values, "fpr_untouched": c.fpr_untouched.values,
                       "point_recall_lift": c.point_recall_lift.values})
    cf.to_csv(TB / "consensus_detection_test.csv", index=False)
    (TB / "frag_consensus.md").write_text(_md(cf))
    k = pd.read_csv(SF / "knee_control.csv")
    rows = []
    for m in k[k.client == 2].method:
        r2 = k[(k.client == 2) & (k.method == m)].iloc[0]
        r1 = k[(k.client == 1) & (k.method == m)].iloc[0]
        r3 = k[(k.client == 3) & (k.method == m)].iloc[0]
        rows.append({"detector": SHORT.get(m, m), "c2 w2-20": r2.flag_rate_w2_20, "c2 w21-25": r2.flag_rate_w21_25,
                     "c2 ratio": r2.ratio_w21_25_over_w2_20, "c2 w25": r2.w25, "c1 ratio": r1.ratio_w21_25_over_w2_20,
                     "c3 ratio": r3.ratio_w21_25_over_w2_20})
    kd = pd.DataFrame(rows)
    kd.to_csv(TB / "knee_control_compact.csv", index=False)
    (TB / "frag_knee.md").write_text(_md(kd, "{:.3f}"))


def fl_fragments() -> None:
    f = pd.read_csv(SF / "fl_impact_summary.csv")
    f = f[f.status == "COMPLETE"]
    rows = []
    for key in FL_KEYS:
        for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
            row = {"family": key, "mode": mode}
            for net in ("raw", "rep"):
                for seed in (42, 1042):
                    r = f[(f.key == key) & (f["mode"] == mode) & (f.seed == seed) & (f.client == 1)].iloc[0]
                    row[f"{net}_s{seed}"] = f"{r[f'oos_mse_{net}_all']:.3f}/{r[f'clean_oos_mse_{net}_all']:.3f} (x{r[f'ratio_mse_{net}_all']:.2f})"
            b = f[(f.key == key) & (f["mode"] == mode) & (f.client.isin([2, 3]))]
            row["benign_ratio_raw_min-max"] = f"{b.ratio_mse_raw_all.min():.3f}-{b.ratio_mse_raw_all.max():.3f}"
            row["benign_ratio_rep_min-max"] = f"{b.ratio_mse_rep_all.min():.3f}-{b.ratio_mse_rep_all.max():.3f}"
            c1 = f[(f.key == key) & (f["mode"] == mode) & (f.client == 1)]
            row["consensus_recall_inj"] = f"{c1.inpipeline_consensus_recall.min():.2f}-{c1.inpipeline_consensus_recall.max():.2f}"
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TB / "fl_client1_summary.csv", index=False)
    (TB / "frag_fl_client1.md").write_text(_md(df))
    u = pd.read_csv(MU / "update_attack_summary.csv", keep_default_na=False, na_values=[""])
    u = u[u.status == "COMPLETE"]
    rows = []
    for attack in ("signflip", "scaling", "inradius_bias"):
        for mode in ("fedavg", "fedprox_inv_loss"):
            row = {"attack": attack, "mode": mode}
            for net in ("raw", "rep"):
                for seed in (42, 1042):
                    b = u[(u.attack == attack) & (u["mode"] == mode) & (u.seed == seed) & (u.client.isin([1, 2]))]
                    row[f"benign_{net}_s{seed}"] = f"{b[f'damage_ratio_{net}_all'].mean():.2f}"
            a = u[(u.attack == attack) & (u["mode"] == mode) & (u.client == 3)]
            row["attacker_client3_raw"] = "/".join(f"{x:.2f}" for x in a.sort_values("seed").damage_ratio_raw_all)
            c1 = u[(u.attack == attack) & (u["mode"] == mode) & (u.client == 1)].sort_values("seed")
            row["w_att_raw(att/clean)"] = "/".join(f"{x:.4f}" for x in c1.attacker_weight_norm_mean_raw) + " vs " + "/".join(f"{x:.4f}" for x in c1.attacker_weight_norm_mean_clean_run_raw)
            row["w_att_rep(att/clean)"] = "/".join(f"{x:.4f}" for x in c1.attacker_weight_norm_mean_rep) + " vs " + "/".join(f"{x:.4f}" for x in c1.attacker_weight_norm_mean_clean_run_rep)
            row["norm_submitted/benign_median"] = "/".join(f"{a_:.2f}:{b_:.2f}" for a_, b_ in zip(c1.median_norm_submitted, c1.median_norm_benign))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TB / "update_attack_summary_compact.csv", index=False)
    (TB / "frag_update.md").write_text(_md(df))


def build_reports() -> None:
    """Substitute {{frag_*}} markers of reports/_templates/*.tmpl with the generated tables (tables/frag_*.md)."""
    tdir = RUN / "reports" / "_templates"
    for tmpl in sorted(tdir.glob("*.tmpl")):
        text = tmpl.read_text()
        for frag in TB.glob("frag_*.md"):
            text = text.replace("{{" + frag.stem + "}}", frag.read_text())
        left = [w for w in text.split("{{")[1:]]
        if left:
            raise SystemExit(f"unresolved markers in {tmpl.name}: {[x.split('}}')[0] for x in left]}")
        (RUN / "reports" / tmpl.stem).write_text(text)
        print("wrote", tmpl.stem)


if __name__ == "__main__":
    c = build_all_cells()
    fl_fragments()
    repair_knee_fragments()
    write_fragments()
    if (RUN / "reports" / "_templates").exists():
        build_reports()
    print(c.stage.value_counts().to_string())
    print(c.status.value_counts().to_string())
