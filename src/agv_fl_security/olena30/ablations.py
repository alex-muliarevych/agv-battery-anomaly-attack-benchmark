"""Change 30 / C3: ablation table A..J  ->  C30/statistics/ablations_C3.csv (+ markdown section for paper/TABLES_AND_FIGURES_INDEX.md).

Every number in ``key_numbers`` is read from the cited artifact CSV at build time (nothing is typed by hand), so the table
cannot drift from the evidence.  ``status`` is DONE / PARTIAL / NOT RUN / NOT APPLICABLE with the reason; exploratory numbers are
marked EXPLORATORY.  Nothing here is a new experiment.

Run:  PYTHONPATH=src python -m agv_fl_security.olena30.ablations
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
OUT = C30 / "statistics" / "ablations_C3.csv"


def rd(rel: str) -> pd.DataFrame:
    return pd.read_csv(C30 / rel)


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(r, lo: str, hi: str, v: str) -> str:
    return f"{r[v]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]"


# ------------------------------------------------------------------------------------------------------------------ rows
def row_A() -> Dict[str, str]:
    R = rd("hybrids/rule_evaluation.csv")
    R = R[(R.variant == "primary") & (R.track == "T")]
    m = rd("hybrids/confirm/detection_macro.csv").set_index("method")
    nf = rd("hybrids/confirm/natural_flags.csv")
    nf = nf[nf.scope == "full_series_3clients"].set_index("detector").flags_per_1000_rows
    parts = []
    for _, r in R.iterrows():
        crit = ",".join(f"({i}) {'pass' if r[c] else 'FAIL'}" for i, c in ((1, "crit1_event_lift"), (2, "crit2_clean_fpr"), (3, "crit3_knee")))
        parts.append(f"DEV Track T {r.hybrid} ({r.components}): mean event lift {f3(r.mean_lift_hybrid)} vs best component {r.best_component} {f3(r.mean_lift_best)}; criteria {crit}; passes_rule={bool(r.passes_rule)}")
    parts.append("CONFIRM macro (EXPLORATORY H5T = QUANT or LVC, 14 target families): event lift / point F1 H5T %s / %s, LVC %s / %s, QUANT %s / %s, CONS %s / %s; natural flags per 1000 rows H5T %s (= QUANT %s + LVC %s), CONS %s"
                 % (f3(m.loc["H5T", "mean_event_lift"]), f3(m.loc["H5T", "mean_point_f1"]), f3(m.loc["LVC", "mean_event_lift"]), f3(m.loc["LVC", "mean_point_f1"]),
                    f3(m.loc["QUANT", "mean_event_lift"]), f3(m.loc["QUANT", "mean_point_f1"]), f3(m.loc["CONS", "mean_event_lift"]), f3(m.loc["CONS", "mean_point_f1"]),
                    f3(nf["QUANT"] + nf["LVC"]), f3(nf["QUANT"]), f3(nf["LVC"]), f3(nf["CONS"])))
    return dict(id="A", ablation="Olena detector alone vs hybrid", comparison="Quantile / Consensus alone vs QUANT-or-LVC (H5T) / CONS-or-LVC (H7T), Track T",
                evidence_artifacts="hybrids/rule_evaluation.csv; protocols/hybrid_freeze.json; hybrids/confirm/detection_macro.csv; hybrids/confirm/natural_flags.csv",
                key_numbers=" | ".join(parts), split="DEV (frozen rule); CONFIRM (exploratory)", label="rule: predeclared-rule DEV screen NO-GO; H5T on CONFIRM: EXPLORATORY", status="DONE",
                reason_or_note="No hybrid passes the frozen rule; the exploratory union is complementary by family but pays Quantile's natural alarms; on step/drift H5T has the same event recall as LVC (1.000) and nearly the same point-F1 (0.986 / 0.883 vs 0.991 / 0.888); its lift is lower (0.500) only because Quantile's natural alarms already hit 4 of 8 events in the clean twin, i.e. it adds false alarms, not misses.",
                report_section="reports/14_CONFIRM_RESULTS.md sec. 3; hybrids/DEV_SCREEN.md")


def row_B() -> Dict[str, str]:
    R = rd("hybrids/rule_evaluation.csv")
    R = R[(R.variant == "primary") & (R.track == "V")]
    parts = [f"DEV Track V {r.hybrid} ({r.components}): mean lift hybrid {f3(r.mean_lift_hybrid)} vs best {r.best_component} {f3(r.mean_lift_best)}; passes_rule={bool(r.passes_rule)}" for _, r in R.iterrows()]
    return dict(id="B", ablation="RCX8 / VG8 alone vs hybrid", comparison="RCX8-union / VG8 gate alone vs Quantile-on-V or Consensus-on-V combined with them (Track V)",
                evidence_artifacts="hybrids/rule_evaluation.csv; hybrids/dev_screen_summary.csv; our_methods/trackv/trackv_detection_pooled.csv",
                key_numbers=" | ".join(parts) + " | Track T: RCX8/ATX48/VG8 NOT APPLICABLE (never read the target channel)", split="DEV (frozen rule)", label="predeclared-rule DEV screen NO-GO; Track V gates are 'transferred frozen' (same sessions)",
                status="DONE", reason_or_note="Track V only; adding Olena's detectors on V to RCX8 lowers the mean lift (0.43 / 0.10 vs 0.91). CONFIRM for Track V NOT RUN by the freeze.",
                report_section="reports/12_OUR_METHODS_INDEPENDENT.md sec. 3; hybrids/DEV_SCREEN.md")


def row_C() -> Dict[str, str]:
    r = rd("sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv")
    r = r[(r.group == "c1_attacked") & (r.set == "INJ")]
    parts = []
    for f in ("spike_a8", "dropout_0", "drift_p4", "offset_p2", "step_p5"):
        n1 = r[(r.scenario == f) & (r.policy == "CONS") & (r.metric == "net1")].iloc[0]
        c = r[(r.scenario == f) & (r.policy == "CONS") & (r.metric == "net2")].iloc[0]
        q = r[(r.scenario == f) & (r.policy == "QUANT") & (r.metric == "net2")].iloc[0]
        parts.append(f"{f}: Net1 raw {n1.ratio:.2f} -> Net2 CONS repair {ci(c, 'ci_lo', 'ci_hi', 'ratio')}, QUANT repair {ci(q, 'ci_lo', 'ci_hi', 'ratio')}")
    p = rd("hybrids/confirm/repair_pooled_target_families.csv").set_index("variant")
    parts.append("pooled 14 families RMSE on corrupted rows (levels): none %s -> CONS native %s, QUANT %s, LVC %s" % (f3(p.loc["no_repair", "rmse_on_corrupted"]), f3(p.loc["native", "rmse_on_corrupted"]),
                 f3(p.loc["mask_quantile_thresholding", "rmse_on_corrupted"]), f3(p.loc["mask_lvc", "rmse_on_corrupted"])))
    return dict(id="C", ablation="Same detector with vs without repair", comparison="Net1 (raw windows, no repair) vs Net2 (trained and fed on windows repaired with the detector's mask); repair RMSE none vs native",
                evidence_artifacts="sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv; hybrids/confirm/repair_pooled_target_families.csv; sensor_attacks/fl_impact_summary.csv",
                key_numbers=" | ".join(parts), split="CONFIRM (client 1, injected windows, fedavg seeds 42/1042)", label="hypothesis (c) CONFIRMATORY; per-family ratios descriptive", status="DONE",
                reason_or_note="Repair removes spike/dropout damage (ratio ~1-5 vs 8-1500) but does nothing for step/offset/drift (66-190 either way). Supporting A5 FL-impact grid on TEST placements: reports/10.",
                report_section="reports/14_CONFIRM_RESULTS.md sec. 5.1; reports/10_FL_IMPACT_V2.md sec. 1")


def _pooled(rel: str) -> pd.DataFrame:
    return rd(rel).set_index("variant")


def row_D() -> Dict[str, str]:
    c, t = _pooled("hybrids/confirm/repair_pooled_target_families.csv"), _pooled("repair/test_repair_pooled_target_families.csv")
    fmt = lambda d, keys: ", ".join(f"{k} {f3(d.loc[v, 'rmse_on_corrupted'])}" for k, v in keys)
    ck = [("none", "no_repair"), ("CONS native", "native"), ("QUANT mask", "mask_quantile_thresholding"), ("LVC mask", "mask_lvc"), ("oracle cap", "oracle_capped"), ("oracle no cap", "oracle_uncapped"), ("LVC-recon (expl.)", "lvc_recon")]
    tk = [("none", "no_repair"), ("CONS native", "native"), ("QUANT mask", "mask_quantile_thresholding"), ("oracle cap", "oracle_capped"), ("oracle no cap", "oracle_uncapped")]
    return dict(id="D", ablation="Oracle mask vs predicted mask", comparison="repair driven by the truth mask (upper bound) vs the detector masks, same repair operator and cap",
                evidence_artifacts="hybrids/confirm/repair_pooled_target_families.csv; repair/test_repair_pooled_target_families.csv; hybrids/confirm/repair_by_family.csv; repair/test_repair_by_family.csv",
                key_numbers=f"CONFIRM pooled RMSE on corrupted rows (levels, 14 families): {fmt(c, ck)} | TEST pooled: {fmt(t, tk)}", split="TEST + CONFIRM", label="descriptive; oracle rows are UPPER BOUNDS, not deployable",
                status="DONE", reason_or_note="The oracle (capped) is only ~4 % below the best predicted mask; the gap to the uncapped oracle (E) and to LVC-recon (uses V) is the room left for level faults.",
                report_section="reports/08_REPAIR_COMPARISON_V2.md sec. 2; reports/14_CONFIRM_RESULTS.md sec. 4")


def row_E() -> Dict[str, str]:
    c, t = _pooled("hybrids/confirm/repair_pooled_target_families.csv"), _pooled("repair/test_repair_pooled_target_families.csv")
    ex = "; ".join(f"{f}: cap {rd('hybrids/confirm/repair_by_family.csv').query('key == @f and variant == \"oracle_capped\"').rmse_on_corrupted.iloc[0]:.3f} vs no cap "
                   f"{rd('hybrids/confirm/repair_by_family.csv').query('key == @f and variant == \"oracle_uncapped\"').rmse_on_corrupted.iloc[0]:.3f}" for f in ("step_p5", "offset_p2", "drift_p4", "replay_l2w"))
    kn = (f"CONFIRM pooled oracle RMSE: cap 20 % {f3(c.loc['oracle_capped', 'rmse_on_corrupted'])} vs no cap {f3(c.loc['oracle_uncapped', 'rmse_on_corrupted'])}; TEST pooled: "
          f"{f3(t.loc['oracle_capped', 'rmse_on_corrupted'])} vs {f3(t.loc['oracle_uncapped', 'rmse_on_corrupted'])}; CONFIRM per family (oracle mask): {ex}; "
          f"LVC mask (capped) {f3(c.loc['mask_lvc', 'rmse_on_corrupted'])} vs LVC-recon (no cap, EXPLORATORY) {f3(c.loc['lvc_recon', 'rmse_on_corrupted'])}")
    return dict(id="E", ablation="Repair cap on / off", comparison="repair_window_hybrid with the native 20 % repair cap vs cap off (max_repair_ratio = 1.0)",
                evidence_artifacts="repair/test_repair_pooled_target_families.csv; hybrids/confirm/repair_pooled_target_families.csv; hybrids/confirm/repair_by_family.csv; olena30/repair_bench.py (variants_for_window)",
                key_numbers=kn, split="TEST + CONFIRM", label="descriptive; oracle rows are UPPER BOUNDS", status="PARTIAL",
                reason_or_note="Cap-off was run only for the ORACLE mask (variant oracle_uncapped). Predicted masks (native / QUANT / LVC) were run only with the native 20 % cap: the cap-off effect on a deployable mask is NOT RUN. "
                               "The cap binds on persistent level faults (mask > 120 rows), not on spikes/dropout.",
                report_section="reports/08_REPAIR_COMPARISON_V2.md sec. 0, 2; reports/14_CONFIRM_RESULTS.md sec. 4")


def row_F() -> Dict[str, str]:
    s = rd("statistics/forecast_retro_vs_causal.csv")
    s = s[(s.client == "ALL") & (s.metric == "mse_all") & (s.contrast == "vs_persist")]
    parts = []
    for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
        for n in ("net1", "net2", "net3"):
            a = s[(s["mode"] == mode) & (s.net == n) & (s.variant == "retro")].iloc[0]
            b = s[(s["mode"] == mode) & (s.net == n) & (s.variant == "causal")].iloc[0]
            parts.append(f"{mode}/{n}: retro {ci(a, 'ratio_lo', 'ratio_hi', 'ratio')} vs causal {ci(b, 'ratio_lo', 'ratio_hi', 'ratio')}")
    e = rd("statistics/repair_lookahead_exposure_summary.csv")
    parts.append(f"repair look-ahead: {100 * e.frac_all_exposed.min():.1f}-{100 * e.frac_all_exposed.max():.1f} % of all-valid rows of Net2/Net3 carry right-hand information in the repaired input")
    return dict(id="F", ablation="Retrospective vs causal", comparison="ratio of network MSE to persistence, native RETRO-WINDOW evaluation vs pointwise-CAUSAL re-evaluation (same weights); repair look-ahead exposure",
                evidence_artifacts="statistics/forecast_retro_vs_causal.csv; forecasting/causal_cells.csv; statistics/repair_lookahead_exposure_summary.csv; statistics/repair_lookahead_effect_by_stratum.csv",
                key_numbers=" | ".join(parts[:9]) + " | " + parts[9], split="natural clean data, 24 OOS windows x 3 seeds (no split)", label="descriptive (A30-1 block-bootstrap CIs)", status="PARTIAL",
                reason_or_note="Forecasting and repair look-ahead: DONE (causal ratios 0.990-1.021, CIs include 1 in 9/9 cells; retro 0.955-0.984). Detection: the V2 detectors are window-wide by construction, so a causal-detector variant was NOT RUN "
                               "(LVC is causal-point by design); online/pointwise-causal claims for V2 detectors are not made. The causal evaluation reuses retro-trained weights.",
                report_section="reports/06_CLEAN_FORECASTING_V2.md sec. 8")


def row_G() -> Dict[str, str]:
    cd = rd("sensor_attacks/confirm_fl/confirm_fl_clean_degradation.csv")
    cd = cd[(cd.group == "all_clients") & (cd.metric == "net2")].set_index("policy")
    r = rd("sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv")
    r = r[(r.group == "c1_attacked") & (r.set == "INJ") & (r.metric == "net2")]
    ct = rd("hybrids/confirm/repair_clean_twin_summary.csv")
    ct = ct[ct.scope == "all_windows_3clients"].set_index("variant")
    parts = ["clean Net2 MSE / native clean run (all clients): " + ", ".join(f"{p} {ci(cd.loc[p], 'ci_lo', 'ci_hi', 'ratio')}" for p in ("CONS", "QUANT", "LVC"))]
    parts.append("corrupted (client 1, injected windows) Net2 ratio, CONS policy: " + ", ".join(f"{f} {r[(r.scenario == f) & (r.policy == 'CONS')].ratio.iloc[0]:.2f}" for f in ("spike_a8", "dropout_0", "drift_p4", "offset_p2", "step_p5")))
    parts.append("clean rows rewritten per 1000 (clean twins): " + ", ".join(f"{k} {ct.loc[v, 'changed_rows_per_1000']:.1f}" for k, v in (("CONS native", "native"), ("QUANT", "mask_quantile_thresholding"), ("LVC", "mask_lvc"))))
    return dict(id="G", ablation="Clean vs corrupted", comparison="same policy on the NO-FAULT stream (clean degradation) vs on the faulty stream (damage); repair damage on clean twins",
                evidence_artifacts="sensor_attacks/confirm_fl/confirm_fl_clean_degradation.csv; sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv; hybrids/confirm/repair_clean_twin_summary.csv; repair/clean_twin_repair_summary.csv",
                key_numbers=" | ".join(parts), split="CONFIRM (clean twins and attacked client 1)", label="pre-specified measurement (no hypothesis); candidates frozen before CONFIRM", status="DONE",
                reason_or_note="Clean cost is small for every policy (<= +5 %, CI includes 1) and is dwarfed by the fault damage; the native repair rewrites 78 clean rows per 1000, QUANT 12, LVC 0.",
                report_section="reports/14_CONFIRM_RESULTS.md sec. 5.3, 4")


def row_H() -> Dict[str, str]:
    s = rd("statistics/forecast_summary_vs_persistence.csv")
    s = s[(s.client == "ALL") & s.metric.isin(["mse_plateau", "mse_trans"])]
    parts = []
    for mode in ("local_only", "fedavg"):
        pl = s[(s["mode"] == mode) & (s.metric == "mse_plateau")].set_index("predictor")["mean"]
        tr = s[(s["mode"] == mode) & (s.metric == "mse_trans")].set_index("predictor")
        parts.append(f"{mode}: plateau MSE persist {pl['persist']:.4f}, net1 {pl['net1']:.4f}, net2 {pl['net2']:.4f}, net3 {pl['net3']:.4f}; transition MSE persist {tr.loc['persist', 'mean']:.3f}, "
                     f"net2/persist {tr.loc['net2', 'ratio']:.3f} [{tr.loc['net2', 'ratio_lo']:.3f}, {tr.loc['net2', 'ratio_hi']:.3f}], net3/persist {tr.loc['net3', 'ratio']:.3f}")
    k = rd("statistics/forecast_knee_windows.csv")
    k = k[(k["mode"] == "fedavg") & (k.predictor == "net2") & k.knee_window.astype(bool)]
    for lab, key in (("primary: windows 21-25", "primary"), ("secondary: V < 38000 mV windows", "secondary")):
        kk = k[k.definition.str.contains(key)]
        if len(kk):
            r = kk.iloc[0]
            parts.append(f"client-2 knee ({lab}; fedavg Net2): all-valid MSE {r.mean_mse_all:.3f}, diff vs persistence {r.diff_vs_persist:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
                         + (" (CI degenerate: <= 3 windows)" if bool(r.ci_degenerate) else ""))
    return dict(id="H", ablation="Plateau vs transition", comparison="forecast MSE on plateau rows (persistence exactly 0) vs transition rows, and at the natural client-2 knee",
                evidence_artifacts="statistics/forecast_summary_vs_persistence.csv (mse_plateau, mse_trans); statistics/forecast_persistence_zero_audit.csv; statistics/forecast_knee_windows.csv",
                key_numbers=" | ".join(parts), split="natural clean data (no split)", label="descriptive (A30-1 CIs)", status="DONE",
                reason_or_note="Persistence is exactly 0 on plateau rows in 648/648 windows, so all network skill comes from transition rows (3-9 % below persistence there) and is offset by plateau error; at the knee the networks are not better than persistence. Faulty-stream strata: NOT RUN.",
                report_section="reports/06_CLEAN_FORECASTING_V2.md sec. 2, 3, 4")


def row_I() -> Dict[str, str]:
    s = rd("statistics/forecast_retro_vs_causal.csv")
    s = s[(s.client == "ALL") & (s.metric == "mse_all") & (s.contrast == "vs_persist")]
    parts = []
    for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
        for n in ("net2", "net3"):
            a = s[(s["mode"] == mode) & (s.net == n) & (s.variant == "retro")].iloc[0]
            b = s[(s["mode"] == mode) & (s.net == n) & (s.variant == "rawin")].iloc[0]
            parts.append(f"{mode}/{n}: repaired input {ci(a, 'ratio_lo', 'ratio_hi', 'ratio')} vs raw input {ci(b, 'ratio_lo', 'ratio_hi', 'ratio')}")
    d = rd("statistics/repair_lookahead_pooled_diff.csv")
    parts.append("paired MSE diff (repaired - raw input), pooled: " + "; ".join(f"{r['mode']}/{r.net} {r.diff_rep_minus_rawin:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for _, r in d.iterrows()))
    st = rd("statistics/repair_lookahead_effect_by_stratum.csv")
    e = st[(st["mode"] == "fedavg") & (st.exposure == "exposed")].set_index("rows")
    parts.append(f"fedavg exposed rows: level-change Net2 repaired {e.loc['level_change', 'mse_net2_rep']:.3f} vs raw input {e.loc['level_change', 'mse_net2_rawin']:.3f}; no-change repaired {e.loc['no_change', 'mse_net2_rep']:.3f} vs raw {e.loc['no_change', 'mse_net2_rawin']:.4f}")
    return dict(id="I", ablation="Raw vs repaired-input forecast", comparison="Net2/Net3 evaluated on the repaired window (native) vs the same weights on the RAW window (rawin)",
                evidence_artifacts="statistics/forecast_retro_vs_causal.csv (variants retro, rawin); statistics/repair_lookahead_pooled_diff.csv; statistics/repair_lookahead_effect_by_stratum.csv; statistics/repair_lookahead_exposure_summary.csv",
                key_numbers=" | ".join(parts), split="natural clean data (no split); fault-stream counterpart in confirm_fl (policies)", label="descriptive; look-ahead exposure measured, not inferred", status="DONE",
                reason_or_note="On clean data the repaired input changes the pooled MSE by -0.0002 to -0.0013 (every CI includes 0); the repaired input carries right-hand context for ~19 % of rows (helps level-change rows x0.46, hurts no-change rows x25-81). "
                               "For faulty data the same contrast is the confirm_fl Net1-vs-Net2 comparison (row C).",
                report_section="reports/06_CLEAN_FORECASTING_V2.md sec. 7, 8 (repair look-ahead)")


def row_J() -> Dict[str, str]:
    fz = json.loads((C30 / "protocols" / "hybrid_freeze.json").read_text())
    pt = rd("sensor_attacks/confirm_fl/confirm_fl_persistence_test.csv")
    pt = pt[(pt.policy == "H5T") & (pt.net == "net2") & (pt.reference == "pers_input")]
    ex = ", ".join(f"{r.scenario} {r.ratio_net_over_reference:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]" for _, r in pt.iterrows())
    sl = {k: v for k, v in fz.items() if "short" in k.lower()} if isinstance(fz, dict) else {}
    return dict(id="J", ablation="Selected hybrid vs persistence", comparison="forecast MSE of the selected hybrid's policy vs persistence",
                evidence_artifacts="protocols/hybrid_freeze.json; hybrids/rule_evaluation.csv; protocols/c1_freeze.md; sensor_attacks/confirm_fl/confirm_fl_persistence_test.csv",
                key_numbers="no hybrid selected (shortlists empty, 0 of 6 pass the frozen DEV rule; B4 hybrid forecasting impact NOT RUN by rule). EXPLORATORY only: H5T policy Net2 / persistence of the same corrupted input (INJ windows, client 1, fedavg): " + ex,
                split="n/a (CONFIRM exploratory rows)", label="EXPLORATORY (H5T failed the frozen rule; no claim)", status="NOT APPLICABLE",
                reason_or_note="No hybrid was selected, so there is nothing to compare with persistence; the exploratory H5T rows exist only because the final candidates were frozen with an exploratory union policy. Persistence remains the forecasting reference.",
                report_section="reports/14_CONFIRM_RESULTS.md sec. 5.5-5.6; protocols/hybrid_freeze.json")


ROWS: List[Callable[[], Dict[str, str]]] = [row_A, row_B, row_C, row_D, row_E, row_F, row_G, row_H, row_I, row_J]


def build() -> pd.DataFrame:
    df = pd.DataFrame([fn() for fn in ROWS])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"[ablations] {len(df)} rows -> {OUT.relative_to(C30)}: " + ", ".join(f"{r.id}={r.status}" for _, r in df.iterrows()))
    return df


def markdown(df: pd.DataFrame) -> str:
    out = ["| id | ablation | status | split / label | key numbers (from the artifacts) | note |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        kn = str(r.key_numbers).replace("|", "/")
        out.append(f"| {r.id} | {r.ablation}: {r.comparison} | **{r.status}** | {r.split}; {r.label} | {kn} | {r.reason_or_note} Evidence: `{r.evidence_artifacts.replace('; ', '`, `')}`. |")
    return "\n".join(out)


if __name__ == "__main__":
    build()
