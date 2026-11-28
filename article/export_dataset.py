"""Export the result dataset of the anomaly and attack analysis (folder ../dataset) with human-readable names.

Sources: the frozen outputs of the replication of Olena Pavliuk's pipeline (REPLICATION) and of the extended anomaly
and attack experiment (EXTENDED). The dataset holds counts and metrics only; the raw AGV telemetry is not included.

Run after build_tables_figures.py:  python article/export_dataset.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from naming import CATEGORY, CROSS_CHECK, DETECTOR, FAMILY, POLICY

REPO = Path(__file__).resolve().parents[1]
REPLICATION = REPO / "research_artifacts/olena-new-benchmark/change30-final-v2"
EXTENDED = REPO / "research_artifacts/olena-new-benchmark/change31-quantile-lvc"
OUT = REPO / "dataset"
OUT.mkdir(exist_ok=True)

CAT_OF = {k: c for c, ks in CATEGORY.items() for k in ks}
CAT_OF.update({k: "Voltage channel fault" for k in FAMILY if k.startswith("volt_")})
COUNTS = {"n_eff": "corrupted_rows", "tp": "true_positive_rows", "fp": "false_positive_rows",
          "fn": "false_negative_rows", "tn": "true_negative_rows", "n_true_events": "events",
          "n_events_hit": "events_detected", "n_events_hit_clean_twin": "events_hit_on_clean_twin",
          "n_pred_events": "flagged_runs", "n_pred_events_true": "flagged_runs_touching_an_event",
          "n_untouched": "unchanged_rows", "n_flag_untouched_clean_twin": "unchanged_rows_flagged_on_clean_twin",
          "n_windows": "windows"}


def with_metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    tp, fp, fn = d.true_positive_rows, d.false_positive_rows, d.false_negative_rows
    d["precision"] = tp / np.maximum(1, tp + fp)
    d["recall"] = tp / np.maximum(1, tp + fn)
    s = d.precision + d.recall
    d["f1"] = np.where(s > 0, 2 * d.precision * d.recall / s.where(s > 0, 1), 0.0)
    ep = d.flagged_runs_touching_an_event / np.maximum(1, d.flagged_runs)
    er = d.events_detected / np.maximum(1, d.events)
    s = ep + er
    d["event_f1"] = np.where(s > 0, 2 * ep * er / s.where(s > 0, 1), 0.0)
    d["event_recall_lift"] = (d.events_detected - d.events_hit_on_clean_twin) / np.maximum(1, d.events)
    d["neg_fpr"] = d.unchanged_rows_flagged_on_clean_twin / np.maximum(1, d.unchanged_rows)
    return d


def detection(df: pd.DataFrame) -> pd.DataFrame:
    keep = df.key.isin(CAT_OF) & ~df.key.str.startswith("volt_") & df.method.isin(DETECTOR)
    if "channel" in df:
        keep &= df.channel.isna() | (df.channel == "target")  # battery-level rows only, as in the paper
    d = df[keep].copy()
    d["anomaly_type"], d["category"] = d.key.map(FAMILY), d.key.map(CAT_OF)
    d["method"] = d.method.map(DETECTOR)
    d = d.rename(columns=COUNTS)[["anomaly_type", "category", "method"] + list(COUNTS.values())]
    return with_metrics(d)


def summary(d: pd.DataFrame, by) -> pd.DataFrame:
    cols = ["precision", "recall", "f1", "event_f1", "event_recall_lift", "neg_fpr"]
    return d.groupby(by, sort=False)[cols].mean().reset_index()


# ---------------------------------------------------------------- types and placements
rows = []
DEF = {
    "spike_a3": "Six isolated spikes of +/-3 levels per window, random sign, minimum gap 20 samples",
    "spike_a8": "Six isolated spikes of +/-8 levels per window, random sign, minimum gap 20 samples",
    "dropout_0": "Three runs of 3-10 samples set to zero",
    "step_p5": "Jump of +/-5 levels from a random onset in [60, 300) to the end of the window",
    "offset_p2": "Offset of +2 levels for 300 samples",
    "drift_p4": "Linear ramp from 0 to +4 levels over the whole window",
    "missing_30": "Block of 30 missing samples, then the forward filling of the pipeline",
    "missing_120": "Block of 120 missing samples, then the forward filling of the pipeline",
    "stuck_60": "Value at the block start held for 60 samples",
    "stuck_300": "Value at the block start held for 300 samples",
    "noise_sd1": "Gaussian noise with standard deviation 1 level on a 200-sample block",
    "noise_sd2": "Gaussian noise with standard deviation 2 levels on a 200-sample block",
    "osc_a2p20": "Sinusoid with amplitude 2 levels and period 20 samples on a 300-sample block",
    "replay_l2w": "300-sample segment replaced by the same client's signal recorded 1200 samples earlier",
    "mixed_step_spike": "Step of +/-5 levels followed by spikes of +/-8 levels",
    "mixed_drift_dropout": "Drift from 0 to +4 levels followed by zero dropouts",
    "volt_5000": "Six isolated voltage spikes of +/-5000 mV per window; battery level untouched",
    "volt_10000": "Six isolated voltage spikes of +/-10000 mV per window; battery level untouched",
    "volt_step_1150": "Voltage step of +/-1150 mV (about 5 levels); battery level untouched",
    "volt_offset_460": "Voltage offset of +460 mV (about 2 levels) for 300 samples; battery level untouched",
    "volt_drift_920": "Voltage ramp from 0 to +/-920 mV (about 4 levels); battery level untouched",
}
ATTACK = {"offset_p2", "drift_p4", "osc_a2p20", "replay_l2w", "mixed_step_spike", "mixed_drift_dropout"}
IN_TEST = set(CATEGORY) - {"Combined"}
for k, name in FAMILY.items():
    rows.append({"anomaly_type": name, "category": CAT_OF[k],
                 "typical_origin": "Attack" if k in ATTACK else "Sensor fault or attack",
                 "definition": DEF[k],
                 "in_test_set": CAT_OF[k] in IN_TEST or k in {"volt_5000", "volt_10000"},
                 "in_final_confirmation_set": True})
pd.DataFrame(rows).to_csv(OUT / "anomaly_types.csv", index=False)
pd.DataFrame([
    {"set": "Development", "clients": "1, 3", "windows": "3, 8, 13, 18", "use": "All design decisions"},
    {"set": "Test", "clients": "1, 3", "windows": "5, 10, 15, 20, 23", "use": "Detection results of the paper"},
    {"set": "Confirmation", "clients": "1, 3", "windows": "6, 11, 16, 21",
     "use": "Predeclared comparison of the two detectors"},
    {"set": "Final confirmation", "clients": "1, 2, 3", "windows": "4, 9, 14, 19, 24",
     "use": "Detection and correction results of the paper; frozen before evaluation"},
]).to_csv(OUT / "placement_sets.csv", index=False)

# ---------------------------------------------------------------- detection, test set
t = pd.read_csv(REPLICATION / "detection/test_detection.csv")
v = pd.read_csv(REPLICATION / "our_methods/lvc/lvc_detection_by_family.csv")
t = pd.concat([t, v[v["set"] == "test"]], ignore_index=True)
det_test = detection(t)
det_test.to_csv(OUT / "detection_test_set.csv", index=False, float_format="%.4f")
nat = pd.read_csv(REPLICATION / "detection/natural_fp_v2.csv")
nat = nat[(nat.scope == "all_w1_25") & (nat.client == 0)]
nat = pd.DataFrame({"method": nat.method.map(DETECTOR), "rows": nat.n_rows, "flagged_rows": nat.n_flags})
nat = pd.concat([nat, pd.DataFrame([{"method": CROSS_CHECK, "rows": 45000, "flagged_rows": 0}])], ignore_index=True)
nat["stream_pct"] = 100 * nat["flagged_rows"] / nat["rows"]
nat.to_csv(OUT / "natural_flags_clean_series.csv", index=False, float_format="%.3f")
s = summary(det_test, ["method"]).merge(nat[["method", "stream_pct"]], on="method").sort_values("f1", ascending=False)
s.to_csv(OUT / "detection_test_set_summary.csv", index=False, float_format="%.4f")
summary(det_test, ["category", "method"]).to_csv(OUT / "detection_test_set_by_category.csv", index=False,
                                                 float_format="%.4f")

# ---------------------------------------------------------------- detection, final confirmation set
c = pd.read_csv(EXTENDED / "statistics/descriptive_detection.csv")
det_conf = detection(c[c.channel == "target"])
det_conf.to_csv(OUT / "detection_final_confirmation_set.csv", index=False, float_format="%.4f")
summary(det_conf, ["category", "method"]).to_csv(OUT / "detection_final_confirmation_set_by_category.csv",
                                                 index=False, float_format="%.4f")

# ---------------------------------------------------------------- correction, final confirmation set
POL = ["RAW", "CONS", "QUANT", "LVCR", "C31", "VREC", "ORACLE"]
rep = pd.read_csv(EXTENDED / "statistics/descriptive_repair.csv")
rep = rep[rep.policy.isin(POL) & rep.key.isin(CAT_OF) & ~rep.key.str.startswith("volt_")]
corr = pd.DataFrame({"anomaly_type": rep.key.map(FAMILY), "category": rep.key.map(CAT_OF),
                     "policy": rep.policy.map(POLICY), "corrupted_rows": rep.n_on_corrupted,
                     "mae_before_correction": rep.sae_before_on_corrupted / rep.n_on_corrupted,
                     "mae_after_correction": rep.sae_on_corrupted / rep.n_on_corrupted,
                     "rows_changed": rep.n_changed, "rows_changed_outside_corruption": rep.n_changed_but_uncorrupted})
corr.to_csv(OUT / "correction_final_confirmation_set.csv", index=False, float_format="%.4f")
cl = pd.read_csv(EXTENDED / "statistics/descriptive_clean_series.csv")
cl = cl[(cl.scope == "all_3x25") & cl.policy.isin(POL)]
pd.DataFrame({"policy": cl.policy.map(POLICY), "rows": cl.n_rows, "rows_changed": cl.n_changed,
              "rows_changed_per_1000": cl.rows_changed_per_1000,
              "mae_against_recorded_level": cl.mae_vs_clean_all_rows}).to_csv(
    OUT / "correction_clean_series.csv", index=False, float_format="%.4f")
vf = pd.read_csv(EXTENDED / "statistics/descriptive_voltage_controls_stage_a.csv")
vf = vf[vf.policy.isin(POL)]
pd.DataFrame({"anomaly_type": vf.key.map(FAMILY), "policy": vf.policy.map(POLICY),
              "rows_with_corrupted_voltage": vf.n_v_corrupted_rows,
              "level_mae_on_those_rows": vf.level_mae_on_vcorrupted_rows}).to_csv(
    OUT / "correction_voltage_channel_faults.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- checks against the tables of the paper, manifest
gen = Path(__file__).resolve().parent / "generated"
m = pd.read_csv(gen / "attack_detection_test_macro.csv", index_col=0)
assert np.allclose(s.set_index("method").loc[m.index, "f1"], m.f1, atol=1e-4)
mae = pd.read_csv(gen / "correction_mae.csv", index_col=0)
chk = corr.pivot_table(index="anomaly_type", columns="policy", values="mae_after_correction")
assert np.isclose(chk.loc[FAMILY["step_p5"], POLICY["C31"]], mae.loc["step_p5", "C31"], atol=1e-3)
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(OUT.glob("*.csv"))]
(OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
