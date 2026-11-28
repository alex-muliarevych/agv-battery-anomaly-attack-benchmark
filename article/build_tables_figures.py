"""Tables and figures of the anomaly and attack sections of the article (Sections 2.1, 2.7, 3.3-3.5).

Reads only the frozen outputs of the replication of Olena Pavliuk's pipeline (REPLICATION) and of the extended anomaly
and attack experiment (EXTENDED); nothing is re-run. Metrics follow the manuscript's
own definitions (Olena's notebook `_eval_detector_on_scenario`): precision = TP / max(1, TP + FP), recall =
TP / max(1, TP + FN), F1 = 2PR / (P + R), event F1 from event precision / recall. Neg-FPR is the analogue of her
negative-control window: the flag rate on the clean twin of the same window. Stream (%) is the share of the
clean 3 x 15 000-row series that the detector flags. Event-recall lift (event recall minus event recall on the
clean twin) is the added metric that corrects event recall for natural staircase alarms. All names come from naming.py.

Run:  python article/build_tables_figures.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from naming import (CATEGORY, COLOR, CROSS_CHECK, DETECTOR, FAMILY, POLICY, POLICY_COLOR,  # noqa: E402
                    SINGLE14)

REPO = Path(__file__).resolve().parents[1]
REPLICATION = REPO / "research_artifacts/olena-new-benchmark/change30-final-v2"
EXTENDED = REPO / "research_artifacts/olena-new-benchmark/change31-quantile-lvc"
OUT = Path(__file__).resolve().parent
GEN, FIG = OUT / "generated", OUT / "figures"
for d in (GEN, FIG):
    d.mkdir(exist_ok=True)


def _prf(tp, fp, fn):
    p = tp / np.maximum(1, tp + fp)
    r = tp / np.maximum(1, tp + fn)
    f = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    return p, r, f


def _event_f1(ep, er):
    ep, er = np.nan_to_num(ep), np.nan_to_num(er)
    return np.where(ep + er > 0, 2 * ep * er / np.where(ep + er > 0, ep + er, 1), 0.0)


def _metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["precision"], df["recall"], df["f1"] = _prf(df.tp.values, df.fp.values, df.fn.values)
    ep = df.n_pred_events_true / np.maximum(1, df.n_pred_events)
    er = df.n_events_hit / np.maximum(1, df.n_true_events)
    df["event_f1"] = _event_f1(ep.values, er.values)
    df["event_lift"] = (df.n_events_hit - df.n_events_hit_clean_twin) / np.maximum(1, df.n_true_events)
    df["neg_fpr"] = df.n_flag_untouched_clean_twin / np.maximum(1, df.n_untouched)
    return df


def _by_category(df: pd.DataFrame, cats, cols) -> pd.DataFrame:
    rows = []
    for cat in cats:
        g = df[df.key.isin(CATEGORY[cat])].groupby("method")[cols].mean()
        g["category"] = cat
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


COLS = ["precision", "recall", "f1", "event_f1", "event_lift", "neg_fpr"]
CATS4 = [c for c in CATEGORY if c != "Combined"]

# ---------------------------------------------------------------- test set: 8 detectors of the manuscript + ours
test = pd.read_csv(REPLICATION / "detection/test_detection.csv")
lvc = pd.read_csv(REPLICATION / "our_methods/lvc/lvc_detection_by_family.csv")
lvc = lvc[lvc["set"] == "test"]
test = pd.concat([test, lvc], ignore_index=True)
test = test[test.key.isin(SINGLE14)]
test["method"] = test.method.map(DETECTOR)
test = _metrics(test)

nat = pd.read_csv(REPLICATION / "detection/natural_fp_v2.csv")
nat = nat[(nat.scope == "all_w1_25") & (nat.client == 0)].set_index("method")["flags_per_1000_rows"]
stream = {DETECTOR[m]: v / 10.0 for m, v in nat.items()}
stream[CROSS_CHECK] = 0.0  # 0 flags on 3 x 15 000 clean rows (our_methods/lvc/natural_clean_summary.csv)

macro = test.groupby("method")[COLS].mean()
macro["stream_pct"] = pd.Series(stream)
macro = macro.sort_values("f1", ascending=False)
macro.to_csv(GEN / "attack_detection_test_macro.csv", float_format="%.4f")
by_cat = _by_category(test, CATS4, COLS)
by_cat.to_csv(GEN / "attack_detection_test_by_category.csv", index=False, float_format="%.4f")
per_family = test[["key", "method"] + COLS]
per_family.to_csv(GEN / "attack_detection_test_per_family.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- final confirmation set (fresh placements, 3 clients)
c31d = pd.read_csv(EXTENDED / "statistics/descriptive_detection.csv")
c31d = c31d[c31d.channel == "target"]
c31d["method"] = c31d.method.map(DETECTOR)
c31d = _metrics(c31d)
conf_cat = _by_category(c31d, list(CATEGORY), COLS)
conf_cat.to_csv(GEN / "attack_detection_confirm_by_category.csv", index=False, float_format="%.4f")
c31d[["key", "method"] + COLS].to_csv(GEN / "attack_detection_confirm_per_family.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- correction error (final confirmation set)
POL = ["RAW", "CONS", "QUANT", "LVCR", "C31", "VREC", "ORACLE"]
rep = pd.read_csv(EXTENDED / "statistics/descriptive_repair.csv")
rep = rep[rep.policy.isin(POL)]
rep_t = rep.pivot_table(index="key", columns="policy", values="mae_after")[POL]
rep_t.to_csv(GEN / "correction_mae.csv", float_format="%.4g")
clean = pd.read_csv(EXTENDED / "statistics/descriptive_clean_series.csv")
clean = clean[(clean.scope == "all_3x25") & clean.policy.isin(POL)].set_index("policy")[
    ["rows_changed_per_1000", "mae_vs_clean_all_rows"]].loc[POL]
clean.to_csv(GEN / "correction_clean_series.csv", float_format="%.4g")
volt = pd.read_csv(EXTENDED / "statistics/descriptive_voltage_controls_stage_a.csv")
volt = volt[volt.policy.isin(POL)].pivot_table(index="key", columns="policy",
                                               values="level_mae_on_vcorrupted_rows")[POL]
volt.to_csv(GEN / "correction_voltage_faults_level_mae.csv", float_format="%.4g")

# ---------------------------------------------------------------- figures (style of the manuscript's own plots)
plt.rcParams.update({"font.size": 10})

# Figure: macro point F1 and Neg-FPR over the 14 single anomaly types (test set)
sub = macro.sort_values("f1", ascending=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
y = np.arange(len(sub))
colors = [COLOR[m] for m in sub.index]
ax1.barh(y, sub.f1, color=colors, alpha=0.88)
ax1.set_yticks(y)
ax1.set_yticklabels(sub.index, fontsize=9)
for lab in ax1.get_yticklabels():
    if lab.get_text() == CROSS_CHECK:
        lab.set_color(COLOR[CROSS_CHECK])
ax1.set_xlabel("Mean Point-Level F1 over 14 Anomaly and Attack Types (Test Set)")
ax1.set_title("Detector Effectiveness under the Extended Benchmark")
ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
for yi, v, lift in zip(y, sub.f1, sub.event_lift):
    ax1.text(v + 0.005, yi, f"{v:.3f}  (event lift {lift:+.2f})", va="center", fontsize=8)
ax1.set_xlim(0, max(sub.f1) * 1.45)
ax2.barh(y, sub.neg_fpr, color=colors, alpha=0.72)
ax2.set_xlabel("Mean False Positive Rate on Clean Twin Windows (Lower = Better)")
ax2.set_title("Negative Control False Positive Rate (Neg-FPR)")
ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
for yi, v, sp in zip(y, sub.neg_fpr, sub.stream_pct):
    ax2.text(v + 0.002, yi, f"{v:.3f}  (stream {sp:.2f} %)", va="center", fontsize=8)
ax2.set_xlim(0, max(sub.neg_fpr) * 1.4)
plt.tight_layout()
fig.savefig(FIG / "attack_benchmark_f1_fpr.png", dpi=150)
plt.close(fig)

# Figure: per-type point F1 heat map (test set), types grouped by the categories of Section 2.1
order_m = list(macro.index)
fam_order = [f for c in CATS4 for f in CATEGORY[c]]
mat = per_family.pivot_table(index="method", columns="key", values="f1").loc[order_m, fam_order]
fig, ax = plt.subplots(figsize=(15, 5.4))
im = ax.imshow(mat.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(np.arange(len(fam_order)))
ax.set_xticklabels([FAMILY[k] for k in fam_order], rotation=30, ha="right", fontsize=9)
ax.set_yticks(np.arange(len(order_m)))
ax.set_yticklabels(order_m, fontsize=9)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else "black")
for lab in ax.get_yticklabels():
    if lab.get_text() == CROSS_CHECK:
        lab.set_color(COLOR[CROSS_CHECK])
x0 = 0
for c in CATS4:
    n = len(CATEGORY[c])
    ax.axvline(x0 - 0.5, color="black", linewidth=1.0)
    ax.text(x0 + n / 2 - 0.5, -0.8, c, ha="center", va="bottom", fontsize=9)
    x0 += n
ax.set_title("Point-Level F1 per Anomaly and Attack Type (Test Set, Clients 1 and 3, 10 Placements per Type)", pad=22)
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Point F1")
plt.tight_layout()
fig.savefig(FIG / "attack_family_f1_heatmap.png", dpi=150)
plt.close(fig)

# Figure: correction of a combined attack (final confirmation set, client 1, window 9)
def zoom_figure(z) -> None:
    wi = int(np.where(z["windows"] == 9)[0][0])
    x, clean_w = z["x"][wi], z["clean"][wi]
    qflag, lflag = z["q_score"][wi] > 0, z["lvc_flag"][wi].astype(bool)
    rows_i = np.arange(len(x))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7.2), sharex=True)
    ax1.plot(rows_i, x, color="steelblue", linewidth=1.3, label="Attacked signal (step ±5 + spikes ±8)")
    ax1.plot(rows_i, clean_w, color="black", linewidth=0.9, alpha=0.6, label="Clean reference")
    ax1.plot(rows_i, z["out__QUANT"][wi], color="seagreen", linestyle="--", linewidth=1.4,
             label=f"Corrected: {POLICY['QUANT']}")
    ax1.scatter(rows_i[qflag], x[qflag], color="crimson", zorder=5, s=22,
                label=f"Quantile Thresholding flags ({int(qflag.sum())})")
    ax1.set_ylabel("Battery Level")
    ax1.set_title(f"Combined attack (client 1, window 9): {POLICY['QUANT']}")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="lower left")
    ax2.plot(rows_i, x, color="steelblue", linewidth=1.3, label="Attacked signal")
    ax2.plot(rows_i, clean_w, color="black", linewidth=0.9, alpha=0.6, label="Clean reference")
    ax2.plot(rows_i, z["out__C31"][wi], color="#c0392b", linestyle="--", linewidth=1.6,
             label=f"Corrected: {POLICY['C31']}")
    ax2.fill_between(rows_i, 0, 1, where=lflag, transform=ax2.get_xaxis_transform(), color="#c0392b", alpha=0.10,
                     label=f"Voltage Cross-Check flags ({int(lflag.sum())} rows, voltage reconstruction)")
    ax2.scatter(rows_i[qflag & ~lflag], x[qflag & ~lflag], color="crimson", zorder=5, s=22,
                label=f"Quantile Thresholding flags outside them ({int((qflag & ~lflag).sum())}, interpolation repair)")
    ax2.set_ylabel("Battery Level")
    ax2.set_xlabel("Sample Index within the Window")
    ax2.set_title(f"Same window: {POLICY['C31']}")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    fig.savefig(FIG / "correction_zoom_combined_attack.png", dpi=150)
    plt.close(fig)


# The pointwise output holds battery-level values of the dataset, which this repository does not redistribute;
# README.md shows how to regenerate it. Without it the published figure is kept.
ZOOM = EXTENDED / "stage_a/pointwise/mixed_step_spike__confirm31__c1.npz"
if ZOOM.exists():
    zoom_figure(np.load(ZOOM))
else:
    print(f"kept the published correction_zoom_combined_attack.png: {ZOOM.relative_to(REPO)} is not regenerated")

# Figure: correction error per anomaly type and changes to clean data per policy
FAM_C = ["spike_a3", "spike_a8", "dropout_0", "step_p5", "offset_p2", "drift_p4", "mixed_step_spike",
         "mixed_drift_dropout"]
POL_F = ["RAW", "CONS", "QUANT", "LVCR", "C31", "VREC"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [3.2, 1]})
xx = np.arange(len(FAM_C))
w = 0.135
for k, pol in enumerate(POL_F):
    ax1.bar(xx + (k - 2.5) * w, rep_t.loc[FAM_C, pol].values, width=w, color=POLICY_COLOR[pol], label=POLICY[pol])
ax1.set_yscale("log")
ax1.set_xticks(xx)
ax1.set_xticklabels([FAMILY[f] for f in FAM_C], fontsize=9)
ax1.set_ylabel("Correction MAE on Corrupted Rows (Levels, Log Scale)")
ax1.set_title("Correction Error per Anomaly Type (Final Confirmation Set)")
ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
yy = np.arange(len(POL_F))
ax2.barh(yy, clean.loc[POL_F, "rows_changed_per_1000"].values, color=[POLICY_COLOR[p] for p in POL_F])
ax2.set_yticks(yy)
ax2.set_yticklabels([])
ax2.invert_yaxis()
for yi, v in zip(yy, clean.loc[POL_F, "rows_changed_per_1000"].values):
    ax2.text(v + 1.0, yi, f"{v:.1f}", va="center", fontsize=8.5)
ax2.set_xlim(0, clean.rows_changed_per_1000.max() * 1.25)
ax2.set_xlabel("Rows Changed per 1000 Clean Rows")
ax2.set_title("Changes to Clean Data")
ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
h, lab = ax1.get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
plt.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(FIG / "correction_error_by_type.png", dpi=150)
plt.close(fig)

# PNGs without an alpha channel: pdfLaTeX embeds RGB PNGs directly, RGBA ones must be re-encoded on every compile
from PIL import Image  # noqa: E402
for name in ("attack_benchmark_f1_fpr.png", "attack_family_f1_heatmap.png",
             "correction_zoom_combined_attack.png", "correction_error_by_type.png"):
    if not (FIG / name).exists():
        continue
    im = Image.open(FIG / name)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        bg.save(FIG / name)

# ---------------------------------------------------------------- numbers used verbatim in the text
num = {"macro_test": macro.round(4).to_dict(orient="index"), "clean_series": clean.round(4).to_dict(orient="index")}
(GEN / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
pd.set_option("display.width", 200)
print(macro.round(3).to_string())
print(by_cat.round(3).to_string())
print(conf_cat.round(3).to_string())
print(rep_t.round(3).to_string())
print(clean.round(3).to_string())
print(volt.round(3).to_string())
