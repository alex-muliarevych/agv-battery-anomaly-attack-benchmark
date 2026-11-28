"""LaTeX tables (MDPI style) of the anomaly and attack sections, generated from generated/*.csv.

Run after build_tables_figures.py:  python article/make_tables_tex.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from naming import CATEGORY, CROSS_CHECK, FAMILY_TEX, POLICY_TEX, UNION

GEN = Path(__file__).resolve().parent / "generated"
TEX = GEN / "tables"
TEX.mkdir(exist_ok=True)
for old in TEX.glob("*.tex"):
    old.unlink()


def f(v, d=3):
    return "--" if pd.isna(v) else f"{v:.{d}f}"


def bold_if(s, cond):
    return f"\\textbf{{{s}}}" if cond else s


def float_open(caption, label, colspec, size="small", wide=False, pos="!htb"):
    """Tables of the main text float (here, top or bottom); those of the appendix use pos="H" so that they stay
    before the references."""
    pad = "\\setlength{\\tabcolsep}{4pt}\n" if size == "footnotesize" else ""
    s = f"\\begin{{table}}[{pos}]\n"
    if wide:
        s += "\\begin{adjustwidth}{-\\extralength}{0cm}\n"
    return (s + f"\\caption{{{caption}}}\\label{{{label}}}\n\\centering\n\\{size}\n{pad}"
            f"\\begin{{tabularx}}{{\\{'linewidth' if wide else 'textwidth'}}}{{{colspec}}}\n\\toprule\n")


def float_close(note="", wide=False):
    s = "\\bottomrule\n\\end{tabularx}\n"
    if note:
        s += f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}\n"
    if wide:
        s += "\\end{adjustwidth}\n"
    return s + "\\end{table}\n"


RAGGED = ">{\\raggedright\\arraybackslash}"
CATS4 = [c for c in CATEGORY if c != "Combined"]

# ------------------------------------------------------------------ Table: compared correction policies (Section 2.8)
POLICY_ROWS = [
    ("RAW", "--", "--", "Reference (damage left by the anomaly)"),
    ("CONS", "LVCC", "Interpolation repair", "Correction stage of the original pipeline"),
    ("QUANT", "Quantile Thresholding", "Interpolation repair",
     "Strongest detector of the controlled validation (Section~\\ref{subsec:detector_comparison})"),
    ("LVCR", CROSS_CHECK, "Voltage reconstruction", "Voltage Cross-Check alone"),
    ("C31", "Quantile Thresholding and " + CROSS_CHECK,
     "Quantile Thresholding flags: interpolation repair; " + CROSS_CHECK + " flags: voltage reconstruction",
     "Proposed combination"),
    ("VREC", "None (every row with a plausible voltage)", "Voltage reconstruction",
     "Same information without detection"),
    ("ORACLE", "True corrupted rows", "Interpolation repair", "Upper reference; uses the ground truth"),
]
s = float_open("Correction policies compared in Section~\\ref{subsec:combined_results}. Each policy consists of a detector "
               "and the correction applied to the rows it flags.", "tab:correction_policies",
               f"{RAGGED}p{{0.25\\textwidth}}{RAGGED}p{{0.2\\textwidth}}{RAGGED}X{RAGGED}p{{0.18\\textwidth}}",
               size="footnotesize")
s += "\\textbf{Policy} & \\textbf{Detector} & \\textbf{Correction of flagged rows} & \\textbf{Role}\\\\\n\\midrule\n"
for code, det, corr, role in POLICY_ROWS:
    s += f"{bold_if(POLICY_TEX[code], code == 'C31')} & {det} & {corr} & {role}\\\\\n"
s += float_close()
(TEX / "tab_correction_policies.tex").write_text(s)

# ------------------------------------------------------------------ Table: macro detection over 14 types (test set)
m = pd.read_csv(GEN / "attack_detection_test_macro.csv", index_col=0)
best = {"f1": m.f1.max(), "event_lift": m.event_lift.max(), "neg_fpr": m.neg_fpr.min(), "stream_pct": m.stream_pct.min()}
s = float_open("Detection performance under the extended benchmark (test set: clients 1 and 3; unweighted mean over the "
               "14 single anomaly and attack types of Table~\\ref{tab:attack_families}). Event lift is the event recall "
               "minus the event recall of the same detector on the clean twin window; Neg-FPR is the flag rate on the "
               "clean twin; Stream (\\%) is the share of the clean series flagged.",
               "tab:attack_macro", f"{RAGGED}p{{0.2\\textwidth}}CCCCCCC", size="footnotesize")
s += ("\\textbf{Method} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{Event F1} & "
      "\\textbf{Event lift} & \\textbf{Neg-FPR} & \\textbf{Stream (\\%)}\\\\\n\\midrule\n")
for name, r in m.iterrows():
    lab = f"{name}$^{{\\dagger}}$" if name == CROSS_CHECK else name
    s += (f"{lab} & {f(r.precision)} & {f(r.recall)} & {bold_if(f(r.f1), r.f1 == best['f1'])} & {f(r.event_f1)} & "
          f"{bold_if(f'{r.event_lift:+.3f}', r.event_lift == best['event_lift'])} & "
          f"{bold_if(f(r.neg_fpr), r.neg_fpr == best['neg_fpr'])} & "
          f"{bold_if(f(r.stream_pct, 2), r.stream_pct == best['stream_pct'])}\\\\\n")
s += float_close(f"$^{{\\dagger}}$ The {CROSS_CHECK} additionally reads the cell-voltage channel, which the other "
                 "detectors do not use (LVCC uses it only in its regime gate); its comparison with them is therefore not "
                 "like-for-like.")
(TEX / "tab_attack_macro.tex").write_text(s)

# ------------------------------------------------------------------ Table: by anomaly category (test set)
bt = pd.read_csv(GEN / "attack_detection_test_by_category.csv")
sel = ["Quantile Thresholding", "Median/MAD", "AR", "LVCC", "Isolation Forest", "Robust Dyn-Dur", CROSS_CHECK]
CAT_TEX = {"Short-term": "Short-term (spikes, dropouts)",
           "Long-term: level shift": "Long-term: level shift (step, offset, drift)",
           "Long-term: held value": "Long-term: held value (missing, stuck)",
           "Long-term: noise, oscillation, replay": "Long-term: noise, oscillation, replay",
           "Combined": "Combined (step + spike, drift + dropout)"}
s = float_open("Detector results per anomaly category (test set; unweighted mean over the types of each category, "
               "Table~\\ref{tab:attack_families}).", "tab:attack_by_type",
               f"{RAGGED}p{{0.17\\textwidth}}{RAGGED}p{{0.2\\textwidth}}CCCCC", size="footnotesize", pos="H")
s += ("\\textbf{Category} & \\textbf{Method} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & "
      "\\textbf{Event F1} & \\textbf{Event lift}\\\\\n\\midrule\n")
for c in CATS4:
    g = bt[bt.category == c].set_index("method").loc[sel]
    bf, bl = g.f1.max(), g.event_lift.max()
    for i, (name, r) in enumerate(g.iterrows()):
        first = f"\\multirow{{{len(sel)}}}{{=}}{{{CAT_TEX[c]}}}" if i == 0 else ""
        s += (f"{first} & {name} & {f(r.precision)} & {f(r.recall)} & {bold_if(f(r.f1), r.f1 == bf)} & "
              f"{f(r.event_f1)} & {bold_if(f'{r.event_lift:+.3f}', r.event_lift == bl)}\\\\\n")
    if c != CATS4[-1]:
        s += "\\midrule\n"
s += float_close()
(TEX / "tab_attack_by_type.tex").write_text(s)

# ------------------------------------------------------------------ Table: final confirmation set incl. combined
ct = pd.read_csv(GEN / "attack_detection_confirm_by_category.csv")
sel = ["Quantile Thresholding", "LVCC", CROSS_CHECK, UNION]
cats5 = list(CATEGORY)
s = float_open("Detection on the final confirmation set (fresh placements in windows 4, 9, 14, 19 and 24 of all three "
               "clients, frozen before evaluation), including the combined anomalies. The flag union flags a row when "
               "Quantile Thresholding or the Voltage Cross-Check flags it.", "tab:attack_confirm",
               f"{RAGGED}p{{0.17\\textwidth}}{RAGGED}p{{0.27\\textwidth}}CCCC", size="footnotesize", pos="H")
s += ("\\textbf{Category} & \\textbf{Method} & \\textbf{F1} & \\textbf{Event F1} & \\textbf{Event lift} & "
      "\\textbf{Neg-FPR}\\\\\n\\midrule\n")
for c in cats5:
    g = ct[ct.category == c].set_index("method").loc[sel]
    bf = g.f1.max()
    for i, (name, r) in enumerate(g.iterrows()):
        first = f"\\multirow{{{len(sel)}}}{{=}}{{{CAT_TEX[c]}}}" if i == 0 else ""
        label = "Flag union" if name == UNION else name  # defined in the caption; one line instead of three
        s += (f"{first} & {label} & {bold_if(f(r.f1), r.f1 == bf)} & {f(r.event_f1)} & {r.event_lift:+.3f} & "
              f"{f(r.neg_fpr)}\\\\\n")
    if c != cats5[-1]:
        s += "\\midrule\n"
s += float_close()
(TEX / "tab_attack_confirm.tex").write_text(s)

# ------------------------------------------------------------------ Table: final confirmation set, point F1 (main text)
HEAD = {"Quantile Thresholding": "Quantile Thresholding", "LVCC": "LVCC", CROSS_CHECK: CROSS_CHECK, UNION: "Flag union"}
s = float_open("Point F1 on the final confirmation set (fresh placements in windows 4, 9, 14, 19 and 24 of all three "
               "clients, frozen before evaluation; unweighted mean over the types of each category). The flag union "
               "flags a row when Quantile Thresholding or the Voltage Cross-Check flags it. Event F1, event lift and "
               "Neg-FPR are given in Table~\\ref{tab:attack_confirm}.", "tab:attack_confirm_f1",
               f"{RAGGED}p{{0.3\\textwidth}}CCCC", size="footnotesize")
s += "\\textbf{Category} & " + " & ".join(f"\\textbf{{{HEAD[m]}}}" for m in sel) + "\\\\\n\\midrule\n"
for c in cats5:
    g = ct[ct.category == c].set_index("method").loc[sel]
    s += CAT_TEX[c] + " & " + " & ".join(bold_if(f(v), v == g.f1.max()) for v in g.f1) + "\\\\\n"
s += float_close()
(TEX / "tab_attack_confirm_f1.tex").write_text(s)

# ------------------------------------------------------------------ Table: correction error (final confirmation set)
rp = pd.read_csv(GEN / "correction_mae.csv", index_col=0)
cl = pd.read_csv(GEN / "correction_clean_series.csv", index_col=0)
pols = ["RAW", "CONS", "QUANT", "LVCR", "C31", "VREC", "ORACLE"]
detector_based = ["CONS", "QUANT", "LVCR", "C31"]
groups = [(c, CATEGORY[c]) for c in CATEGORY] + [
    ("Voltage channel fault (battery level not attacked)",
     ["volt_5000", "volt_10000", "volt_step_1150", "volt_offset_460", "volt_drift_920"])]
s = float_open("Correction error: mean absolute error of the corrected battery level against the clean level on the "
               "corrupted rows (battery-level units; final confirmation set, 15 placements per type). For voltage "
               "channel faults, the error is measured on the rows with a corrupted voltage, where the battery level "
               "itself is correct. The last row gives the number of rows that each policy changes per 1000 rows of the "
               "clean series.", "tab:correction_mae",
               f"{RAGGED}p{{0.2\\linewidth}}" + "".join(f"{RAGGED}X" for _ in pols), size="footnotesize", wide=True,
               pos="H")
s += "\\textbf{Anomaly type} & " + " & ".join(f"\\textbf{{{POLICY_TEX[p]}}}" for p in pols) + "\\\\\n\\midrule\n"
for gname, keys in groups:
    s += f"\\multicolumn{{{len(pols) + 1}}}{{l}}{{\\textit{{{gname}}}}}\\\\\n"
    for k in keys:
        r = rp.loc[k, pols]
        bmin = r[detector_based].min()
        s += f"{FAMILY_TEX[k]} & " + " & ".join(
            bold_if(f(r[p], 2), p in detector_based and r[p] == bmin) for p in pols) + "\\\\\n"
    s += "\\midrule\n"
s += "Rows changed per 1000 clean rows & " + " & ".join(f(cl.loc[p, "rows_changed_per_1000"], 1) for p in pols) + "\\\\\n"
s += float_close("Bold: lowest error among the four detector-based policies. Voltage reconstruction of all rows uses no "
                 "detector, and the oracle uses the ground truth; both serve as references.", wide=True)
(TEX / "tab_correction_mae.tex").write_text(s)
print("written", sorted(p.name for p in TEX.iterdir()))
