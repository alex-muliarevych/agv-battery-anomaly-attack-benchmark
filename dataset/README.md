# Result dataset: anomaly and attack analysis of AGV battery telemetry

This folder holds the results behind the anomaly and attack sections of the article by Olena Pavliuk and
Oleksandr Muliarevych on anomaly detection and data recovery for federated battery monitoring in AGV fleets. Every
number in those sections (Tables 3, 6 and 7, Tables A1–A3 of the appendix, Figures 3–6) can be recomputed from these files.

The results come from two experiments on the same data and pipeline:

- **Replication of Olena Pavliuk's pipeline.** Her published notebook (`Anomaly&FL_Final_v2`) was run unchanged, and
  her eight detectors were then scored on 14 additional anomaly and attack types (the *test set*).
- **Extended anomaly and attack experiment.** Fresh placements of the anomaly types, two combined attacks and
  voltage channel faults (the *final confirmation set*), the Voltage Cross-Check and seven correction policies,
  including the Combined policy.

The raw telemetry of the AGV is not included; it is published by Olena Pavliuk (see the repository README). The
files contain counts and metrics only. They are produced by `article/export_dataset.py`.

License: CC BY 4.0 (`../LICENSE-DATA`). Citation: `../CITATION.cff`.

## Files

| File | Content |
|---|---|
| `anomaly_types.csv` | The 21 anomaly and attack types: category, typical origin, definition, and the sets they were placed in |
| `placement_sets.csv` | Clients and windows of the development, test, confirmation and final confirmation sets |
| `detection_test_set.csv` | Detection counts and metrics per anomaly type and method (test set; 8 detectors of the paper and the Voltage Cross-Check) |
| `detection_test_set_summary.csv` | Mean over the 14 single anomaly types per method, with the stream ratio (paper: detection summary table) |
| `detection_test_set_by_category.csv` | Mean per anomaly category and method (paper: per-category table) |
| `natural_flags_clean_series.csv` | Flags each detector raises on the clean series (3 × 15,000 rows), i.e., the stream ratio |
| `detection_final_confirmation_set.csv` | Detection counts and metrics on the final confirmation set (Quantile Thresholding, LVCC, Voltage Cross-Check, flag union) |
| `detection_final_confirmation_set_by_category.csv` | Mean per category on the final confirmation set (paper: confirmation table) |
| `correction_final_confirmation_set.csv` | Correction error of the seven policies per anomaly type (paper: correction table and figure) |
| `correction_clean_series.csv` | Rows each policy changes on the clean series |
| `correction_voltage_channel_faults.csv` | Battery-level error each policy introduces when only the voltage is corrupted |
| `SHA256SUMS` | Checksums of the CSV files |

## Names

Method and policy names are the ones used in the paper.

- **Detectors from Olena's study:** Quantile Thresholding, Median/MAD, AR, LVCC (Local-Volatility Corridor
  Consensus), Isolation Forest, Robust Dyn-Dur, NMS, Adaptive TDV.
- **Voltage Cross-Check:** flags a row when the battery level disagrees by more than one level with the level implied
  by the cell voltage (median of the last 15 residuals; line calibrated on the other two sessions).
- **Flag union:** a row is flagged when Quantile Thresholding or the Voltage Cross-Check flags it.
- **Correction policies** are named "detector → correction". *Interpolation repair* is the correction stage of the
  pipeline (linear bridging between unflagged samples, blended with the LSTM forecast on longer gaps, at most 20% of
  a window). *Voltage reconstruction* replaces the level by the rounded level implied by the voltage. The
  **Combined** policy sends Quantile Thresholding flags to the interpolation repair and Voltage Cross-Check flags to
  the voltage reconstruction. *Voltage reconstruction of all rows* uses no detector, and the *oracle* repairs the
  true corrupted rows; both are references.

## Columns

Detection files (one row per anomaly type and method; counts are summed over the placements):

| Column | Meaning |
|---|---|
| `corrupted_rows` | Rows whose value changed after rounding, clipping and forward filling (the ground truth) |
| `true_positive_rows`, `false_positive_rows`, `false_negative_rows`, `true_negative_rows` | Row-level confusion counts |
| `events`, `events_detected` | Runs of corrupted rows, and those with a flag inside or up to two samples after them |
| `events_hit_on_clean_twin` | Events that the same detector "hits" on the same window without injection (natural alarms) |
| `flagged_runs`, `flagged_runs_touching_an_event` | Runs of flags, and those that touch an event |
| `unchanged_rows`, `unchanged_rows_flagged_on_clean_twin` | Rows the injection left unchanged, and those flagged on the clean twin |
| `precision`, `recall`, `f1` | Row-level metrics: precision = TP / max(1, TP + FP), recall = TP / max(1, TP + FN) |
| `event_f1` | F1 of event recall and the share of flagged runs that touch an event |
| `event_recall_lift` | Event recall minus the event recall on the clean twin |
| `neg_fpr` | Share of unchanged rows flagged on the clean twin |
| `stream_pct` | Share of the clean series (3 × 15,000 rows) flagged, in % |

Correction files:

| Column | Meaning |
|---|---|
| `mae_before_correction`, `mae_after_correction` | Mean absolute error against the clean level on the corrupted rows, in battery levels |
| `rows_changed`, `rows_changed_outside_corruption` | Rows the policy changed, and those that were not corrupted |
| `rows_changed_per_1000` | Rows changed per 1000 rows of the clean series |
| `level_mae_on_those_rows` | Battery-level error on the rows with a corrupted voltage, where the true level is unchanged |

## Data and placements

One AGV recorded three operating sessions; each session is one client. Per session, the first 1000 rows are
dropped and the next 15,000 rows (25 windows of 600 samples, about ten minutes each) are analysed. Anomalies are
placed in rows 40–559 of a window, on the battery level (or on the voltage for voltage channel faults), rounded to
integers and clipped to 0–100. The development set was used for all design decisions; the final confirmation set
was generated with a fresh random seed and frozen before any method was evaluated on it.

Limits: one vehicle, synthetic anomalies, and an attacker that does not adapt to the detectors or change the battery
level and the voltage consistently. The confirmation sets are new placements in the same sessions, not new data.
