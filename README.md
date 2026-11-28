# AGV battery anomaly and attack benchmark

Code, event registries and results behind the anomaly and attack analysis of the article
*Outlier Detection and Voltage-Based Data Recovery for Automated Guided Vehicle Battery Telemetry under Sensor
Faults and Cyberattacks* by Olena Pavliuk and Oleksandr Muliarevych (MDPI *Applied Sciences*, 2026). Every number,
table and figure of that analysis can be recomputed from this repository, and the whole chain can be rerun from the
public inputs in about two minutes on a laptop CPU.

## Authors and credits

- **Experiments, code and results in this repository:** Oleksandr Muliarevych.
- **Dataset and evaluated detection methods:** Olena Pavliuk. The telemetry of the three AGV sessions is published
  in [opavliuk1980/IEEE-BigData-2026](https://github.com/opavliuk1980/IEEE-BigData-2026) (folder `data`); her
  notebook `Anomaly&FL_Final_v2.ipynb` with the eight detectors (Quantile Thresholding, Median/MAD, AR, LVCC,
  Isolation Forest, Robust Dyn-Dur, NMS, Adaptive TDV), the interpolation repair and the federated LSTM pipeline is
  published in [opavliuk1980/Anomaly_select](https://github.com/opavliuk1980/Anomaly_select). Neither is copied
  here: `scripts/fetch_inputs.py` downloads both at fixed commits and checks their SHA-256.

## The experiments

All experiments use the same data, the three sessions of one AGV, and the same detection methods, those of Olena
Pavliuk's notebook. They were carried out in three steps; each step has a code package in `src/agv_fl_security/`
and a result folder in `results/`.

| Step | Code | Results | Content |
|---|---|---|---|
| 1. Injection | `injection` | `results/1-injection/` | Generator of the anomaly and attack types; the frozen development and test placements (16 types, clients 1 and 3) |
| 2. Detection | `detection` | `results/2-detection/` | Olena Pavliuk's notebook run unchanged; her eight detectors and the Voltage Cross-Check on 14 anomaly and attack types (test set); calibration and false alarms of the Voltage Cross-Check; predeclared comparison of Quantile Thresholding and the Voltage Cross-Check on the confirmation set |
| 3. Correction | `correction` | `results/3-correction/` | Final confirmation set (21 types, including two combined attacks and five voltage channel faults; clients 1–3), frozen before evaluation; detection and seven correction policies, including the Combined policy |

The other packages are support modules from earlier steps of the same project that these three import; for example,
`prior_benchmark` holds the injectors that the generator reuses. The step packages also contain parts whose outputs
the article does not use (a forecasting stage, model-update attacks, a screen of hybrid detectors that was rejected);
of those, only the summary statistics of the forecasting stage in `results/3-correction/statistics/` are included.
The protocols and records inside `results/` call the three steps Change 29, 30 and 31 (C29, C30, C31), with the run
identifiers `r1-20261122`, `c30-r1-20261124` and `c31-r1-20261124`.

| Method (article) | Implementation |
|---|---|
| Raw and modified detectors: Quantile Thresholding, Median/MAD, AR, Isolation Forest; Robust Dyn-Dur, Adaptive TDV, LVCC; NMS | Olena Pavliuk's notebook (`scripts/fetch_inputs.py` writes its code cell to `results/2-detection/native_notebook_snapshot/cell1_source.py`), executed unchanged by `detection/native_loader.py` |
| Interpolation repair | Olena Pavliuk's notebook, as above |
| Voltage Cross-Check | `detection/lvc.py` |
| Voltage reconstruction; Combined policy | `correction/routing.py` |

## Where each result of the article comes from

| Article | Evidence in this repository |
|---|---|
| Figure 1 (framework) | `article/figures/Fig1_framework.tex`, `.pdf` |
| Section 2.1.1: model of normal signal behaviour (correlation, staircase, residual) | `article/normal_model_stats.py` → `article/generated/normal_model_stats.csv` |
| Sections 2.1.1 and 3.4: level–voltage relation, calibration of the Voltage Cross-Check | `2-detection/our_methods/lvc/calibration.csv`, `.json` (slopes, intercepts, residual SD per leave-one-session-out fit) |
| Section 3.4: comparison declared before the confirmation set was evaluated | `2-detection/protocols/c1_freeze.md` (declaration), `hybrids/confirm/hypotheses_ab.json`, `hypothesis_a_lvc_vs_quant.csv`, `hypothesis_b_quant_vs_lvc.csv`, per type in `hybrids/confirm/detection_by_family.csv` |
| Section 3.4: no false alarm on 3 × 15,000 clean rows | `2-detection/our_methods/lvc/natural_clean_summary.csv`, `dataset/natural_flags_clean_series.csv` |
| Table 2 (correction policies) | `article/generated/tables/tab_correction_policies.tex` |
| Table 3 (anomaly and attack types) | `dataset/anomaly_types.csv`, `dataset/placement_sets.csv`, registries below |
| Table 6, Figure 3 (detection under the extended benchmark, test set) | `dataset/detection_test_set.csv`, `dataset/detection_test_set_summary.csv`; inputs `2-detection/detection/test_detection.csv`, `detection/natural_fp_v2.csv`, `our_methods/lvc/lvc_detection_by_family.csv` |
| Figure 4, Table A1 (per type and per category) | `article/generated/attack_detection_test_per_family.csv`, `dataset/detection_test_set_by_category.csv` |
| Table 7 (final confirmation set, point F1), Table A2 (all metrics) | `dataset/detection_final_confirmation_set*.csv`; input `3-correction/statistics/descriptive_detection.csv` |
| Section 3.5, exploratory: reconstruction from the median-filtered voltage | `3-correction/exploratory/voltage_filter/` (plan written before the run, results, validation); code `correction/explore_vfilter.py` |
| Figures 5 and 6, Table A3 (correction error, Combined policy) | `dataset/correction_*.csv`; inputs `3-correction/statistics/descriptive_repair.csv`, `descriptive_clean_series.csv`, `descriptive_voltage_controls_stage_a.csv`, per window in `stage_a/*.csv`, per scenario in `stage_a/_parts/` |

`dataset/README.md` describes the columns. The article figures are in `article/figures/`, the LaTeX tables in
`article/generated/tables/`.

## The injected anomalies and attacks

Each placement of an anomaly or attack is a *scenario*. Its registry entry (`synthetic_overlays/<scenario>/meta.json`)
holds the type, parameters, client, windows, random-number seed, affected rows and the SHA-256 of the overlay;
`attack_masks_eval_only/<scenario>.npz` holds the masks of the corrupted rows; `index.csv` lists all scenarios. The
overlaid series themselves contain the telemetry and are not published: `scripts/regenerate_overlays.py` rebuilds
them from the public dataset and checks every one against the frozen hashes.

The confirmatory evaluation was fixed before any result existed: `3-correction/protocols/` holds the
pre-registered protocol (`CHANGE31_PROTOCOL.md`), the frozen candidate and the frozen confirmation set with the
SHA-256 of every file that defines the computation. `correction/freeze_guard.py` refuses to evaluate if any of these
files differs. For this publication, author labels and local paths were removed from some frozen files and the hashes
recorded for them were updated; no computation, parameter or result changed, as the reproduction below shows.

## Reproduce

Python 3.12 or later:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
scripts/reproduce.sh
```

The script downloads the inputs, checks the frozen code, regenerates all 159 overlays of the four placement sets, runs
the notebook pipeline once (local training, seed 42) for the LSTM checkpoint, reruns the Voltage Cross-Check, the
predeclared comparison on the confirmation set and the correction policies on the final confirmation set, the post hoc
exploratory comparison with median-filtered voltage reconstruction, recomputes the statistics of the normal-behaviour
model, rebuilds the article tables, figures and dataset, and reports any published file that differs from the rebuilt
one. On the published state it reports none.

To recompute only the tables, figures and dataset from the published results, without downloading anything:

```sh
python article/build_tables_figures.py && python article/make_tables_tex.py && python article/export_dataset.py
```

## Names in the article and in the files

The tables, figures and `dataset/` use the names of the article. Result files and code keep the internal codes of
the runs; `article/naming.py` maps all of them.

| Article | Code and folder |
|---|---|
| Development set (windows 3, 8, 13, 18; clients 1 and 3) | `dev`; `1-injection/synthetic_overlays/*__dev__*` |
| Test set (windows 5, 10, 15, 20, 23; clients 1 and 3) | `test`; `1-injection/synthetic_overlays/*__test__*` |
| Confirmation set (windows 6, 11, 16, 21; clients 1 and 3) | `confirm`; registry `2-detection/sensor_attacks/overlays_confirm/`, results `2-detection/hybrids/confirm/` (the folder of the final candidates of that run) |
| Final confirmation set (windows 4, 9, 14, 19, 24; clients 1–3) | `confirm31`; registry `3-correction/overlays_confirm31/` |
| Anomaly and attack types (Table 3) | keys such as `spike_a3`, `step_p5`, `mixed_step_spike`, `volt_step_1150`; `article/naming.py` maps them to the labels of `dataset/anomaly_types.csv` |
| Voltage Cross-Check | `LVC` (`detection/lvc.py`) |
| Quantile Thresholding, LVCC as detectors of a correction policy | `QUANT`, `CONS` |
| Combined policy | `C31` (`correction/routing.py`) |
| Voltage Cross-Check → voltage reconstruction; voltage reconstruction of all rows | `LVCR`; `VREC` |
| No correction; oracle | `RAW`; `ORACLE` |
| Correction experiment on the final confirmation set | Stage A (`correction/stage_a.py`, results `3-correction/stage_a/`) |
| Statistics of the final confirmation set | Stage D (`correction/stage_d.py`, results `3-correction/statistics/`) |

## Limits

One vehicle in three sessions, synthetic anomalies, and an attacker that does not adapt to the detectors and does not
change the battery level and the battery voltage consistently. The confirmation sets are new placements in the same
sessions, not new data.

## License and citation

- Code: MIT (`LICENSE`).
- Result tables, event registries, protocols and figures: CC BY 4.0 (`LICENSE-DATA`).
- Olena Pavliuk's dataset and notebook are not part of this repository; their use is governed by her repositories.

Please cite the article and this repository (`CITATION.cff`).
