# AGV battery anomaly and attack benchmark

Code, event registries and results behind the anomaly and attack analysis of the article
*Adaptive Consensus-Based Outlier Detection and Data Recovery for Federated Battery Monitoring in AGV Fleets under
Four Attack Scenarios* by Olena Pavliuk and Oleksandr Muliarevych (MDPI *Applied Sciences*, 2026). Every number,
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

| Run | Folder | Content |
|---|---|---|
| `r1-20261122` | `research_artifacts/olena-new-benchmark/r1-20261122/` | Generator of the anomaly and attack types and the frozen development and test placements (16 types, clients 1 and 3) |
| `c30-r1-20261124` | `research_artifacts/olena-new-benchmark/change30-final-v2/` | Olena Pavliuk's notebook run unchanged; her eight detectors and the Voltage Cross-Check scored on 14 anomaly and attack types (test set); calibration and false alarms of the Voltage Cross-Check; predeclared comparison of Quantile Thresholding and the Voltage Cross-Check on the confirmation set (windows 6, 11, 16, 21; master seed 30) |
| `c31-r1-20261124` | `research_artifacts/olena-new-benchmark/change31-quantile-lvc/` | Final confirmation set (21 types including two combined attacks and five voltage channel faults; clients 1–3; windows 4, 9, 14, 19, 24; master seed 31), frozen before evaluation; detection and seven correction policies, including the Combined policy |

The code is in `src/agv_fl_security/`: `olena29`, `olena30` and `olena31` are the packages of the three runs (named
after the notebook they evaluate), the other packages are support modules they import. The packages also contain
parts whose outputs the article does not use (forecasting stage, model-update attacks, hybrid screens); of those, only
the summary statistics of the forecasting stage in `change31-quantile-lvc/statistics/` are included.

## Where each result of the article comes from

| Article | Evidence in this repository |
|---|---|
| Figure 1 (framework) | `article/figures/Fig1_framework.tex`, `.pdf` |
| Section 2.1.1: model of normal signal behaviour (correlation, staircase, residual) | `article/normal_model_stats.py` → `article/generated/normal_model_stats.csv` |
| Sections 2.1.1 and 3.4: level–voltage relation, calibration of the Voltage Cross-Check | `change30-final-v2/our_methods/lvc/calibration.csv`, `.json` (slopes, intercepts, residual SD per leave-one-session-out fit) |
| Section 3.4: comparison declared before the confirmation set was evaluated | `change30-final-v2/protocols/c1_freeze.md` (declaration), `hybrids/confirm/hypotheses_ab.json`, `hypothesis_a_lvc_vs_quant.csv`, `hypothesis_b_quant_vs_lvc.csv`, per type in `hybrids/confirm/detection_by_family.csv` |
| Section 3.4: no false alarm on 3 × 15,000 clean rows | `change30-final-v2/our_methods/lvc/natural_clean_summary.csv`, `dataset/natural_flags_clean_series.csv` |
| Table 2 (correction policies) | `article/generated/tables/tab_correction_policies.tex` |
| Table 3 (anomaly and attack types) | `dataset/anomaly_types.csv`, `dataset/placement_sets.csv`, registries below |
| Table 6, Figure 3 (detection under the extended benchmark, test set) | `dataset/detection_test_set.csv`, `dataset/detection_test_set_summary.csv`; inputs `change30-final-v2/detection/test_detection.csv`, `detection/natural_fp_v2.csv`, `our_methods/lvc/lvc_detection_by_family.csv` |
| Table 7, Figure 4 (per category and per type) | `dataset/detection_test_set_by_category.csv`, `article/generated/attack_detection_test_per_family.csv` |
| Table 8 (final confirmation set) | `dataset/detection_final_confirmation_set*.csv`; input `change31-quantile-lvc/statistics/descriptive_detection.csv` |
| Table 9, Figures 5 and 6 (correction error, Combined policy) | `dataset/correction_*.csv`; inputs `change31-quantile-lvc/statistics/descriptive_repair.csv`, `descriptive_clean_series.csv`, `descriptive_voltage_controls_stage_a.csv`, per window in `stage_a/*.csv`, per scenario in `stage_a/_parts/` |

`dataset/README.md` describes the columns. The article figures are in `article/figures/`, the LaTeX tables in
`article/generated/tables/`.

## The injected anomalies and attacks

Each placement of an anomaly or attack is a *scenario*. Its registry entry (`synthetic_overlays/<scenario>/meta.json`)
holds the type, parameters, client, windows, random-number seed, affected rows and the SHA-256 of the overlay;
`attack_masks_eval_only/<scenario>.npz` holds the masks of the corrupted rows; `index.csv` lists all scenarios. The
overlaid series themselves contain the telemetry and are not published: `scripts/regenerate_overlays.py` rebuilds
them from the public dataset and checks every one against the frozen hashes.

The confirmatory evaluation was fixed before any result existed: `change31-quantile-lvc/protocols/` holds the
pre-registered protocol (`CHANGE31_PROTOCOL.md`), the frozen candidate and the frozen confirmation set with the
SHA-256 of every file that defines the computation. `olena31/freeze_guard.py` refuses to evaluate if any of these
files differs. For this publication, author labels and local paths were removed from some frozen files and the hashes
recorded for them were updated; no computation, parameter or result changed, as the reproduction below shows.

## Reproduce

Python 3.12 or later:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
scripts/reproduce.sh
```

The script downloads the inputs, checks the frozen code, regenerates all 159 overlays of the four placement sets,
runs the notebook pipeline once (local training, seed 42) for the LSTM checkpoint, reruns the Voltage Cross-Check,
the predeclared comparison on the confirmation set and the correction policies on the final confirmation set,
recomputes the statistics of the normal-behaviour model, rebuilds the article tables, figures and dataset, and
reports any published file that differs from the rebuilt one. On the published state it reports none.

To recompute only the tables, figures and dataset from the published results, without downloading anything:

```sh
python article/build_tables_figures.py && python article/make_tables_tex.py && python article/export_dataset.py
```

## Names in the article and in the files

The tables, figures and `dataset/` use the names of the article. Result files and code keep the internal codes of
the runs; `article/naming.py` maps all of them.

| Article | Code and folder |
|---|---|
| Development set (windows 3, 8, 13, 18; clients 1 and 3) | `dev`; `r1-20261122/synthetic_overlays/*__dev__*` |
| Test set (windows 5, 10, 15, 20, 23; clients 1 and 3) | `test`; `r1-20261122/synthetic_overlays/*__test__*` |
| Confirmation set (windows 6, 11, 16, 21; clients 1 and 3) | `confirm`; registry `change30-final-v2/sensor_attacks/overlays_confirm/`, results `change30-final-v2/hybrids/confirm/` (the folder of the final candidates of that run) |
| Final confirmation set (windows 4, 9, 14, 19, 24; clients 1–3) | `confirm31`; registry `change31-quantile-lvc/overlays_confirm31/` |
| Anomaly and attack types (Table 3) | keys such as `spike_a3`, `step_p5`, `mixed_step_spike`, `volt_step_1150`; `article/naming.py` maps them to the labels of `dataset/anomaly_types.csv` |
| Voltage Cross-Check | `LVC` (`olena30/lvc.py`) |
| Quantile Thresholding, LVCC as detectors of a correction policy | `QUANT`, `CONS` |
| Combined policy | `C31` (`olena31/routing.py`) |
| Voltage Cross-Check → voltage reconstruction; voltage reconstruction of all rows | `LVCR`; `VREC` |
| No correction; oracle | `RAW`; `ORACLE` |
| Correction experiment on the final confirmation set | Stage A (`olena31/stage_a.py`, results `change31-quantile-lvc/stage_a/`) |
| Statistics of the final confirmation set | Stage D (`olena31/stage_d.py`, results `change31-quantile-lvc/statistics/`) |

## Limits

One vehicle in three sessions, synthetic anomalies, and an attacker that does not adapt to the detectors and does not
change the battery level and the cell voltage consistently. The confirmation sets are new placements in the same
sessions, not new data.

## License and citation

- Code: MIT (`LICENSE`).
- Result tables, event registries, protocols and figures: CC BY 4.0 (`LICENSE-DATA`).
- Olena Pavliuk's dataset and notebook are not part of this repository; their use is governed by her repositories.

Please cite the article and this repository (`CITATION.cff`).
