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
| `c30-r1-20261124` | `research_artifacts/olena-new-benchmark/change30-final-v2/` | Olena Pavliuk's notebook run unchanged; her eight detectors and the Voltage Cross-Check scored on 14 anomaly and attack types (test set); calibration and false alarms of the Voltage Cross-Check |
| `c31-r1-20261124` | `research_artifacts/olena-new-benchmark/change31-quantile-lvc/` | Final confirmation set (21 types including two combined attacks and five voltage channel faults; clients 1–3; windows 4, 9, 14, 19, 24; master seed 31), frozen before evaluation; detection and seven correction policies, including the Combined policy |

The code is in `src/agv_fl_security/`: `olena29`, `olena30` and `olena31` are the packages of the three runs (named
after the notebook they evaluate), the other packages are support modules they import. The packages also contain
parts whose outputs the article does not use (forecasting stage, model-update attacks, hybrid screens); of those, only
the summary statistics of the forecasting stage in `change31-quantile-lvc/statistics/` are included.

## Where each result of the article comes from

| Article | Evidence in this repository |
|---|---|
| Figure 1 (framework) | `article/figures/Fig1_framework.tex`, `.pdf` |
| Sections 2.1.1 and 3.4: level–voltage relation, calibration of the Voltage Cross-Check | `change30-final-v2/our_methods/lvc/calibration.csv`, `.json` (slopes, intercepts, residual SD per leave-one-session-out fit) |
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

The script downloads the inputs, checks the frozen code, regenerates all 127 overlays, runs the notebook pipeline
once (local training, seed 42) for the LSTM checkpoint, reruns the Voltage Cross-Check and the correction policies
on the final confirmation set, rebuilds the article tables, figures and dataset, and reports any published file that
differs from the rebuilt one. On the published state it reports none.

To recompute only the tables, figures and dataset from the published results, without downloading anything:

```sh
python article/build_tables_figures.py && python article/make_tables_tex.py && python article/export_dataset.py
```

## Names

The article's names and the internal codes of the result files are mapped in `article/naming.py`. The most frequent
codes: `LVC` is the Voltage Cross-Check, `QUANT` Quantile Thresholding, `CONS` LVCC, `C31` the Combined policy,
`LVCR` Voltage Cross-Check → voltage reconstruction, `VREC` voltage reconstruction of all rows.

## Limits

One vehicle in three sessions, synthetic anomalies, and an attacker that does not adapt to the detectors and does not
change the battery level and the cell voltage consistently. The confirmation sets are new placements in the same
sessions, not new data.

## License and citation

- Code: MIT (`LICENSE`).
- Result tables, event registries, protocols and figures: CC BY 4.0 (`LICENSE-DATA`).
- Olena Pavliuk's dataset and notebook are not part of this repository; their use is governed by her repositories.

Please cite the article and this repository (`CITATION.cff`).
