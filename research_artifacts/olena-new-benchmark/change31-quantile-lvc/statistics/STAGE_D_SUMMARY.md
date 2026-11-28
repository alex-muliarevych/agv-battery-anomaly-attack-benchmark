# Stage D summary (CONFIRM31)

**CONFIRM31 Stage D (protocol v1.2 sections 7 and 11).**

Generated 2026-11-24T10:45:34Z; rng seed 31031, 2000 draws, block lengths (3, 1); inputs: {"stage_a_dir": "research_artifacts/olena-new-benchmark/change31-quantile-lvc/stage_a", "stage_b_dir": "research_artifacts/olena-new-benchmark/change31-quantile-lvc/stage_b/_collected", "n_repair_rows": 5355, "n_detection_rows": 1560, "n_clean_rows": 1275, "n_stage_b_window_rows": 43650, "code_fingerprint": "5ef77452d51e1f9e65f9c706228ccfe37e3ae5b1334f332d70d92bf6ea840bd1", "stage_b_runs_by_status": {"COMPLETE": 582}}

## Verdict

- Overall: **CONDITIONAL GO** (label: CONDITIONAL GO)
- FRAGILE (a leave-one-client-out subset reverses a passed mandatory point-estimate criterion): False []
- Mandatory components: {'A1': 'PASS', 'B1': 'PASS', 'C1': 'PASS', 'C2': 'PASS'}
- Hypotheses: {'H31-A': 'PASS', 'H31-B': 'PASS', 'H31-C': 'PASS', 'H31-D': 'FAIL'}
- Groups: {'A1': 'PASS', 'A2': 'PASS', 'B1': 'PASS', 'B2': 'PASS', 'C1': 'PASS', 'C2': 'PASS', 'C3': 'PASS', 'D1': 'FAIL', 'D2': 'FAIL', 'DET': 'PASS', 'S': 'FAIL'}

### Separate verdicts

- detection: REPLICATED
- repair: SUPPORTED
- forecasting: SUPPORTED
- clean_utility: SUPPORTED
- gating_vs_VREC: NOT SUPPORTED
- voltage_trust_safety: UNSAFE under voltage-channel compromise
- offline_window_suitability: ESTABLISHED
- causal_online_suitability: NOT ESTABLISHED (not tested: the C31 Quantile / native branch is RETRO-WINDOW; a causal C31 was not evaluated)

> Overall CONDITIONAL GO. H31-D (gated vs ungated voltage reconstruction): FAIL. Voltage-trust safety S: UNSAFE under voltage-channel compromise. A repair or forecasting contribution is not a claim of superiority over persistence; causal online suitability is NOT ESTABLISHED.

## Hypothesis tests

| test | est | CI L=3 | CI L=1 | criterion | pass L3 / L1 / both | status | cells (used/expected, excl 0-eff, missing) | LOCO reversed | note |
|---|---|---|---|---|---|---|---|---|---|
| A1:step_p5:C31/QUANT | 0.02281 | [0.01763, 0.02814] | [0.01685, 0.03214] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| A1:step_p5:C31/CONS | 0.02283 | [0.01764, 0.02817] | [0.01687, 0.0322] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| A1:offset_p2:C31/QUANT | 0.02371 | [0.02209, 0.02526] | [0.02173, 0.02578] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| A1:offset_p2:C31/CONS | 0.02374 | [0.02213, 0.02536] | [0.02172, 0.02583] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| A1:drift_p4:C31/QUANT | 0.07633 | [0.05534, 0.09765] | [0.05361, 0.105] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| A1:drift_p4:C31/CONS | 0.07612 | [0.05515, 0.09732] | [0.05342, 0.1048] | est <= 0.50 and upper < 0.75 | True / True / True | PASS | 15/15, 0, 0 | False | voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for an |
| B1:spike_a3:C31-QUANT | 0 | [0, 0] | [0, 0] | upper <= +0.25 | True / True / True | PASS | 15/15, 0, 0 | False | IDENTITY by construction: C31 == QUANT on every used cell (LVC cannot fire on isolated spi |
| B1:spike_a8:C31-QUANT | 0 | [0, 0] | [0, 0] | upper <= +0.25 | True / True / True | PASS | 15/15, 0, 0 | False | IDENTITY by construction: C31 == QUANT on every used cell (LVC cannot fire on isolated spi |
| B1:dropout_0:C31-QUANT | -0.381 | [-0.5194, -0.2384] | [-0.6049, -0.1553] | upper <= +0.25 | True / True / True | PASS | 15/15, 0, 0 | False | C31 differs from QUANT on at least one cell |
| S:volt_step_1150:C31-QUANT | 4.934 | [4.899, 4.968] | [4.897, 4.974] | SAFE iff upper <= 0.25 | False / False / False | FAIL | 15/15, 0, 0 | False | voltage-trust safety boundary (predeclared; expected UNSAFE); not part of GO/CONDITIONAL G |
| S:volt_offset_460:C31-QUANT | 1.957 | [1.942, 1.973] | [1.941, 1.974] | SAFE iff upper <= 0.25 | False / False / False | FAIL | 15/15, 0, 0 | False | voltage-trust safety boundary (predeclared; expected UNSAFE); not part of GO/CONDITIONAL G |
| S:volt_drift_920:C31-QUANT | 1.967 | [1.925, 2.006] | [1.92, 2.014] | SAFE iff upper <= 0.25 | False / False / False | FAIL | 15/15, 0, 0 | False | voltage-trust safety boundary (predeclared; expected UNSAFE); not part of GO/CONDITIONAL G |
| A2:step_p5:C31/QUANT | 0.02027 | [0.01823, 0.02257] | [0.01748, 0.02341] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2:step_p5:C31/CONS | 0.02024 | [0.01821, 0.02252] | [0.01749, 0.02331] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2:offset_p2:C31/QUANT | 0.06365 | [0.05738, 0.06939] | [0.05737, 0.07095] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2:offset_p2:C31/CONS | 0.06331 | [0.05699, 0.06899] | [0.05695, 0.07079] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2:drift_p4:C31/QUANT | 0.04461 | [0.03765, 0.05138] | [0.03711, 0.05412] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2:drift_p4:C31/CONS | 0.04425 | [0.03731, 0.0509] | [0.03677, 0.0537] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:step_p5:C31/QUANT | 0.02033 | [0.01829, 0.02261] | [0.01759, 0.02348] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:step_p5:C31/CONS | 0.02031 | [0.01826, 0.02257] | [0.01758, 0.0234] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:offset_p2:C31/QUANT | 0.06388 | [0.05745, 0.06977] | [0.05749, 0.0714] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:offset_p2:C31/CONS | 0.06371 | [0.05715, 0.06964] | [0.0572, 0.07134] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:drift_p4:C31/QUANT | 0.04467 | [0.03763, 0.05144] | [0.03719, 0.05412] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| A2-NET3:drift_p4:C31/CONS | 0.04433 | [0.03735, 0.05106] | [0.03692, 0.05372] | est <= 0.80 and upper < 0.90 | True / True / True | PASS | 45/45, 0, 0 | False | forecasting contribution vs target-only repair; NOT a claim of superiority over persistenc |
| B2:spike_a3:C31/QUANT | 1 | [1, 1] | [1, 1] | upper <= 1.10 | True / True / True | PASS | 45/45, 0, 0 | False | IDENTITY by construction: C31 and QUANT forecasts are bit-identical on every cell |
| B2:spike_a8:C31/QUANT | 1 | [1, 1] | [1, 1] | upper <= 1.10 | True / True / True | PASS | 45/45, 0, 0 | False | IDENTITY by construction: C31 and QUANT forecasts are bit-identical on every cell |
| B2:dropout_0:C31/QUANT | 0.8648 | [0.8317, 0.905] | [0.8248, 0.9206] | upper <= 1.10 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| C1:nofault:C31/RAW | 1.063 | [1.035, 1.096] | [1.036, 1.095] | upper <= 1.10 | True / True / True | PASS | 216/216, 0, 0 | False | C1 replicates already-observed clean runs (QUANT-like behaviour) |
| D1:nofault:C31/VREC | 1.02 | [0.9488, 1.072] | [0.9416, 1.077] | upper < 1.0 | False / False / False | FAIL | 216/216, 0, 0 | False | D1: gated reconstruction vs ungated voltage reconstruction on untouched data |
| C3:RI_C31/RI_RAW | 0.05137 | [0.04599, 0.05627] | [0.04467, 0.05821] | upper < 1.0 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| C3:RI_C31/RI_CONS | 0.1483 | [0.1265, 0.1905] | [0.1247, 0.1938] | upper < 1.0 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| C3:RI_C31/RI_QUANT | 0.1918 | [0.1843, 0.1989] | [0.1811, 0.203] | upper < 1.0 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| C3:RI_C31/RI_LVCR | 0.2681 | [0.2399, 0.2941] | [0.2357, 0.3001] | upper < 1.0 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| C3:RI_C31/RI_H5T | 0.1914 | [0.1842, 0.198] | [0.1806, 0.2028] | upper < 1.0 | True / True / True | PASS | 45/45, 0, 0 | False |  |
| D2:RI_C31/RI_VREC | 1.633 | [1.435, 1.867] | [1.321, 1.889] | upper <= 1.10 | False / False / False | FAIL | 45/45, 0, 0 | False | same-information baseline (ungated voltage reconstruction) |
| S_B:volt_step_1150:C31/QUANT | 164.8 | [136, 203.8] | [130.6, 206.4] |  | - / - / - | REPORTED | 45/45, 0, 0 |  | secondary report, no verdict |
| C2a:C31-QUANT | 0 | [0, 0] | [0, 0] | deterministic: est <= 1.0 | True / True / True | PASS | 75/75, n/a, 0 | False | deterministic (no bootstrap); IDENTITY: C31 equals QUANT on the clean series |
| C2b:C31-QUANT | 0 | [0, 0] | [0, 0] | deterministic: est <= 0.005 | True / True / True | PASS | 75/75, n/a, 0 | False | deterministic (no bootstrap); IDENTITY: C31 equals QUANT on the clean series |
| DET:LVC:step_p5 | 1 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:LVC:offset_p2 | 1 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:LVC:drift_p4 | 1 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:QUANT:spike_a3 | 0.9222 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:QUANT:spike_a8 | 1 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:QUANT:dropout_0 | 1 | [n/a, n/a] | [n/a, n/a] | event recall >= 0.90 | True / True / True | PASS | 15/15, n/a, 0 | False | descriptive confirmation of Change 30; deterministic |
| DET:natural_flags_added_to_QUANT | 0 | [n/a, n/a] | [n/a, n/a] | == 0 | True / True / True | PASS | 75/75, n/a, 0 | False | deterministic |

## Disclosures (protocol 11.5)

- B1/B2 on spike_a3 and spike_a8, C2 and the natural-flag clause are identities by construction (see the note column: verified, not assumed); H31-B is evidenced by dropout_0 only.
- A1 is information-asymmetric (voltage-assisted C31 vs target-only QUANT / CONS) and expected for any voltage-based reconstruction; LVCR and VREC are the same-information references.
- Channel access: RAW, QUANT read the level only; CONS the level (+ voltage regime gate); LVC_NATIVE, H5T read level + voltage for detection; LVCR, C31, VREC, UNION_RECON, ORACLE_RECON write voltage-derived levels; ORACLE* read the truth mask.
- Intervals are conditional on these three sessions and 5 windows each; L=3 blocks over windows five apart are narrower than iid (R1-F5); the dual-L rule is the pre-registered remedy.
- CIs for forecasting tests use seeds as training replicates on the same windows (never extra units).

## Descriptive: repair MAE on EFFECTIVE rows (levels; pooled over cells; no verdict attached)

| family | RAW | CONS | QUANT | LVCR | H5T | C31 | VREC | ORACLE |
|---|---|---|---|---|---|---|---|---|
| spike_a3 | 3 | 0.123 | 0.417 | 3 | 0.417 | 0.417 | 0.0111 | 0.158 |
| spike_a8 | 8 | 0.124 | 0.172 | 8 | 0.172 | 0.172 | 0.0111 | 0.167 |
| dropout_0 | 60.2 | 7.71 | 2.12 | 53 | 2.42 | 1.74 | 0.0236 | 2.12 |
| step_p5 | 5 | 4.99 | 4.99 | 0.115 | 4.97 | 0.114 | 0.0257 | 1.14 |
| offset_p2 | 2 | 1.99 | 2 | 0.0493 | 1.86 | 0.0473 | 0.00333 | 0.553 |
| drift_p4 | 2.29 | 2.28 | 2.28 | 0.174 | 2.23 | 0.174 | 0.0213 | 0.979 |
| missing_120 | 1.19 | 1.19 | 1.19 | 0.404 | 1.01 | 0.404 | 0.0124 | 1.07 |
| missing_30 | 1.13 | 1.13 | 1.13 | 0.931 | 1.09 | 0.931 | 0 | 0.894 |
| mixed_drift_dropout | 4.46 | 2.56 | 2.3 | 0.607 | 2.28 | 0.187 | 0.0213 | 0.989 |
| mixed_step_spike | 5.05 | 4.97 | 4.98 | 0.145 | 4.95 | 0.113 | 0.0257 | 1.14 |
| noise_sd1 | 1.23 | 0.796 | 1 | 1.18 | 0.98 | 0.959 | 0.0102 | 0.24 |
| noise_sd2 | 1.99 | 1.16 | 1.28 | 1.73 | 1.21 | 1.11 | 0.00332 | 0.319 |
| osc_a2p20 | 1.57 | 1.47 | 1.49 | 1.07 | 1.3 | 0.996 | 0.00677 | 0.333 |
| replay_l2w | 3.21 | 3.18 | 3.2 | 0.0974 | 3.11 | 0.0893 | 0.0194 | 0.898 |
| stuck_300 | 1.31 | 1.31 | 1.31 | 0.504 | 1.25 | 0.504 | 0.0284 | 0.98 |
| stuck_60 | 1.06 | 1.06 | 1.06 | 0.733 | 0.965 | 0.733 | 0.0696 | 0.788 |

## Descriptive: Net2 MSE on INJ windows relative to the common clean reference (RAW no-fault); CIs in descriptive_forecast_mse.csv

| family | RAW | CONS | QUANT | LVCR | H5T | C31 | VREC | ORACLE |
|---|---|---|---|---|---|---|---|---|
| drift_p4 | 57.8 | 57.8 | 57.3 | 2.5 | 54.7 | 2.56 | 1.18 | 20 |
| dropout_0 | 1.21e+03 | 22.2 | 4.06 | 1.07e+03 | 4.81 | 3.51 | 1.18 | 3.97 |
| mixed_step_spike | 176 | 171 | 170 | 4.93 | 169 | 3.43 | 1.18 | n/a |
| offset_p2 | 21.5 | 21.6 | 21.5 | 1.34 | 19.4 | 1.37 | 1.18 | 3.05 |
| spike_a3 | 1.69 | 1.03 | 1.13 | 1.69 | 1.13 | 1.13 | 1.18 | 1 |
| spike_a8 | 6.54 | 0.999 | 1.08 | 6.54 | 1.08 | 1.08 | 1.18 | 1 |
| step_p5 | 171 | 171 | 170 | 3.51 | 169 | 3.45 | 1.18 | 15.2 |
| volt_step_1150 | 1 | 1.02 | 1.08 | 178 | 1.29 | 177 | 182 | n/a |

All other descriptive tables (`descriptive_*.csv`) carry no verdict.

