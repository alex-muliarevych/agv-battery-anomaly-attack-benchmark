# CHANGE31_PROTOCOL — Confirmatory evaluation of Quantile repair + LVC reconstruction (pre-confirmation protocol)

Status: **PRE-CONFIRMATION, written before any Change 31 code was run and before any CONFIRM31 overlay existed.**
Version history is kept at the end of this file. After the candidate freeze (`candidate_freeze.json`) and the CONFIRM31
registry freeze (`confirm31_freeze.json`) nothing in §3–§9 may change; any later change is an explicitly labelled
amendment that cannot rescue a failed hypothesis.

Run id `c31-r1-20261124`. Branch `research/31-quantile-lvc-reconstruction`,
starting commit `74c9778`. Artifact root `research_artifacts/olena-new-benchmark/change31-quantile-lvc/` (= `C31/`,
gitignored, private). Change 29 (`r1-20261122/`) and Change 30 (`change30-final-v2/`) archives are READ ONLY.

## 0. Starting state (audited 2026-11-24, before this protocol)

| check | result |
|---|---|
| HEAD of `research/olena-new-anomaly-benchmark` | `74c9778` = expected |
| C30 MANIFEST verify | 3822 / 3822 files, 0 mismatched or missing, 0 unlisted |
| C29 MANIFEST verify | 4910 / 4910, 0 mismatched; 1 unlisted Finder `.DS_Store` |
| V2 notebook `Anomaly&FL_Final_v2.ipynb` | `a586c159…44a3` (= C30 snapshot = `nl.NOTEBOOK_SHA256`) |
| executed cell `cell1_source.py` | `cf4a3fde…5b29` (= `nl.CELL_SHA256`) |
| data `out_client{1,2,3}.csv`, `var_list.txt` | `6d9264f2…`, `a05cf6c4…`, `19121ad1…`, `bd12b9c7…` = the hashes recorded in every C30 run status |
| injected placements of C29 / C30 (all overlay meta + Track V parts) | DEV {3, 8, 13, 18}, TEST {5, 10, 15, 20, 23}, CONFIRM {6, 11, 16, 21}; clients 1 and 3 only; client 2 never injected; LVC-C calibration used windows 1–2 |

Retained Change 30 conclusions (not modified by Change 31): hybrid verdict **NO-GO**; standalone LVC **CONDITIONAL GO**;
LVC reconstruction results **EXPLORATORY**; forecasting superiority over persistence **not established**.

## 1. Question and hypotheses

Does one simple, operational routing — Olena's Quantile flags → Olena's native repair, LVC flags → voltage-based level
reconstruction, everything else unchanged — give a reproducible improvement over its components on fresh placements?
A negative result is acceptable. Directional hypotheses (thresholds in §7):

- **H31-A** (persistent level corruption: step, offset, drift): C31 improves repair and forecasting relative to QUANT and to
  CONS (Olena native Consensus + native repair).
- **H31-B** (spikes, zero dropouts): C31 retains QUANT's repair and forecasting effectiveness (non-inferiority).
- **H31-C** (trade-off): C31 does not materially degrade untouched (no-fault) data and has a better robustness index than
  every component and the previous union policy.
- **H31-D** (gating, same information): C31 is better than ungated voltage reconstruction (VREC) on untouched data and not
  materially worse under faults; this isolates the benefit of *conditional* reconstruction.

## 2. Threat model and applicability

- Target channel: `fh6000ens_energy_signalsbattery_value_64` (integer level). Voltage: `…battery_cell_voltage_63` (mV).
- LVC reconstruction **assumes an available and sufficiently trustworthy voltage channel**. A level-only fault/attacker
  may corrupt the level; it does not control the voltage in a coordinated way. **No protection from coordinated
  multi-channel compromise is claimed.** LVC detects *inconsistency* between two channels; it cannot attribute the
  inconsistency to one channel from these observations, so voltage trust is an assumption, not an established fact
  (§6 tests what happens when it is violated).
- Kept separate, never pooled: (i) honest sensor faults (C29 group G1), (ii) synthetic malicious level manipulations
  (G2), (iii) voltage-channel negative controls (target untouched), (iv) model-update poisoning — **out of scope**.
- Synthetic attacks are oblivious (not adaptive to LVC or Quantile); no resistance to an adaptive adversary is claimed.
- One AGV, three sessions (= the three FL clients). Sessions are not independent robots.

## 3. Frozen operational hybrid C31 (primary candidate)

Inputs per (client c, FL step / window w; 600 rows): the RAW level window `x` and voltage window `v` as produced by the
notebook's own loader (after its fill rules), the raw level/voltage series up to the end of the window (for the LVC
trailing median), and the frozen Change 30 LOSO calibration `(a_c, b_c, thr_c)` (`olena30.lvc.calibrate_loso` on the
C29 clean reference: a ≈ 0.004365–0.004369 per mV, b ≈ −132.7, thr = max(1.0, q0.999) = 1.0 for all clients).

1. **Quantile branch (Olena, unchanged):** `q_score` = score array of V2 `Quantile Thresholding` from
   `detect_enabled_methods(x, …)` (native config, quantile_q = 0.95; whole-window statistic). `M_Q = q_score > 0`.
2. **LVC branch (Change 30, unchanged):** r_t = y_t − (a v_t + b); s_t = |median(r_{t−14..t})| over the raw series
   (causal, crosses window boundaries); `M_L = s_t > thr`.
3. **Voltage plausibility (new guard, stated now):** `P_t` = v_t finite AND −2 ≤ a v_t + b ≤ 102 (implied level within
   the physical range ±2 levels). Reconstruction set `M_R = M_L & P`. Rows of `M_L & ~P` are not reconstructed; they are
   treated like unflagged-by-LVC rows (Quantile branch if `M_Q`, else unchanged). The guard never changes detection.
4. **Precedence:** a row flagged by both detectors is reconstructed from voltage (`M_R` wins). Native-repair set
   `N = M_Q & ~M_R`.
5. **Step 1 — reconstruction:** `x1 = x`; `x1[M_R] = clip(rint(a v + b), 0, 100)` (integer levels). **No cap.**
6. **Step 2 — native repair:** `x2, n = repair_window_hybrid(x1, N, cfg, lstm_pred_series = the same Net1 prediction the
   native pipeline passes, severity_scores = q_score)`. The native **20 % cap applies to `N` only** (by Quantile severity,
   as in the native code). Reconstructed rows are clean anchors of the native repair.
7. Output `x2` replaces the window that the native pipeline feeds to Net2/Net3 (prediction input and training data).
8. **No feedback:** both detectors always read the original immutable observation stream; a repair never influences any
   later detection, LVC score or calibration (calibration is frozen from the C29 clean reference of the other clients).
9. Sustained vs isolated anomalies: no explicit rule. By construction LVC needs a majority (≥ 8 of 15) of residuals
   shifted by > 1 level, so isolated anomalies (< 8 consecutive samples) reach only the Quantile branch, and sustained
   inconsistencies reach the reconstruction branch after a delay of about 7 rows (not back-filled in the primary).
10. Routing uses no attack family, truth mask, severity, clean reference value or future observation beyond the window
    (the Quantile statistics and the native right-hand anchors use the current window: **RETRO-WINDOW**; the LVC branch
    alone is **CAUSAL-POINT**).

The DEV routing check (§5) may replace steps 4–6 only by one of the two predeclared alternatives: V2 *Quantile
precedence* (`M_R' = M_R & ~M_Q`, `N = M_Q`) or V3 *parallel* (native repair of the RAW window with `N = M_Q & ~M_R`, then
overwrite `M_R` rows with the reconstruction; raw anchors). Selection rule (stated now): V1 (above) is primary unless V2 or
V3 lowers the pooled DEV MAE on effectively corrupted rows (row-weighted over the 14 target-channel C29 families plus the
2 DEV mixed families) by more than 5 % relative to V1 and does not increase the number of changed rows on the full clean
series; ties keep V1. Exactly one candidate is frozen in `candidate_freeze.json`.

## 4. Policies compared (identical observations, target, horizon and evaluation rows)

| id | role | detection → repair |
|---|---|---|
| RAW | baseline 1 | none (Net2 trained on raw windows; same seeds as every Net2) |
| CONS | baseline 2 (Olena native) | V2 Consensus → native repair, cap 20 % (the notebook unmodified) |
| QUANT | baseline 3 | Quantile → native repair, cap 20 % |
| LVCR | baseline 4 | LVC (with guard P) → reconstruction, no cap, nothing else |
| H5T | baseline 5 (C30 union) | Quantile OR LVC → native repair, severity max of scores, cap 20 % |
| **C31** | **frozen candidate** | §3 |
| VREC | same-information baseline | every row with P → clip(rint(a v + b), 0, 100); no detection |
| ORACLE | UPPER BOUND (labelled) | truth EFFECTIVE mask → native repair, no cap (benign clients: no repair) |
| PERS-* | forecasting references | persistence y(t−1) on the raw/corrupted input, on the clean series (oracle), and on each policy's repaired window |

Stage A additionally evaluates (repair only): LVC→native (C30 `LVC`), ORACLE-cap (20 %), ORACLE-RECON (truth mask →
reconstruction) and the ablations of §8. Net1 (raw input) is reported but is not a policy (it differs from Net2 by init
seed).

## 5. Data, DEV checks and the fresh confirmation registry

- **DEV (implementation checks, routing comparison):** Change 29 `dev` overlays (windows 3, 8, 13, 18; clients 1, 3;
  16 families) + DEV-only mixed and voltage-persistent overlays generated on the same DEV windows (master seed 3101).
  DEV results may be looked at freely; they select nothing except the §3 routing rule.
- **CONFIRM31 (fresh, frozen before any evaluation):** windows **{4, 9, 14, 19, 24}** (never injected in C29/C30), clients
  **{1, 2, 3}** (client 2 never injected before; its window 24 lies in its end-of-discharge knee), master seed **31**,
  `rng = default_rng([31, family_id, severity_id, window, client])` with the unchanged C29 generator (`syn.MASTER` set in
  process only, as in C30). The clean data of these windows were observed in C29/C30 (natural flags, clean forecasts), so
  this is **confirmation across new synthetic placements in previously un-injected windows of the same three sessions —
  not independent raw-data validation.**
- Primary families: `spike_a3`, `spike_a8`, `dropout_0`, `step_p5`, `offset_p2`, `drift_p4`, and a **no-fault** control.
- Secondary families: `noise_sd1`, `noise_sd2`, `osc_a2p20`, `replay_l2w`, `stuck_60`, `stuck_300`, `missing_30`,
  `missing_120`; mixed abrupt + persistent `mixed_step_spike` (step_p5 then spike_a8, independent rng streams) and
  `mixed_drift_dropout` (drift_p4 then dropout_0); voltage-only controls `volt_5000`, `volt_10000` (C29 spikes) and NEW
  persistent voltage controls `volt_step_1150` (±1150 mV ≈ 5 levels from a random onset in [60, 300) to the window end),
  `volt_offset_460` (+460 mV ≈ 2 levels, 300-row block), `volt_drift_920` (0 → ±920 mV ≈ 4 levels ramp over the window).
  Voltage-control amplitudes are integers in mV; the level target is untouched.
- Truth masks: EFFECTIVE = corrupted ≠ clean (after rounding/clip/notebook fill), evaluation only; voltage controls use
  the voltage EFFECTIVE mask for "V-corrupted rows".
- The registry (`confirm31_freeze.json`) stores scenario ids, windows, clients, seeds, generator/driver sha256, per-overlay
  sha256 and the index sha256. Every evaluation verifies the overlay hash before use. **Overlays are never regenerated
  because of results.**

## 6. Stages

**Stage A — repair only (offline, deterministic).** All CONFIRM31 scenarios × clients 1–3. Quantile and LVC as in §3; CONS
uses Net1 pre-update errors of the native `local_only` seed-42 checkpoint (as C30 TEST/CONFIRM); the same Net1
predictions feed `lstm_pred_series`. Metrics per (scenario, client, window): MAE/RMSE vs clean on EFFECTIVE rows before
and after; error-removal fraction 1 − MAE_after/MAE_before; MAE on untouched rows and number of changed-but-uncorrupted
rows; flags and actual repaired/reconstructed rows; overlap rows (both detectors) and the operator applied; detection
P/R/F1, event recall, event-recall lift over the clean twin, FPR on untouched rows (`olena29.screen.window_metrics`);
detection delay (first flagged row − event start) and reconstruction delay (first event row with |repaired − clean| ≤ 0.5).
Clean-data damage on the full clean series (3 × 25 windows) per policy. Pointwise repaired signals and detector outputs are
saved (NPZ).

**Stage B — downstream forecasting.** Verbatim hash-verified V2 pipeline, mode `fedavg` (= **client-side norm-clipped
FedAvg**), seeds **42, 1042, 2042**, policies composed on the namespace (C30 `confirm_fl` technique, no notebook edit).
Matrix: primary fault families × attacked client {1, 2, 3} (client c's target, all 5 CONFIRM31 windows) × all 8 policies ×
3 seeds; no-fault × 8 policies × 3 seeds; secondary `mixed_step_spike`, `volt_step_1150` × clients 1–3 × policies
{RAW, CONS, QUANT, LVCR, H5T, C31, VREC} × 3 seeds (queued last). Forecasts scored against the CLEAN target, all valid rows
30..599 of each window (as C30). Window sets: INJ (the attacked client's 5 injected windows), NEXT (the window after each),
ALL (attacked client, OOS steps 2–25), BENIGN (the two other clients, steps 2–25). References: the **common untouched
clean reference** = RAW policy, no-fault run, same seed/client/window; also CONS no-fault (native clean) and each policy's
own no-fault run; persistence on the same input, on the clean series and after repair. Absolute MSE/MAE and ratios.
Checkpoints are kept for seed 42; for other seeds `checkpoints.pt` is deleted after COMPLETE with its sha256 recorded.

**Stage C — ablations and safety boundaries (exploratory unless stated in §7).** Quantile-only vs LVC-only vs C31 (from
A/B); native repair vs reconstruction on the same LVC mask (C30 `LVC` vs LVCR); common operator vs distinct operators on
the same union mask (H5T vs C31; and UNION-RECON = union mask → reconstruction); 20 % cap (C31-NOCAP: no cap on `N`;
C31-CAPALL: one 20 % cap on `N ∪ M_R` by severity max(q, s)); conflict policy (V1 vs V2 vs V3); voltage-only controls;
client-2 knee (windows 21–25) natural flags/changes; clean-data damage. Ablations are Stage A only.

**Stage D — statistics.** A30-1 block bootstrap (`olena30.stats_blocks`), 2000 draws, rng **31031**: seeds with
replacement; for each client (stratum) independently one circular moving-block draw (L = 3) over its 5 CONFIRM31 windows
(or its 24 OOS windows), shared by all drawn seeds; percentile 95 % CI. Stage A has no seed dimension (constant seed).
Ratios = ratio of resampled means (numerator and denominator drawn jointly); row-weighted MAE comparisons use per-cell
sums. Joint statistics over families (robustness index) use one shared draw per replicate. Experimental units are the
(client, window) cells (15 per family); seeds are training replicates, never extra units. Intervals are reported with the
number of distinct cells per replicate; with 5 windows and L = 3 they are near-degenerate and conditional on these
sessions. Joint claims use the intersection–union rule (every component test must pass), which needs no multiplicity
adjustment; no single-family claim is made from a joint test.

## 7. Predeclared decision rules (fixed now; "upper" = upper 95 % bound of §6 Stage D)

Materiality margins (fixed a priori): repair superiority ≥ 50 % error reduction; forecasting superiority ≥ 20 % MSE
reduction; repair non-inferiority +0.25 level MAE (a quarter of the sensor resolution); forecasting / utility
non-inferiority +10 % MSE.

- **A1 (repair):** for each family f ∈ {step_p5, offset_p2, drift_p4} and X ∈ {QUANT, CONS}: R = MAE_C31 / MAE_X on EFFECTIVE
  rows (row-weighted, 15 cells): est ≤ 0.50 and upper < 0.75. A1 iff all 6 pass.
- **A2 (forecasting):** same f, X: R = mean Net2 MSE_C31 / mean Net2 MSE_X, INJ windows: est ≤ 0.80 and upper < 0.90. A2 iff
  all 6 pass. Net3 under the same rule is reported as a replication. **H31-A iff A1 and A2.**
- **B1 (repair, non-inferiority):** f ∈ {spike_a3, spike_a8, dropout_0}: D = MAE_C31 − MAE_QUANT on EFFECTIVE rows, upper ≤
  +0.25. **B2 (forecasting):** Net2 MSE_C31 / MSE_QUANT on INJ, upper ≤ 1.10. **H31-B iff B1 and B2 for all 3 families.**
- **C1 (clean utility):** no-fault Net2 MSE C31 / RAW, all clients, OOS steps 2–25: upper ≤ 1.10.
  **C2 (clean damage, full clean series, deterministic):** rows changed per 1000 by C31 ≤ QUANT + 1.0 and MAE vs clean over
  all rows ≤ QUANT + 0.005 levels. **C3 (trade-off):** robustness index RI_p = geometric mean over the 6 primary fault
  families of (mean Net2 INJ MSE of p / mean Net2 MSE of the common clean reference on the same cells); for every
  X ∈ {RAW, CONS, QUANT, LVCR, H5T}: RI_C31 / RI_X upper < 1.0 (joint draws). **H31-C iff C1, C2 and C3.**
- **D1:** no-fault Net2 MSE C31 / VREC upper < 1.0. **D2:** RI_C31 / RI_VREC upper ≤ 1.10. **H31-D iff D1 and D2.**
- **Detection (descriptive confirmation of C30):** REPLICATED iff LVC event recall ≥ 0.90 on each of step/offset/drift,
  QUANT event recall ≥ 0.90 on each of spike_a3/spike_a8/dropout_0, and the C31 flag set adds 0 natural flags to QUANT on
  the full clean series.
- **Safety boundary S (voltage trust; predeclared characterisation, expected to show the vulnerability):** on
  `volt_step_1150`, `volt_offset_460`, `volt_drift_920` (Stage A): D_S = level MAE vs clean of C31 − QUANT over V-corrupted
  rows; **SAFE** iff upper ≤ 0.25 for all three, otherwise **UNSAFE under voltage compromise** with the measured damage;
  Stage B `volt_step_1150` Net2 C31 / QUANT on INJ reported.
- **Overall:** **GO** iff H31-A, H31-B, H31-C and H31-D. **CONDITIONAL GO** iff A1, B1, C1 and C2 hold but at least one of
  A2, B2, C3, H31-D fails (disclosed; "bounded repair contribution"). **NO-GO** iff A1, B1, C1 or C2 fails. A repair
  contribution does not establish forecasting superiority; failing to beat persistence does not by itself invalidate a
  supported repair contribution. Separate verdicts: detection, repair, forecasting, clean utility, voltage-trust safety,
  offline/window suitability (requires A1, B1, C1, C2), causal online suitability (the C31 Quantile/native branch is
  RETRO-WINDOW; only the LVC/reconstruction branch is causal; a causal C31 is **not tested** → NOT ESTABLISHED).
- Persistence: for every policy and family, Net2 vs same-input persistence and vs persistence after repair on INJ is
  reported with CIs (descriptive; no verdict depends on it).
- After the confirmation result no other hybrid is developed or evaluated in Change 31.

## 8. Failure handling

Failed or incomplete runs keep `status.json` with the exception; they are retried once unchanged; persistent failures are
reported as NOT RUN with the reason and excluded from estimates (never imputed). A genuine implementation defect found
after the freeze is fixed transparently in an amendment (code diff, affected cells re-run, both results reported); the
decision rules are never changed.

## 9. Artifacts

`C31/protocols/` (this protocol copy, `candidate_freeze.json`, `confirm31_freeze.json`), `dev_check/`,
`overlays_confirm31/` (C29 layout), `stage_a/` (per-window CSV, pointwise NPZ), `stage_b/<scenario>/<policy>/seed<s>/`
(status, per_window, predictions, windows, per_method, fl_rounds, policy_audit, overlay), `statistics/`, `figures/` (PNG,
SVG) + `figure_data/` (CSV), `gallery/index.html`, `reports/`, `reviewer_reports/`, `RUN_STATE.md`, `MANIFEST.json`.

## 10. Clarifications settled before the candidate freeze (v1.1; no hypothesis, margin or rule changed)

Recorded after the DEV implementation checks (`C31/dev_check/DEV_CHECK_REPORT.md`, `STAGE_B_READINESS.md`) and before
`candidate_freeze.json`; CONFIRM31 did not exist.
1. DEV routing rule (§3) applied literally: V2 +7.1 % and V3 +17.0 % pooled DEV MAE vs V1 → **V1 frozen**.
2. Mixed families are a *sequential* composition: the second fault acts on the output of the first (a spike inside a step
   is step ± 8), with each component's own rng stream.
3. ORACLE_CAP ranks truth rows by |corrupted − clean| under the 20 % cap (the C30 oracle-cap definition); ORACLE (no cap)
   and ORACLE_RECON are unaffected. ORACLE is an *oracle-mask native repair*: an upper bound on detection for the native
   operator, **not** a forecasting upper bound (on a step lasting to the window end the native repair has only a left anchor).
4. Repair metrics use window rows ≥ 30 (the LSTM sequence warm-up; C30 convention); counts on rows < 30 are reported.
5. Policies that use the voltage map raise an error when the calibration or voltage is missing (no silent fallback).
6. Stage B runs with `--parallel 12 --threads 1` (thread count verified not to change results: 29/29 runs bit-identical).
7. Disclosed DEV observations (they change nothing): VREC pooled DEV MAE 0.003 vs C31 0.290 and fewer clean changed rows
   (7.5 vs 11.8 per 1000) — the level channel is close to a quantised function of voltage, so H31-D is at risk; on DEV
   voltage-persistent controls C31 damages the correct level by 4.93 / 1.96 / 1.94 levels (step / offset / drift); the
   plausibility guard never activated on DEV, the clean series or the C30 CONFIRM overlays.

## 11. Pre-confirmation review fixes (v1.2; R1 `reviewer_reports/R1_PRECONFIRMATION_REVIEW.md`, PASS WITH FIXES)

Written before CONFIRM31 existed. Hypotheses, margins and thresholds of §7 are unchanged; the candidate (`routing.py`,
sha256 `27074de0…`) is unchanged. This section fully specifies Stage D (R1-F1), enforces the freeze (F2) and adds
disclosures (F4, F6–F8). The only change in decision strictness is 11.3 (more conservative).

11.1 **Estimators (implemented in `olena31/stage_d.py`, hashed into `confirm31_freeze.json`).**
- Repair tests (A1, B1, S): cells = the (client, window) placements of CONFIRM31 for the family. Per cell and policy p,
  S_p = Σ |repaired_p − clean| over the EFFECTIVE rows with in-window index ≥ 30 (for S: the voltage-EFFECTIVE rows), and
  n = their number. Cells with n = 0 carry no rows and are excluded (count reported). A1 ratio = ΣS_C31 / ΣS_X;
  B1 and S difference = (ΣS_C31 − ΣS_QUANT) / Σn (row-weighted). Bootstrap via ratio of resampled cell means (numerator
  and denominator jointly), constant seed column.
- Forecasting tests (A2, B2, Net3 replication): cells = (seed, attacked client c, window w ∈ INJ_c); value = Net2 window
  MSE vs the clean target over rows 30..599 (equal rows per window ⇒ cell-weighted mean). Ratio = mean MSE_C31 / mean MSE_X
  over the same cells.
- C1 / D1: no-fault runs, cells = (seed, client ∈ {1, 2, 3}, w ∈ 2..25); ratio of mean Net2 MSE.
- RI (C3, D2): R_{p,f} = mean over the cells (seed, attacked client c, w ∈ INJ_c) of MSE_{p,f} / mean over the same cells
  of the RAW no-fault Net2 MSE (seed s, client c, window w); RI_p = exp(mean_f log R_{p,f}) over the 6 primary families.
  Joint bootstrap: each replicate draws seeds once and, per client, one window-position draw over its 5 INJ windows,
  shared by all families and policies; the statistic is RI_C31 / RI_X of that replicate.
- C2 (deterministic): full clean series, all 600 rows of each of the 3 × 25 windows: rows changed per 1000 and MAE vs clean.
- Detection rule: event recall pooled over cells (event-weighted) per family; natural flags on the full clean series.
- Every test starts its own `numpy.random.default_rng(31031)`, 2000 draws, percentile 95 % interval.

11.2 **Missing data.** A cell is missing if its run is FAILED or NOT RUN after one unchanged retry; no imputation. A test
with a missing required cell is INCOMPLETE; a hypothesis with an INCOMPLETE component is INCOMPLETE. If any of A1, B1, C1,
C2 is INCOMPLETE the overall verdict is INCOMPLETE (reported, no GO / NO-GO); otherwise an INCOMPLETE non-mandatory
component counts as not supported. Zero-effective injected windows stay in the forecasting tests (they are injected
windows) and are counted.

11.3 **Block length (R1-F5, more conservative).** R1's simulation at this design size (15 cells × 3 seeds) gave 70–82 %
coverage for L = 3 over windows five apart and 78–92 % for L = 1. Every interval test is therefore computed with L = 3
(A30-1, continuity with C30) **and** L = 1; a test **passes only if it passes under both**. Fragility: each mandatory test's
point-estimate criterion is recomputed leaving one client out (3 subsets) and per client; the verdict carries the label
**FRAGILE** if any LOCO subset reverses a passed point-estimate criterion. CIs remain conditional on these sessions.

11.4 **Freeze enforcement (F2, F3).** `confirm31_freeze.json` records the sha256 of `routing.py`, `stage_a.py`,
`stage_b.py`, `stage_b_collect.py`, `stage_d.py`, `overlays31.py`, `freeze_guard.py`, `olena30/lvc.py`,
`olena30/stats_blocks.py`, `olena29/synthetic.py`, the notebook cell and this protocol; Stage A (`--set confirm31`),
Stage B (`confirm31` source) and Stage D refuse to run on a mismatch, and `routing.py` must equal the candidate-freeze hash.
The Stage B smoke and regression are re-run with the final harness code before the freeze step.

11.5 **Disclosures (F4, F6–F8).**
- By construction C31 ≡ QUANT wherever LVC does not fire: on isolated spikes B1/B2 are near-identities, so the informative
  content of H31-B rests on `dropout_0`; C2 is a deterministic property of the clean series already visible on DEV
  (533 = 533 changed rows); C1 compares Quantile-repaired with raw training on clean data whose QUANT-vs-native behaviour
  C30 already observed; A1 is expected for any voltage-based reconstruction. These are labelled in the reports.
- Channel access: RAW, QUANT read the level only; CONS reads the level (+ voltage in its regime gate); LVC_NATIVE, H5T read
  level + voltage for detection; LVCR, C31, VREC, UNION_RECON, ORACLE_RECON write voltage-derived levels; ORACLE* read the
  truth mask. H31-A is a voltage-assisted method against target-only baselines; LVCR and VREC are the same-information
  references and are reported next to every A/B/C number.
- H31-D is kept as predeclared (no margin on D1; no voltage-spike term). The voltage-spike controls, where gating can
  protect the level (DEV: VREC damage 21.9 levels vs C31 0.02 on `volt_5000`), are reported descriptively in §S. A
  CONDITIONAL GO sentence must state the H31-D outcome and the safety qualifier S together; A2 is never worded as
  superiority over persistence.
- Threat model additions: C31 needs a clean calibration reference (a contaminated reference raised thr from 1.0 to 5.1 in
  R1's check); honest, uncoordinated single-channel voltage faults are inside the unsafe region, not only coordinated
  attacks.
- Stage A uses the clean-trained `local_only` Net1 for Consensus errors and `lstm_pred_series` (offline surrogate of the
  pipeline); Stage B is the complete effect.
- A "genuine implementation defect" (§8) is code behaviour that contradicts the text of §3–§7/§11, shown by a failing
  test or a reproducible counterexample; a result-dependent preference is not a defect.

11.6 **Implementation resolutions (Stage D, before CONFIRM31; `C31/dev_check/STAGE_D_READINESS.md` §3, accepted by the
PI).** The bootstrap draws over design positions (5 INJ windows, 24 OOS windows); a zero-effective repair cell keeps its
position and is dropped inside a replicate. A1/A2 pass per L requires the estimate criterion and the interval criterion.
The LOCO point criterion of an interval-only test applies its threshold to the estimate; FRAGILE counts LOCO reversals of
A1, B1, C1, C2 only. A group with an INCOMPLETE sub-test is INCOMPLETE even if another sub-test failed (failing ids are
listed). C2 is two deterministic rows (C2a rows changed, C2b MAE). The detection clause "adds 0 natural flags" counts
|M_R \ M_Q| on the 75 clean windows. BENIGN = per (seed, attacked client, step) the mean of the two other clients. Separate
verdicts: repair = A1 ∧ B1; forecasting = A2 ∧ B2 ∧ C3; clean utility = C1 ∧ C2; gating vs VREC = D1 ∧ D2; offline
suitability = A1 ∧ B1 ∧ C1 ∧ C2; causal online = NOT ESTABLISHED by design.

## Version history
- v1 (2026-11-24): written before any Change 31 code or CONFIRM31 overlay existed.
- v1.1 (2026-11-24): §10 clarifications, before the candidate freeze; §1–§9 unchanged.
- v1.2 (2026-11-24): §11 R1 fixes (Stage D specification, missing-data rule, dual block length, freeze
  enforcement, disclosures), before CONFIRM31 generation; §7 thresholds and the candidate unchanged.
