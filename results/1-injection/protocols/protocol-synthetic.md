# Protocol — SYNTHETIC faults / attacks track (Change 29, r1-20261122) — FROZEN before the test stage

Companion: `threat-model.md` (G1 honest faults, G2 deliberate sensor attacks, G3 model-update poisoning).
Frozen grid + sha256 of THIS file: `synthetic_freeze.json` (written before any test-stage run; the dev stage ran after this file
was frozen in content, the test stage and every FL run after `shortlist.json` was written).
Code: `src/agv_fl_security/injection/{synthetic,screen,attack_runner}.py`; tests `tests/test_olena29_synthetic.py`.

## 1. Data, target, units
Arrays are the notebook's own `load_and_prepare_clients` output (clean reference cached in
`synthetic_overlays/_clean_reference.npz`, equal to the native stitched signals of the local_only seed-42 run). 3 clients x 15000
rows (25 windows of 600 s, window w = rows [600(w-1), 600w)). Target `fh6000ens_energy_signalsbattery_value_64`
("level units", integer staircase, |step| <= 2); voltage `..._cell_voltage_63` (integer, plausibly mV, read only by the Consensus
regime gate). CSVs are never touched. Amplitudes are in LEVEL units; every corrupted target is rounded to an integer
(`np.rint`) and clipped to [0, 100] (assumed physical range; dropout to 0 is a legal value). NaN (missing family) goes through the
notebook's own fill chain `ffill().bfill().fillna(0.0)` (native fills NaN at load time).

## 2. Families (frozen; all events inside rows [40, 560) of a window)
| key | family | group | parameters (target units) | repo source re-expressed |
|---|---|---|---|---|
| spike_a3 / spike_a8 | isolated spikes | G1 | 6 per window (1 %), sign random, +-3 / +-8 levels, min gap 20 | forecast13 faults F1; prior_benchmark F01 |
| step_p5 | level jump | G1 | +-5 (random sign) from onset in [60,300) to window end | prior_benchmark F04 / A02 |
| stuck_60 / stuck_300 | stuck / hold (frozen segment) | G1 (+G2 reading) | value at block start held 60 / 300 s | forecast13 F2; prior_benchmark F03 |
| dropout_0 | dropout to 0 | G1 | 3 runs of 3-10 samples set to 0 | rcr24 dropout=0.0 |
| missing_30 / missing_120 | missing segment | G1 | NaN 30 / 120 s then notebook ffill | forecast13 F3; prior_benchmark F02 |
| noise_sd1 / noise_sd2 | Gaussian noise | G1 | sd 1 / 2 levels on a 200 s block, rounded | prior_benchmark F06 |
| osc_a2p20 | oscillation | G2 | amp 2, period 20 s, 300 s block, rounded | rcr22 osc / rcr24 T1-T4 |
| offset_p2 | bounded offset | G2 | +2 levels, 300 s | rcr22 S2_offset; prior_benchmark A02 |
| drift_p4 | slow drift | G2 | ramp 0 -> +4 levels over the whole 600 s window, rounded | forecast13 F4; prior_benchmark A03 |
| replay_l2w | replayed segment | G2 | 300 s replaced by own clean signal from 1200 s earlier | prior_benchmark A05 |
| volt_5000 / volt_10000 | voltage-only spikes | G1 | 6 per window, +-5000 / +-10000 mV on the voltage column only; target untouched | forecast13 F1 (amplitude re-set to >= 5 V) |
16 keys. Voltage-only scenarios have NO target truth; their effect is the change of flags/repairs on the (clean) target rows
versus the clean twin (only the Consensus regime gate reads voltage; any other detector must show 0 change - a check).
RNG: `default_rng([29, family_id, severity_id, window, client])` (window = 1-based injected window).
Truth: EFFECTIVE mask = rows with corrupted != clean (after rounding/clip/ffill) is the ONLY truth used in scores;
NOMINAL mask stored for reference. Events = connected runs of the effective mask, runs closer than 3 rows merged.
Known limits of the design: stuck_60 / stuck_300 / missing_30 have many NOMINAL rows with no change on a flat staircase
(effective << nominal); drift and replay restart at window borders (corruption is confined to injected windows); the replay
family needs window >= 3.

## 3. Placements, clients, sets
* DEV windows {3, 8, 13, 18}; TEST windows {5, 10, 15, 20, 23}: disjoint. Within a set the windows are injected together in one
  series; every injected window is one PLACEMENT.
* Fault clients: 1 and 3 in both sets for the detection/repair replay (client 3 is the G3 attacker only in the FL update runs,
  which carry no sensor fault, so nothing is mixed); FL-impact runs inject client 1 only (TEST windows). Client 2 is never
  injected (natural knee control).  Scenario ids `<key>__<dev|test>__c<client>`: 16 keys x 2 clients x 2 sets = 64 scenarios.
* Natural knee / end-of-discharge control (no injection): flag rates of every detector on the CLEAN windows 21-25 vs 2-20,
  client 2 (collapse in window 25: idx 14400-14999, target <= 10 from idx 14851) and, for contrast, clients 1 and 3. Rates only,
  no accuracy claim (`sensor_fault_results/knee_control.csv`).

## 4. Detection-only replay (screen.py)
For each scenario x client, all 25 windows are replayed sequentially exactly as `run_streaming_fl_and_detection` does it:
`ns.lstm_window_predict_and_metrics` (pre_err) -> `ns.detect_enabled_methods` (13 detectors, carried RM tau / ACI alpha /
calibration errors) -> `ns._build_shared_clean_eval_mask` -> calibration update. pre_err comes from the NATIVE raw-net
checkpoint of that window (local_only, seed 42, per client; trained on the clean history) applied to the CORRUPTED window: a
cheap, faithful proxy (the real run would train the net on corrupted history; that effect is measured separately in the FL runs).
Pre-validation: on the clean signals the replay must reproduce the native per-window flag counts (975 cells: 3 clients x 25 windows
x 13 detectors; `audits/screen_clean_equivalence.csv`); windows before the first injection are also asserted equal to the clean replay.
Metrics, per detector x scenario x client x placement (then pooled; no per-point independence is assumed):
* point precision / recall / F1 vs the EFFECTIVE mask in the injected windows; FPR on untouched rows of the SAME windows;
* event recall = share of true events with >= 1 flagged row within the event +-2 rows; event precision = share of predicted events
  (flag runs, gaps < 3 merged) overlapping a true event +-2; event-F1 = harmonic mean (pooled counts over placements/clients);
* detection delay = first flagged row (within event +-2) minus event start, mean over hit events, seconds;
* chance baselines on the SAME rows/events from the detector's flags in the CLEAN twin window (natural alarms): event recall /
  point recall of the clean twin; `event_lift`, `point_recall_lift` = difference (the detectors flag 1-30 % of clean rows);
* AUROC / AUPRC of the detector's continuous `level` array vs the effective mask over the injected windows (diagnostic; the level
  is not comparable across detectors; Isolation Forest / Quantile levels are not scores in the ROC sense);
* per-placement spread: sd / min / max over the (window, client) placements of event-F1 and point-F1 (`*_detection_by_placement.csv`).

## 5. Shortlist rule (predeclared; computed from DEV metrics only; written to `shortlist.json` before the test stage)
Mandatory: Robust Dyn-Dur, NMS, Local-Vol Corridor Consensus, Median / MAD, Quantile Thresholding. Plus the top-2 OTHER detectors by
the mean of scenario-level pooled event-F1 over dev target-channel scenarios with >= 1 true event; ties by mean point-F1, then name.
Use of the shortlist: the repair stage adds a repair variant driven by each shortlisted detector's mask; the detector-comparison
report highlights them. The detector x family matrix uses ALL 13 detectors on TEST placements; NO threshold, parameter, family,
severity or placement is changed after the dev stage (test metrics are never used for tuning; a bug found later is reported as
a deviation, not silently fixed).

## 6. Repair stage (TEST placements; screen.py)
On the corrupted test windows, with the same replay outputs: (a) NATIVE repair (`repair_window_hybrid`, Consensus mask score > 0,
severity = score, notebook cap 20 %, LSTM prediction from the replayed pre-net); (b) ORACLE repair with the effective truth mask
(upper reference; `oracle_capped` keeps the notebook's 20 % cap with severity |corrupted - clean|, `oracle_uncapped` removes the cap);
(c) repair driven by each shortlisted detector's mask; (d) no repair; (e) native repair on the CLEAN twin (natural false-repair
baseline). Metrics vs the CLEAN window on rows >= 30: MAE / RMSE on corrupted rows (before vs after) and on untouched rows;
false repair = rows changed by repair that were not corrupted; damaging repair = rows with |repaired - clean| > |corrupted - clean|;
jump count = |diff| > 2 after repair (clean windows have none or few: reported).

## 7. Forecast / FL impact (G1/G2), attack_runner.py `fl`
Full native pipeline `ns.run_streaming_fl_and_detection` UNCHANGED (notebook defaults, `run_control_validation=False`, no logs), corrupted
client-1 signals + clean clients 2-3, pass-through recorder (`instrument.install`) for the per-window predictions.
Grid (frozen): families spike_a8, stuck_300, dropout_0, noise_sd2, drift_p4 (client 1, TEST windows) x modes local_only / fedavg /
fedprox_inv_loss x seeds 42, 1042 = 30 runs. Metrics: native per_window (vs the corrupted target, shared clean mask) AND forecast error of
BOTH nets (raw-input net, repaired-input net) vs the CLEAN target on all rows >= 30 and on untouched rows, per client (corrupted 1;
benign 2, 3) over OOS windows 2-25, plus injected-window / non-injected split for client 1; baseline = the native clean run of the same
(mode, seed) recomputed with the same function from its stored predictions (`raw_replication/native/...`); persistence reference
(forecast = previous clean value) reported as the scale. Seeds 42 and 1042 are two repetitions, not independent samples.
A clean-control run through the same runner (identity attack) must reproduce the native per-window metrics exactly.

## 8. Model-update attacks (G3), attack_runner.py `update`
Attacker client 3. Both exchanged nets (seed_offset 0 raw, 5000 repaired) are attacked in every round (start round 1).
`_state_dict_weighted_avg` is wrapped to replace the attacker's local state (flat vector arithmetic; the global state of the step is stashed by wrapping
`federated_lstm_step`): signflip = qa27 `submit("signflip", sev=1)` (global - 1*(local-global)); scaling = qa27 `submit("scale", sev=10)`; inradius_bias =
global + median-benign-norm * unit(grad of mean forecast wrt all parameters on the attacker's own window, eval mode, torch RNG state restored).
Modes fedavg, fedprox_inv_loss x 3 attacks x seeds 42, 1042 = 12 runs; local_only = N/A. Metrics: OOS MSE (native per_window, raw and repaired
nets) of the benign clients 1-2 (and attacker client 3 reported separately) vs the native clean run of the same (mode, seed); damage ratio = attacked / clean;
forecast MSE vs clean target on all rows; attacker's normalised aggregation weight per round (fedprox_inv_loss: loss-based weight; is the attacker up/down-weighted);
update norms (honest vs submitted vs benign median) and L2 distance of the benign clients' pre-update global state from the clean-run state.

## 9. Uncertainty / reporting rules
Only descriptive spread: per-placement (window x client) and per-seed values are shown; no confidence intervals, no p-values over autocorrelated rows, no
independence between rows or windows is assumed. Every number carries client, target + unit, mode, family/severity, seed(s), baseline, artifact path.
No "accuracy on real data": the real-data flag counts are alarm rates. No universal winner is claimed.

## 10. Run bookkeeping
Every run writes `status.json` (COMPLETE / FAILED + exception; config hash); runners skip COMPLETE runs with the same config hash. Aggregated cell table:
`tables/all_cells.csv` (COMPLETE / NOT RUN + reason / N/A). Threads 3, <= 3 parallel processes.
