# C1 freeze — final candidates and confirmatory protocol (written BEFORE any CONFIRM data were read)

Inputs to this decision: `protocols/hybrid_freeze.json` (DEV screen: all 6 predeclared hybrids FAIL the frozen rule →
both shortlists EMPTY → hybrid verdict NO-GO per `hybrid_predeclare.md`), reports 07 (V2 detectors), 12 (LVC, Track V),
Gate A review `reviewer_reports/phase_a_review.md`. CONFIRM overlays: `protocols/confirm_freeze.json`
(sha256 75c741b0…2aee; 32 scenarios, windows {6, 11, 16, 21}, clients 1 and 3, master seed 30) — untouched so far.

## Frozen candidates (Track T, target channel; no re-tuning after this point)
| role | id | definition (frozen) |
|---|---|---|
| simple forecasting baseline | PERS | persistence y(t−1) |
| best Olena single detector (H0) | QUANT | V2 Quantile Thresholding, native config |
| Olena native system (H1) | CONS | V2 Local-Vol Corridor Consensus + native repair (cap 20 %), native config |
| strongest independent comparator | LVC | level–voltage consistency, LOSO calibration, thr = max(1, q0.999) (NEW, not RCX) |
| hybrid | — | none passed the frozen DEV rule → NO-GO; QUANT∪LVC (H5T) is carried ONLY as a descriptive, EXPLORATORY row; no claim may be based on it whatever its CONFIRM result |
Track V: RCX8-union and VG8 gate (LOSO as frozen) vs OLENA-V2-ON-V: confirmatory evaluation NOT RUN (their prior
validation used these same sessions; Track V numbers stay "independent B2, transferred frozen"); recorded as a limitation.

## Confirmatory measurements on CONFIRM (all pre-specified)
1. Detection, every candidate: point P/R/F1, event-recall lift and point-recall lift over the clean twin, FPR on
   unchanged rows, delay (C29 `window_metrics`), per family and pooled; natural clean flags reused from DEV-free sources.
2. Repair (same operator `repair_window_hybrid`, cap 20 %) driven by each candidate mask, plus no repair, oracle-cap and
   oracle-nocap (upper bounds), plus P-LVC-recon (LVC rows ← round(a·V+b), EXPLORATORY): RMSE/MAE on corrupted rows,
   untouched-row damage.
3. Forecasting (complete effect): full V2 native pipeline, fedavg, seeds 42 and 1042, client-1 target corrupted with
   the CONFIRM overlays of families spike_a8, dropout_0, drift_p4, offset_p2, step_p5, plus a no-fault run; repair
   source policies: CONS (native), QUANT, LVC, H5T (exploratory), LVC-recon (exploratory). Metric: all-valid MSE vs the
   CLEAN target for Net1/Net2/Net3 and persistence, attacked and benign clients, ratio to the clean run.
Primary confirmatory comparisons (directional hypotheses stated now): (a) LVC event-recall lift > QUANT on
step/offset/drift families and LVC natural flags ≤ QUANT; (b) QUANT > LVC on spike/dropout; (c) forecasting: no
candidate policy beats persistence on all-valid rows under faults unless its repair removes the corrupted input.
Statistics: paired by (family, client, window, seed); CIs with the corrected bootstrap of Gate A fix B1.
