# Change 30 — predeclared Phase B methods, tracks and hybrid rules (frozen BEFORE any DEV evaluation)

Written 2026-11-24 after Gate A0/A1 evidence (no detection result of any new method seen yet).
Inputs: `reports/11_OUR_METHODS_PORTABILITY_AUDIT.md` (W1), `source_audit/method_registry.csv` (W2).

## Facts that constrain the design
- Olena's target `battery_value_64` is an integer staircase (SoC-like, schema key `soc_pct`, marked derived-from-V);
  level ~= 0.00437*V_mV - 133 (Pearson 0.9995-0.9998 on her rows). V, I (mA), nav speed (m/s), wheel L/R (mm/s)
  exist on the same rows (lag 0), so cross-sensor checks are physically possible.
- RCX8 / ATX48 / VG8 never read the target. They forecast dV(t+60 s) in mV and gate on V/I/speed/wheel consistency.
  They were developed, tuned and validated on THESE SAME three sessions (Changes 13-28): nothing here is independent
  validation of them; all their cells are labelled "transferred frozen, developed on the same sessions".
- VG8 = V-free ridge + q99 current-speed gate routing to speed-only (not a slow-distortion detector). RCX = cross-sensor
  gate routing (not cross-model voting). Nothing of ours detects bounded slow V drift (C26 recall 0.01-0.05).

## Two attack-channel tracks (never pooled)
- Track T (target channel; Olena's task): Change 29 overlays on `battery_value_64` (16 families incl. 2 voltage-only
  controls), V/I/speed untouched. Applicable: Olena V2 detectors + Consensus, LVC (below). RCX8/ATX48/VG8 =
  NOT APPLICABLE (they do not observe the attacked channel) — reported as N/A, never as 0.
- Track V (sensor channels of our task): existing generators on V/I/speed/wheel (`rcr22/attacks.py::apply` S1-S9,
  C28 honest dropout/stuck-V, `rcr24/attacks3.py::attack3` adaptive families A-E, frozen specs), target untouched
  (assumption: the logger's level does not follow tampered V; the "SoC-consistent" V+level attack is out of scope and
  reported as a blind spot). Applicable: RCX8 gates (`qa27/quality.py::rcx_evidence`), VG8 gate, ATX48/RCX8/VG8
  forecasting (dV(t+60)), and Olena V2 detectors applied to the V series as generic univariate detectors with NO LSTM
  channel (lstm_errs = 0 -> Dyn-Dur without LSTM term, Consensus impulse path): label `OLENA-V2-ON-V (no LSTM)`.
  Adaptive (detector-aware) attacks are reported in a separate table from oblivious ones.

## New method LVC (level-voltage consistency) — NEW, not RCX/ATX/VG8, CAUSAL-POINT
- Calibration (no data of the evaluated client): OLS fit level = a*V_mV + b on all rows of the OTHER two clients'
  raw evaluation range (rows [1000,16000) of each file = Olena's 15000 rows), excluding client 2 rows with V < 38000 mV
  (documented knee/stale tail). Residual r_t = y_t - (a*V_t + b).
- Score: s_t = |median(r_{t-14..t})| (trailing 15-sample median, causal). Threshold thr = max(1.0, q0.999 of s on the
  calibration rows). Flag t if s_t > thr. Warm-up: first 14 samples of the series use the available trailing samples.
- Variant LVC-C (sensitivity, chosen or rejected on DEV only): same, but a, b fitted on the evaluated client's own
  windows 0-1 (rows 0-1199 of her range = trusted commissioning; never DEV/TEST/CONFIRM windows), thr as above
  computed on those rows.
- Expected blind spots (stated before testing): isolated spikes (median suppresses), "SoC-consistent" attacks,
  attacks smaller than ~1 level, natural knee where the level-V map bends (client 2, V < 38 V).

## Hybrid candidates (Track T unless noted). Union = OR of row flags. All masks evaluated with identical code.
- H0 best simple Olena baseline: Quantile Thresholding (C29 + V2 TEST evidence; fixed now, not re-selected).
- H1 Olena native: Local-Vol Corridor Consensus + native repair (`repair_window_hybrid`, cap 20%).
- H2/H3/H4 RCX8 / ATX48 / VG8 alone: Track V only (N/A on Track T).
- H5 Quantile + RCX8 -> Track V (Quantile on V) ; H5T Quantile OR LVC -> Track T.
- H6 Quantile + VG8 gate -> Track V.
- H7 Consensus + RCX8 -> Track V ; H7T Consensus OR LVC -> Track T.
- H8 Consensus + VG8 gate -> Track V.
- H9 native Consensus repair + LVC check -> Track T: rows flagged by Consensus are repaired natively; rows flagged ONLY
  by LVC are flagged (trust reduced) but NOT rewritten ("conservative").
- Routing hypothesis (Track T, H10): Quantile flags -> native repair; LVC flags -> flag-only; no other rule.
Repair policies for the B4 forecasting test (same operator isolates detector quality):
  P-native = `repair_window_hybrid` (cap 20%) on the candidate mask; P-nocap = same with cap off (DIAGNOSTIC);
  P-flag = no rewrite (raw input; flags only reported); P-oracle = true effective mask (UPPER BOUND only);
  P-LVC-recon = replace LVC-flagged target rows by round(a*V+b) (NEW, EXPLORATORY, labelled).

## Selection rule (DEV only; frozen in `protocols/hybrid_freeze.json` before TEST/CONFIRM)
Per track, a hybrid is shortlisted iff on DEV (pooled over families of its track, per-family table also kept):
(1) mean event-recall lift over its best component >= +0.10 on at least 2 families with no family losing > 0.05,
(2) clean-row FPR (unchanged rows of all DEV windows + natural clean windows) <= best component FPR + 0.01,
(3) natural-knee flag-rate ratio <= 1.5x the best component's.
At most 2 hybrids per track are shortlisted (ties: lower clean FPR, then simpler rule). If none passes, the final
candidate is the strongest simple baseline and the hybrid verdict is NO-GO. The forecasting test (B4) runs only for
shortlisted Track-T hybrids (Track V forecasting uses the frozen dV(t+60) LOSO evaluation already defined in C22-C24).
