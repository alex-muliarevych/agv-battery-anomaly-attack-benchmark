# Risk audit — native notebook (Gate 1/2, 2026-11-23)
Label: OFFLINE-OK = acceptable for offline curation of a fully observed window; NOT-CAUSAL = invalid for an online/causal claim.

| # | Issue | Where | Severity | Label |
|---|---|---|---|---|
| R1 | Raw and repaired nets have different inits (seed vs seed+1000), different batch/dropout RNG (offset 0 vs 5000) and data-dependent early stopping ⇒ raw-vs-repaired difference mixes treatment with optimisation noise | l.2209-2212, 2368-2388, 593 | HIGH | confound |
| R2 | Repaired net evaluated on a REPAIRED input window; the repair used right anchors, centred stats and the future neighbour ⇒ the forecast for y[t] sees information from > t | l.2350-2357, 927, 887 | HIGH | NOT-CAUSAL |
| R3 | Boundary 3-point smoothing modifies UNFLAGGED neighbours (n_changed_not_flagged ≈ 40-110 per window) | l.885-887 | MEDIUM | OFFLINE-OK but undisclosed |
| R4 | Prediction scaling (median/MAD) fitted on the evaluated window incl. future rows | l.737 | LOW-MED | NOT-CAUSAL |
| R5 | "Clean" evaluation rows selected by AR+Consensus on the evaluated window itself; excludes level transitions (where errors are) ⇒ optimistic, not verified truth | l.683-709 | HIGH | selection bias |
| R6 | Residual LSTM with zero-init head = persistence at initialisation; target is an integer staircase (|Δ|≤2, ~91 % zero Δ) ⇒ persistence is the decisive baseline; MSE values are tiny in level² units | l.488-496 | HIGH | interpretation |
| R7 | Per-point Wilcoxon + Holm over autocorrelated rows ⇒ p-values not valid evidence | l.2099-2168 | MEDIUM | statistics |
| R8 | Many detectors flag 15-30 % of rows of a clean staircase (MAD collapse on quantized data); "anomaly counts" on real data are NOT accuracy (no manual truth) | l.1676-1724 | HIGH | interpretation |
| R9 | Threshold shown in native plots = mean of window thresholds; Consensus/RM/ACI boundaries vary per index | l.2552-2553 | MEDIUM | visualisation |
| R10 | Control validation spikes are injected into a pseudo-cleaned window (rolling-median outlier removal) and scored with the SAME window statistics; positives are 12 isolated ±6.5·MAD spikes only | l.1839-1966 | MEDIUM | narrow positive class |
| R11 | Huber (sklearn HuberRegressor convergence) and TDV counts are library-version sensitive (local sklearn 1.9.1 vs Colab); they feed Consensus votes ⇒ repaired-net trajectories differ | parity audit | MEDIUM | reproducibility |
| R12 | Timestamps dropped; 25 windows are index-based; client 2 has a 213 s gap and client 3 a 197 s gap inside used range | data registry | LOW | time base |
| R13 | Shortest-client truncation to 15000 cuts client 1/3 tails; client 2 discharges to battery_value 1 / ~30.6 V (end-of-discharge knee inside window 25) | load_and_prepare_clients | INFO | regime |
