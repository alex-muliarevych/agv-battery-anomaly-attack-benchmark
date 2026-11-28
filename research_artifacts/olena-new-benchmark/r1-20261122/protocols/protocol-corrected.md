# Protocol — CORRECTED evaluation track and DIAGNOSTIC controls (Change 29, r1-20261122)

Owner: Oleksandr Muliarevych. Status: DRAFT v1, to be frozen at Gate 1 together with protocol-native.md.
Everything in this track is labelled CORRECTED or DIAGNOSTIC. It never overwrites or relabels the NATIVE track.

## Task (unchanged from native)
- Target `fh6000ens_energy_signalsbattery_value_64` ("battery_value"), integer-valued, unit undocumented in
  var_list (reported as "level units", never mV/%). Voltage `..._cell_voltage_63` is context only (regime gate).
- 3 clients, 15000 points each (native load: trim 1000, numeric, truncate to 25×600, ffill/bfill/0).
- 1-step-ahead forecast of y[t] from y[t-30:t] (lstm_seq_len 30), ~1 s sampling with a few gaps (data-registry).
- 25 non-overlapping windows of 600; window 1 = warm-up; windows 2..25 = out-of-sample (test-then-train).

## Why a corrected track (from the Gate-1 risk audit)
1. Raw net and repaired net have different initial weights (seed vs seed+1000) and different minibatch/dropout RNG
   (seed_offset 0 vs 5000) and data-dependent early stopping ⇒ raw-vs-repaired differences mix treatment and noise.
2. The repaired net is evaluated on a REPAIRED input window whose repair used the whole window (right anchors,
   centred rolling stats, 3-point boundary smoothing with the future neighbour) ⇒ not a causal forecast.
3. Robust scaling (median/MAD) for prediction is fitted on the evaluated window itself (incl. future rows).
4. The "clean" evaluation subset is chosen by AR + Consensus detections on the evaluated window ⇒ selected rows,
   not verified truth; excludes level transitions where forecasting is hard.
5. The forecaster is residual with a zero-initialised head ⇒ at init it IS persistence; persistence is the
   decisive baseline on a quantized staircase.
6. Per-point Wilcoxon over autocorrelated rows overstates significance.

## Variant factors (each run records its full factor tuple; native = all factors at NATIVE)
| factor | NATIVE | CORRECTED / DIAGNOSTIC levels |
|---|---|---|
| init | raw seed, rep seed+1000 | `paired`: both nets from torch.manual_seed(seed) |
| batches | offsets 0 / 5000 | `paired`: both offset 0 (same randperm + dropout stream; same n_samples per window) |
| epochs | early stopping (native) | `fixed`: patience disabled ⇒ warm-up 8, OOS 6 epochs for both nets |
| repair | native hybrid (Consensus mask) | `none` (repaired net trains on raw = pure init/batch noise control); `no_smoothing` (skip _apply_boundary_smoothing); `causal` (left anchor only, no future values; DIAGNOSTIC implementation, labelled) |
| eval input | raw→raw net, repaired→rep net | `raw_input`: both nets predict from the RAW past window (deployment view: repair cannot see the future) |
| eval rows | shared AR+Consensus clean mask | `all_valid`: all rows idx ≥ 30 in each OOS window (primary); clean-mask = sensitivity view |
| scaling | fitted on evaluated window | `past`: median/MAD of the previous window (causal); training scaling unchanged (training happens after the window is observed) |
| FL aggregation | fedavg; fedprox_inv_loss (FedProx μ=0.05 + n/loss^τ) | add `fedprox_std` (FedProx μ=0.05, weights = n_c), reported separately from fedprox_inv_loss |

Primary CORRECTED configuration ("C1"): init=paired, batches=paired, epochs=fixed, repair=native, eval input=raw_input,
eval rows=all_valid, scaling=past. Secondary "C1-nativeinput": same but eval input native (shows how much of the
native benefit is the repaired-input evaluation). Diagnostic set for Stage 2 (client-2 root cause): one-factor-at-a-time
from NATIVE: init paired; batches paired; epochs fixed; repair none; repair no_smoothing; eval rows all_valid;
eval input raw. All on 3 modes × 3 seeds (identical to native seeds 42, 1042, 2042).

## Baselines (computed on exactly the same rows)
- Persistence ŷ[t] = y[t-1] (raw past). Rolling median of last 5 raw values. Range filter: persistence of the last
  value that lies within ±k·MAD(diff) of the previous accepted value (k=4, fixed a priori).

## Metrics and statistics
- Per (mode, seed, client, window): MSE, MAE, RMSE on all_valid rows (primary) and clean-mask rows (sensitivity),
  skill vs persistence = 1 − MSE_model / MSE_persistence (NaN if MSE_persistence = 0, reported as count).
- Unit of inference: OOS window (24 per client) nested in seed (3). Uncertainty: paired differences rep − raw,
  95 % CI by hierarchical bootstrap (resample seeds, then windows within seed; 2000 draws, rng 29029). No per-point tests.
- Repair benefit "survives matched comparison" iff the C1 paired difference CI excludes 0 in the benefit direction AND
  the `repair=none` control difference CI includes 0 (i.e. the effect is not init/batch noise).
- No model selection or threshold tuning on these metrics; all settings above are fixed before the corrected runs.
