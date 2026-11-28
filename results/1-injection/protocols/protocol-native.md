# Protocol — NATIVE reproduction track (Change 29, r1-20261122) — FROZEN at Gate 1 (2026-11-23)

Source: frozen notebook `Anomaly&FL.ipynb` sha256 7c181f9c…7916, single cell exec'd verbatim
(`src/agv_fl_security/injection/native_loader.py`, cell sha256 dc4056f3…3774). Instrumentation = pass-through wrappers
(`instrument.py`), tested to be RNG-neutral (tests/test_olena29_native.py; smoke2b no-instrument run identical counts).
Runner `runner_native.py` replicates main() for one (mode, seed). All Config fields are notebook defaults except
data/results paths.

## Data path (native)
var_list → build_col_names (230 cols; inserts at 34 and 174) → read CSV, timestamp parse, dropna, sort → numeric →
trim first 1000 rows → truncate all clients to min length (client 2: 15187) then to 25×600 = 15000 → ffill/bfill/0 →
plain numpy arrays (timestamps dropped; map saved in data_registry/timestamp_map.parquet). Target
`fh6000ens_energy_signalsbattery_value_64` (integer, unit undocumented); voltage `..._cell_voltage_63` (integer,
plausibly mV) passed only to the Consensus regime gate.

## Per window (600 points, step 600, 25 windows; window 1 = warm-up, 2..25 = "prequential OOS")
1. Raw net predicts the window (pre-update) → pre_err = |y - ŷ| (rows ≥ 30). Scaling: median/MAD of THIS window.
2. 13 detectors on the raw window (Consensus also uses pre_err and voltage); RM tau / ACI alpha / calibration errs carry over.
3. Repair mask = Consensus score>0, capped to 20 % by severity; repair_window_hybrid (anchors left AND right, short gaps
   ≤3 linear, long gaps bridge+0.25·LSTM clipped to 3.5·MAD; boundary cosine taper; 3-point smoothing of the
   unflagged neighbours).
4. Shared "clean" mask = rows ≥ 30 not within ±2 of AR or Consensus flags (fallback all rows if < 20).
5. Metrics: raw net on raw input vs raw target; repaired net on REPAIRED input vs RAW target; both on the clean mask.
6. Train: raw net on raw window (init seed, batch seed offset 0); repaired net on repaired window (init seed+1000,
   offset 5000). warm-up 8 / OOS 6 epochs with early stopping (min 3, tol 1.5 %, patience 2). local_only: per-client
   models, update clamped to L2 2.5. fedavg: n-weighted average. fedprox_inv_loss: FedProx μ=0.05 + weights
   n/max(loss, median loss)^0.35; epochs reported clipped to median±1.
7. Final per-method mask = vote ratio ≥ 0.30 (windows do not overlap ⇒ equals the per-window flag); method_thresh in
   plots = MEAN of window thresholds (native plot artefact, not the decision boundary).

## Matrix (executed 2026-11-23): 3 modes × 3 seeds (42, 1042, 2042) × 3 clients, control validation on,
per-step logs/plots for seed 42 (main() semantics). Outputs: raw_replication/native/<mode>/seed<seed>/.
Parity: raw_replication/native/_summary/native_oos_summary_parity.csv, audits/parity_<mode>_seed42.csv.
