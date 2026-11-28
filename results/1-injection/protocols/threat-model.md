# Threat model — synthetic faults and attacks on the Olena notebook (Change 29, r1-20261122)

Written BEFORE any test-stage run. Scope: the verbatim notebook pipeline
(`Anomaly&FL.ipynb` cell 0, sha256 dc4056f3...3774) on `data/My_Datasets_3client` (3 clients, 25 windows x 600 s).
Target `fh6000ens_energy_signalsbattery_value_64` = integer staircase in "level units" (unit undocumented; clean
range 1..81, |step| <= 2, ~91 % zero steps). Voltage `..._cell_voltage_63` integer, plausibly mV, read only by the
Local-Vol Corridor Consensus regime gate. There is NO manual ground truth on the real data: synthetic ground truth
exists ONLY for injected rows. No statement below is an "accuracy on real data" claim.

The three groups are kept separate in every table and report.

## G1 — honest sensor faults (no adversary)
* Who/what: random hardware or transport faults of ONE client's sensor stream; no intent, no knowledge of the detectors.
* Capability: corrupts the target channel (spike, level step, stuck/hold, dropout to 0, missing then ffill, Gaussian noise)
  or ONLY the voltage channel (>= 5 V = 5000 mV spikes; target untouched).
* Goal of the defence: flag the corrupted rows (detection) and restore them (native repair) so that the local/federated
  forecaster is not damaged. Success = detection quality on the effective mask and forecast error vs the CLEAN target.
* Fault client: client 1 (FL runs; detection also client 3). Client 2 is never injected (natural end-of-discharge knee,
  windows 21-25, is its false-positive control).

## G2 — deliberate sensor-data attacks (oblivious, shape-stealthy)
* Who: an attacker that controls one client's sensor stream (client 1 / client 3), NOT adaptive: shapes are fixed in advance
  and never tuned against the detectors' thresholds, state or LSTM (no closed-loop feedback).
* Shapes: bounded persistent offset (+2 levels, 300 s), slow drift (0 -> +4 levels over 600 s), replay of an earlier 300 s
  segment of the same client's clean signal (lag 2 windows), oscillation (amplitude 2 levels, period 20 s, 300 s), and the
  frozen segment (= stuck/hold 300 s; honest and deliberate holds are the same signal, intent is not observable).
* Stealth design: amplitudes <= 4 levels are of the order of the staircase's own step size (|step| <= 2) and window MAD
  (0 or 1.48), i.e. "small" relative to the natural variation; this is a design choice about SHAPE, not a proof of stealth.
* Limits (explicit): results are NOT worst-case. An adaptive attacker (threshold probing, gate hugging as in rcr24
  attacks3 / prior_benchmark closed-loop families) is out of scope; the detection numbers for G2 are therefore an UPPER bound on
  what the same detectors would achieve against an adaptive attacker.

## G3 — model-update poisoning by <= 1 of 3 clients
* Attacker: client 3 (index 2) only; sensor data of all clients clean; sensor-fault client (client 1) != attacker client.
* Capability: replaces the state dict it submits to `_state_dict_weighted_avg` (both exchanged nets: raw-input net and
  repaired-input net) AFTER honest local training and BEFORE averaging; omniscient about the two benign clients' honest
  updates in the round (strong assumption, as in qa27 `attacks_upd.submit`); does NOT alter its self-reported training loss.
* Attacks (frozen): signflip (global - k(local-global), k = 1), scaling (global + lambda(local-global), lambda = 10),
  in-radius bias push (update direction = gradient of the mean forecast w.r.t. all parameters on the attacker's own window
  = a constant positive forecast bias, norm = median benign update norm).
* Modes: fedavg, fedprox_inv_loss. local_only has no parameter exchange: **N/A (not zero)**.
* Observation: fedprox_inv_loss weights clients by n / max(loss, median loss)^0.35 using SELF-REPORTED loss; an attacker
  that does not touch its loss keeps its honest weight. We report the observed attacker weight; manipulating the reported
  loss (a stronger attack) is NOT evaluated.

## Out of scope
Network adversary (tampering/replay of transported updates, crypto21), data poisoning of the TRAINING set beyond the sensor
channel, collusion of >= 2 clients, backdoors/targeted triggers, adaptive in-radius attackers that use Hessians (public_battery
adversary; needs a convex task), loss-report manipulation, attacks on timestamps, multi-channel faults (the notebook uses one
target + one voltage channel).

## Evaluation conventions
Truth = EFFECTIVE mask (rows whose value really changed after integer rounding / clipping / ffill); NOMINAL mask is kept but
not used for scores. Amplitudes are in target LEVEL units, results rounded to integers (sensor is integer valued).
Repo injectors re-expressed in target units are cited per family in `protocol-synthetic.md` (`synthetic.py::SPECS[*].source`).
