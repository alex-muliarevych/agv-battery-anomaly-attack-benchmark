"""FROZEN protocol constants for Change 27 (Quality-Aware FedAvg: q = sensor-data quality, r = update trust).

Edited only through the dated amendments in docs/research/change27-research-protocol.md. ``protocol_hash()`` is stored in every result file.
AGV: ONE physical robot, three recorded sessions = three logical FL clients (seeds/windows are NOT independent replications).
"""
import hashlib
import json

# ---- aggregation rule  alpha_k = n_k q_k r_k / sum_j n_j q_j r_j   applied to norm-bounded updates
Q_MIN = 0.2                  # q in [Q_MIN, 1]
R_MIN = 0.1                  # r in [R_MIN, 1]
CLIP_KAPPA = 2.0             # update bound = CLIP_KAPPA * median_j ||d_j|| ; IDENTICAL in clipped-FedAvg, q-only, r-only, q x r (isolates q and r from clipping)
WEIGHT_CAP = 1.0             # no weight cap in the primary rule (concentration is REPORTED, not enforced)
# ---- r (update trust): peer-agreement audit, no server data
R_NORM_TAU = 2.0             # norm score = min(1, TAU * median_norm / norm)  (soft, applies beyond 1/TAU of the median... see trust.py)
R_COS_LO_HI = "ROUND-INDEXED honest envelope from clean dev control runs (3 dev seeds x 3 clients): lo[r] = min honest max-peer cosine at round r - 0.05; hi[r] = max(25th percentile, lo[r] + 0.10); dev false-positive rate (honest s_cos < 1) is reported. Reason: honest peer cosine collapses from ~0.8 (rounds 1-3) to ~0 (rounds 5-10), so a constant threshold is meaningless late"
# ---- q (sensor quality)
Q_SCALE_S = 0.5              # q = clip(1 - max(0, u - u0)/S, Q_MIN, 1): an excess-evidence rate of S (50 % of rows) maps to Q_MIN; S selected on dev (Amendment 2)
Q_U0 = "u0_k = client k's OWN evidence rate on its trusted commissioning period (first COMMISSION_FRAC of the session; never corrupted, never used for training/eval windows); RCX gates are fitted on the pooled commissioning periods only"
COMMISSION_FRAC = 0.10
BLOCK_S, TEST_ROLE, VAL_ROLE, ROLE_MOD = 600.0, 2, 4, 5   # partition I: block b = floor((t - t0)/600 s); b%5==2 test, b%5==4 validation, others train; windows must lie wholly in one block (purge)
KNEE_MV = 41000.0            # partition IK: sessions 1,2 keep only rows before the first V < KNEE_MV (clean reference); session3 keeps the whole body -> the knee is learnable only from session3
OLENA_VOTE_REGIME = 4        # regime-aware rule: an Olena flag is discounted when RCX passes (physics-consistent) and votes < 4/7
# ---- FL (identical to Change 25 Protocol B Full-LSTM: shape, optimiser, schedule)
FAMILY = "Full"
ROUNDS = 10
LOCAL_EPOCHS = 2
FEDPROX_MU = 0.01
FINAL_MODEL = "BEST pooled-client-validation round (primary, identical rule for every arm, as unified25.fed_train); LAST round reported as secondary and must agree in sign for a GO"
DAMP_C = 0.5                 # damped-FedAvg control: global step = DAMP_C x FedAvg step (a defence gain must beat this control)
# ---- seeds (disjoint from Changes 13-26)
DEV_SEEDS = (27901, 27902, 27903)       # development / calibration of r thresholds, q scale sanity; never in a result table
TRAIN_SEEDS = (27001, 27002, 27003)     # evaluation model seeds (paired across arms)
SENSOR_SEED = 27101                     # base for sensor-corruption seeds (per scenario: SENSOR_SEED + trial)
# ---- decision rule (reused from Change 25): macro mean over evaluation clients of the paired (A-B) mean abs-V MAE (mV)
MIN_EFFECT_MV, MIN_EFFECT_FRAC = 3.0, 0.03
CLEAN_COST_FRAC = 0.03       # RQ6: clean-data MAE must not be worse than FedAvg by more than 3 %
BOOT_REPS, BOOT_SEED = 2000, 27   # two-way bootstrap over cells AND seeds; a SUPPORTED call also needs the same sign in 3/3 model seeds


def protocol_dict() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper() and not k.startswith("_")}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True).encode()).hexdigest()

TRIM_F = 2                                                          # replication: trimmed-mean trims f = 2 per side (matches the public-battery f = 2 bound)
