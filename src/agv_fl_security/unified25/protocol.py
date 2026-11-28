"""FROZEN protocol constants for Change 25 (unified 60 s forecasting: training-time cleaning, LSTM, federated learning).

Written before any Change-25 model or result. Edited only through documented amendments in
docs/research/change25-unified-protocol.md. ``protocol_hash()`` is stored in every result file.
One physical AGV, three recorded sessions: seeds / windows are NOT independent replications.
"""
import hashlib
import json

HORIZON_S = 60.0
CONTEXT_S_ = 60.0                # feature look-back (= forecast13 CONTEXT_S)
SEQ_K = 60                       # LSTM input: 60 steps on a 1 s grid, step k = last sample at or before t-(59-k) s (causal, no interpolation)
V_SCALE_MV = 100.0               # voltage inputs are (V(t-k) - V(t)) / 100 mV; target dV / 100 mV (no absolute-level input to dV heads)
TRAIN_STRIDE = 3                 # LSTM/FL training uses every 3rd eligible decision row (heavy overlap); evaluation uses ALL eligible rows
# LSTM (architecture shape fixed a priori from V20.9: stacked LSTM 64 + 32, Huber, small lr; NO hyper-parameter search)
HIDDEN = (64, 32)
DROPOUT = 0.1
HUBER_DELTA = 1.0                # in scaled units (= 100 mV)
LR = 1e-3
BATCH = 256
MAX_EPOCHS = 30
PATIENCE = 5
TRAIN_SEEDS = (25001, 25002, 25003)
ATTACK_SEEDS = (25101, 25102, 25103)          # fresh: disjoint from every seed used in Changes 13-24 and Article A
# Protocol A
FOLDS = ("session1", "session2", "session3")  # held-out session; train = the other two (LOSO)
INNER_TRAIN_FRACTION = 0.75                   # change-13 nested_rows: inner train / inner val inside each TRAINING session
# Amendment 2 (after the smoke diagnostic that Olena flags only the last 5-25 % of each session, so the nested 75/25 split gives bit-identical raw/FO training rows):
# LOSO inner validation = interleaved 600 s blocks (every 5th block) of the TWO TRAINING sessions with purge (a window must lie wholly inside one block span);
# training rows therefore include the end-of-discharge region where cleaning acts. Ridge-blk (matched comparator) uses the same train windows.
BLOCK_S, VAL_EVERY = 600.0, 5
# Protocol B
B_FRACTIONS = (0.6, 0.2, 0.2)                 # change-13 split_rows (gap 360 s between segments)
FL_ROUNDS = 10
FL_LOCAL_EPOCHS = 2
FEDPROX_MU = 0.01
# Attack registry (inference-time sensor corruption of the evaluated session, BEFORE any cleaning)
C22_SCENARIOS = ("S1_spike1500", "S2_offset300", "S3_drift400", "S4_bump400", "S5_osc30_a300", "S6_osc30_a500",
                 "S7_osc30_a500c", "S8_osc30_i500", "S9_osc30_vis")
C24_FIXED = ("S1_spikes", "S2_smooth_drift", "S3_current_only", "S4_partial_coupling", "S5_mixed", "S6_coordinated")
HONEST = ("HI1_spike", "HI2_dropout", "HI3_stuck", "HI4_bias", "H1_dropout0_5s", "H2_stuck_10s", "H3_voffset60")
# Anchors for absolute future voltage Vhat = anchor(t) + dVhat
# ---- Amendment 1 (pre-compute review; no result existed): definitions, decision rules, missing constants
KAPPA = 8.0                      # RCX gate threshold (as Change 22 RCX8)
OPTIMIZER = "adam (state reset at every local round / every fit)"
FL_WEIGHT = "number of TRAIN windows after TRAIN_STRIDE"
SCALER_FIT = "inner-train rows of the training sessions (A) / train segments (B)"
BOOT_REPS, BOOT_SEED, BOOT_BLOCK_S = 2000, 25, 600.0
VOLTAGE_ATTACKS = ("S1_spike1500", "S2_offset300", "S3_drift400", "S4_bump400", "S5_osc30_a300", "S6_osc30_a500", "S7_osc30_a500c",
                   "S9_osc30_vis", "S1_spikes", "S2_smooth_drift", "S4_partial_coupling", "S5_mixed", "S6_coordinated")   # V channel modified
CURRENT_ATTACKS = ("S8_osc30_i500", "S3_current_only")                                                                   # V untouched, I modified
HONEST_SET = HONEST
ATX_TRAINING_FAMILIES = ("S6_osc30_a500", "S7_osc30_a500c", "S9_osc30_vis", "S5_osc30_a300")   # overlap the ATX augmentation grid (osc); marked in tables
CLEANED_MEANS = "FO (feature-only) for P1,P2,P5,P9,P10; FT is exploratory everywhere"
# Decision rule (identical for every primary). effect = macro mean over the 3 sessions of the per-session paired difference
# (A - B) of mean abs-V MAE (mV, 'obs' anchor, headline) over the named attack set, averaged over attack seeds.
# SUPPORTED   : A better than B by >= max(3 mV, 3 % of B) in the macro mean AND better in 3/3 sessions AND session-pooled 600 s block-bootstrap 95 % CI < 0.
# HARMFUL     : the mirror image.  INCONCLUSIVE otherwise.  Worst observed single (scenario, session) outcome is reported separately (not a bound).
# Vocabulary: 'consistent in k/3 sessions' only; no p-values/independence claims (n = 3 sessions of one AGV). The same rule is also evaluated on the
# deployable 'gate' anchor (secondary) and the per-window decomposition anchor-error / dV-error is always reported.
MIN_EFFECT_MV, MIN_EFFECT_FRAC = 3.0, 0.03
ANCHORS = ("obs", "gate", "rec", "oracle")   # gate = causal gate-cleaned V (Q.clean_arm E8) deployable anchor; rec = Olena (OFFLINE, noncausal, uses future rows); oracle diagnostic
OFFLINE_REFERENCE = "Every arm that uses Olena reconstruction at INFERENCE (L1, L3, OL+RCX-L, rec anchor) is an OFFLINE reference: the chain self-calibrates on and recovers with the whole series, so rec(t) may use samples after t, including the target interval. These are NEVER called 'improves/beats' a causal arm; P6 and P8 are descriptive offline references."
SKILL_GATE = "LSTM must beat persistence on inner-val (A) / validation segment (B) MAE per fold; recorded, but test results are reported for every model unfiltered"
RIDGE_INNER_STRIDE = TRAIN_STRIDE  # matched comparator uses the same stride-3 rows as the LSTM (all-inner-rows Ridge also reported)
FT_ORDER = "clean the training series first, then (ATX) augment the cleaned series; FT labels from the cleaned V; ATX under FO keeps original labels"
# Primary comparisons (pre-registered; everything else is exploratory)
PRIMARY = ("P1 RCX8 trained on Olena-cleaned (feature-only) vs RCX8 original: attacked and clean abs-V MAE, macro over sessions",
           "P2 ATX48 trained on Olena-cleaned (feature-only) vs ATX48 original",
           "P3 feature+target cleaning vs feature-only cleaning (RCX8 and ATX48)",
           "P4 LSTM-Full vs Ridge-Full matched on inner-train rows: clean abs-V MAE",
           "P5 LSTM-Full L2 (clean-trained) vs L0 under voltage attacks (excess MAE)",
           "P6 [OFFLINE REFERENCE, descriptive] LSTM-Full L1 (Olena inference cleaning) vs L0 under VOLTAGE_ATTACKS",
           "P7 LSTM routing (RCX-L) vs LSTM-Full: excess MAE",
           "P8 [OFFLINE REFERENCE, descriptive] OL+RCX-L vs EACH parent (RCX-L and OL-LSTM-Full) separately: conjunctive",
           "P9 FedAvg-CLEANED vs FedAvg-RAW (test MAE, attacked and clean)",
           "P10 FedProx-CLEANED vs FedProx-RAW",
           "P11 FedAvg/FedProx vs centralised vs local-only (RAW)")
OLENA_SPAN = "pre-tail rows of the series (stale tail kept raw); each series self-calibrated alone (Olena chain unchanged, client1/R08 constants)"


def protocol_dict() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True).encode()).hexdigest()
