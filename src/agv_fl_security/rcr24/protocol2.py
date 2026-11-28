"""FROZEN Phase 2 protocol for Change 24 (joint recovery + routing). Written and tagged `change24-phase2-protocol` before any DEV2/EVAL2 run.
Phase 1 constants (protocol.py) are untouched. Exploratory: the same three sessions of one AGV have been examined repeatedly.
"""
import hashlib
import json

DEV_SEEDS = (700, 701, 702)                 # fresh: disjoint from 0-4, 100-102, 200-204, 300-302, 400-402, 500-502, 600-604, 1000+ (ATX aug)
EVAL_SEEDS = (800, 801, 802, 803, 804)
HONEST_SEEDS = EVAL_SEEDS
CAL_SEED = 2000                             # training-only masked-reconstruction calibration injections (never DEV/EVAL)

# G: current-speed gate threshold = this quantile of TRAINING clean residuals (Phase 1 / RCX used 0.999). Chosen from a clean
# false-positive budget; the attack position was SEEN in a probe diagnostic (docs/generated/c24/phase2/diag_partial_coupling.json).
G_Q = 0.99
G_Q_ALT = {"G98": 0.98, "G995": 0.995}
# B: recovery-reliability gate. Masked-reconstruction calibration on the two TRAINING sessions of each LOSO fold: V-only offset faults of
# CAL_AMP mV in blocks of CAL_LENGTHS seconds are injected, the causal physics recovery (run_gate) is run, and the q90 absolute V error is
# tabulated by seconds-since-flag-onset (bin edges CAL_EDGES). A recovered V is trusted while the run is shorter than L* = left edge of the
# first bin whose q90 error exceeds RELIAB_TOL_MV (0 if the first bin already does => B == RCX).
CAL_AMP = 400.0
CAL_LENGTHS = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0)
CAL_EDGES = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 1e9)
CAL_FRAC = 0.10
RELIAB_TOL_MV = 10.0                        # strict tolerance = the informativeness floor; a priori
RELIAB_TOL_ALT_MV = 50.0                    # lenient tolerance ~ half the forecast clean MAE (105.6 mV): declared BEFORE DEV after the training-only
                                            # calibration table showed the strict one abstains everywhere (lstar = 0, B == RCX). No third value.

# Arms. Adaptive DEV search (175 candidates, Phase 1 grid, per (defence, tier)) for ADAPT_ARMS; others evaluated on counterpart attacks.
ADAPT_ARMS = ("vfree", "sonly", "RCX8", "ATX48", "G8", "VG8", "GATX48", "C2", "B", "B50", "RACR", "RACR50", "G98", "G995")
# VG8 = V-free + q99 current gate (route to speed-only), no V-I gate: the plain current-gate control. G98/G995 = G8 with q98/q99.5 threshold (POST-HOC sensitivity).
# Amendment 2 (after the independent critique, before any EVAL2 run; the first DEV2 run was discarded): see design.md.
OFFLINE_ARMS = ("OL+RCX8", "OL+G8")         # Olena native chain, OFFLINE (look-ahead); never in a causal headline table
OFFLINE_PARENT = {"OL+RCX8": "RCX8", "OL+G8": "G8"}
REF_ARMS = ("raw", "med9")
SCENARIOS = ("S1_spikes", "S2_smooth_drift", "S3_current_only", "S4_partial_coupling", "S5_mixed", "S6_coordinated")
# New exploratory screen (Phase 2). Practical baseline = per-tier worst case of the best TAX-ELIGIBLE arm among {vfree, RCX8, ATX48 if tax<=5 %}.
MIN_REDUCTION = 0.20
MIN_ABS_MV = 10.0
MAX_CLEAN_TAX = 0.05
MIN_SESSIONS = 2
HONEST_FLOOR_MV = 10.0
BASELINE_POOL = ("vfree", "RCX8", "ATX48")      # + G8, VG8 for any recovery/reconstruction-specific claim (RECOVERY_PARENT)
RECOVERY_PARENT = {"B": "RCX8", "B50": "RCX8", "RACR": "G8", "RACR50": "G8", "C2": "G8"}   # a recovery arm must beat its parent AND VG8 by the same rule


def protocol_hash() -> str:
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper()}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
