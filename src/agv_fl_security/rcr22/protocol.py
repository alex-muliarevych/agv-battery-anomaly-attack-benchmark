"""FROZEN protocol constants for change 22 (exploratory hypothesis generation; see design.md).

Edited only before the freeze tags. ``protocol_hash()`` is written into every results file. Items marked
DEV-SELECTED are filled by ``scripts/run_change22.py dev`` on DEV seeds and frozen in ``frozen_selection.json``
before the first EVAL seed is run.
"""
import hashlib
import json

HORIZON_S = 60.0
# Predictor: change-13 group-B Huber ridge, hyper-parameters fixed A PRIORI (not selected; change-13 C1 default).
RIDGE_ALPHA = 0.1
RIDGE_LOSS = "huber"
SPLIT = "LOSO"                   # primary: train on the two other sessions (all rows), test on the held-out session
DEV_SEEDS = (100, 101, 102)
EVAL_SEEDS = (0, 1, 2, 3, 4)
BLOCK_S = 600.0                  # bootstrap block, contiguous in time
BOOT_REPS = 2000
BOOT_SEED = 22
R_ATTACKER_MV_PER_A = 180.0      # attacker's fixed knowledge of the V-I coupling (documented 175-188 mV/A)

# Scenario matrix (all inference-time sensor corruption of the HELD-OUT session, placed BEFORE cleaning).
# kind, amplitude (mV), period (s), exposure (fraction of time), block (s), current coupling gain
SCENARIOS = {
    "N0_null":        dict(kind="null"),
    "S1_spike1500":   dict(kind="spike", amp=1500.0, frac=0.01),
    "S2_offset300":   dict(kind="offset", amp=300.0, frac=0.30, block_s=120.0),
    "S3_drift400":    dict(kind="drift", amp=400.0, frac=0.30, block_s=300.0),
    "S4_bump400":     dict(kind="bump", amp=400.0, frac=0.30, block_s=120.0),
    "S5_osc30_a300":  dict(kind="osc", amp=300.0, period_s=30.0, frac=0.30, block_s=600.0, couple=0.0),
    "S6_osc30_a500":  dict(kind="osc", amp=500.0, period_s=30.0, frac=0.30, block_s=600.0, couple=0.0),
    "S7_osc30_a500c": dict(kind="osc", amp=500.0, period_s=30.0, frac=0.30, block_s=600.0, couple=1.0),
    # Amendment 1 (before any eval seed): current-only attack and a speed-consistent V+I+speed attacker
    "S8_osc30_i500":  dict(kind="osc", amp=500.0, period_s=30.0, frac=0.30, block_s=600.0, couple=1.0, v=0),
    "S9_osc30_vis":   dict(kind="osc", amp=500.0, period_s=30.0, frac=0.30, block_s=600.0, couple=1.0, spd=1),
}
K_ATT_A_PER_MS = 4.24            # attacker's knowledge: OLS slope of current on navigation speed (A per m/s)
SPD_MAX_SHIFT = 0.15             # attacker may shift navigation speed by at most this (m/s); speed clipped to [0, 0.2995]
SPD_CAP = 0.2995
CS_WIN_ROWS = 30                 # causal rolling window (rows ~ s) of the current-speed / wheel-speed residuals
CS_Q = 0.999                     # alarm threshold = this quantile of the clean training residual (not tuned)
# Informativeness floor on the reference arm's excess error (declared before any eval run)
INFORMATIVE_MIN_MV = 10.0
INFORMATIVE_MIN_FRAC = 0.05      # of clean raw MAE
# Candidate screens
GATE_MIN_REDUCTION = 0.20
GATE_MAX_CLEAN_TAX = 0.05
GATE_MIN_SESSIONS = 2
# Arms / grids (DEV-SELECTED where noted)
MEDIAN_K = (3, 5, 9, 15)         # causal median pool; eligible iff dev clean tax <= GATE_MAX_CLEAN_TAX
GATE_KAPPA = (4.0, 6.0, 8.0)     # CR-QGRF gate threshold; DEV-SELECTED by min mean excess on S5/S6, tax <= 5 %
TRIVIAL_ARMS = ("vfree", "sonly")  # Amendment 1: always-V-free (I+speed) and speed-only models; pool members if tax <= 5 %
# Adaptive attack search (against each defence separately, equal budget, DEV seeds only)
ADAPT_AMP = (100.0, 200.0, 300.0, 500.0)       # attacker magnitude cap 500 mV
ADAPT_PERIOD = (20.0, 30.0, 45.0, 60.0)
ADAPT_COUPLE = (0.0, 0.5, 0.75, 0.9, 1.0)
ADAPT_SPD = (0, 1)               # also move navigation speed consistently with the injected current (limited by speed range)


def protocol_dict() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True).encode()).hexdigest()
