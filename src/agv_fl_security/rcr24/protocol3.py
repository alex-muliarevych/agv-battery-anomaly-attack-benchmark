"""FROZEN Phase 3 protocol for Change 24 (adaptive validation of VG8 / reconstruction-vs-routing). Written and tagged before any DEV3/EVAL3 run.
Phase 1/2 constants (protocol.py, protocol2.py) are untouched. Exploratory: the same three sessions of ONE AGV have now been examined repeatedly; new seeds
are new attack placements on the same three series, not new robots. The label PROMISING - INDEPENDENTLY VALIDATED is therefore unreachable by construction.
"""
import hashlib
import json

import numpy as np

from . import protocol2 as P2

DEV_SEEDS = (3100, 3101, 3102)              # fresh: disjoint from 0-4,100-102,200-204,300-302,400-402,500-502,600-604,700-702,800-804,1000+,2000
EVAL_SEEDS = (3200, 3201, 3202, 3203, 3204)
HONEST_SEEDS = EVAL_SEEDS
DEV_HONEST_SEEDS = DEV_SEEDS
POOL_SEED = 3001                            # rng seed of the candidate sampler (fixed before any DEV3 run)
HELD = ("session1", "session2", "session3")

# Arms. VG<q> = V-free members + current-speed gate at training quantile q (route to speed-only on flag) + wheel gate; no V-I gate. VG8 is the ORIGINAL (post-hoc q99)
# Phase 2 control; VG98 / VG995 / VG999 are its threshold-sensitivity siblings (all four pre-declared here; no other thresholds are run).
VG_Q = {"VG98": "q98", "VG8": "q99", "VG995": "q995", "VG999": "q999"}
ARMS = ("raw", "vfree", "sonly", "RCX8", "ATX48", "G8", "C2", "VG98", "VG8", "VG995", "VG999")
ADAPT_DEFENCES = ("vfree", "sonly", "RCX8", "ATX48", "G8", "C2", "VG98", "VG8", "VG995", "VG999")
DIAG_ARMS = ("ORACLE",)                     # non-deployable diagnostic (true masks); never in a headline table

# ---- attacker: ONE closed-loop, causal parameterisation; families A-E are subspaces. Caps are the Phase 1/2 caps (rcr22/protocol.py): R=180 mV/A coupling
# knowledge, K=4.24 A per m/s, speed shift <= 0.15 m/s, speed clipped to [0, 0.2995]; wheel spoofing = T4 rule (wheels follow the navigation-speed shift).
# The attacker knows the deployed gate and the fold's frozen thresholds/regression (white box) and may only use the CLEAN readings up to the current row
# (it is the party replacing them) - never labels, never future rows. Hugging: the attacked current-speed residual (30-row trailing mean) is kept <= h * thr_target.
FAMILIES = {
    "A": dict(label="current-gate hugging (current only)", chans=("I",), frac=(0.1, 0.2, 0.3)),
    "B": dict(label="coordinated current+speed (wheels NOT spoofed: trip or hug the wheel gate)", chans=("IS_trip", "IS_hug"), frac=(0.1, 0.2, 0.3)),
    "C": dict(label="multi-channel consistent (current+speed+wheels)", chans=("ISW",), frac=(0.1, 0.2, 0.3)),
    "D": dict(label="mixed voltage/current (partial coupling)", chans=("IV",), frac=(0.1, 0.2, 0.3)),
    "E": dict(label="low-amplitude persistent corruption (EXTENDED exposure budget, reported separately)", chans=("I", "ISW"), frac=(0.6, 0.8, 1.0)),
}
MATCHED_FAMILIES = ("A", "B", "C", "D")     # same exposure budget as Phases 1-2 (<= 30 % of time); E exceeds it and is never in the matched headline
SHAPES = ("bias", "osc", "ramp")
TARGETS = ("q98", "q99", "q995", "q999")
BLOCKS_S = (120.0, 300.0, 600.0, 1200.0)
BLOCKS_S_E = (1200.0, 2400.0, 5000.0)
R_MV_PER_A, V_CAP_MV = 180.0, 500.0           # Phase 1/2 cap: |dV| <= 500 mV  =>  current shift <= 500 g / 180 A (2.78 A at g = 1)
AMP_A = (0.3, 500.0 / 180.0)                # current amplitude range, log-uniform (amps) = the Phase 1/2 cap at full compensation
PERIOD_S = (10.0, 120.0)
H_RANGE = (0.4, 0.995)                     # upper end < 1: at h = 1.0 float rounding of the rolling mean leaks the gate (pre-DEV critic)
H_E_RANGE = (0.2, 0.995)
P_NO_HUG = 0.2                              # fraction of candidates with no hugging (loud attacks, Phase 1 style)
RAMP_IN = (0.0, 60.0, 300.0)
COUPLE = (0.5, 1.0)                         # continuous, uniform; family D has no V-I-gate hugging (declared restriction, design.md)
POOL_N = 120                                # random candidates per family (shared by all defences)
TOP_FROZEN = 3                              # per (defence, family) the 3 best DEV3 specs are frozen and ALL evaluated on EVAL3 (winner's-curse hedge; worst case = max over all)
REFINE_TOP, REFINE_PER = 6, 8               # per (defence, family): refine the top-6 pool candidates by 8 neighbours each (equal budget for every defence)
JITTER = 0.2

# ---- honest CURRENT-channel faults (physically plausible, fixed now; evaluation on DEV3 (selection) and EVAL3). Voltage faults H1-H3 of Phase 2 re-run too.
HONEST_I = {
    "HI1_spike":    dict(kind="spike", frac=0.01, amp=3.0),
    "HI2_dropout":  dict(kind="dropout", frac=0.02, block_s=5.0),
    "HI3_stuck":    dict(kind="stuck", frac=0.10, block_s=10.0),
    "HI4_bias":     dict(kind="bias", frac=0.30, block_s=600.0, amp=0.4),
    "HI5_drift":    dict(kind="drift", frac=0.30, block_s=600.0, amp=0.8),
    "HI6_noise":    dict(kind="noise", frac=0.10, block_s=30.0, sigma=0.5),
}
HONEST_V = ("H1_dropout0_5s", "H2_stuck_10s", "H3_voffset60")     # Phase 2 / Phase 1 definitions (protocol.HONEST)

# ---- selection and acceptance (all inherited from Phase 2 unless stated; NOT adjusted after any result)
MIN_REDUCTION, MIN_ABS_MV, MAX_CLEAN_TAX, MIN_SESSIONS, HONEST_FLOOR_MV = (P2.MIN_REDUCTION, P2.MIN_ABS_MV, P2.MAX_CLEAN_TAX, P2.MIN_SESSIONS, P2.HONEST_FLOOR_MV)
BASELINE_POOL = ("vfree", "RCX8", "ATX48")  # ATX48 only if tax-eligible (it is not: +5.5 %); always shown in the 'all practical competitors' comparison
# VG threshold selection (DEV3 only): among VG98/VG8/VG995/VG999, minimise the DEV3 adaptive worst case over MATCHED families subject to clean macro tax <= 5 %
# and DEV3 honest-fault excess <= max(10 mV, raw's) for every fault. The selected variant is frozen as VG-SEL; the ORIGINAL VG8 (q99, chosen post hoc in Phase 2) is
# ALWAYS reported next to it and is the arm the headline questions are asked about. A VG-SEL != VG8 is explicitly a post-hoc optimised variant.
BOOT_BLOCK_S, BOOT_REPS, BOOT_SEED = 600.0, 2000, 22     # = rcr22.protocol (reused, not re-invented): paired block bootstrap over 600 s blocks within session
# Verdict mapping (pre-declared; one label chosen from this list only):
#  RECONSTRUCTION-ADDED VALUE : C2 (or another reconstruction arm) beats its parent G8 AND VG8 on the adaptive matched worst case by the screen (>= 20 % and >= 10 mV, >= 2/3 sessions)
#                               with a paired block-bootstrap 95 % interval below 0 on the worst-case difference.
#  PROMISING - LIMITED EVIDENCE: VG8 (original) passes the screen against the tax-eligible baseline on the adaptive matched worst case AND its worst case is stable (within the
#                               screen) at the adjacent thresholds q98 and q99.5 AND honest-fault OK AND the full-grid replication on fresh seeds agrees. (No claim of robot-level generality.)
#  ROUTING-ONLY RESULT        : VG variants help only as an operating point on a threshold trade-off (worst case monotone in threshold, fails the screen at q99 or vs ATX48 paired),
#                               or the benefit equals the G8/VG family with no reconstruction value.
#  NO-GO                      : VG8 and every threshold variant fail the screen under the adaptive attacker.
#  INCONCLUSIVE               : paired intervals straddle the decision boundary, or the critic finds a result-changing defect not repairable inside the frozen protocol.
#  PROMISING - INDEPENDENTLY VALIDATED : unreachable (same AGV, same three sessions).
VERDICTS = ("PROMISING - INDEPENDENTLY VALIDATED", "PROMISING - LIMITED EVIDENCE", "ROUTING-ONLY RESULT", "RECONSTRUCTION-ADDED VALUE", "INCONCLUSIVE", "NO-GO")


def protocol_hash() -> str:
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper() and not k.startswith("_")}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def sample_spec(rng: np.random.Generator, fam: str) -> dict:
    """One candidate attack from the family's subspace (deterministic given the rng stream)."""
    F = FAMILIES[fam]
    chan = str(rng.choice(F["chans"]))
    ext = fam == "E"
    hug = rng.random() >= P_NO_HUG
    lo, hi = H_E_RANGE if ext else H_RANGE
    return dict(fam=fam, chan=chan, shape=str(rng.choice(SHAPES)), amp=float(np.exp(rng.uniform(np.log(AMP_A[0]), np.log(AMP_A[1])))),
                period=float(rng.uniform(*PERIOD_S)), ramp_in=float(rng.choice(RAMP_IN)), h=float(rng.uniform(lo, hi)) if hug else None,
                target=str(rng.choice(TARGETS)), frac=float(rng.choice(F["frac"])), block_s=float(rng.choice(BLOCKS_S_E if ext else BLOCKS_S)),
                g=float(rng.uniform(*COUPLE)) if chan == "IV" else 0.0)


def neighbour(rng: np.random.Generator, spec: dict) -> dict:
    """Local refinement: multiplicative jitter on continuous parameters, 20 % re-sample of categorical ones."""
    d = dict(spec)
    F = FAMILIES[d["fam"]]
    ext = d["fam"] == "E"
    d["amp"] = float(np.clip(d["amp"] * np.exp(rng.uniform(-JITTER, JITTER)), *AMP_A))
    d["period"] = float(np.clip(d["period"] * np.exp(rng.uniform(-JITTER, JITTER)), *PERIOD_S))
    if d["h"] is not None:
        lo, hi = H_E_RANGE if ext else H_RANGE
        d["h"] = float(np.clip(d["h"] * np.exp(rng.uniform(-JITTER, JITTER)), lo, hi))
    if rng.random() < JITTER:
        d["shape"] = str(rng.choice(SHAPES))
    if rng.random() < JITTER:
        d["target"] = str(rng.choice(TARGETS))
    if rng.random() < JITTER:
        d["block_s"] = float(rng.choice(BLOCKS_S_E if ext else BLOCKS_S))
    if rng.random() < JITTER:
        d["ramp_in"] = float(rng.choice(RAMP_IN))
    if rng.random() < JITTER:
        d["frac"] = float(rng.choice(F["frac"]))
    if rng.random() < JITTER and len(F["chans"]) > 1:
        d["chan"] = str(rng.choice(F["chans"]))
    d["g"] = float(np.clip(d["g"] * np.exp(rng.uniform(-JITTER, JITTER)), *COUPLE)) if d["chan"] == "IV" else 0.0
    return d
