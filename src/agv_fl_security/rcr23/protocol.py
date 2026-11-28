"""FROZEN protocol for change 23 (written before any change-23 run). Builds on change 22 (rcr22), which is not modified."""
import hashlib
import json

from ..rcr22 import protocol as P22

DEV_SEEDS = (300, 301, 302)
EVAL_SEEDS = (200, 201, 202, 203, 204)
# Attack-augmentation grid used ONLY to train the AT predictors on the two TRAINING sessions (seen families).
AUG_AMP = (200.0, 500.0)
AUG_PERIOD = (20.0, 30.0, 45.0)
AUG_COUPLE = ((0.0, 0), (0.75, 0), (1.0, 0), (1.0, 1))      # (V-I coupling gain, speed coupling flag)
AUG_SEEDS = (1, 2)                                           # placements per grid point on each training session
# Unseen attack families (never in augmentation, never searched on dev): amplitude 500 mV, exposure 30 %, 600 s blocks.
UNSEEN = {
    "U1_osc15_v":        dict(kind="osc", amp=500.0, period_s=15.0, frac=0.30, block_s=600.0, couple=0.0),
    "U2_osc90_vi":       dict(kind="osc", amp=500.0, period_s=90.0, frac=0.30, block_s=600.0, couple=1.0),
    "U3_square40_vis":   dict(kind="square", amp=500.0, period_s=40.0, frac=0.30, block_s=600.0, couple=1.0, spd=1),
    "U4_chirp_vi":       dict(kind="chirp", amp=500.0, period_s=60.0, frac=0.30, block_s=600.0, couple=1.0),
    "U5_randwalk_i":     dict(kind="rw", amp=500.0, frac=0.30, block_s=600.0, couple=1.0, v=0),
    "U6_osc30_c50_s0":   dict(kind="osc", amp=500.0, period_s=30.0, frac=0.30, block_s=600.0, couple=0.5),
}
SEEN = {k: P22.SCENARIOS[k] for k in ("S6_osc30_a500", "S7_osc30_a500c", "S9_osc30_vis")}
# Adaptive search per defence on DEV seeds over the change-22 grid (equal budget), evaluated once on EVAL seeds.
# Arms: raw, vfree (trivial), RCX8 (change 22, unchanged), AT (attack-augmented full ridge, no gates),
# ATX8 (RCX routing whose full / V-free / speed-only members are all attack-augmented ridges).
CLEAN_WEIGHTS = (4, 16, 48)   # Amendment 1 (dev-only, before eval): clean windows replicated w times vs augmented ones (weighting knob)
ARMS = ("raw", "vfree", "RCX8") + tuple(f"AT{w}" for w in CLEAN_WEIGHTS) + tuple(f"ATX{w}" for w in CLEAN_WEIGHTS)
# Screens (declared): vs the strongest of {raw, vfree, RCX8} per scenario: >= 20 % excess reduction in >= 2 sessions,
# clean tax <= 5 %, reference excess >= max(10 mV, 5 % clean MAE) for the cell to count; a method claim also needs the
# adaptive worst case (all frozen adaptive attacks) >= 20 % below the best of {vfree, RCX8}.
MIN_REDUCTION = 0.20
MAX_TAX = 0.05


def protocol_hash() -> str:
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper()}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
