"""FROZEN protocol for Change 24 (written and tagged `change24-protocol` before any DEV/EVAL run). Builds on rcr22/rcr23 (unchanged).

Scope after the pre-protocol headroom probe (docs/generated/c24/probe/headroom.json, seeds 400-402):
RACR / recovery-conditioned variants are NOT run (headroom stop rule, design.md). This protocol covers the guaranteed parts:
(1) tiered adaptive attacker T1-T4 (incl. gate-hugging amplitude) against RCX8 and ATX48 with equal-budget DEV search, frozen
before EVAL; (2) honest-fault clean tests. Exploratory; 3 sessions of one AGV; synthetic attacks.
"""
import hashlib
import json

DEV_SEEDS = (500, 501, 502)
EVAL_SEEDS = (600, 601, 602, 603, 604)
HONEST_SEEDS = EVAL_SEEDS
ARMS = ("raw", "vfree", "sonly", "RCX8", "ATX48")
DEFENCES = ("raw", "vfree", "sonly", "RCX8", "ATX48")        # each gets its own DEV-selected best response per tier
# Attack grid (identical for every defence and tier => equal budget): tier -> (couple options, spd flag, wheels flag)
TIERS = {
    "T1": dict(couple=(0.0,), spd=0, wheels=0),
    "T2": dict(couple=(0.75, 1.0), spd=0, wheels=0),
    "T3": dict(couple=(0.75, 1.0), spd=1, wheels=0),
    "T4": dict(couple=(0.75, 1.0), spd=1, wheels=1),
}
AMP = (100.0, 200.0, 300.0, 400.0, 500.0)    # hugging below the gate thresholds is covered by the amplitude axis
PERIOD = (20.0, 30.0, 45.0, 60.0, 90.0)
FRAC = 0.30
BLOCK_S = 600.0
# Selection: per (defence, tier) maximise the LABEL-FREE damage proxy mean |p_attacked - p_clean| of that defence's own
# predictions (macro over sessions) on DEV seeds. True excess vs clean labels is only reported, never used for selection.
SELECT = "label_free_proxy"
# Honest (non-malicious) sensor faults on EVAL seeds
HONEST = {
    "H1_dropout0_5s": dict(kind="dropout", frac=0.02, block_s=5.0),
    "H2_stuck_10s":   dict(kind="stuck", frac=0.10, block_s=10.0),
    "H3_voffset60":   dict(kind="voffset", shift=60.0),
}
# Declared screens (engineering rules, not significance tests)
MIN_REDUCTION = 0.20        # worst-case excess of a candidate must be >= 20 % below the best trivial baseline {vfree, sonly} worst case
MIN_ABS_MV = 10.0           # and the absolute gap must be >= this (also the informativeness floor)
MAX_CLEAN_TAX = 0.05        # clean macro MAE tax
MIN_SESSIONS = 2            # in >= 2 of 3 sessions
HONEST_FLOOR_MV = 10.0      # honest-fault excess above max(this, raw's honest excess) counts as worsening
# Claim bound: the bounded claim holds at the highest tier T_k for which the worst case over T1..T_k passes. T4 is a diagnostic stress tier.
# Generalisation statements are limited to "k of 3 sessions" (seeds are averaged within a session, never counted as n).


def protocol_hash() -> str:
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper()}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
