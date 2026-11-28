"""FROZEN protocol constants for change 13. Edited only before the freeze tag; see design.md section 2.

Nothing here may be changed after seeing a 60 s (or 300 s) outcome. ``protocol_hash()`` is written
into every results file so a post-hoc edit is visible.
"""
import hashlib
import json

HORIZON_PRIMARY_S = 60.0
HORIZON_SECONDARY_S = 300.0
CONTEXT_S = 60.0                  # feature look-back
TARGET_BRACKET_TOL_S = 3.0        # max span between the two samples bracketing t+H (linear interpolation)
CONTEXT_MAX_DT_S = 3.0            # no sampling gap longer than this inside context or trajectory
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)  # forward temporal train/val/test by row
SPLIT_GAP_S = CONTEXT_S + HORIZON_SECONDARY_S   # 360 s between segments, for BOTH horizons
NESTED_TRAIN_FRACTION = 0.75      # LOSO: inner train/val split of each non-held-out session
MOVING_SPEED_MS = 0.05            # "moving" threshold on navigation speed (m/s)
TAIL_MIN_ROWS = 30                # stale-tail rule: reused from my3_data.frozen_tail_start
BOOTSTRAP_BLOCK_S = 600.0         # blocked temporal bootstrap block length
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 13

# Phase 2 grids (recorded exhaustively; selection on validation only)
TREND_WINDOWS_S = (10, 30, 60)
TREND_DAMPING = (0.0, 0.25, 0.5, 1.0)
RIDGE_ALPHAS = (1e-3, 1e-1, 10.0)
RIDGE_LOSSES = ("l2", "huber")
HUBER_K = 1.345

# Feature groups (A = voltage only; B = A + verified load). SoC is NOT a feature (sensitivity only).
GROUP_A = ("d10", "d30", "d60", "s10", "s30", "s60")
GROUP_B_EXTRA = ("i_last", "i_m10", "i_m60", "spd_m10", "spd_m60", "mov60")

# Phase 2 GO gate
GATE_MIN_IMPROVEMENT = 0.05
GATE_MIN_SESSIONS = 2
GATE_MATERIAL_DEGRADATION = 0.05    # third session may not be worse than baseline by more than 5 %
GATE_BIAS_RATIO = 1.0               # |bias_cand| <= max(|bias_base|, 0.10 * MAE_base)
GATE_BIAS_FRAC_MAE = 0.10

# Phase 4 GO gate (corruption-induced MAE)
FAULT_GATE_MIN_REDUCTION = 0.20
FAULT_GATE_MAX_CLEAN_TAX = 0.03
FAULT_PILOT_SEEDS = (0, 1, 2)


def protocol_dict() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True).encode()).hexdigest()
