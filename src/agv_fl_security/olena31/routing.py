"""Change 31 routing / repair operators: ONE code path for Stage A (offline repair) and Stage B (V2 pipeline composition).

Frozen definition: ``docs/research/olena31/protocols/CHANGE31_PROTOCOL.md`` §3-§4 (+ ``protocols/candidate_freeze.json``).

Every policy maps one 600-row RAW window (level ``win``, voltage ``volt_win``) plus the detector outputs computed on the
RAW observation stream (Quantile score, Consensus score, LVC flag/score) to the window fed to Net2/Net3.  No policy reads
the attack family, the truth mask (except the labelled ORACLE upper bounds), the clean reference or future windows.
The native repair is injected as ``repair_fn`` (the notebook's own ``repair_window_hybrid``), so offline and in-pipeline
results use the same function.

C31 (primary, variant V1, protocol §3):
    M_Q = q_score > 0                     (Olena V2 Quantile Thresholding, whole-window statistic)
    M_L = LVC flag (s_t > thr)            (Change 30 LVC, causal trailing median of the level-voltage residual)
    P   = v finite and -2 <= a v + b <= 102 (voltage plausibility guard; never changes detection)
    M_R = M_L & P                         -> x1[M_R] = clip(rint(a v + b), 0, 100), no cap
    N   = M_Q & ~M_R                      -> native repair of x1 (cap 20 % on N, Quantile severity; x1 rows are anchors)
Variants V2 (Quantile precedence) and V3 (parallel, raw anchors) exist only for the predeclared DEV routing check.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

PLAUS_LO, PLAUS_HI = -2.0, 102.0          # implied-level plausibility range (level units)
LEVEL_LO, LEVEL_HI = 0.0, 100.0           # physical level range (clip)
CAP_NATIVE = 0.20                         # notebook max_repair_ratio

POLICIES_B = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE")
POLICIES_A_EXTRA = ("LVC_NATIVE", "ORACLE_CAP", "ORACLE_RECON", "C31_V1", "C31_V2", "C31_V3", "C31_NOCAP", "C31_CAPALL",
                    "UNION_RECON")
UPPER_BOUNDS = ("ORACLE", "ORACLE_CAP", "ORACLE_RECON")
NEEDS_VOLTAGE = ("LVCR", "C31_V1", "C31_V2", "C31_V3", "C31_NOCAP", "C31_CAPALL", "UNION_RECON", "VREC", "ORACLE_RECON")
PRIMARY_VARIANT = "V1"                    # frozen in protocols/candidate_freeze.json; "C31" == "C31_" + PRIMARY_VARIANT

RepairFn = Callable[..., Tuple[np.ndarray, int]]


# ------------------------------------------------------------------------------------------------ voltage -> level
def implied_level(volt: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * np.asarray(volt, dtype=np.float64) + b


def v_plausible(volt: np.ndarray, a: float, b: float) -> np.ndarray:
    il = implied_level(volt, a, b)
    with np.errstate(invalid="ignore"):
        return np.isfinite(il) & (il >= PLAUS_LO) & (il <= PLAUS_HI)


def recon_values(volt: np.ndarray, a: float, b: float) -> np.ndarray:
    """clip(rint(a v + b), 0, 100); only meaningful where ``v_plausible``."""
    return np.clip(np.rint(implied_level(volt, a, b)), LEVEL_LO, LEVEL_HI)


def reconstruct(win: np.ndarray, rmask: np.ndarray, volt: np.ndarray, a: float, b: float) -> np.ndarray:
    out = np.asarray(win, dtype=np.float64).copy()
    m = np.asarray(rmask, dtype=bool)
    out[m] = recon_values(np.asarray(volt, dtype=np.float64)[m], a, b)
    return out


# ------------------------------------------------------------------------------------------------ helpers
def cap_mask(mask: np.ndarray, severity: np.ndarray, max_ratio: float = CAP_NATIVE) -> np.ndarray:
    """Same rule as the notebook's ``_cap_repair_mask`` (used only by the C31_CAPALL ablation)."""
    mask = np.asarray(mask, dtype=bool).copy()
    n = len(mask)
    if n == 0 or not np.any(mask):
        return mask
    max_allowed = max(1, int(np.floor(np.clip(max_ratio, 0.01, 1.0) * n)))
    idx = np.where(mask)[0]
    if len(idx) <= max_allowed:
        return mask
    order = idx[np.argsort(-np.asarray(severity, dtype=np.float64)[idx])]
    out = np.zeros(n, dtype=bool)
    out[order[:max_allowed]] = True
    return out


def nocap(cfg: Any) -> Any:
    return dataclasses.replace(cfg, max_repair_ratio=1.0)


def _arr(x: Optional[np.ndarray], n: int, dtype=np.float64) -> np.ndarray:
    return np.zeros(n, dtype=dtype) if x is None else np.asarray(x, dtype=dtype)


# ------------------------------------------------------------------------------------------------ policies
def apply_policy(policy: str, win: np.ndarray, volt_win: Optional[np.ndarray], *, cfg: Any, repair_fn: RepairFn,
                 q_score: Optional[np.ndarray] = None, cons_score: Optional[np.ndarray] = None,
                 lvc_flag: Optional[np.ndarray] = None, lvc_score: Optional[np.ndarray] = None,
                 a: Optional[float] = None, b: Optional[float] = None, truth_mask: Optional[np.ndarray] = None,
                 lstm_pred_series: Optional[np.ndarray] = None,
                 oracle_severity: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Repaired window and an audit dict for one (client, window).

    ``truth_mask`` / ``oracle_severity`` (|corrupted - clean|, the C30 oracle-cap ranking) are read ONLY by ORACLE*
    policies.  Policies that use the voltage map require ``volt_win``, ``a`` and ``b`` (no silent fallback)."""
    if policy == "C31":
        policy_eff = "C31_" + PRIMARY_VARIANT
    else:
        policy_eff = policy
    x = np.asarray(win, dtype=np.float64)
    n = len(x)
    zero = np.zeros(n, dtype=bool)
    q = _arr(q_score, n)
    cs = _arr(cons_score, n)
    MQ = q > 0.0
    ML = _arr(lvc_flag, n, bool)
    ls = _arr(lvc_score, n)
    lvc_sev = np.where(ML, ls, 0.0)
    if a is not None and b is not None and volt_win is not None:
        P = v_plausible(volt_win, a, b)
        v = np.asarray(volt_win, dtype=np.float64)
    else:
        P, v = zero.copy(), np.zeros(n)
    MR = ML & P
    if policy_eff in NEEDS_VOLTAGE and (a is None or b is None or volt_win is None):
        raise ValueError(f"policy {policy!r} needs volt_win, a and b")

    def native(xin: np.ndarray, mask: np.ndarray, sev: np.ndarray, c: Any = cfg) -> Tuple[np.ndarray, int]:
        out_, k_ = repair_fn(xin, np.asarray(mask, dtype=bool), c, lstm_pred_series=lstm_pred_series, severity_scores=sev)
        return np.asarray(out_, dtype=np.float64), int(k_)

    recon = zero.copy()          # rows rewritten by voltage reconstruction
    nat = zero.copy()            # rows handed to the native repair (before its cap)
    k = 0
    if policy_eff == "RAW":
        out = x.copy()
    elif policy_eff == "CONS":
        nat = cs > 0.0
        out, k = native(x, nat, cs)
    elif policy_eff == "QUANT":
        nat = MQ
        out, k = native(x, nat, q)
    elif policy_eff == "LVC_NATIVE":                       # C30 'LVC': LVC flags -> native repair, LVC severity
        nat = ML
        out, k = native(x, nat, lvc_sev)
    elif policy_eff == "H5T":                              # C30 union: Quantile OR LVC -> native repair
        nat = MQ | ML
        out, k = native(x, nat, np.where(nat, np.maximum(q, lvc_sev), 0.0))
    elif policy_eff == "LVCR":
        recon = MR
        out = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
    elif policy_eff in ("C31_V1", "C31_NOCAP"):
        recon = MR
        nat = MQ & ~MR
        x1 = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
        out, k = native(x1, nat, q, nocap(cfg) if policy_eff == "C31_NOCAP" else cfg)
    elif policy_eff == "C31_V2":                           # Quantile precedence on overlaps
        recon = MR & ~MQ
        nat = MQ
        x1 = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
        out, k = native(x1, nat, q)
    elif policy_eff == "C31_V3":                           # parallel: native repair on the RAW window, then overwrite
        recon = MR
        nat = MQ & ~MR
        o, k = native(x, nat, q)
        out = reconstruct(o, recon, v, a, b) if recon.any() else o
    elif policy_eff == "C31_CAPALL":                       # one 20 % cap on N u M_R by severity max(q, s)
        u = MQ | MR
        keep = cap_mask(u, np.where(u, np.maximum(q, lvc_sev), 0.0), getattr(cfg, "max_repair_ratio", CAP_NATIVE))
        recon = MR & keep
        nat = MQ & ~MR & keep
        x1 = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
        out, k = native(x1, nat, q, nocap(cfg))
    elif policy_eff == "UNION_RECON":                      # common operator = reconstruction on the union mask
        recon = (MQ | ML) & P
        out = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
    elif policy_eff == "VREC":                             # same information, no gating: every plausible row
        recon = P.copy()
        out = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
    elif policy_eff in ("ORACLE", "ORACLE_CAP"):
        t = _arr(truth_mask, n, bool)
        nat = t
        sev = np.where(t, _arr(oracle_severity, n), 0.0) if oracle_severity is not None else t.astype(np.float64)
        out, k = native(x, t, sev, nocap(cfg) if policy_eff == "ORACLE" else cfg)
    elif policy_eff == "ORACLE_RECON":
        t = _arr(truth_mask, n, bool)
        recon = t & P
        out = reconstruct(x, recon, v, a, b) if recon.any() else x.copy()
    else:
        raise ValueError(f"unknown policy {policy!r}")

    info = {
        "policy": policy, "policy_eff": policy_eff, "n_rows": n,
        "n_q_flag": int(MQ.sum()), "n_lvc_flag": int(ML.sum()), "n_overlap_q_lvc": int((MQ & ML).sum()),
        "n_lvc_implausible_v": int((ML & ~P).sum()) if a is not None else 0,
        "n_cons_flag": int((cs > 0.0).sum()),
        "n_recon": int(recon.sum()), "n_native_mask": int(nat.sum()), "n_native_repaired": int(k),
        "n_changed": int(np.sum(out != x)),
    }
    return out, info
