"""Server-side aggregation on flat update vectors (any dimension). QA-FedAvg(q, r) and the matched baselines.

alpha_k = n_k q_k r_k / sum_j n_j q_j r_j  applied to norm-bounded updates  d~_k = d_k * min(1, CLIP_KAPPA * median||d|| / ||d_k||).
The bound is the same function in every clipped arm, so  clip-only vs q / r / q x r  isolates the weights.
FORMAL NOTE: with the bound active the applied step is  sum_k alpha_k d~_k  (not sum_k alpha_k d_k): QA-FedAvg is FedAvg-with-weights on a clipped update set.
Weights are strictly positive when n_k > 0 and q, r >= (Q_MIN, R_MIN); non-finite or zero-norm-safe handling is deterministic (see ``sanitize``).
"""
from __future__ import annotations

import numpy as np

from . import protocol as P
from . import trust

EPS = 1e-12


def sanitize(D: np.ndarray):
    """Rows with non-finite entries are zeroed and flagged INVALID (weight 0); if every row is invalid the step is the zero update."""
    ok = np.isfinite(D).all(axis=1)
    return np.where(ok[:, None], D, 0.0), ok


def clip_bound(D: np.ndarray, kappa: float = P.CLIP_KAPPA):
    nrm = np.linalg.norm(D, axis=1)
    b = kappa * max(float(np.median(nrm)), EPS)
    f = np.minimum(1.0, b / np.maximum(nrm, EPS))
    return D * f[:, None], f, b


def normalise(w: np.ndarray, valid: np.ndarray) -> np.ndarray:
    w = np.where(valid & np.isfinite(w) & (w > 0), w, 0.0)
    s = w.sum()
    if s <= 0:                                              # defined fallback: uniform over valid rows; zero update if none
        w = valid.astype(float)
        s = w.sum()
        if s <= 0:
            return np.zeros(len(w))
    return w / s


def cap_weights(a: np.ndarray, cap: float) -> np.ndarray:
    """Water-filling cap: no weight above `cap`, surplus redistributed proportionally over the uncapped (sum stays 1 when cap >= 1/K)."""
    a = a.copy()
    if cap >= 1.0 or cap * len(a) < 1.0 - 1e-12:
        return a
    for _ in range(len(a)):
        over = a > cap + 1e-15
        if not over.any():
            break
        surplus = (a[over] - cap).sum()
        a[over] = cap
        free = ~over & (a < cap - 1e-15)
        if not free.any():
            break
        a[free] += surplus * a[free] / a[free].sum()
    return a


class Aggregator:
    """kind: fedavg | damped | clip | median | weighted | qcc07.  For 'weighted': use_q/use_r select the factors; r_mode in trust.r_scores.
    q_override: replace the supplied q (shuffled placebo permutation, oracle, spoof); r_oracle: dict-free ground-truth array (NON-DEPLOYABLE)."""

    def __init__(self, name: str, kind: str, use_q: bool = False, use_r: bool = False, r_mode: str = "full", cos_lo: float = 0.0, cos_hi: float = 0.3,
                 clip: bool = True, cap: float = P.WEIGHT_CAP, deployable: bool = True, peer_rank: int = 1):
        self.name, self.kind, self.use_q, self.use_r, self.r_mode = name, kind, use_q, use_r, r_mode
        self.cos_lo, self.cos_hi, self.clip, self.cap, self.deployable = cos_lo, cos_hi, clip, cap, deployable
        self.peer_rank = peer_rank
        self.state: dict = {}

    def step(self, D: np.ndarray, n: np.ndarray, q: np.ndarray, rnd: int, r_oracle: np.ndarray | None = None):
        D, valid = sanitize(np.asarray(D, np.float64))
        n = np.asarray(n, float)
        K = len(D)
        info = dict(valid=valid.copy(), q_used=np.ones(K), r_used=np.ones(K), clip_factor=np.ones(K), bound=np.nan)
        if self.kind == "median":
            out = np.median(D[valid], axis=0) if valid.any() else np.zeros(D.shape[1])
            a = np.full(K, np.nan)
            return out, dict(info, alpha=a, base=a)
        if self.kind == "trim":                                              # coordinate-wise trimmed mean, trimming f = P.TRIM_F values per side (Change 27 replication baseline)
            X = np.sort(D[valid], axis=0)
            t = min(P.TRIM_F, (len(X) - 1) // 2)
            out = X[t:len(X) - t].mean(axis=0) if len(X) else np.zeros(D.shape[1])
            a = np.full(K, np.nan)
            return out, dict(info, alpha=a, base=a)
        if self.kind == "qcc07":
            return self._qcc(D, n, q, valid, info)
        Dc = D
        if self.clip and self.kind not in ("fedavg", "damped"):
            Dc, f, b = clip_bound(D)
            info.update(clip_factor=f, bound=b)
        w = n.copy()
        base = normalise(w, valid)
        if self.kind == "weighted":
            if self.use_q:
                info["q_used"] = np.clip(q, P.Q_MIN, 1.0)
                w = w * info["q_used"]
            if self.use_r:
                if r_oracle is not None:
                    r = r_oracle
                    ev = {}
                else:
                    lo, hi = (np.atleast_1d(self.cos_lo), np.atleast_1d(self.cos_hi))
                    k = min(max(rnd, 1), len(lo)) - 1                      # round-indexed honest envelope (dev calibration) or scalar
                    r, ev = trust.r_scores(D, self.r_mode, float(lo[k]), float(hi[k]), self.peer_rank)
                info.update(r_used=r, r_evidence=ev)
                w = w * r
        a = normalise(w, valid)
        if self.cap < 1.0:
            a = cap_weights(a, self.cap)
        out = a @ Dc
        if self.kind == "damped":
            out = P.DAMP_C * out
        if not np.isfinite(out).all():
            raise ArithmeticError("non-finite aggregate")
        return out, dict(info, alpha=a, base=base)

    def _qcc(self, D, n, q, valid, info):
        """Change 07 quality-conditioned centred clipping (frozen kappa=3, beta=1; median-centred, scalar radius around the coordinate median - NOT the shared 2x bound)."""
        from ..domain import ClientUpdate
        from ..public_battery import defense
        ups = [ClientUpdate(f"c{i:03d}", 0, D[i], int(max(n[i], 1))) for i in range(len(D))]
        qd = {f"c{i:03d}": float(q[i]) for i in range(len(D))}
        out, diag = defense.aggregate_defense(ups, qd, defense.DefenseConfig(kappa=3.0, beta=1.0))
        a = np.array(diag["weight"])
        return out, dict(info, alpha=a, base=a, clip_factor=np.array(diag["clip_factor"]), q_used=np.array(diag["quality_used"]))


def arm_registry(cos_lo: float, cos_hi: float, peer_rank: int = 1) -> dict[str, Aggregator]:
    """Arm name -> Aggregator. Quality source (q) is attached by the runner (computed / ablation / shuffled / oracle / spoof)."""
    kw = dict(cos_lo=cos_lo, cos_hi=cos_hi, peer_rank=peer_rank)
    return {
        "FedAvg": Aggregator("FedAvg", "fedavg"),
        "Clip": Aggregator("Clip", "clip", **kw),
        "Median": Aggregator("Median", "median"),
        "Trim": Aggregator("Trim", "trim"),
        "Damped": Aggregator("Damped", "damped"),
        "QCC07": Aggregator("QCC07", "qcc07", use_q=True),
        "q": Aggregator("q", "weighted", use_q=True, **kw),
        "r": Aggregator("r", "weighted", use_r=True, **kw),
        "qr": Aggregator("qr", "weighted", use_q=True, use_r=True, **kw),
        "r_norm": Aggregator("r_norm", "weighted", use_r=True, r_mode="norm", **kw),
        "r_cos": Aggregator("r_cos", "weighted", use_r=True, r_mode="cos", **kw),
        "oracle_r": Aggregator("oracle_r", "weighted", use_r=True, deployable=False, **kw),
        "oracle_qr": Aggregator("oracle_qr", "weighted", use_q=True, use_r=True, deployable=False, **kw),
    }
