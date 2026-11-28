"""Change 23 arms: attack-augmented ridge predictors (AT) and routing with them (ATX). Change-22 arms are reused unchanged."""
import dataclasses

import numpy as np

from ..forecast13.features import feature_matrix
from ..forecast13.models import HuberRidge
from ..rcr22 import arms as A22
from ..rcr22 import protocol as P22
from . import attacks as AT
from . import protocol as P

N_V = A22.N_V


@dataclasses.dataclass
class Fold23:
    base: A22.Fold
    at: dict          # clean weight w -> (full, vfree, sonly) attack-augmented ridges


def make_fold23(sessions: dict, held: str, base: A22.Fold) -> Fold23:
    others = [o for k, o in sessions.items() if k != held]
    Xc, yc, Xa, ya = [], [], [], []
    for o in others:
        w = A22.tail_free_windows(o)
        Xc.append(feature_matrix(o, w.rows, "B")[0])
        yc.append(w.y)
        for amp in P.AUG_AMP:
            for per in P.AUG_PERIOD:
                for g, sp in P.AUG_COUPLE:
                    for sd in P.AUG_SEEDS:
                        cfg = dict(kind="osc", amp=amp, period_s=per, frac=0.30, block_s=600.0, couple=g, spd=sp)
                        v, i, spd, _ = AT.apply(o, f"AUG{amp}_{per}_{g}_{sp}", cfg, 1000 + sd)
                        o2 = dataclasses.replace(o, v=v, i=i, spd=spd)
                        Xa.append(feature_matrix(o2, w.rows, "B")[0])
                        ya.append(w.y)                        # CLEAN labels
    at = {}
    for wt in P.CLEAN_WEIGHTS:
        X = np.vstack(Xc * wt + Xa)
        y = np.concatenate(yc * wt + ya)
        mk = lambda cols: HuberRidge(P22.RIDGE_ALPHA, P22.RIDGE_LOSS).fit(X[:, cols], y)  # noqa: E731
        at[wt] = (mk(list(range(12))), mk(list(range(N_V, 12))), mk([9, 10, 11]))
    return Fold23(base, at)


def predict(arm: str, f: Fold23, v, i, spd):
    b = f.base
    if arm in ("raw", "vfree", "RCX8"):
        return A22.predict(arm, b, v, i, spd)
    wt = int(arm.lstrip("ATX"))
    full, vf, so = f.at[wt]
    if arm.startswith("ATX"):     # RCX routing with attack-augmented members
        swapped = dataclasses.replace(b, full=full, vfree=vf, sonly=so)
        return A22._rcx(swapped, v, i, spd, 8.0)
    from ..forecast13 import quality as Q
    c = Q.clean_arm("A", None, b.s.t, v, i, spd, b.cal)
    return full.predict(A22._X(Q.as_session(b.s, c), b.w.rows)), {}
