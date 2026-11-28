import warnings

import numpy as np

from ..forecast13.task import load_sessions
from ..rcr22 import arms as A22
from ..rcr22 import runner as R22
from . import arms as A
from . import attacks as AT

warnings.filterwarnings("ignore")
_C: dict = {}


def fold(held):
    if "s" not in _C:
        _C["s"] = load_sessions()
    if held not in _C:
        _C[held] = A.make_fold23(_C["s"], held, R22.fold(held))
    return _C[held]


def run_task(t: dict) -> dict:
    f = fold(t["held"])
    b = f.base
    v, i, spd, fv = AT.apply(b.s, t["scenario"], t["cfg"], t["seed"]) if t["cfg"]["kind"] != "null" else \
        (b.s.v, b.s.i, b.s.spd, np.zeros(b.s.n, bool))
    td = b.s.t[b.w.rows]
    out = {}
    for arm in t["arms"]:
        p, _ = A.predict(arm, f, v, i, spd)
        e = p - b.w.y
        out[arm] = dict(mae=float(np.abs(e).mean()), n=int(len(e)), blocks=A22.block_sums(e, td))
    return dict(held=t["held"], scenario=t["scenario"], seed=t["seed"], arms=out)
