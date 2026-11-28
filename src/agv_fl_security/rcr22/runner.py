"""One (fold, scenario, seed) evaluation task for change 22 (picklable, used by scripts/run_change22.py)."""
import warnings

import numpy as np

from ..forecast13.task import load_sessions
from . import arms as A
from . import attacks as AT

warnings.filterwarnings("ignore")
_CACHE: dict = {}


def fold(held: str) -> A.Fold:
    if "sessions" not in _CACHE:
        _CACHE["sessions"] = load_sessions()
    if held not in _CACHE:
        _CACHE[held] = A.make_fold(_CACHE["sessions"], held)
    return _CACHE[held]


def run_task(task: dict) -> dict:
    """task: held, scenario(name), cfg, seed, arms(list). Returns per-arm metrics against the CLEAN labels."""
    f = fold(task["held"])
    v, i, spd, fv = AT.apply(f.s, task["scenario"], task["cfg"], task["seed"])
    td = f.s.t[f.w.rows]
    out = {}
    for arm in task["arms"]:
        p, info = A.predict(arm, f, v, i, spd)
        e = p - f.w.y
        out[arm] = dict(mae=float(np.abs(e).mean()), bias=float(e.mean()), n=int(len(e)),
                        blocks=A.block_sums(e, td), **info)
    return dict(held=task["held"], scenario=task["scenario"], seed=task["seed"], faulty_frac=float(fv.mean()),
                arms=out)
