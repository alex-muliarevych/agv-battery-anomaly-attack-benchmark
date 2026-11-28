"""Scenario enumeration and materialisation for Article A.

Every historical scenario is materialised through the UNMODIFIED ``rcr24.runner3.build`` (single source of truth: the wheel spoofing of
family C, the hugging loop, the honest-fault generators, ...). The only new builder is C18F (Change 18's generator applied to the V channel of
a session). Corruption masks are the *effective modification* masks (observed != clean), computed uniformly by differencing, so they exist
for every kind of scenario and mean the same thing everywhere.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import protocol as AP
from .inventory import frozen_id

ROOT = Path(__file__).resolve().parents[3]
FROZEN_ATTACKS = ROOT / "docs/generated/c24/phase3/frozen_attacks.json"
CHANNELS = ("V", "I", "S", "W")


@dataclass
class Scen:
    set: str                      # CLEAN | ADAPT69 | GRID175 | FIXED6 | HONEST9 | C18F | GRIDOL
    scenario_id: str
    session: str
    seed: int
    task: dict                    # runner3.build task (kind, spec/tier/name/..., seed) -- or kind 'c18f'
    family: str = ""              # analysis family label
    meta: dict = field(default_factory=dict)

    @property
    def run_key(self) -> str:
        return f"{self.set}|{self.scenario_id}|{self.session}|{self.seed}"


def frozen_specs(path: Path = FROZEN_ATTACKS) -> dict[str, dict]:
    """unique frozen specs keyed by scenario id (insertion order = sorted json keys: deterministic)."""
    fz = json.loads(Path(path).read_text())
    uniq: dict[str, dict] = {}
    for _, v in fz.items():
        for x in [v] + v["alts"]:
            uniq[json.dumps(x["spec"], sort_keys=True)] = x["spec"]
    return {frozen_id(sp): sp for _, sp in sorted(uniq.items())}


def grid_points() -> list[dict]:
    from ..rcr24 import protocol as P1
    return [dict(tier=tier, amp=amp, period=per, couple=g) for tier, t in P1.TIERS.items()
            for amp, per, g in itertools.product(P1.AMP, P1.PERIOD, t["couple"])]


def grid_id(p: dict) -> str:
    return f"{p['tier']}_a{p['amp']:g}_p{p['period']:g}_g{p['couple']:g}"


def enumerate_set(name: str) -> list[Scen]:
    """All scenario runs of a set (all sessions x seeds), in a deterministic order."""
    from ..rcr24 import protocol2 as P2
    from ..rcr24 import protocol3 as P3
    out: list[Scen] = []
    H = AP.HELD
    if name == "CLEAN":
        out = [Scen("CLEAN", "null", h, 0, dict(held=h, kind="null", seed=0), "clean") for h in H]
    elif name == "ADAPT69":
        for sid, sp in frozen_specs().items():
            for h in H:
                for sd in AP.EVAL3_SEEDS:
                    out.append(Scen("ADAPT69", sid, h, sd, dict(held=h, kind="attack3", seed=sd, spec=sp, tag=json.dumps(sp, sort_keys=True)),
                                    sp["fam"], dict(spec=sp)))
    elif name == "GRID175":
        for p in grid_points():
            for h in H:
                for sd in AP.EVAL3_SEEDS:
                    out.append(Scen("GRID175", grid_id(p), h, sd, dict(held=h, kind="tier", seed=sd, **p), p["tier"], dict(p)))
    elif name == "FIXED6":
        for nm in P2.SCENARIOS:
            for h in H:
                for sd in AP.EVAL3_SEEDS:
                    out.append(Scen("FIXED6", nm, h, sd, dict(held=h, kind="scenario", name=nm, seed=sd), nm.split("_")[0]))
    elif name == "HONEST9":
        for sd in AP.EVAL3_SEEDS:
            for h in H:
                for nm in P3.HONEST_I:
                    out.append(Scen("HONEST9", nm, h, sd, dict(held=h, kind="honest_i", name=nm, seed=sd), nm.split("_")[0]))
                for nm in P3.HONEST_V:
                    out.append(Scen("HONEST9", nm, h, sd, dict(held=h, kind="honest_v", name=nm, seed=sd), nm.split("_")[0]))
    elif name == "C18F":
        for fid, lv, sd, h in itertools.product(AP.C18F_FAMILIES, AP.C18F_LEVELS, AP.C18F_SEEDS, H):
            out.append(Scen("C18F", f"C18F_{fid}_{lv}", h, sd, dict(held=h, kind="c18f", fid=fid, level=lv, seed=sd), fid, dict(role="EVAL")))
    elif name == "GRIDOL":
        for tier, t in AP.GRID_OL["couples"].items():
            for amp, per, g, h, sd in itertools.product(AP.GRID_OL["amps"], AP.GRID_OL["periods"], t, H, AP.GRID_OL["seeds"]):
                p = dict(tier=tier, amp=amp, period=per, couple=g)
                out.append(Scen("GRIDOL", grid_id(p), h, sd, dict(held=h, kind="tier", seed=sd, **p), tier, dict(p)))
    else:
        raise ValueError(name)
    return out


def envelope_prefix(v: np.ndarray) -> int:
    """k = first row outside the Change 18 dev envelope [40000, 50000] mV (len(v) if none). generate() is only valid on a series inside it."""
    lo, hi = AP.C18F_ENVELOPE_MV
    bad = np.flatnonzero((v < lo) | (v > hi))
    return int(bad[0]) if len(bad) else len(v)


def c18f_build(s, fid: str, level: str, seed: int):
    """Change 18 generator, UNMODIFIED, on the longest in-envelope prefix of a session's V; the untouched suffix is appended (protocol.py, C18F adapter).
    Returns (v, mask, events, params). The mask/events index rows of the full session (the prefix starts at row 0)."""
    from ..prior_benchmark import scenarios as S18
    k = envelope_prefix(s.v)
    y, mask_p, events, params = S18.generate(s.v[:k], fid, level, seed)
    if not np.isfinite(y).all():
        raise ValueError(f"{fid}: non-finite values cannot be fed to the forecasters")
    v = np.concatenate([y, s.v[k:]])
    mask = np.concatenate([mask_p, np.zeros(len(s.v) - k, bool)])
    params = dict(params, prefix_rows=k, prefix_fraction=k / len(s.v))
    return v, mask, events, params


@dataclass
class Inputs:
    s2: object                    # session with (possibly spoofed) wheel channels
    v: np.ndarray
    i: np.ndarray
    spd: np.ndarray
    masks: dict                   # channel -> row-level bool: effective modification (observed != clean)
    recipe: dict                  # lossless deterministic recipe
    chan_sha: dict                # sha256 of each attacked channel array (verifies a regeneration bit-for-bit)


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def materialize(jf, sc: Scen) -> Inputs:
    """Attacked observations of one scenario run, through the frozen builders."""
    from ..rcr24 import runner3 as R
    b = jf.f23.base
    s = b.s
    if sc.task["kind"] == "c18f":
        v, mask, events, params = c18f_build(s, sc.task["fid"], sc.task["level"], sc.task["seed"])
        s2, i, spd = s, s.i, s.spd
        extra = dict(c18_params=params, n_events=len(events))
    else:
        s2, v, i, spd, _ = R.build(jf, sc.task)
        extra = {}
    masks = dict(V=v != s.v, I=i != s.i, S=spd != s.spd, W=(s2.wl != s.wl) | (s2.wr != s.wr))
    recipe = dict(set=sc.set, scenario_id=sc.scenario_id, task={k: v for k, v in sc.task.items() if k != "tag"}, **extra)
    return Inputs(s2, v, i, spd, masks, recipe, dict(V=sha(v), I=sha(i), S=sha(spd), WL=sha(s2.wl), WR=sha(s2.wr)))


def window_flags(t: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> dict:
    """Window-level indicators from a row-level modification mask (protocol.py definitions).
    aff60 = any modified row in [t_r - 60 s, t_r] (exact influence set of Full); aff90 = aff60 widened by GATE_RESIDUAL_ROWS - 1 earlier rows (descriptive:
    NOT the influence set of the recursive V-I gate); afftgt = any modified row in (t_r, t_r + 60 s]; frac60 = fraction of the 60 s context rows modified."""
    cs = np.r_[0, np.cumsum(mask.astype(np.int64))]
    tr = t[rows]
    lo60 = np.searchsorted(t, tr - AP.CONTEXT_S, side="left")
    lo90 = np.maximum(lo60 - (AP.GATE_RESIDUAL_ROWS - 1), 0)
    hi = np.searchsorted(t, tr + AP.HORIZON_S, side="right")
    n60 = (cs[rows + 1] - cs[lo60])
    return dict(aff60=n60 > 0, aff90=(cs[rows + 1] - cs[lo90]) > 0, afftgt=(cs[np.minimum(hi, len(t))] - cs[rows + 1]) > 0,
                frac60=n60 / np.maximum(rows + 1 - lo60, 1))
