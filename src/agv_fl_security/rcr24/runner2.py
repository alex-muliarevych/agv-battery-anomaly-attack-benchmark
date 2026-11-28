"""Phase 2 task runner: (fold, kind, seed) -> per-arm metrics vs clean labels. Kinds: attack | scenario | honest | null."""
import warnings

import numpy as np

from ..rcr22 import attacks as AT22
from ..rcr22 import protocol as P22
from . import attacks as AT
from . import joint as J

warnings.filterwarnings("ignore")
_C: dict = {}


def scenario(s, name: str, seed: int):
    """Fixed-config scenarios S1-S6 (Phase 2 protocol). Returns (session, v, i, spd)."""
    SC = P22.SCENARIOS
    one = {"S1_spikes": SC["S1_spike1500"], "S2_smooth_drift": SC["S3_drift400"], "S3_current_only": SC["S8_osc30_i500"],
           "S4_partial_coupling": dict(kind="osc", amp=400.0, period_s=30.0, frac=0.30, block_s=600.0, couple=0.75)}
    if name in one:
        v, i, spd, _ = AT22.apply(s, "C24P2_" + name, one[name], seed)
        return s, v, i, spd
    if name == "S5_mixed":
        v, i, spd = s.v.copy(), s.i.copy(), s.spd.copy()
        v1, _, _, _ = AT22.apply(s, "C24P2_S5a", SC["S1_spike1500"], seed)
        _, i3, _, _ = AT22.apply(s, "C24P2_S5c", SC["S8_osc30_i500"], seed)
        v, i = v + (v1 - s.v), i + (i3 - s.i)
        rng = np.random.default_rng([seed, 905])
        hi = (s.tail_start if s.tail_start is not None else s.n) - 1
        for a, b in AT22._blocks(rng, s.n, hi - 60, s.t, 0.02, 5.0):
            v[a:b] = 0.0
        return s, v, i, spd
    if name == "S6_coordinated":
        return AT.attack(s, "T4", 300.0, 30.0, 0.75, seed)
    raise ValueError(name)


def _preds(jf, arms, v, i, spd, s_clean):
    g = J.gate_of(jf, v, i, spd) if any(a in ("RCX8", "ATX48", "G8", "VG8", "G98", "G995", "GATX48", "B", "B50", "RACR", "RACR50", "OL+RCX8", "OL+G8") for a in arms) else None
    out = {}
    for a in arms:
        gate = g if a in ("RCX8", "ATX48", "G8", "VG8", "G98", "G995", "GATX48", "B", "B50", "RACR", "RACR50") else None
        out[a] = J.predict(a, jf, v, i, spd, gate=gate, s_clean=s_clean)
    return out


def _clean(held, arms):
    k = (held, tuple(arms))
    if k not in _C:
        jf = J.jfold(held)
        s = jf.f23.base.s
        _C[k] = {a: p[0] for a, p in _preds(jf, [a for a in arms if a != "ORACLE"], s.v, s.i, s.spd, s).items()}
    return _C[k]


def run_task(t: dict) -> dict:
    jf = J.jfold(t["held"])
    b = jf.f23.base
    s, w = b.s, b.w
    arms = list(t["arms"])
    pc = _clean(t["held"], arms)
    kind = t["kind"]
    if kind == "attack":
        s2, v, i, spd = AT.attack(s, t["tier"], t["amp"], t["period"], t["couple"], t["seed"])
    elif kind == "scenario":
        s2, v, i, spd = scenario(s, t["name"], t["seed"])
    elif kind == "honest":
        s2, v, i, spd = AT.honest(s, t["name"], t["seed"])
    else:
        s2, v, i, spd = s, s.v, s.i, s.spd
    jf2 = J.with_session(jf, s2)
    y = w.y
    P = _preds(jf2, arms, v, i, spd, s)
    clean_raw = float(np.abs(pc["raw"] - y).mean())
    hi_load = np.abs(s.i[w.rows]) >= np.quantile(np.abs(s.i[w.rows]), 0.9)
    e_vf = np.abs(P["vfree"][0] - y) if "vfree" in P else None
    PARENT = {"B": "RCX8", "B50": "RCX8", "RACR": "G8", "RACR50": "G8", "C2": "G8", "G8": "RCX8", "VG8": "G8", "GATX48": "ATX48",
              "OL+RCX8": "RCX8", "OL+G8": "G8"}
    out = {}
    for a in arms:
        p, info = P[a]
        e = np.abs(p - y)
        d = dict(mae=float(e.mean()), clean_mae=float(np.abs(pc[a] - y).mean()) if a in pc else None,
                 proxy=float(np.abs(p - pc[a]).mean()) if a in pc else None)
        if "uI" in info:
            d.update(uI=float(info["uI"].mean()), uV=float(info["uV"].mean()), uS=float(info["uS"].mean()),
                     uI_hiload=float(info["uI"][hi_load].mean()), uV_hiload=float(info["uV"][hi_load].mean()))
        if e_vf is not None and a != "vfree":
            d.update(worse_vs_vfree=float((e - e_vf > 5.0).mean()), better_vs_vfree=float((e_vf - e > 5.0).mean()))
        if a in PARENT and PARENT[a] in P:
            d["diff_parent"] = float(np.abs(p - P[PARENT[a]][0]).mean())
        out[a] = d
    keep = {k: t[k] for k in ("held", "kind", "tier", "amp", "period", "couple", "seed", "name") if k in t}
    return dict(**keep, clean_raw=clean_raw, arms=out)
