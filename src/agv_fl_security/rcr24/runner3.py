"""Phase 3 task runner: (fold, kind, seed, spec) -> per-arm metrics vs clean labels. Kinds: attack3 | tier | scenario | honest_i | honest_v | null.
Optional per-600 s-block absolute-error sums (``blocks``) feed the paired block bootstrap."""
import warnings

import numpy as np

from . import attacks as AT1
from . import attacks3 as AT3
from . import joint as J
from . import joint3 as J3
from . import protocol3 as P3
from . import runner2 as R2

warnings.filterwarnings("ignore")
_C: dict = {}
GATED = {"RCX8", "ATX48", "G8", "VG98", "VG8", "VG995", "VG999"}


def _preds(jf, arms, v, i, spd, s_clean):
    g = J.gate_of(jf, v, i, spd) if GATED & set(arms) else None
    return {a: J3.predict3(a, jf, v, i, spd, gate=g if a in GATED else None, s_clean=s_clean) for a in arms}


def _clean(held, arms):
    k = (held, tuple(arms))
    if k not in _C:
        jf = J.jfold(held)
        s = jf.f23.base.s
        _C[k] = {a: p[0] for a, p in _preds(jf, [a for a in arms if a != "ORACLE"], s.v, s.i, s.spd, s).items()}
    return _C[k]


def build(jf, t):
    s = jf.f23.base.s
    k = t["kind"]
    if k == "attack3":
        s2, v, i, spd, m = AT3.attack3(jf, t["spec"], t["seed"])
        return s2, v, i, spd, m
    if k == "tier":
        s2, v, i, spd = AT1.attack(s, t["tier"], t["amp"], t["period"], t["couple"], t["seed"])
    elif k == "scenario":
        s2, v, i, spd = R2.scenario(s, t["name"], t["seed"])
    elif k == "honest_i":
        s2, v, i, spd = AT3.honest_i(s, t["name"], t["seed"])
    elif k == "honest_v":
        s2, v, i, spd = AT1.honest(s, t["name"], t["seed"])
    else:
        s2, v, i, spd = s, s.v, s.i, s.spd
    return s2, v, i, spd, None


def run_task(t: dict) -> dict:
    jf = J.jfold(t["held"])
    b = jf.f23.base
    s, w = b.s, b.w
    arms = list(t["arms"]) if "raw" in t["arms"] else ["raw"] + list(t["arms"])
    pc = _clean(t["held"], arms)
    s2, v, i, spd, m = build(jf, t)
    jf2 = J.with_session(jf, s2)
    y = w.y
    P = _preds(jf2, arms, v, i, spd, s)
    clean_raw = float(np.abs(pc["raw"] - y).mean())
    out = {}
    if t.get("blocks"):
        tw = s.t[w.rows]
        bid = np.floor((tw - tw.min()) / P3.BOOT_BLOCK_S).astype(int)
        nb = int(bid.max()) + 1
        cnt = np.bincount(bid, minlength=nb)
    for a in arms:
        p, info = P[a]
        e = np.abs(p - y)
        d = dict(mae=float(e.mean()), clean_mae=float(np.abs(pc[a] - y).mean()) if a in pc else None, proxy=float(np.abs(p - pc[a]).mean()) if a in pc else None)
        if "uI" in info:
            d.update(fire=float(info.get("uI_pre", info["uI"]).mean()), uV=float(info["uV"].mean()), uS=float(info["uS"].mean()))
        if t.get("blocks") and a in pc:
            d["blk_att"] = np.round(np.bincount(bid, weights=e, minlength=nb), 3).tolist()
            d["blk_cln"] = np.round(np.bincount(bid, weights=np.abs(pc[a] - y), minlength=nb), 3).tolist()
        out[a] = d
    keep = {k: t[k] for k in ("held", "kind", "tier", "amp", "period", "couple", "seed", "name", "spec", "tag") if k in t}
    res = dict(**keep, clean_raw=clean_raw, arms=out)
    if t.get("blocks"):
        res["blk_cnt"] = cnt.tolist()
    if m is not None:
        res["mean_abs_di"] = float(np.abs(i - s.i)[m["mask_i"]].mean()) if m["mask_i"].any() else 0.0
        res["frac_attacked_rows"] = float(m["mask_i"].mean())
    return res
