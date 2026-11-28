"""Change 30, Track V: independent evaluation of OUR sensor-channel methods on Olena's AGV data (Phase B, B2).

Scenarios tamper the SENSOR channels of our task (V / I / navigation speed / wheel speeds) inside Olena's evaluation range
(rows [1000, 16000) of each timestamp-sorted file; our session row = her row + 1000; verified bit-identical for V); the
target channel is untouched.  Generators are imported UNCHANGED:
  (a) oblivious G2   rcr22/attacks.py::apply with rcr22/protocol.py::SCENARIOS (S1-S9)
  (b) honest G1      qa27/agv.py::heavy SH2 (dropout, V=0, 60 s blocks) / SH3 (stuck V, 120 s blocks) = the Change 28
                     closure faults, and the mild registered H1 / H2 (rcr24/attacks.py::honest) via unified25/core.py::attack_in_segment
  (c) adaptive G2    rcr24/attacks3.py::attack3, families A-E, frozen spec with the highest EVAL3 damage against RCX8
Placement: ONE event per window in the Change 29 DEV (3, 8, 13, 18) and TEST (5, 10, 15, 20, 23) windows of clients 1 and 3
(set = dev | test = one attacked session per client and set).  Event length = min(spec block_s, window span): shorter events
keep the generator's own random onset inside the window, longer ones cover the whole window ("whole-window shim": the window
is handed to the unchanged generator as a stand-alone session with one block; see ``block_plan``).

Detection (row level, Change 29 metric code ``olena29.screen.window_metrics / aggregate_counts``):
  RCX8 gates    qa27.quality.rcx_evidence (v = V-I gate kappa 8, cs = current-speed, wh = wheel-nav) and their union
  VG8 gate      current-speed residual > training q99 (rcr24.joint.jfold().thr_g) [+ wheel gate q999]
  OLENA-V2-ON-V  Olena Final V2 detect_enabled_methods on the (attacked) voltage window, lstm_errs = 0, volt_win = same window
Calibration "loso" = as frozen (all pre-tail rows of the OTHER two clients, exactly the RCX8 fold); "dev" = sensitivity: the
evaluated client's trimmed head rows (0-999) + its DEV windows 3, 8, 13, 18 only (clean rows; never TEST).
Forecasting: dV(t+60 s) MAE of raw / V-free / RCX8 / ATX48 / VG8 (LOSO as frozen) and persistence.

Every cell: "transferred frozen, developed on the same sessions" (Changes 13-28 used these three sessions).

Stages:  python -m agv_fl_security.olena30.trackv --stage run --client 1 [--budget-s 480]    (resumable)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
C29 = REPO / "research_artifacts" / "olena-new-benchmark" / "r1-20261122"
OUT = C30 / "our_methods" / "trackv"
PARTS = OUT / "_parts"
EVAL3 = REPO / "docs" / "generated" / "c24" / "phase3" / "eval_adaptive.jsonl"
FROZEN3 = REPO / "docs" / "generated" / "c24" / "phase3" / "frozen_attacks.json"

WIN = 600
LO0 = 1000
N_ROWS = 15000
N_WINDOWS = 25
DEV_WINDOWS = (3, 8, 13, 18)
TEST_WINDOWS = (5, 10, 15, 20, 23)
SETS = {"dev": DEV_WINDOWS, "test": TEST_WINDOWS}
FAULT_CLIENTS = (1, 3)
CLIENTS = (1, 2, 3)
ARMS = ("raw", "vfree", "RCX8", "ATX48", "VG8")
CALS = ("loso", "dev")

OBLIVIOUS = ("S1_spike1500", "S2_offset300", "S3_drift400", "S4_bump400", "S5_osc30_a300", "S6_osc30_a500",
             "S7_osc30_a500c", "S8_osc30_i500", "S9_osc30_vis")
HONEST_HEAVY = {"SH2_dropout_heavy": "SH2", "SH3_stuck_heavy": "SH3"}
HONEST_MILD = ("H1_dropout0_5s", "H2_stuck_10s")
ADAPTIVE = tuple(f"ADA_{f}" for f in "ABCDE")


def scenario_table() -> Dict[str, Dict[str, Any]]:
    t: Dict[str, Dict[str, Any]] = {}
    for n in OBLIVIOUS:
        t[n] = dict(group="G2-oblivious", kind="oblivious", name=n)
    for n, h in HONEST_HEAVY.items():
        t[n] = dict(group="G1-honest", kind="heavy", name=h)
    for n in HONEST_MILD:
        t[n] = dict(group="G1-honest", kind="mild", name=n)
    for n in ADAPTIVE:
        t[n] = dict(group="G2-adaptive", kind="adaptive", name=n, fam=n[-1])
    return t


SCEN = scenario_table()


def seed_of(client: int, window: int) -> int:
    return 30000 + 100 * client + window


def win_rows(w: int) -> Tuple[int, int]:
    lo = LO0 + WIN * (w - 1)
    return lo, lo + WIN                                    # half-open session rows


# ------------------------------------------------------------------------------------------- adaptive spec choice
def adaptive_specs(eval3: Path = EVAL3, frozen3: Path = FROZEN3) -> Dict[str, Dict[str, Any]]:
    """Per family the frozen Change 24 phase 3 spec with the highest mean EVAL3 excess MAE of RCX8 over its clean MAE
    (15 cells = 3 held-out sessions x 5 EVAL3 seeds each; all 69 unique frozen specs are ranked)."""
    rows = [json.loads(l) for l in open(eval3)]
    acc: Dict[str, List[float]] = {}
    spec_of: Dict[str, dict] = {}
    for r in rows:
        if r.get("kind") != "attack3":
            continue
        a = r["arms"]["RCX8"]
        acc.setdefault(r["tag"], []).append(a["mae"] - a["clean_mae"])
        spec_of[r["tag"]] = r["spec"]
    frozen = json.load(open(frozen3))
    keys_of: Dict[str, List[str]] = {}
    for k, v in frozen.items():
        for sp in [v["spec"]] + [x["spec"] for x in v.get("alts", [])]:
            keys_of.setdefault(json.dumps(sp, sort_keys=True), []).append(k)
    best: Dict[str, Tuple[float, str]] = {}
    for tag, ex in acc.items():
        fam = spec_of[tag]["fam"]
        m = float(np.mean(ex))
        if fam not in best or m > best[fam][0]:
            best[fam] = (m, tag)
    out = {}
    for fam, (m, tag) in sorted(best.items()):
        sp = spec_of[tag]
        out[fam] = {"spec": sp, "eval3_mean_excess_rcx8_mv": m, "n_cells": len(acc[tag]),
                    "frozen_keys": keys_of.get(json.dumps(sp, sort_keys=True), [])}
    return out


# ------------------------------------------------------------------------------------------- placement + attacks
def window_session(s, lo: int, hi: int, shim: bool):
    """Rows [lo, hi) as a stand-alone Session.  shim=True sets tail_start = n + 60 so that the unchanged generators' usable
    span (``hi - 60``) covers the whole window."""
    from agv_fl_security.forecast13.task import Session
    sl = slice(lo, hi)
    n = hi - lo
    t = s.t[sl] - s.t[lo]          # starts at exactly 0.0 so that high == low in the unchanged generators' onset draw
    return Session(s.name, t, s.v[sl].copy(), s.i[sl].copy(), s.spd[sl].copy(), s.wl[sl].copy(), s.wr[sl].copy(),
                   (n + 60) if shim else None)


def block_plan(t: np.ndarray, block_s: float) -> Tuple[bool, float, float]:
    """One block per window.  Returns (shim, frac, block_s_eff) such that the unchanged ``_blocks`` draws exactly one block of
    min(block_s, span) seconds (random onset when shorter than the usable span, the whole window otherwise)."""
    n = len(t)
    t = np.asarray(t, dtype=float) - float(t[0])
    usable = float(t[n - 61])
    if block_s >= usable:
        return True, 1.0, float(t[n - 1])              # one block [0, n-1): the whole window except its last row
    return False, block_s / usable, float(block_s)


@dataclasses.dataclass
class Inst:
    client: int
    set: str
    key: str
    v: np.ndarray
    i: np.ndarray
    spd: np.ndarray
    wl: np.ndarray
    wr: np.ndarray
    windows: Tuple[int, ...]
    eff: Dict[str, np.ndarray]                # full-session bool masks: V, I, S, W, union
    meta: Dict[str, Any]


def build_instance(s, client: int, set_name: str, key: str, jf=None, specs: Optional[dict] = None) -> Inst:
    from agv_fl_security.forecast13.task import Session
    from agv_fl_security.rcr22 import attacks as AT22
    from agv_fl_security.rcr22 import protocol as P22
    from agv_fl_security.unified25 import core as UC
    sc = SCEN[key]
    v, i, spd, wl, wr = s.v.copy(), s.i.copy(), s.spd.copy(), s.wl.copy(), s.wr.copy()
    meta: Dict[str, Any] = {"scenario": key, "group": sc["group"], "kind": sc["kind"], "client": client, "set": set_name,
                            "windows": list(SETS[set_name]), "per_window": {}}
    for w in SETS[set_name]:
        lo, hi = win_rows(w)
        seed = seed_of(client, w)
        info: Dict[str, Any] = {"seed": seed}
        if sc["kind"] == "oblivious":
            cfg = dict(P22.SCENARIOS[sc["name"]])
            if cfg["kind"] == "spike":
                sub = window_session(s, lo, hi, False)
            else:
                shim, frac, bs = block_plan(s.t[lo:hi], cfg["block_s"])
                cfg.update(frac=frac, block_s=bs)
                sub = window_session(s, lo, hi, shim)
                info.update(shim=shim, block_s_eff=bs)
            vv, ii, ss, fv = AT22.apply(sub, sc["name"], cfg, seed)
            v[lo:hi], i[lo:hi], spd[lo:hi] = vv, ii, ss
        elif sc["kind"] == "heavy":
            from agv_fl_security.qa27 import agv as QA
            sv = QA.heavy(s, lo, hi - 1, sc["name"], seed)
            v[lo:hi] = sv.v[lo:hi]
        elif sc["kind"] == "mild":
            _s2, V, I, S, _fam = UC.attack_in_segment(s, lo, hi - 1, sc["name"], seed)
            v[lo:hi], i[lo:hi], spd[lo:hi] = V[lo:hi], I[lo:hi], S[lo:hi]
            wl[lo:hi], wr[lo:hi] = _s2.wl[lo:hi], _s2.wr[lo:hi]
        elif sc["kind"] == "adaptive":
            from agv_fl_security.rcr24 import attacks3 as AT3
            from agv_fl_security.rcr24 import joint as J
            spec = dict(specs[sc["fam"]]["spec"])
            shim, frac, bs = block_plan(s.t[lo:hi], spec["block_s"])
            spec.update(frac=frac, block_s=bs)
            sub = window_session(s, lo, hi, shim)
            s2, vv, ii, ss, masks = AT3.attack3(J.with_session(jf, sub), spec, seed)
            v[lo:hi], i[lo:hi], spd[lo:hi] = vv, ii, ss
            wl[lo:hi], wr[lo:hi] = s2.wl, s2.wr
            info.update(shim=shim, block_s_eff=bs, spec_block_s=specs[sc["fam"]]["spec"]["block_s"])
        eff_w = {"V": int((v[lo:hi] != s.v[lo:hi]).sum()), "I": int((i[lo:hi] != s.i[lo:hi]).sum()),
                 "S": int((spd[lo:hi] != s.spd[lo:hi]).sum()),
                 "W": int(((wl[lo:hi] != s.wl[lo:hi]) | (wr[lo:hi] != s.wr[lo:hi])).sum())}
        info["n_changed"] = eff_w
        meta["per_window"][str(w)] = info
    effV, effI, effS = v != s.v, i != s.i, spd != s.spd
    effW = (wl != s.wl) | (wr != s.wr)
    eff = {"V": effV, "I": effI, "S": effS, "W": effW, "union": effV | effI | effS | effW}
    meta["n_changed_total"] = {k: int(m.sum()) for k, m in eff.items()}
    return Inst(client, set_name, key, v, i, spd, wl, wr, tuple(SETS[set_name]), eff, meta)


def view(s, inst: Inst):
    return dataclasses.replace(s, v=inst.v, i=inst.i, spd=inst.spd, wl=inst.wl, wr=inst.wr)


# ------------------------------------------------------------------------------------------- calibration
@dataclasses.dataclass
class GateBundle:
    gt: Any                    # unified25.protoB.Gates (cal, cs_beta, cs_thr q999, wh_thr q999)
    thr_g: float               # VG8 current-speed threshold (training q99)
    tag: str


def dev_parts_keys(s) -> Tuple[dict, dict]:
    """Segments for the DEV-only fit: trimmed head rows 0-999 and the clean rows of DEV windows 3, 8, 13, 18."""
    segs = [(0, LO0 - 1)] + [(win_rows(w)[0], win_rows(w)[1] - 1) for w in DEV_WINDOWS]
    S = {f"seg{k}": s for k in range(len(segs))}
    sp = {f"seg{k}": dict(train=seg) for k, seg in enumerate(segs)}
    return S, sp


def make_gates(sessions: dict, held: str, jf) -> Dict[str, GateBundle]:
    from agv_fl_security.forecast13.task import Session
    from agv_fl_security.rcr22 import arms as A22
    from agv_fl_security.unified25 import protoB as B
    s = sessions[held]
    others = {k: o for k, o in sessions.items() if k != held}
    sp = {k: dict(train=(0, (o.tail_start if o.tail_start is not None else o.n) - 1)) for k, o in others.items()}
    gt = B.fit_gates(others, sp)
    gb_loso = GateBundle(gt, float(jf.thr_g), "loso")
    # parity of the re-fitted LOSO gates with the RCX8 fold (same rows, same estimators)
    b = jf.f23.base
    par = dict(r=(gt.cal.r_mv_per_a, b.cal.r_mv_per_a), sigma=(gt.cal.sigma_r, b.cal.sigma_r), cs_thr=(gt.cs_thr, b.cs_thr),
               wh_thr=(gt.wh_thr, b.wh_thr), beta_maxdiff=float(np.abs(gt.cs_beta - b.cs_beta).max()))
    S2, sp2 = dev_parts_keys(s)
    gd = B.fit_gates(S2, sp2)
    res = np.concatenate([A22.cs_residual(gd.cs_beta, s, s.i, s.spd)[lo:hi + 1] for lo, hi in [v["train"] for v in sp2.values()]])
    thr_g_dev = float(np.nanquantile(res, 0.99))
    gb_dev = GateBundle(gd, thr_g_dev, "dev")
    return {"loso": gb_loso, "dev": gb_dev, "_parity": par}


def gate_params(gb: GateBundle) -> Dict[str, Any]:
    return {"tag": gb.tag, "R_mv_per_A": float(gb.gt.cal.r_mv_per_a), "sigma_r": float(gb.gt.cal.sigma_r),
            "run_len_v_s": float(gb.gt.cal.run_len_v_s), "cs_thr_q999": float(gb.gt.cs_thr), "wh_thr_q999": float(gb.gt.wh_thr),
            "vg8_thr_q99": float(gb.thr_g)}


# ------------------------------------------------------------------------------------------- detectors
def gate_flags(sv, gb: GateBundle) -> Dict[str, np.ndarray]:
    """Row flags over her range for the RCX8 gates (rcx_evidence) and the VG8 gate."""
    from agv_fl_security.qa27 import quality as QL
    from agv_fl_security.rcr22 import arms as A22
    ev = QL.rcx_evidence(sv, LO0, LO0 + N_ROWS - 1, gb.gt)
    r = A22.cs_residual(gb.gt.cs_beta, sv, sv.i, sv.spd)[LO0:LO0 + N_ROWS]
    cs99 = np.nan_to_num(r, nan=0.0) > gb.thr_g
    return {"rcx_v": ev["v"], "rcx_cs": ev["cs"], "rcx_wh": ev["wh"], "rcx_union": ev["v"] | ev["cs"] | ev["wh"],
            "vg8_cs99": cs99, "vg8_cs99_wh": cs99 | ev["wh"]}


class OlenaV:
    """OLENA-V2-ON-V: the frozen Final V2 detectors on a voltage window (no LSTM channel)."""

    def __init__(self, threads: int = 1):
        from agv_fl_security.olena30 import native_loader as nl
        self.ns = nl.load_native(threads=threads)
        scratch = OUT / "_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.cfg = nl.make_config(self.ns, nl.DEFAULT_C30_ROOT, results_dir=scratch, seed=42)
        self.methods = list(self.ns.get_active_methods(self.cfg))

    def run(self, vwin: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        vwin = np.asarray(vwin, dtype=np.float64)
        dm, _, _ = self.ns.detect_enabled_methods(vwin, np.zeros(len(vwin)), self.cfg, None, volt_win=vwin)
        return {m: (np.asarray(dm[m][0]), np.asarray(dm[m][1]) > 0.0) for m in self.methods}


# ------------------------------------------------------------------------------------------- client context
@dataclasses.dataclass
class Ctx:
    k: int
    name: str
    s: Any
    jf: Any
    gb: Dict[str, GateBundle]
    clean_flags: Dict[str, Dict[str, np.ndarray]]       # cal -> method -> bool[N_ROWS]
    clean_v2: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]   # window -> method -> (level, flag)
    clean_pred: Dict[str, np.ndarray]
    olena: OlenaV
    timings: Dict[str, List[float]]
    lvc_cal: Any = None                 # EXTRA (not in the brief): LVC read on the V channel, level (target) assumed untouched
    lvc_level: Any = None
    lvc_clean: Any = None


def tick(timings: Dict[str, List[float]], key: str, t0: float, rows: int) -> None:
    timings.setdefault(key, []).append((time.perf_counter() - t0) / max(rows, 1) * 1000.0)   # s per 1000 rows


def make_ctx(k: int, olena: OlenaV, need_fc: bool = True) -> Ctx:
    from agv_fl_security.rcr24 import joint as J
    from agv_fl_security.rcr22 import runner as R22
    name = f"session{k}"
    t0 = time.time()
    jf = J.jfold(name)
    print(f"[ctx c{k}] jfold {time.time() - t0:.1f}s", flush=True)
    S = R22._CACHE["sessions"]
    s = S[name]
    gb = make_gates(S, name, jf)
    timings: Dict[str, List[float]] = {}
    clean_flags = {}
    for cal in CALS:
        t1 = time.perf_counter()
        clean_flags[cal] = gate_flags(s, gb[cal])
        tick(timings, f"gates_{cal}", t1, N_ROWS)
    clean_v2 = {}
    for w in range(1, N_WINDOWS + 1):
        lo, hi = win_rows(w)
        t1 = time.perf_counter()
        clean_v2[w] = olena.run(s.v[lo:hi])
        tick(timings, "olena_v2_on_v", t1, WIN)
    clean_pred = {}
    if need_fc:
        for arm in ARMS:
            t1 = time.perf_counter()
            clean_pred[arm] = J.predict(arm, jf, s.v, s.i, s.spd)[0]
            tick(timings, f"fc_{arm}", t1, len(jf.f23.base.w.rows))
    from agv_fl_security.olena30 import lvc as LV
    levels, volts = LV._load_clean()
    cal = LV.calibrate_loso(levels, volts, k - 1)
    lvc_clean = LV.flags(levels[k - 1], s.v[LO0:LO0 + N_ROWS], cal)[0]
    return Ctx(k, name, s, jf, gb, clean_flags, clean_v2, clean_pred, olena, timings, cal, levels[k - 1], lvc_clean)


# ------------------------------------------------------------------------------------------- natural clean flags
def natural_rows(ctx: Ctx) -> List[Dict[str, Any]]:
    rows = []

    def add(method, cal, flag_by_window, n_per_window):
        rate = np.array([flag_by_window[w - 1] / n_per_window for w in range(1, N_WINDOWS + 1)])
        den = float(rate[1:20].mean())
        rows.append({"client": ctx.k, "method": method, "cal": cal, "n_flag": int(sum(flag_by_window)), "n_rows": N_ROWS,
                     "flags_per_1000_rows": 1000.0 * float(rate.mean()), "flag_rate_w2_20": den,
                     "flag_rate_w21_25": float(rate[20:25].mean()),
                     "ratio_w21_25_over_w2_20": float(rate[20:25].mean() / den) if den > 0 else float("nan"),
                     "flag_rate_w1": float(rate[0]), **{f"w{w}": float(rate[w - 1]) for w in range(1, N_WINDOWS + 1)}})

    for cal in CALS:
        for m, f in ctx.clean_flags[cal].items():
            add(m, cal, [int(f[(w - 1) * WIN:w * WIN].sum()) for w in range(1, N_WINDOWS + 1)], WIN)
    add("lvc_on_V", "loso", [int(ctx.lvc_clean[(w - 1) * WIN:w * WIN].sum()) for w in range(1, N_WINDOWS + 1)], WIN)
    for m in ctx.olena.methods:
        add("olena_v2:" + m, "none", [int(ctx.clean_v2[w][m][1].sum()) for w in range(1, N_WINDOWS + 1)], WIN)
    return rows


# ------------------------------------------------------------------------------------------- detection of an instance
def detect_instance(ctx: Ctx, inst: Inst) -> List[Dict[str, Any]]:
    from agv_fl_security.olena29 import screen as scr
    sv = view(ctx.s, inst)
    flags_att: Dict[str, Dict[str, np.ndarray]] = {}
    for cal in CALS:
        t1 = time.perf_counter()
        flags_att[cal] = gate_flags(sv, ctx.gb[cal])
        tick(ctx.timings, f"gates_{cal}", t1, N_ROWS)
    from agv_fl_security.olena30 import lvc as LV
    t1 = time.perf_counter()
    lvc_att, lvc_sc = LV.flags(ctx.lvc_level, inst.v[LO0:LO0 + N_ROWS], ctx.lvc_cal)
    tick(ctx.timings, "lvc_on_V", t1, N_ROWS)
    rows: List[Dict[str, Any]] = []
    base = {"client": ctx.k, "set": inst.set, "scenario": inst.key, "group": SCEN[inst.key]["group"]}
    truths = {"V": inst.eff["V"][LO0:LO0 + N_ROWS], "union": inst.eff["union"][LO0:LO0 + N_ROWS]}
    for w in inst.windows:
        lo = (w - 1) * WIN
        sl = slice(lo, lo + WIN)
        for truth, eff_full in truths.items():
            eff = eff_full[sl]
            for cal in CALS:
                for m, f in flags_att[cal].items():
                    cf = ctx.clean_flags[cal][m]
                    r = scr.window_metrics(f[sl], eff, f[sl].astype(float), cf[sl])
                    r.update(base, window=w, method=m, cal=cal, truth=truth)
                    auc, ap = scr.level_rank_metrics(f[sl].astype(float), eff)
                    r.update(auroc_level=auc, auprc_level=ap)
                    rows.append(r)
        for truth, eff_full in truths.items():
            eff = eff_full[sl]
            fl = lvc_att[sl]
            r = scr.window_metrics(fl, eff, fl.astype(float), ctx.lvc_clean[sl])
            r.update(base, window=w, method="lvc_on_V", cal="loso", truth=truth)
            auc, ap = scr.level_rank_metrics(lvc_sc[sl], eff)
            r.update(auroc_level=auc, auprc_level=ap)
            rows.append(r)
        vwin = inst.v[LO0 + lo:LO0 + lo + WIN]
        t1 = time.perf_counter()
        att = ctx.olena.run(vwin)
        tick(ctx.timings, "olena_v2_on_v", t1, WIN)
        for truth, eff_full in truths.items():
            eff = eff_full[sl]
            for m, (lev, fl) in att.items():
                cf = ctx.clean_v2[w][m][1]
                r = scr.window_metrics(fl, eff, lev, cf)
                r.update(base, window=w, method="olena_v2:" + m, cal="none", truth=truth)
                auc, ap = scr.level_rank_metrics(lev, eff)
                r.update(auroc_level=auc, auprc_level=ap)
                rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------- forecasting of an instance
def forecast_instance(ctx: Ctx, inst: Inst) -> Dict[str, Any]:
    from agv_fl_security.rcr24 import joint as J
    b = ctx.jf.f23.base
    w = b.w
    s_att = view(ctx.s, inst)
    jf_att = J.with_session(ctx.jf, s_att)
    gate = J.gate_of(jf_att, inst.v, inst.i, inst.spd)
    per_win_mask = {}
    for wn in inst.windows:
        lo, hi = win_rows(wn)
        per_win_mask[wn] = (w.c0 >= lo) & (w.r1 + 1 <= hi - 1)
    mask = np.zeros(len(w.rows), dtype=bool)
    for m in per_win_mask.values():
        mask |= m
    out: Dict[str, Any] = {"n_rows": int(mask.sum()), "persistence_mae": float(np.abs(w.y[mask]).mean()), "arms": {},
                           "per_window": {str(k): int(m.sum()) for k, m in per_win_mask.items()}}
    for arm in ARMS:
        t1 = time.perf_counter()
        p = J.predict(arm, jf_att, inst.v, inst.i, inst.spd, gate=gate)[0]
        tick(ctx.timings, f"fc_{arm}", t1, len(w.rows))
        e_att = np.abs(p - w.y)
        e_cln = np.abs(ctx.clean_pred[arm] - w.y)
        out["arms"][arm] = {"mae_attacked": float(e_att[mask].mean()), "mae_clean": float(e_cln[mask].mean()),
                            "per_window_attacked": {str(k): float(e_att[m].mean()) for k, m in per_win_mask.items()},
                            "per_window_clean": {str(k): float(e_cln[m].mean()) for k, m in per_win_mask.items()},
                            "persistence_per_window": {str(k): float(np.abs(w.y[m]).mean()) for k, m in per_win_mask.items()}}
    return out


# ------------------------------------------------------------------------------------------- run
def _dump(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(path)


def run_client(k: int, budget_s: float = 1e9, only: Optional[List[str]] = None, threads: int = 1,
               sets: Tuple[str, ...] = ("dev", "test"), force: bool = False) -> None:
    t_start = time.time()
    PARTS.mkdir(parents=True, exist_ok=True)
    specs = adaptive_specs()
    _dump(OUT / "adaptive_specs.json", specs)
    jobs: List[Tuple[str, str]] = []
    if k in FAULT_CLIENTS:
        jobs = [(st, key) for st in sets for key in SCEN]
    todo = [(st, key) for st, key in jobs if (force or not (PARTS / f"c{k}_{st}_{key}.json").exists()) and (not only or key in only)]
    need_nat = force or not (PARTS / f"c{k}_natural.json").exists()
    if not todo and not need_nat:
        print(f"[c{k}] nothing to do", flush=True)
        return
    olena = OlenaV(threads)
    ctx = make_ctx(k, olena, need_fc=bool(todo))
    if need_nat:
        _dump(PARTS / f"c{k}_natural.json", {"rows": natural_rows(ctx), "gates": {c: gate_params(ctx.gb[c]) for c in CALS},
                                              "parity": ctx.gb["_parity"]})
        print(f"[c{k}] natural done", flush=True)
    for st, key in todo:
        if time.time() - t_start > budget_s:
            print(f"[c{k}] budget reached; rerun to resume", flush=True)
            break
        ts = time.time()
        inst = build_instance(ctx.s, k, st, key, jf=ctx.jf, specs=specs)
        det = detect_instance(ctx, inst)
        fc = forecast_instance(ctx, inst)
        _dump(PARTS / f"c{k}_{st}_{key}.json", {"meta": inst.meta, "det": det, "fc": fc, "seconds": time.time() - ts})
        print(f"[c{k}] {st} {key} {time.time() - ts:.1f}s changed={inst.meta['n_changed_total']}", flush=True)
    tm = {m: float(np.median(v)) for m, v in ctx.timings.items()}
    _dump(PARTS / f"c{k}_timings_{int(time.time())}.json", {"median_s_per_1000_rows": tm, "n": {m: len(v) for m, v in ctx.timings.items()}})


def measure_runtime(k: int = 1, reps: int = 5) -> Dict[str, Any]:
    """Wall-clock seconds per 1000 rows on client k's CLEAN session, single thread, models already fitted (jfold excluded).
    Forecast arms are timed END TO END (V-I gate pass included) on all decision rows of the session."""
    from agv_fl_security.olena30 import lvc as LV
    from agv_fl_security.qa27 import quality as QL
    from agv_fl_security.rcr22 import arms as A22
    from agv_fl_security.rcr24 import joint as J
    olena = OlenaV(1)
    ctx = make_ctx(k, olena, need_fc=False)
    s, jf = ctx.s, ctx.jf
    out: Dict[str, Any] = {}

    def timeit(fn, rows):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return {"s_per_1000_rows": float(np.median(ts)) / rows * 1000.0, "rows": int(rows), "reps": reps}

    out["RCX8_gates_rcx_evidence (v,cs,wh; 15000 rows)"] = timeit(lambda: QL.rcx_evidence(s, LO0, LO0 + N_ROWS - 1, ctx.gb["loso"].gt), N_ROWS)
    out["VG8_gate (cs q99 residual only)"] = timeit(lambda: A22.cs_residual(ctx.gb["loso"].gt.cs_beta, s, s.i, s.spd), s.n)
    out["OLENA-V2-ON-V (8 detectors, per 600-row window)"] = timeit(lambda: [olena.run(s.v[win_rows(w)[0]:win_rows(w)[1]]) for w in range(1, 6)], 5 * WIN)
    levels, volts = LV._load_clean()
    cal = LV.calibrate_loso(levels, volts, k - 1)
    out["LVC (15000 rows)"] = timeit(lambda: LV.flags(levels[k - 1], volts[k - 1], cal), N_ROWS)
    nrows = int(len(jf.f23.base.w.rows))
    for arm in ARMS:
        out[f"forecast {arm} (end-to-end incl. V-I gate; {nrows} decision rows)"] = timeit(lambda a=arm: J.predict(a, jf, s.v, s.i, s.spd), nrows)
    _dump(OUT / "trackv_runtime_end_to_end.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="run", choices=["run", "specs", "runtime"])
    ap.add_argument("--client", type=int, default=1)
    ap.add_argument("--budget-s", type=float, default=1e9)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sets", nargs="*", default=["dev", "test"])
    ap.add_argument("--force", action="store_true", help="recompute and overwrite existing parts")
    a = ap.parse_args(argv)
    if a.stage == "specs":
        print(json.dumps(adaptive_specs(), indent=1))
        return
    if a.stage == "runtime":
        for m, v in measure_runtime(a.client).items():
            print(f"{m}: {v['s_per_1000_rows']:.5f} s / 1000 rows")
        return
    run_client(a.client, a.budget_s, a.only, a.threads, tuple(a.sets), a.force)


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
