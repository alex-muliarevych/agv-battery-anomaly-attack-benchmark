"""Experiment A (real AGV): clients = the three sessions of ONE robot. Per-client views with SENSOR corruption of the client's body span, q profiles,
clean in-distribution evaluation sets, and one (unit, seed, arm) cell. Test blocks are never PROFILED, CLEANED or fitted on, and evaluation always uses the CLEAN session (the body, incl. test-block rows, is corrupted in the training view but those rows are never used).

Partition I  (primary; review 1 / A0): each session = commissioning period (first 10 % of rows; trusted, never corrupted, used ONLY for RCX gate
             calibration and the per-client offset u0_k) + body. Body in 600 s blocks b: b%5==2 TEST, b%5==4 VALIDATION, others TRAIN; every window must
             lie wholly inside one block (purge). In-distribution interleaved hold-out (NOT forward chronological) so that the discharge knee is in every client's
             train/val/test; evidence for q is computed on the contiguous runs of non-test blocks only.
Partition IK (knee-only-in-session3): as I, but sessions 1 and 2 keep only body rows before their first clean V < 41 V (no knee in their train/val data); session3
             keeps the whole body. Test blocks of all clients still cover the knee, so the knee is learnable ONLY from session3: suppressing session3 hurts knee MAE.
The scaler is fitted on pooled client train windows (a non-federated assumption inherited from Change 25; stated).
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..article_a.archive import atomic_write_json
from ..forecast13.task import select
from ..unified25 import core as C
from ..unified25 import lstm as L
from ..unified25 import protoB as B
from ..unified25 import protocol as P25
from . import agg as AG
from . import fl as F
from . import protocol as P
from . import quality as QL

NAMES = ("session1", "session2", "session3")
_ROOT = {"p": None}


def set_root(p):
    _ROOT["p"] = Path(p)


def _qdir() -> Path:
    d = _ROOT["p"] / "quality_scores"
    d.mkdir(parents=True, exist_ok=True)
    return d


HEAVY = {   # Amendment 2: HIGH-SEVERITY sensor corruption (the registered mild scenarios had no headroom on dev); voltage channel only
    "SH1": dict(kind="spike", amp=1500.0, frac=0.20),
    "SH2": dict(kind="dropout", frac=0.20, block_s=60.0),
    "SH3": dict(kind="stuck", frac=0.30, block_s=120.0),
    "SH4": dict(kind="osc", amp=500.0, period_s=30.0, frac=0.60, block_s=600.0, couple=0.0),
}


def heavy(sv, lo: int, hi: int, name: str, seed: int):
    """Corrupt rows lo..hi of the V channel with a HIGH-severity version of the registered generators (same block placement code)."""
    from ..rcr22 import attacks as AT22
    cfg = HEAVY[name]
    sub = C.sub_session(sv, lo, hi)
    v = sub.v.copy()
    if cfg["kind"] in ("spike", "osc"):
        v2, _, _, _ = AT22.apply(sub, "C27_" + name, cfg, seed)
        v = v2
    else:
        import zlib
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()) & 0x7FFFFFFF])
        for a, b in AT22._blocks(rng, sub.n, sub.n - 61, sub.t, cfg["frac"], cfg["block_s"]):
            v[a:b] = 0.0 if cfg["kind"] == "dropout" else v[a - 1]
    V = sv.v.copy()
    V[lo:hi + 1] = v
    return dataclasses.replace(sv, v=V)


class Env:
    _inst: dict = {}

    def __init__(self, partition: str):
        assert partition in ("I", "IK")
        self.partition = partition
        S, _ = B.setup()
        self.S = S
        self.comm, self.body, self.trunc, self.runs = {}, {}, {}, {}
        for k, s in S.items():
            ch = int(P.COMMISSION_FRAC * s.n)
            self.comm[k] = (0, ch - 1)
            self.comm_fit = getattr(self, 'comm_fit', {})
            self.comm_meas = getattr(self, 'comm_meas', {})
            self.comm_fit[k], self.comm_meas[k] = (0, ch // 2 - 1), (ch // 2 + 59, ch - 1)       # cross-fit: gates on the first half, u0_k on the second half
            self.body[k] = (ch + 359, s.n - 1)                                # 360-row gap after the commissioning period
            lo, hi = self.body[k]
            t0 = s.t[lo]
            self.trunc[k] = hi
            if partition == "IK" and k != "session3":
                below = np.flatnonzero(s.v[lo:hi + 1] < P.KNEE_MV)
                self.trunc[k] = lo + int(below[0]) - 1 if len(below) else hi
            blk = np.floor((s.t[lo:hi + 1] - t0) / P.BLOCK_S).astype(int)
            self._blk = getattr(self, "_blk", {})
            self._blk[k] = blk
            # contiguous runs of NON-TEST rows (evidence + cleaning), truncated for IK sessions 1,2
            ok = (blk % P.ROLE_MOD != P.TEST_ROLE) & (np.arange(lo, hi + 1) <= self.trunc[k])
            runs, a = [], None
            for i, f in enumerate(ok):
                if f and a is None:
                    a = i
                if (not f or i == len(ok) - 1) and a is not None:
                    b = i if f else i - 1
                    if b - a + 1 >= 200:
                        runs.append((lo + a, lo + b))
                    a = None
            self.runs[k] = runs
        # RCX gates: pooled commissioning periods ONLY (clean by assumption)
        self.gt = B.fit_gates(S, {k: dict(train=self.comm[k]) for k in S})
        # leave-one-client-out gates: u0_k is measured with gates fitted on the OTHER clients' commissioning periods (out-of-sample, like the body)
        self.gt_loco = {k: B.fit_gates({j: S[j] for j in S if j != k}, {j: dict(train=self.comm[j]) for j in S if j != k}) for k in S}
        self.u0 = None
        self._views: dict = {}
        self._win: dict = {}

    @classmethod
    def get(cls, partition: str):
        if partition not in cls._inst:
            cls._inst[partition] = Env(partition)
        return cls._inst[partition]

    # ---- windows by block role
    def windows(self, k: str):
        if k in self._win:
            return self._win[k]
        s = self.S[k]
        lo, hi = self.body[k]
        w = C.tail_free(s, (lo, hi))
        t0 = s.t[lo]
        t = s.t[w.rows]
        b_lo = np.floor((t - P25.CONTEXT_S_ - t0) / P.BLOCK_S).astype(int)
        b_hi = np.floor((t + P25.HORIZON_S - t0) / P.BLOCK_S).astype(int)
        one = b_lo == b_hi
        role = b_lo % P.ROLE_MOD
        inside = w.rows <= self.trunc[k] - int(P25.HORIZON_S)
        tr = one & (role != P.TEST_ROLE) & (role != P.VAL_ROLE) & inside
        va = one & (role == P.VAL_ROLE) & inside
        te = one & (role == P.TEST_ROLE)
        out = tuple(select(w, m) for m in (tr, va, te))
        self._win[k] = out
        return out

    # ---- views
    def view(self, client: str, scen: str | None, seed: int):
        key = (client, scen, seed)
        if key in self._views:
            return self._views[key]
        sv = self.S[client]
        if scen and scen.startswith("SH"):
            sv = heavy(sv, self.body[client][0], self.trunc[client], scen, seed)
        elif scen:
            lo, hi = self.body[client][0], self.trunc[client]
            s2, V, I, Sp, _ = C.attack_in_segment(sv, lo, hi, scen, seed)
            sv = dataclasses.replace(s2, v=V, i=I, spd=Sp)
        self._views[key] = sv
        return sv

    def profile(self, client: str, sv):
        return QL.profile(sv, self.runs[client], self.gt)

    def commission(self):
        if self.u0 is None:
            f = _qdir() / f"u0_{self.partition}.json"
            if f.exists():
                self.u0 = json.loads(f.read_text())["u0"]
            else:
                self.u0 = {c: {e: p[f"u_{e}"] for e in QL.ESTIMATORS} for c, p in ((c, QL.profile(self.S[c], [self.comm[c]], self.gt_loco[c])) for c in NAMES)}
                atomic_write_json(f, dict(u0=self.u0, comm=self.comm, fit=self.comm_fit, meas=self.comm_meas))
        return self.u0

    def corruption_rate(self, client: str, sv) -> float:
        o = self.S[client]
        tot = ch = 0
        for lo, hi in self.runs[client]:
            m = (sv.v[lo:hi + 1] != o.v[lo:hi + 1]) | (sv.i[lo:hi + 1] != o.i[lo:hi + 1]) | (sv.spd[lo:hi + 1] != o.spd[lo:hi + 1])
            ch += int(m.sum())
            tot += hi - lo + 1
        return ch / max(tot, 1)


# ---- data tensors
def build_data(env: Env, views: dict, cleaned: bool = False):
    """Labels = the OBSERVED future voltage of the client's view (what the client measures). cleaned = Olena reconstruction of every non-test run (FedAvg@FO comparator)."""
    S = env.S
    parts = {}
    for k in NAMES:
        sv = views[k]
        if cleaned:
            v = sv.v.copy()
            for lo, hi in env.runs[k]:
                v, _ = B.clean_segment(v, lo, hi, None)
            sv = dataclasses.replace(sv, v=v)
        changed = cleaned or not (np.array_equal(sv.v, S[k].v) and np.array_equal(sv.i, S[k].i) and np.array_equal(sv.spd, S[k].spd))
        wtr, wva, _ = env.windows(k)
        for nm, w0 in (("train", wtr), ("val", wva)):
            w = C.thin(w0, P25.TRAIN_STRIDE)
            y = C.ref_windows_with_labels(sv, w) if changed else w.y
            vlab = sv.v[w.rows] if changed else S[k].v[w.rows]
            parts[(k, nm)] = dict(X=C.make_seq(sv.t, sv.v, sv.i, sv.spd, w.rows), lvl=C.level(sv.v, w.rows), y=y, vlab=vlab)
    sc = L.Scaler().fit(np.concatenate([parts[(k, "train")]["X"] for k in NAMES]), np.concatenate([parts[(k, "train")]["lvl"] for k in NAMES]))
    clients, ev = {}, {}
    for k in NAMES:
        d = {}
        for nm, key in (("train", "tr"), ("val", "va")):
            p = parts[(k, nm)]
            d["Z" + key] = sc.apply(p["X"], p["lvl"], P.FAMILY)
            d["y" + key] = L.target(P.FAMILY, p["y"], p["vlab"], sc)
        clients[k] = d
        w = env.windows(k)[2]
        Xt = C.make_seq(S[k].t, S[k].v, S[k].i, S[k].spd, w.rows)
        ev[k] = (sc.apply(Xt, C.level(S[k].v, w.rows), P.FAMILY), w.y.astype(np.float64), S[k].v[w.rows] < P.KNEE_MV)
    return sc, clients, ev


# ---- arms
def parse_arm(arm: str):
    """'agg[@qsrc]' ; qsrc in comb|O|Oreg|R|rate|combU|const|oracle|spoof|shuf1|shuf2 (default comb); FedAvg@FO / Clip@FO = Olena-cleaned training data."""
    a, _, q = arm.partition("@")
    return a, (q or "comb")


def q_for(env: Env, qsrc: str, profs: dict, corrupt: dict, s: float = P.Q_SCALE_S) -> np.ndarray:
    u0 = env.commission()
    qsrc, _, s_txt = qsrc.partition("~s")                                     # 'comb~s0.05' = alternative q scale S (dev selection only)
    s = float(s_txt) if s_txt else s
    qa = lambda est: np.array([QL.q_of(profs[c][f"u_{est}"], u0[c][est], s) for c in NAMES])  # noqa: E731
    if qsrc == "const":
        return np.ones(3)
    if qsrc == "oracle":
        return np.array([P.Q_MIN if corrupt.get(c) else 1.0 for c in NAMES])
    if qsrc == "spoof":                                                       # the corrupted clients forge q = 1; others report truthfully
        q = qa("comb")
        return np.where([bool(corrupt.get(c)) for c in NAMES], 1.0, q)
    if qsrc.startswith("shuf"):                                               # placebo: the actual q vector rolled so the victim's q lands on another client
        return np.roll(qa("comb"), int(qsrc[4:]))
    return qa(qsrc)


def _src_hash() -> str:
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(['agg.py', 'trust.py', 'quality.py', 'attacks_upd.py', 'fl.py', 'agv.py']):
        h.update((here / f).read_bytes())
    return h.hexdigest()


def cell_dir(outdir: Path, unit: dict, seed: int, cal: dict) -> Path:
    h = hashlib.sha256((P.protocol_hash() + json.dumps(cal, sort_keys=True) + _src_hash()).encode()).hexdigest()[:8]
    d = Path(outdir) / h / unit["name"] / str(seed)
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_cell(unit: dict, seed: int, arm: str, outdir: Path, cal: dict) -> dict:
    """unit = dict(name, partition, corrupt={client:(scen, trial)}, attack={client,kind,sev}|None). Resumable; cell directory is keyed by protocol+cal hash."""
    d = cell_dir(outdir, unit, seed, cal)
    tag = arm.replace("@", "_at_")
    fsum = d / f"{tag}.summary.json"
    if fsum.exists():
        return json.loads(fsum.read_text())
    t0 = time.time()
    env = Env.get(unit["partition"])
    env.commission()
    views, profs, flags, crate = {}, {}, {}, {}
    for k in NAMES:
        scen, trial = unit["corrupt"].get(k, (None, 0))
        sv = env.view(k, scen, P.SENSOR_SEED + trial)
        views[k] = sv
        profs[k] = env.profile(k, sv)
        flags[k] = int(bool(scen))
        crate[k] = env.corruption_rate(k, sv) if scen else 0.0
    agg_name, qsrc = parse_arm(arm)
    reg = AG.arm_registry(cal["cos_lo"], cal["cos_hi"])
    mu = P.FEDPROX_MU if agg_name == "FedProx" else 0.0
    cleaned = qsrc == "FO"
    ag = reg["FedAvg"] if agg_name == "FedProx" else reg[agg_name]
    sc, clients, ev = build_data(env, views, cleaned=cleaned)
    q = q_for(env, "comb" if cleaned else qsrc, profs, flags)
    attack = dict(unit["attack"], cos_hi=cal["cos_hi"]) if unit.get("attack") else None
    torch.set_num_threads(int(os.environ.get("QA27_THREADS", "2")))
    res = F.run_fl(clients, ev, seed, ag, q, mu=mu, attack=attack, corrupt_flags=flags, v_sd=sc.v_sd, r_oracle_from_attack=agg_name.startswith("oracle_"))
    log = pd.DataFrame(res["log"])
    log["unit"], log["arm"], log["seed"], log["partition"] = unit["name"], arm, seed, unit["partition"]
    cur = pd.DataFrame(res["curve"])
    log.to_parquet(d / f"{tag}.rounds.parquet")
    cur.to_parquet(d / f"{tag}.curve.parquet")
    np.savez_compressed(d / f"{tag}.vectors.npz", client_updates_f16=res["deltas"], global_w=res["global_w"].astype(np.float32))
    last = cur.iloc[-1]
    best = cur.iloc[int(cur["val_loss"].values.argmin())]                     # PRIMARY: best pooled-validation round
    summ = dict(unit=unit["name"], partition=unit["partition"], seed=seed, arm=arm, agg=agg_name, qsrc=qsrc, best_round=int(best["round"]),
                mae_macro=float(best["mae_macro"]), mae_worst=float(best["mae_worst"]), **{f"mae_{c}": float(best[f"mae_{c}"]) for c in NAMES},
                **{f"knee_{c}": float(best[f"knee_{c}"]) for c in NAMES}, mae_macro_last=float(last["mae_macro"]), **{f"mae_last_{c}": float(last[f"mae_{c}"]) for c in NAMES},
                val_loss_best=float(best["val_loss"]), mae_init={c: res["init_mae"][c] for c in NAMES}, mae_persist=res["persist"],
                q=[float(x) for x in q], u_comb={c: profs[c]["u_comb"] for c in NAMES}, corruption_rate=crate, attack=unit.get("attack"),
                corrupt={c: unit["corrupt"].get(c) for c in NAMES}, mean_alpha_attacker=float(log[log.is_attacker == 1]["alpha"].mean()) if attack else None,
                seconds=time.time() - t0, protocol_hash=P.protocol_hash(), cal_hash=hashlib.sha256(json.dumps(cal, sort_keys=True).encode()).hexdigest()[:8])
    atomic_write_json(d / f"{tag}.profiles.json", profs)
    atomic_write_json(fsum, summ)
    return summ
