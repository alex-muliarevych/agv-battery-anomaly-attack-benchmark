"""Change 31 / Stage B: downstream forecasting through the VERBATIM, hash-verified V2 notebook pipeline.

Frozen design: ``docs/research/olena31/protocols/CHANGE31_PROTOCOL.md`` §4 (policies) and §6 (Stage B).  Nothing here is tuned.

Every run executes ``ns.run_streaming_fl_and_detection`` of the V2 notebook cell (mode ``fedavg`` = client-side norm-clipped
FedAvg, ``run_control_validation=False``) with the pass-through recorder of ``olena30.instrument``.  The ATTACKED client
(1, 2 or 3; 0-based internally) has its target (and, for the ``volt_*`` families only, its voltage) replaced by a hash-verified
overlay; the other two clients are untouched.  ``nofault`` runs replace nothing.  Forecasts are scored later against the CLEAN
target (``stage_b_collect``).

Policies (``routing.POLICIES_B``; ``routing.apply_policy`` is the ONLY implementation of every policy) are composed on the
notebook namespace, never by editing the notebook:

  * ``detect_enabled_methods`` is wrapped.  The wrapper verifies the window / voltage == the series slice of (client, step),
    stashes the Quantile score, the Consensus score, the series-wise LVC flag / score slice (LOSO calibration of the C29 clean
    reference, computed once on the bound - possibly corrupted - series, as in Change 30) and, for ORACLE* policies only, the
    attacked client's EFFECTIVE truth-mask slice (benign clients: empty).  It returns a ``PolicyMap`` whose virtual entry
    ``C31_POLICY`` has ``score > 0`` on exactly the rows the policy may touch (before any cap).
  * ``cfg.repair_method_source = "C31_POLICY"`` for EVERY policy (CONS and RAW included), so all policies pass through the same
    hooks; ``max_repair_ratio`` stays 0.20 (``apply_policy`` handles no-cap operators internally).
  * ``repair_window_hybrid`` is wrapped.  It verifies its arguments against the stash and returns
    ``routing.apply_policy(policy, win, volt, cfg=<cfg of the call>, repair_fn=<the ORIGINAL notebook repair_window_hybrid>, ...)``.
    The returned count ``n`` is ``n_native_repaired + n_recon`` (rows repaired by the native operator after its cap plus rows
    reconstructed from voltage).  For the native policies (CONS, QUANT, H5T, ORACLE) it equals the notebook's own count.
    The notebook uses ``n`` for logging only.

Outputs per run: ``<out_root>/<scenario>/<policy>/seed<seed>/`` with the artifact set of ``runner_native.write_artifacts`` +
``overlay.npz`` + ``status.json`` + ``policy_audit.parquet`` (75 rows).  For seeds != 42 ``checkpoints.pt`` is deleted after
COMPLETE (sha256 and size are recorded in ``status.json`` first).

    python -m agv_fl_security.olena31.stage_b one    --scenario step_p5__c2 --policy C31 --seed 42 [--threads 3] [--force]
    python -m agv_fl_security.olena31.stage_b jobs   [--all] [--counts]
    python -m agv_fl_security.olena31.stage_b run    --parallel 5 --threads 3 --budget 540      # foreground, resumable
    python -m agv_fl_security.olena31.stage_b daemon --parallel 5 --threads 3                   # until nothing is pending

Freeze enforcement (protocol section 11.4): for the ``confirm31`` overlay source EVERY command that can start a run (pre-flight of ``run`` /
``daemon`` and each ``one`` run, including no-fault runs) first calls ``freeze_guard.require``: the sha256 of every frozen file (this module,
routing.py, stage_a, stage_b_collect, stage_d, ...) must equal ``confirm31_freeze.json["code_sha256"]`` and routing.py must equal the candidate
freeze, otherwise it REFUSES (nothing written).  The other sources (dev / c30confirm / devextra) are unguarded.

Scenario ids: ``nofault`` or ``<family>__c<k>`` (k = 1..3, the attacked client, 1-based).  Overlay sources: ``confirm31``
(C31/overlays_confirm31, frozen in C31/protocols/confirm31_freeze.json), ``dev`` (Change 29 DEV overlays), ``c30confirm``
(Change 30 CONFIRM overlays; regression only), ``devextra`` (C31 DEV-extra mixed / voltage overlays; smoke only).  The overlay sha256 is verified against the source's freeze file before every run.
"""
from __future__ import annotations

import os
import sys

from agv_fl_security.olena30 import attack_runner as ar  # noqa: E402  (sets the torch/BLAS thread env from --threads before numpy)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.olena29 import synthetic as syn  # noqa: E402
from agv_fl_security.olena30 import instrument as ins  # noqa: E402
from agv_fl_security.olena30 import lvc as LV  # noqa: E402
from agv_fl_security.olena30 import native_loader as nl  # noqa: E402
from agv_fl_security.olena30 import runner_native as rn  # noqa: E402
from agv_fl_security.olena31 import freeze_guard as fg  # noqa: E402
from agv_fl_security.olena31 import routing as rt  # noqa: E402

# ------------------------------------------------------------------------------------------------ constants / paths
REPO = nl.REPO_ROOT
C31 = REPO / "research_artifacts" / "olena-new-benchmark" / "change31-quantile-lvc"
C30 = nl.DEFAULT_C30_ROOT
C29 = ar.C29
STAGE_B = C31 / "stage_b"
MODE = "fedavg"
SEEDS = (42, 1042, 2042)
CKPT_SEED = 42                                         # checkpoints.pt is kept for this seed only
NOFAULT = "nofault"
CLIENTS = (1, 2, 3)                                    # attacked client, 1-based
PRIMARY_FAMILIES = ("spike_a3", "spike_a8", "dropout_0", "step_p5", "offset_p2", "drift_p4")
SECONDARY_FAMILIES = ("mixed_step_spike", "volt_step_1150")
SECONDARY_POLICIES = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC")
ALL_POLICIES = tuple(rt.POLICIES_B) + tuple(rt.POLICIES_A_EXTRA)
POLICY_KEY = "C31_POLICY"
Q_NAME = "Quantile Thresholding"
CONS_NAME = "Local-Vol Corridor Consensus"
WIN = 600
N_STEPS = 25
N_CLIENTS = 3
STATUS_VERSION = 1                                     # bump on a semantic change of the run recipe (invalidates results)
EXPECTED_AUDIT_ROWS = N_STEPS * N_CLIENTS
Job = Tuple[str, str, int]                             # (scenario, policy, seed)


@dataclasses.dataclass(frozen=True)
class OverlaySource:
    name: str
    root: Path            # run-root layout of ``syn.load_overlay``: <root>/synthetic_overlays/<sid>/{overlay.npz,meta.json}
    freeze: Path          # json with {"overlay_sha256": {sid: sha256}}
    set_name: str         # the <set> part of sid = <family>__<set>__c<client>


SOURCES: Dict[str, OverlaySource] = {
    "confirm31": OverlaySource("confirm31", C31 / "overlays_confirm31", C31 / "protocols" / "confirm31_freeze.json", "confirm31"),
    "dev": OverlaySource("dev", C29, C29 / "protocols" / "synthetic_freeze.json", "dev"),
    "c30confirm": OverlaySource("c30confirm", C30 / "sensor_attacks" / "overlays_confirm", C30 / "protocols" / "confirm_freeze.json",
                                "confirm"),
    "devextra": OverlaySource("devextra", C31 / "dev_check" / "overlays_dev_extra",              # DEV-only mixed + persistent voltage
                              C31 / "dev_check" / "overlays_dev_extra" / "dev_extra_sha256.json", "dev"),   # families (smoke checks)
}


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def routing_sha256() -> str:
    return file_sha256(Path(rt.__file__))


def guard_source(source: str) -> Optional[Dict[str, Any]]:
    """Protocol section 11.4: the ``confirm31`` source runs only on the frozen code.  Raises ``freeze_guard.FreezeMismatch`` otherwise;
    returns the verification summary (None for the unguarded sources)."""
    if source != "confirm31":
        return None
    return fg.require(SOURCES["confirm31"].freeze)


# ------------------------------------------------------------------------------------------------ scenarios / jobs
_SCEN = re.compile(r"([a-z0-9]+(?:_[a-z0-9]+)*)__c([123])")


def parse_scenario(scenario: str) -> Tuple[Optional[str], Optional[int]]:
    """``nofault`` -> (None, None); ``step_p5__c2`` -> ("step_p5", 1) (attacked client, 0-based)."""
    if scenario == NOFAULT:
        return None, None
    m = _SCEN.fullmatch(scenario)
    if not m:
        raise ValueError(f"bad scenario id {scenario!r}: expected 'nofault' or '<family>__c<1|2|3>'")
    return m.group(1), int(m.group(2)) - 1


def scenario_name(family: Optional[str], client0: Optional[int]) -> str:
    return NOFAULT if family is None else f"{family}__c{int(client0) + 1}"


def job_list() -> List[Job]:
    """Protocol order: (1) nofault x 8 policies x seeds; (2) primary families x clients x 8 policies x seeds, seed-major (all seed-42
    jobs first); (3) secondary families x clients x 7 policies x seeds (seed-major), queued last.  24 + 432 + 126 = 582."""
    jobs: List[Job] = []
    for s in SEEDS:
        for p in rt.POLICIES_B:
            jobs.append((NOFAULT, p, s))
    for s in SEEDS:
        for f in PRIMARY_FAMILIES:
            for c in CLIENTS:
                for p in rt.POLICIES_B:
                    jobs.append((scenario_name(f, c - 1), p, s))
    for s in SEEDS:
        for f in SECONDARY_FAMILIES:
            for c in CLIENTS:
                for p in SECONDARY_POLICIES:
                    jobs.append((scenario_name(f, c - 1), p, s))
    return jobs


def read_jobs_file(path: Path) -> List[Job]:
    """One job per line: ``<scenario> <policy> <seed>``; blank lines and ``#`` comments are ignored (subset / re-run lists)."""
    jobs: List[Job] = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        sc, pol, sd = ln.split()
        parse_scenario(sc)
        if pol not in ALL_POLICIES:
            raise ValueError(f"unknown policy {pol!r} in {path}")
        jobs.append((sc, pol, int(sd)))
    return jobs


def job_dir(out_root: Path, scenario: str, policy: str, seed: int) -> Path:
    return Path(out_root) / scenario / policy / f"seed{seed}"


# ------------------------------------------------------------------------------------------------ overlays
_FREEZE_CACHE: Dict[str, Dict[str, str]] = {}


def freeze_overlay_map(src: OverlaySource, refresh: bool = False) -> Dict[str, str]:
    key = str(src.freeze)
    if refresh or key not in _FREEZE_CACHE:
        _FREEZE_CACHE[key] = dict(json.loads(Path(src.freeze).read_text())["overlay_sha256"])
    return _FREEZE_CACHE[key]


def resolve_sid(fmap: Dict[str, str], set_name: str, family: str, client1: int) -> str:
    """``<family>__<set_name>__c<k>`` if frozen; otherwise the UNIQUE frozen sid with that family and client (any set name)."""
    want = f"{family}__{set_name}__c{client1}"
    if want in fmap:
        return want
    cands = [k for k in fmap if k.count("__") == 2 and k.split("__")[0] == family and k.split("__")[2] == f"c{client1}"]
    if len(cands) == 1:
        return cands[0]
    raise KeyError(f"no unique frozen overlay for family {family!r}, client {client1} (candidates: {cands})")


def expected_overlay_sha(source: str, scenario: str) -> Optional[str]:
    """Frozen sha256 of the scenario's overlay (None for nofault or when the freeze file does not exist yet)."""
    family, c0 = parse_scenario(scenario)
    if family is None:
        return None
    src = SOURCES[source]
    if not Path(src.freeze).exists():
        return None
    fmap = freeze_overlay_map(src)
    try:
        return fmap[resolve_sid(fmap, src.set_name, family, c0 + 1)]
    except KeyError:
        return None


def load_verified_overlay(source: str, family: str, client1: int) -> Dict[str, Any]:
    """Overlay of (family, client) from ``source``; sha256 verified (recomputation AND meta) against the source's freeze file."""
    src = SOURCES[source]
    fmap = freeze_overlay_map(src, refresh=True)
    sid = resolve_sid(fmap, src.set_name, family, client1)
    ov = syn.load_overlay(src.root, sid)
    want = fmap[sid]
    got = syn.overlay_sha256(ov)
    if got != want or ov["meta"].get("sha256") != want:
        raise RuntimeError(f"overlay {sid} ({source}) sha256 mismatch: recomputed {got}, meta {ov['meta'].get('sha256')}, freeze {want}")
    if int(ov["meta"]["client"]) != client1:
        raise RuntimeError(f"overlay {sid}: meta client {ov['meta']['client']} != {client1}")
    ov["scenario_id"], ov["sha256_verified"], ov["source"] = sid, want, source
    return ov


# ------------------------------------------------------------------------------------------------ policy composition
class PolicyMap(dict):
    """The native detector map plus ONE virtual key.  ``in`` / ``[]`` / ``.get`` serve the policy tuple; iteration is native only."""

    def __init__(self, native: Dict[str, Any], policy_entry: Tuple[np.ndarray, np.ndarray, float], key: str = POLICY_KEY):
        super().__init__(native)
        self._pkey = key
        self._pentry = policy_entry

    def __contains__(self, k) -> bool:
        return k == self._pkey or dict.__contains__(self, k)

    def __getitem__(self, k):
        return self._pentry if k == self._pkey else dict.__getitem__(self, k)

    def get(self, k, default=None):
        return self._pentry if k == self._pkey else dict.get(self, k, default)


def effective_policy(policy: str) -> str:
    return "C31_" + rt.PRIMARY_VARIANT if policy == "C31" else policy


def touch_severity(policy: str, q: np.ndarray, cs: np.ndarray, lvc_flag: np.ndarray, lvc_score: np.ndarray,
                   volt: Optional[np.ndarray], a: Optional[float], b: Optional[float],
                   truth: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """(touch mask, severity) of the virtual entry: the rows the policy MAY change (before any cap) and a positive severity there
    (``severity > 0`` == ``touch`` exactly, as the notebook derives the mask from ``score > 0``).  Used only for the recorder /
    the repair-argument integrity check; ``routing.apply_policy`` recomputes the policy itself from the stashed detector outputs."""
    pe = effective_policy(policy)
    n = len(q)
    q = np.asarray(q, dtype=np.float64)
    cs = np.asarray(cs, dtype=np.float64)
    ML = np.asarray(lvc_flag, dtype=bool)
    lvc_sev = np.where(ML, np.asarray(lvc_score, dtype=np.float64), 0.0)
    MQ = q > 0.0
    have_v = a is not None and b is not None and volt is not None
    P = rt.v_plausible(volt, a, b) if have_v else np.zeros(n, dtype=bool)
    MR = ML & P
    t = np.zeros(n, dtype=bool) if truth is None else np.asarray(truth, dtype=bool)
    mix = np.maximum(q, lvc_sev)
    if pe == "RAW":
        touch, sev = np.zeros(n, dtype=bool), np.zeros(n)
    elif pe == "CONS":
        touch, sev = cs > 0.0, np.where(cs > 0.0, cs, 0.0)
    elif pe == "QUANT":
        touch, sev = MQ, np.where(MQ, q, 0.0)
    elif pe == "LVC_NATIVE":
        touch, sev = ML, lvc_sev
    elif pe == "H5T":
        touch = MQ | ML
        sev = np.where(touch, mix, 0.0)
    elif pe == "LVCR":
        touch, sev = MR, np.where(MR, lvc_sev, 0.0)
    elif pe in ("C31_V1", "C31_V2", "C31_V3", "C31_NOCAP", "C31_CAPALL"):
        touch = MQ | MR
        sev = np.where(touch, mix, 0.0)
    elif pe == "UNION_RECON":
        touch = (MQ | ML) & P
        sev = np.where(touch, mix, 0.0)
    elif pe == "VREC":
        touch, sev = P, np.where(P, 1.0, 0.0)
    elif pe in ("ORACLE", "ORACLE_CAP"):
        touch, sev = t, t.astype(np.float64)
    elif pe == "ORACLE_RECON":
        touch = t & P
        sev = touch.astype(np.float64)
    else:
        raise ValueError(f"unknown policy {policy!r}")
    sev = np.asarray(sev, dtype=np.float64)
    touch = np.asarray(touch, dtype=bool)
    if not np.array_equal(sev > 0.0, touch):
        raise RuntimeError(f"policy {policy}: severity > 0 does not equal the touch mask")
    return touch, sev


class PolicyHooks31:
    """Installs the policy wrappers on the notebook namespace (BEFORE ``ins.install``).  Every policy goes through the same hooks."""

    def __init__(self, ns, policy: str, cals: List[LV.LVCCal], attacked: Optional[int] = None, eff_mask: Optional[np.ndarray] = None,
                 n_clients: int = N_CLIENTS, win_len: int = WIN, max_steps: int = N_STEPS):
        if policy not in ALL_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        self.ns, self.policy, self.cals, self.n_clients = ns, policy, cals, n_clients
        self.attacked = attacked
        self.eff_mask = None if eff_mask is None else np.asarray(eff_mask, dtype=bool)
        self.win_len, self.max_steps = int(win_len), int(max_steps)
        self.is_oracle = effective_policy(policy).startswith("ORACLE")
        self.sigs: Optional[List[np.ndarray]] = None
        self.vols: Optional[List[np.ndarray]] = None
        self.lvc: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self.n_det = 0
        self.n_rep = 0
        self.cur: Optional[Dict[str, Any]] = None
        self.audit: List[Dict[str, Any]] = []

    def bind_series(self, sigs: List[np.ndarray], vols: List[np.ndarray]) -> None:
        """Series the stream will see (the attacked client's possibly corrupted ones); LVC flags are series-wise and causal."""
        self.sigs, self.vols = sigs, vols
        self.lvc = [LV.flags(sigs[c], vols[c], self.cals[c]) for c in range(self.n_clients)]

    def install(self) -> "PolicyHooks31":
        g = self.ns.__dict__
        o_det, o_rep = g["detect_enabled_methods"], g["repair_window_hybrid"]
        sig_det, sig_rep = inspect.signature(o_det), inspect.signature(o_rep)
        me = self
        W = self.win_len

        @functools.wraps(o_det)
        def my_detect(*a, **k):
            out = o_det(*a, **k)
            if me.sigs is None:
                raise RuntimeError("PolicyHooks31.bind_series was not called before the stream")
            if me.cur is not None and not me.cur.get("repaired"):
                raise RuntimeError("detect call without a preceding repair call for the previous (client, step)")
            b_ = sig_det.bind(*a, **k)
            b_.apply_defaults()
            args = b_.arguments
            n = me.n_det
            me.n_det += 1
            step, c = n // me.n_clients + 1, n % me.n_clients
            if step > me.max_steps:
                raise RuntimeError("more detect calls than max_steps x n_clients (unexpected control-validation call?)")
            lo = (step - 1) * W
            win = np.asarray(args["win"], dtype=np.float64)
            if not np.array_equal(win, me.sigs[c][lo:lo + W]):
                raise RuntimeError(f"detect call {n}: window != series slice of (client {c + 1}, step {step})")
            volt = args["volt_win"]
            if volt is None or not np.array_equal(np.asarray(volt, dtype=np.float64), me.vols[c][lo:lo + W]):
                raise RuntimeError(f"detect call {n}: voltage window != series slice of (client {c + 1}, step {step})")
            volt = np.asarray(volt, dtype=np.float64)
            det_map, next_rm, next_aci = out
            q = np.asarray(det_map[Q_NAME][1], dtype=np.float64).copy()
            cs = np.asarray(det_map[CONS_NAME][1], dtype=np.float64).copy()
            f_all, s_all = me.lvc[c]
            lvc_flag, lvc_score = f_all[lo:lo + W].copy(), s_all[lo:lo + W].copy()
            cal = me.cals[c]
            eff = np.zeros(W, dtype=bool)
            if me.eff_mask is not None and c == me.attacked:
                eff = me.eff_mask[lo:lo + W].copy()
            truth = eff if me.is_oracle else np.zeros(W, dtype=bool)         # the policy sees the truth mask ONLY for ORACLE*
            touch, sev = touch_severity(me.policy, q, cs, lvc_flag, lvc_score, volt, cal.a, cal.b, truth)
            thr = float(cal.thr) if effective_policy(me.policy) not in ("RAW", "CONS", "QUANT") else 0.0
            pm = PolicyMap(det_map, (sev.copy(), sev, thr))
            for k_, v_ in det_map.items():                       # native entries are the very objects the original returned
                assert pm[k_] is v_
            me.cur = {"step": step, "client": c + 1, "client0": c, "win": win.copy(), "volt": volt.copy(), "mask": touch,
                      "sev": sev.copy(), "q": q, "cs": cs, "lvc_flag": lvc_flag, "lvc_score": lvc_score, "truth": truth,
                      "eff": eff, "repaired": False}
            return pm, next_rm, next_aci

        @functools.wraps(o_rep)
        def my_repair(*a, **k):
            cur = me.cur
            b_ = sig_rep.bind(*a, **k)
            b_.apply_defaults()
            args = b_.arguments
            if cur is None or cur.get("repaired") or not np.array_equal(np.asarray(args["win"], dtype=np.float64), cur["win"]):
                raise RuntimeError("repair call does not follow its detect call for the same window")
            m = np.asarray(args["anom_mask"], dtype=bool)
            sv = np.asarray(args["severity_scores"], dtype=np.float64)
            if not (np.array_equal(m, cur["mask"]) and np.array_equal(sv, cur["sev"])):
                raise RuntimeError("repair arguments differ from the policy mask / severity (repair_method_source path broken)")
            cfg = args["cfg"]
            if float(cfg.max_repair_ratio) != rt.CAP_NATIVE:
                raise RuntimeError(f"cfg.max_repair_ratio {cfg.max_repair_ratio} != {rt.CAP_NATIVE}")
            lps = args["lstm_pred_series"]
            if lps is not None and len(lps) != W:
                raise RuntimeError("lstm_pred_series has the wrong length")
            cal = me.cals[cur["client0"]]
            out, info = rt.apply_policy(me.policy, cur["win"], cur["volt"], cfg=cfg, repair_fn=o_rep, q_score=cur["q"],
                                        cons_score=cur["cs"], lvc_flag=cur["lvc_flag"], lvc_score=cur["lvc_score"], a=cal.a, b=cal.b,
                                        truth_mask=cur["truth"], lstm_pred_series=lps)
            out = np.asarray(out, dtype=np.float64)
            n_rep = int(info["n_native_repaired"]) + int(info["n_recon"])
            changed = out != cur["win"]
            cur["repaired"] = True
            me.n_rep += 1
            row = {"fl_step": cur["step"], "client": cur["client"], "attacked": bool(cur["client0"] == me.attacked),
                   "n_touch": int(cur["mask"].sum()), "n_rep_returned": n_rep, "n_truth_visible": int(cur["truth"].sum()),
                   "n_eff_target": int(cur["eff"].sum()),                  # evaluation-only metadata (never a policy input)
                   "n_changed_on_eff": int((changed & cur["eff"]).sum()), "n_changed_not_eff": int((changed & ~cur["eff"]).sum())}
            row.update(info)
            me.audit.append(row)
            return out, n_rep

        g["detect_enabled_methods"], g["repair_window_hybrid"] = my_detect, my_repair
        return self

    def finish_check(self) -> None:
        if self.n_det != self.n_rep or len(self.audit) != self.n_det:
            raise RuntimeError(f"detect/repair/audit counts differ: {self.n_det}/{self.n_rep}/{len(self.audit)}")


# ------------------------------------------------------------------------------------------------ single run
def run_one(scenario: str, policy: str, seed: int, threads: int = ar._THREADS, force: bool = False, out_root: Path = STAGE_B,
            source: str = "confirm31", data_dir: Path = nl.DATA_DIR) -> dict:
    if policy not in ALL_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    if source not in SOURCES:
        raise ValueError(f"unknown overlay source {source!r}")
    guard = guard_source(source)                           # refuses (raises) on any code / protocol drift; nothing is written
    family, attacked = parse_scenario(scenario)
    out_dir = job_dir(out_root, scenario, policy, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    ns = None
    try:
        inputs = nl.verify_inputs(C30, data_dir)
        ns = nl.load_native(c30_root=C30, threads=threads)
        cfg0 = nl.make_config(ns, C30, results_dir=out_dir / "native_outputs", seed=seed, data_dir=data_dir, run_control_validation=False)
        cfg = dataclasses.replace(cfg0, repair_method_source=POLICY_KEY)
        if float(cfg.max_repair_ratio) != rt.CAP_NATIVE:
            raise RuntimeError("notebook max_repair_ratio is not 0.20")
        ov = None if family is None else load_verified_overlay(source, family, attacked + 1)
        r_sha = routing_sha256()
        parts = {"v": STATUS_VERSION, "scenario": scenario, "policy": policy, "mode": MODE, "seed": seed, "source": source,
                 "cfg": nl.config_hash(cfg), "overlay": None if ov is None else ov["sha256_verified"], "cell": nl.CELL_SHA256,
                 "threads": int(ns._loader_info["torch_threads_final"]), "routing": r_sha}
        chash = ar._hash_parts(parts)
    except BaseException as e:  # noqa: BLE001 - input / overlay verification failures are recorded, never silent
        if ns is not None:
            nl.unload(ns.__name__)
        st = {"status_version": STATUS_VERSION, "status": "FAILED", "stage": "setup", "scenario": scenario, "family": family,
              "attacked_client": None if attacked is None else attacked + 1, "policy": policy, "mode": MODE, "seed": seed, "source": source,
              "routing_sha256": routing_sha256(), "end_utc": ar._now(), "wall_seconds": 0.0,
              "exception": {"type": type(e).__name__, "msg": str(e)[:800], "traceback": traceback.format_exc()[-4000:]}}
        ar._write_json(status_path, st)
        print(f"[FAILED:setup] {scenario} {policy} seed{seed}: {type(e).__name__}: {str(e)[:300]}")
        return st
    prev = ar._read_json(status_path)
    if prev and prev.get("status") == "COMPLETE" and prev.get("config_hash") == chash and not force:
        print(f"[skip] {scenario} {policy} seed{seed}: COMPLETE")
        nl.unload(ns.__name__)
        return prev

    data_hashes = {k: v for k, v in inputs.items() if k not in (nl.CELL_NAME, nl.NOTEBOOK_NAME)}
    freeze_path = SOURCES[source].freeze
    status: Dict[str, Any] = {
        "status_version": STATUS_VERSION, "status": "RUNNING", "scenario": scenario, "family": family,
        "attacked_client": None if attacked is None else attacked + 1, "policy": policy, "mode": MODE, "seed": seed,
        "source": source, "experiment_id": f"c31-r1-20261124/stage_b/{scenario}/{policy}/seed{seed}", "pid": os.getpid(),
        "start_utc": ar._now(), "config_hash": chash, "config_parts": parts, "config": nl.config_dump(cfg),
        "cell_sha256": nl.CELL_SHA256, "notebook_sha256": nl.NOTEBOOK_SHA256, "data_sha256": data_hashes, "versions": rn._versions(),
        "routing_sha256": r_sha, "stage_b_sha256": file_sha256(Path(__file__)),
        "torch_threads": int(ns._loader_info["torch_threads_final"]), "loader": ns._loader_info,
        "env_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "exception": None, "target": "fh6000ens_energy_signalsbattery_value_64", "unit": "level units (undocumented)",
        "overlay_sha256": parts["overlay"], "freeze_file": str(freeze_path),
        "freeze_guard": None if guard is None else {"ok": True, "code_fingerprint": guard["code_fingerprint"], "n_files": guard["n_files"]},
        "freeze_file_sha256": file_sha256(freeze_path) if Path(freeze_path).exists() else None,
        "max_repair_ratio": float(cfg.max_repair_ratio), "repair_method_source": cfg.repair_method_source,
        "n_rep_semantics": "n = n_native_repaired (native operator, after its cap) + n_recon (rows reconstructed from voltage)",
    }
    ar._write_json(status_path, status)
    t0 = time.time()
    hooks: Optional[PolicyHooks31] = None
    rec = None
    stdout_f = open(out_dir / "stdout.log", "w", encoding="utf-8")
    try:
        levels, volts = LV._load_clean(C29)
        cals = [LV.calibrate_loso(levels, volts, c) for c in range(N_CLIENTS)]
        status["lvc_calibration"] = [{"a": c.a, "b": c.b, "thr": c.thr} for c in cals]
        hooks = PolicyHooks31(ns, policy, cals, attacked=attacked, eff_mask=None if ov is None else ov["mask_effective"],
                              win_len=cfg.window_size, max_steps=N_STEPS).install()      # BEFORE the recorder (it wraps the wrappers)
        rec = ins.install(ns)
        with contextlib.redirect_stdout(rn._Tee(sys.stdout, stdout_f)):
            _b, _r, _t, signals, voltages, voltage_col, target_col, usable_len = ns.load_and_prepare_clients(cfg)
            sigs = [np.array(s, copy=True) for s in signals]
            vols = [np.array(v, copy=True) for v in voltages]
            ref_sha = hashlib.sha256(np.stack(sigs).astype(np.float64).tobytes()).hexdigest()
            status.update({"usable_len": int(usable_len), "voltage_col": voltage_col, "target_col": target_col,
                           "clean_signals_sha256": ref_sha,
                           "clean_signals_equal_c29_reference": ref_sha == ar._freeze()["clean_reference_sha256"]})
            if not status["clean_signals_equal_c29_reference"]:
                raise RuntimeError("V2 loader signals differ from the Change 29 clean reference")
            if not (np.array_equal(np.stack(sigs), levels) and np.array_equal(np.stack(vols), volts)):
                raise RuntimeError("LVC calibration arrays differ from the pipeline's clean series")
            if ov is not None:
                if not (np.array_equal(ov["clean_target"], sigs[attacked]) and np.array_equal(ov["clean_voltage"], vols[attacked])):
                    raise RuntimeError(f"overlay clean arrays differ from the V2 loader output for client {attacked + 1}")
                t_chg = not np.array_equal(ov["target"], ov["clean_target"])
                v_chg = not np.array_equal(ov["voltage"], ov["clean_voltage"])
                ch = ov["meta"].get("channel")
                if (ch == "target" and v_chg) or (ch == "voltage" and t_chg):
                    raise RuntimeError(f"overlay channel {ch!r} but target changed={t_chg}, voltage changed={v_chg}")
                sigs[attacked], vols[attacked] = ov["target"].copy(), ov["voltage"].copy()
                keep = [k for k in ("target", "voltage", "clean_target", "clean_voltage", "mask_effective", "mask_nominal",
                                    "mask_voltage_effective", "mask_voltage_nominal") if k in ov]
                np.savez_compressed(out_dir / "overlay.npz", **{k: ov[k] for k in keep})
                status["overlay_meta"] = {k: ov["meta"].get(k) for k in ("scenario_id", "key", "family", "group", "channel", "set", "client",
                                                                         "windows", "params", "n_effective_target", "n_effective_voltage",
                                                                         "sha256")}
                status["overlay_target_changed"], status["overlay_voltage_changed"] = bool(t_chg), bool(v_chg)
            hooks.bind_series(sigs, vols)
            print(f"--- c31 stage_b | scenario={scenario} policy={policy} source={source} mode={MODE} seed={seed} "
                  f"threads={status['torch_threads']}")
            t_s = time.time()
            outputs = ns.run_streaming_fl_and_detection(sigs, voltage_signals=vols, mode=MODE, cfg=cfg, txt_log_file=None,
                                                        csv_writer=None, write_logs=False)
            status["runtime_stream_s"] = time.time() - t_s
        lstm_recs = outputs[4]
        status["summary"] = rn.summary_metrics(lstm_recs)
        status["artifacts"] = rn.write_artifacts(out_dir, ns, cfg, rec, outputs, sigs, vols, MODE, seed)
        hooks.finish_check()
        pd.DataFrame(hooks.audit).to_parquet(out_dir / "policy_audit.parquet", index=False)
        status["policy_audit_rows"] = len(hooks.audit)
        if len(hooks.audit) != EXPECTED_AUDIT_ROWS:
            raise RuntimeError(f"policy audit rows {len(hooks.audit)} != {EXPECTED_AUDIT_ROWS}")
        status["status"] = "COMPLETE"
        ck = out_dir / "checkpoints.pt"
        if seed != CKPT_SEED and ck.exists():
            status["checkpoints_pt"] = {"deleted": True, "sha256": file_sha256(ck), "size_bytes": ck.stat().st_size,
                                        "reason": f"kept for seed {CKPT_SEED} only (protocol section 6)"}
            ck.unlink()
        elif ck.exists():
            status["checkpoints_pt"] = {"deleted": False, "sha256": file_sha256(ck), "size_bytes": ck.stat().st_size}
    except BaseException as e:  # noqa: BLE001 - failed runs keep a status.json
        status["status"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e)[:800], "traceback": traceback.format_exc()[-4000:]}
        print(f"[FAILED] {scenario} {policy} seed{seed}: {type(e).__name__}: {str(e)[:300]}")
    finally:
        status["end_utc"] = ar._now()
        status["wall_seconds"] = time.time() - t0
        stdout_f.close()
        ar._write_json(status_path, status)
        if rec is not None:
            rec.uninstall()
        nl.unload(ns.__name__)
    return status


# ------------------------------------------------------------------------------------------------ orchestration
def is_complete(job: Job, out_root: Path, source: str, r_sha: Optional[str] = None) -> bool:
    """Cheap parent-side check (no notebook load): COMPLETE + the same routing.py + the frozen overlay hash + same source.  The child
    ``one`` command applies the full config-hash comparison."""
    st = ar._read_json(job_dir(out_root, *job[:2], job[2]) / "status.json")
    if not st or st.get("status") != "COMPLETE":
        return False
    if r_sha is None:
        r_sha = routing_sha256()
    if st.get("routing_sha256") != r_sha or st.get("source") != source:
        return False
    fam, _ = parse_scenario(job[0])
    if fam is not None:
        want = expected_overlay_sha(source, job[0])
        if want is None or st.get("overlay_sha256") != want:
            return False
    return True


def preflight(jobs: Sequence[Job], source: str) -> List[str]:
    """Problems that would make EVERY run of ``jobs`` fail (missing freeze file, missing / unverifiable overlay); [] if none.  Verifies
    each distinct (family, client) overlay once (sha256 against the freeze file)."""
    problems: List[str] = []
    src = SOURCES[source]
    try:
        guard_source(source)
    except (fg.FreezeMismatch, FileNotFoundError) as e:
        return [str(e)]
    pairs = sorted({parse_scenario(j[0]) for j in jobs if j[0] != NOFAULT})
    if not pairs:
        return problems
    if not Path(src.freeze).exists():
        return [f"freeze file {src.freeze} does not exist (source {source!r})"]
    for fam, c0 in pairs:
        try:
            load_verified_overlay(source, fam, c0 + 1)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{scenario_name(fam, c0)}: {type(e).__name__}: {str(e)[:200]}")
    return problems


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def externally_running(job: Job, out_root: Path) -> bool:
    st = ar._read_json(job_dir(out_root, job[0], job[1], job[2]) / "status.json")
    return bool(st and st.get("status") == "RUNNING" and st.get("pid") and int(st["pid"]) != os.getpid() and _pid_alive(st["pid"]))


def spawn(job: Job, out_root: Path, source: str, threads: int, env: dict) -> subprocess.Popen:
    d = job_dir(out_root, *job)
    d.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "agv_fl_security.olena31.stage_b", "one", "--scenario", job[0], "--policy", job[1], "--seed", str(job[2]),
           "--threads", str(threads), "--source", source, "--out-root", str(out_root), "--force"]
    lf = open(d.parent / f"launch_seed{job[2]}.log", "w")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def orchestrate(jobs: Sequence[Job], out_root: Path = STAGE_B, source: str = "confirm31", parallel: int = 5, threads: int = 3,
                budget: float = 0.0, est_run_s: float = 150.0, max_retries: int = 1, limit: int = 0, poll: float = 2.0,
                stop_file: Optional[Path] = None, write_progress: bool = True) -> Dict[str, Any]:
    """Foreground scheduler: up to ``parallel`` child processes (one run each).  ``budget`` > 0: no new run is started unless it can
    finish inside the budget (estimated by the mean wall time so far).  A failed job is retried ``max_retries`` times unchanged, then
    recorded as FAILED (in ``_progress.json``; its ``status.json`` carries the exception).  Resumable: pending = not complete."""
    out_root = Path(out_root)
    jobs = list(jobs)
    bad = preflight(jobs, source)
    if bad:
        raise SystemExit("preflight failed, nothing started:\n  " + "\n  ".join(bad[:10]) + (f"\n  ... {len(bad)} problems" if len(bad) > 10 else ""))
    out_root.mkdir(parents=True, exist_ok=True)
    r_sha = routing_sha256()
    t0 = time.time()
    pending = [j for j in jobs if not is_complete(j, out_root, source, r_sha) and not externally_running(j, out_root)]
    n_total, n_done0 = len(jobs), sum(1 for j in jobs if is_complete(j, out_root, source, r_sha))
    if limit:
        pending = pending[:limit]
    running: List[Tuple[Job, subprocess.Popen, float]] = []
    attempts: Dict[Job, int] = {}
    walls: List[float] = []
    failed: Dict[str, Dict[str, Any]] = {}
    session_done, n_retries, n_launched = 0, 0, 0
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    last_prog = 0.0
    stop = {"flag": False}

    def _sig(_signum, _frame):
        stop["flag"] = True
        print(f"{_utc()} [signal] stop requested: no new runs will be started; running run(s) will finish", flush=True)

    old = {}
    for sg in (signal.SIGTERM, signal.SIGINT):
        try:
            old[sg] = signal.signal(sg, _sig)
        except ValueError:                                      # not in the main thread
            pass

    def progress(final: bool = False) -> None:
        nonlocal last_prog
        if not write_progress:
            return
        el = time.time() - t0
        remaining = len(pending) + len(running)
        mean_wall = float(np.mean(walls[-30:])) if walls else est_run_s
        thr = (session_done / el) if (session_done and el > 0) else (parallel / max(mean_wall, 1.0))
        eta = remaining / thr if thr > 0 else float("nan")
        d = {"updated_utc": _utc(), "final": final, "source": source, "out_root": str(out_root), "parallel": parallel, "threads": threads,
             "total_jobs": n_total, "complete_before_start": n_done0, "complete_this_session": session_done,
             "complete_now": n_done0 + session_done, "running": [list(r[0]) for r in running], "pending": len(pending),
             "retries": n_retries, "failed": list(failed.values()), "n_failed": len(failed), "elapsed_s": round(el, 1),
             "mean_run_wall_s": round(mean_wall, 1), "runs_per_hour": round(3600.0 * thr, 2), "eta_s": None if not np.isfinite(eta) else round(eta, 0),
             "eta_utc": None if not np.isfinite(eta) else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + eta))}
        ar._write_json(out_root / "_progress.json", d)
        last_prog = time.time()

    def plog(msg: str) -> None:
        line = f"{_utc()} {msg}"
        if write_progress:
            with open(out_root / "_progress.log", "a") as f:
                f.write(line + "\n")
        print(line, flush=True)

    plog(f"[begin] source={source} parallel={parallel} threads={threads} total={n_total} complete={n_done0} pending={len(pending)} "
         f"budget={budget or 'none'}")
    progress()
    try:
        while pending or running:
            for item in list(running):
                job, p, ts = item
                rc = p.poll()
                if rc is None:
                    continue
                running.remove(item)
                wall = time.time() - ts
                if rc == 0 and is_complete(job, out_root, source, r_sha):
                    walls.append(wall)
                    session_done += 1
                    plog(f"[done] {job} {wall:.0f}s")
                else:
                    st = ar._read_json(job_dir(out_root, *job) / "status.json") or {}
                    exc = st.get("exception") or {}
                    attempts[job] = attempts.get(job, 0) + 1
                    plog(f"[fail] {job} rc={rc} attempt={attempts[job]} {exc.get('type')}: {str(exc.get('msg'))[:160]}")
                    if attempts[job] <= max_retries:
                        n_retries += 1
                        pending.insert(0, job)
                    else:
                        failed["|".join(map(str, job))] = {"job": list(job), "rc": rc, "attempts": attempts[job], "exception": exc}
                progress()
            if (stop["flag"] or (stop_file is not None and Path(stop_file).exists())) and pending:
                plog(f"[stop] stop requested: {len(pending)} job(s) left pending")
                pending.clear()
            while pending and len(running) < parallel:
                est = float(np.mean(walls[-10:])) if walls else est_run_s
                if budget and (time.time() - t0) + est > budget:
                    break
                job = pending.pop(0)
                p = spawn(job, out_root, source, threads, env)
                running.append((job, p, time.time()))
                n_launched += 1
                plog(f"[start] {job}")
            if not running:
                break
            if time.time() - last_prog > 20.0:
                progress()
            time.sleep(poll)
    finally:
        for sg, h in old.items():
            signal.signal(sg, h)
    left = [j for j in jobs if not is_complete(j, out_root, source, r_sha)]
    res = {"started": n_launched, "finished": session_done, "failed": [v["job"] for v in failed.values()], "retries": n_retries,
           "still_pending": len(left), "elapsed_s": round(time.time() - t0, 1)}
    pending.clear()
    progress(final=True)
    plog(f"[end] {json.dumps(res)}")
    return res


def daemon(parallel: int, threads: int, out_root: Path = STAGE_B, source: str = "confirm31", poll: float = 5.0,
           jobs: Optional[Sequence[Job]] = None) -> Dict[str, Any]:
    """Run until no pending job is left.  One daemon per ``out_root`` (lock file with the pid); ``touch <out_root>/_STOP`` stops
    launching new runs (running ones finish)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    lock = out_root / "_daemon.lock"
    if lock.exists():
        try:
            old_pid = int(lock.read_text().split()[0])
        except Exception:
            old_pid = 0
        if old_pid and _pid_alive(old_pid):
            raise SystemExit(f"another daemon (pid {old_pid}) holds {lock}")
    lock.write_text(f"{os.getpid()} {_utc()}\n")
    stop_file = out_root / "_STOP"
    if stop_file.exists():                                   # a stale stop request from an earlier daemon
        stop_file.unlink()
    try:
        return orchestrate(job_list() if jobs is None else jobs, out_root, source, parallel, threads, budget=0.0, poll=poll,
                           stop_file=stop_file)
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--source", default="confirm31", choices=list(SOURCES))
        p.add_argument("--out-root", default=str(STAGE_B))

    o = sub.add_parser("one")
    o.add_argument("--scenario", required=True)
    o.add_argument("--policy", required=True, choices=list(ALL_POLICIES))
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, default=3)
    o.add_argument("--force", action="store_true")
    common(o)
    j = sub.add_parser("jobs")
    j.add_argument("--all", action="store_true")
    j.add_argument("--counts", action="store_true")
    common(j)
    r = sub.add_parser("run")
    r.add_argument("--parallel", type=int, default=5)
    r.add_argument("--budget", type=float, default=540.0)
    r.add_argument("--est", type=float, default=150.0)
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--jobs-file", default=None, help="subset: lines '<scenario> <policy> <seed>' instead of the protocol job list")
    common(r)
    d = sub.add_parser("daemon")
    d.add_argument("--parallel", type=int, default=5)
    d.add_argument("--threads", type=int, default=3)
    d.add_argument("--poll", type=float, default=5.0)
    d.add_argument("--jobs-file", default=None, help="subset: lines '<scenario> <policy> <seed>' instead of the protocol job list")
    common(d)
    a = ap.parse_args(argv)
    if a.cmd == "one":
        parse_scenario(a.scenario)
        try:
            st = run_one(a.scenario, a.policy, a.seed, a.threads, a.force, Path(a.out_root), a.source)
        except (fg.FreezeMismatch, FileNotFoundError) as e:
            print(f"[stage_b] REFUSED: {e}", file=sys.stderr)
            sys.exit(3)
        print(json.dumps({k: st.get(k) for k in ("status", "scenario", "policy", "seed", "wall_seconds")}, default=str))
        if st.get("status") == "FAILED":
            sys.exit(1)
    elif a.cmd == "jobs":
        jobs = job_list()
        if a.counts:
            n1 = sum(1 for s, _, _ in jobs if s == NOFAULT)
            n3 = sum(1 for s, _, _ in jobs if parse_scenario(s)[0] in SECONDARY_FAMILIES)
            print(f"# total {len(jobs)} = nofault {n1} + primary {len(jobs) - n1 - n3} + secondary {n3}")
        r_sha = routing_sha256()
        n = 0
        for job in jobs:
            if a.all or not is_complete(job, Path(a.out_root), a.source, r_sha):
                if not a.counts:
                    print(*job)
                n += 1
        print(f"# {n} listed of {len(jobs)}")
    elif a.cmd == "run":
        jobs = job_list() if a.jobs_file is None else read_jobs_file(Path(a.jobs_file))
        res = orchestrate(jobs, Path(a.out_root), a.source, a.parallel, a.threads, budget=a.budget, est_run_s=a.est, limit=a.limit)
        print(json.dumps(res))
    else:
        res = daemon(a.parallel, a.threads, Path(a.out_root), a.source, a.poll,
                     None if a.jobs_file is None else read_jobs_file(Path(a.jobs_file)))
        print(json.dumps(res))


if __name__ == "__main__":
    main()
