"""Change 30 / C1: CONFIRMATORY forecasting pipeline runs (complete effect of a sensor fault on the V2 native FL pipeline).

Frozen protocol: ``protocols/c1_freeze.md`` (+ ``confirm_freeze.json`` for the overlays).  Nothing here is tuned.

Every run executes ``ns.run_streaming_fl_and_detection`` of the verbatim, hash-verified V2 notebook cell (mode ``fedavg``,
seeds 42 / 1042, ``run_control_validation=False`` as in the A5 FL-impact runs) with the pass-through recorder of
``detection.instrument``.  Client 1's TARGET is replaced by the CONFIRM overlay of the scenario (client 1, all 4 CONFIRM windows
{6, 11, 16, 21}) or left untouched (``nofault``).  Forecasts are scored later against the CLEAN target.

Repair-source POLICIES are implemented by COMPOSITION on the namespace, never by editing the notebook:

  CONS       the notebook unmodified (``repair_method_source`` = Consensus, native severity, cap 20 %)
  QUANT      V2 Quantile Thresholding flags (score > 0, severity = its score), cap 20 %
  LVC        level-voltage consistency flags (LOSO calibration, series-wise causal flags; severity = LVC score s_t), cap 20 %
  H5T        EXPLORATORY: QUANT OR LVC (severity = max of the component scores), cap 20 %
  LVC_RECON  EXPLORATORY: LVC-flagged rows <- clip(round(a V + b), 0, 100) with the LOSO (a, b) of that client and the
             voltage window of the same (client, step); no cap (``max_repair_ratio`` = 1.0 in the config copy)

For every non-native policy ``detect_enabled_methods`` is wrapped so that the returned map answers ONE extra key
``C30_POLICY`` (``PolicyMap``): ``key in map`` and ``map[key]`` serve the policy's (level, score, thr), while iteration
(``items()``) yields exactly the native entries, so the notebook's aggregation loops, the Consensus entry and the model-agnostic
clean mask are untouched.  The run uses a Config COPY with ``repair_method_source = "C30_POLICY"``.  The wrappers are installed
BEFORE the recorder (``ins.install``), so the recorder observes the exact objects the notebook uses (native detector arrays,
the policy mask / severity as the repair arguments, the repaired window actually fed to the networks).

Outputs per run: ``<C30>/sensor_attacks/confirm_fl/<scenario>/<policy>/seed<seed>/`` with the artifact set of
``runner_native.write_artifacts`` + ``status.json`` + ``policy_audit.parquet``.

    python -m agv_fl_security.detection.confirm_fl one  --scenario S --policy P --seed N [--threads 3] [--force]
    python -m agv_fl_security.detection.confirm_fl jobs [--all]
    python -m agv_fl_security.detection.confirm_fl run  [--parallel 3] [--budget 440] [--threads 3] [--limit K]
"""
from __future__ import annotations

import os
import sys

from agv_fl_security.detection import attack_runner as ar  # noqa: E402  (sets the torch/BLAS thread env from --threads before numpy)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.detection import instrument as ins  # noqa: E402
from agv_fl_security.detection import lvc as LV  # noqa: E402
from agv_fl_security.detection import native_loader as nl  # noqa: E402
from agv_fl_security.detection import runner_native as rn  # noqa: E402

C30 = nl.DEFAULT_C30_ROOT
C29 = ar.C29
CONF = C30 / "sensor_attacks" / "overlays_confirm"
FREEZE = C30 / "protocols" / "confirm_freeze.json"
OUT_ROOT = C30 / "sensor_attacks" / "confirm_fl"
MODE = "fedavg"
SEEDS = (42, 1042)
FAMILIES = ("spike_a8", "dropout_0", "drift_p4", "offset_p2", "step_p5")
NOFAULT = "nofault"
SCENARIOS = FAMILIES + (NOFAULT,)
POLICIES = ("CONS", "QUANT", "LVC", "H5T", "LVC_RECON")
EXPLORATORY = ("H5T", "LVC_RECON")
FINAL_CANDIDATES = ("CONS", "QUANT", "LVC")
POLICY_KEY = "C30_POLICY"
Q_NAME = "Quantile Thresholding"
CONS_NAME = "Local-Vol Corridor Consensus"
WIN = 600
STATUS_VERSION = 1
CLIENT_ATTACKED = 0                                   # client 1 (0-based)


def job_dir(scenario: str, policy: str, seed: int, root: Path = C30) -> Path:
    return Path(root) / "sensor_attacks" / "confirm_fl" / scenario / policy / f"seed{seed}"


def job_list(include_verification: bool = True) -> List[Tuple[str, str, int]]:
    """(scenario, policy, seed).  The 2 CONS no-fault runs equal the native clean runs; only seed 42 is re-run (verification)."""
    jobs: List[Tuple[str, str, int]] = []
    if include_verification:
        jobs.append((NOFAULT, "CONS", 42))
    for s in SEEDS:
        for p in POLICIES:
            if p != "CONS":
                jobs.append((NOFAULT, p, s))
    for sc in FAMILIES:
        for s in SEEDS:
            for p in POLICIES:
                jobs.append((sc, p, s))
    return jobs


def is_complete(job: Tuple[str, str, int], root: Path = C30) -> bool:
    st = ar._read_json(job_dir(*job, root=root) / "status.json")
    return bool(st and st.get("status") == "COMPLETE")


# ------------------------------------------------------------------------------------------------ CONFIRM overlays
def load_verified_confirm_overlay(family: str) -> Dict[str, Any]:
    """CONFIRM overlay of client 1, sha256-verified (recomputation AND meta) against ``protocols/confirm_freeze.json``."""
    sid = syn.scenario_id(family, "confirm", 1)
    ov = syn.load_overlay(CONF, sid)
    want = json.loads(FREEZE.read_text())["overlay_sha256"][sid]
    got = syn.overlay_sha256(ov)
    if got != want or ov["meta"]["sha256"] != want:
        raise RuntimeError(f"CONFIRM overlay {sid} sha256 mismatch: recomputed {got}, meta {ov['meta']['sha256']}, freeze {want}")
    ov["scenario_id"], ov["sha256_verified"] = sid, want
    return ov


# ------------------------------------------------------------------------------------------------ policy composition
class PolicyMap(dict):
    """The native detector map plus ONE virtual key.  ``in`` / ``[]`` serve the policy tuple; iteration is native only."""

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


def policy_entry(policy: str, native_map: Dict[str, Any], lvc_flag: np.ndarray, lvc_score: np.ndarray,
                 lvc_thr: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """(level, score, thr) of the policy for ONE window: ``score > 0`` is the repair mask, ``score`` its severity."""
    lvc_flag = np.asarray(lvc_flag, dtype=bool)
    lvc_sev = np.where(lvc_flag, np.asarray(lvc_score, dtype=np.float64), 0.0)
    if policy == "QUANT":
        lv, sc, th = native_map[Q_NAME]
        return np.asarray(lv, dtype=np.float64).copy(), np.asarray(sc, dtype=np.float64).copy(), float(th)
    if policy in ("LVC", "LVC_RECON"):
        return np.asarray(lvc_score, dtype=np.float64).copy(), lvc_sev, float(lvc_thr)
    if policy == "H5T":
        q = np.asarray(native_map[Q_NAME][1], dtype=np.float64)
        sev = np.where((q > 0) | lvc_flag, np.maximum(q, lvc_sev), 0.0)
        return sev.copy(), sev, float(lvc_thr)
    raise ValueError(policy)


def lvc_recon_window(win: np.ndarray, flag: np.ndarray, volt: np.ndarray, a: float, b: float) -> Tuple[np.ndarray, int]:
    """P-LVC-recon: flagged rows <- clip(round(a V + b), 0, 100); all other rows unchanged; no cap."""
    out = np.asarray(win, dtype=np.float64).copy()
    f = np.asarray(flag, dtype=bool)
    out[f] = np.clip(np.rint(a * np.asarray(volt, dtype=np.float64)[f] + b), 0.0, 100.0)
    return out, int(f.sum())


class PolicyHooks:
    """Installs the policy wrappers on the notebook namespace (BEFORE ``ins.install``).  CONS installs nothing."""

    def __init__(self, ns, policy: str, cals: Optional[List[LV.LVCCal]] = None, n_clients: int = 3, win_len: int = WIN,
                 max_steps: int = 25):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.ns, self.policy, self.cals, self.n_clients = ns, policy, cals, n_clients
        self.win_len, self.max_steps = int(win_len), int(max_steps)
        self.sigs: Optional[List[np.ndarray]] = None
        self.vols: Optional[List[np.ndarray]] = None
        self.lvc: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self.n_det = 0
        self.cur: Optional[Dict[str, Any]] = None
        self.audit: List[Dict[str, Any]] = []

    def bind_series(self, sigs: List[np.ndarray], vols: List[np.ndarray]) -> None:
        self.sigs, self.vols = sigs, vols
        if self.policy != "CONS":
            self.lvc = [LV.flags(sigs[c], vols[c], self.cals[c]) for c in range(self.n_clients)]

    def install(self) -> "PolicyHooks":
        if self.policy == "CONS":
            return self
        g = self.ns.__dict__
        o_det, o_rep = g["detect_enabled_methods"], g["repair_window_hybrid"]
        sig_det, sig_rep = inspect.signature(o_det), inspect.signature(o_rep)
        me = self

        @functools.wraps(o_det)
        def my_detect(*a, **k):
            out = o_det(*a, **k)
            if me.sigs is None:
                raise RuntimeError("PolicyHooks.bind_series was not called before the stream")
            ar_ = sig_det.bind(*a, **k)
            ar_.apply_defaults()
            ar_ = ar_.arguments
            n = me.n_det
            me.n_det += 1
            step, c = n // me.n_clients + 1, n % me.n_clients
            if step > me.max_steps:
                raise RuntimeError("more detect calls than max_steps x n_clients (unexpected control-validation call?)")
            W = me.win_len
            lo = (step - 1) * W
            win = np.asarray(ar_["win"], dtype=np.float64)
            if not np.array_equal(win, me.sigs[c][lo:lo + W]):
                raise RuntimeError(f"detect call {n}: window != series slice of (client {c + 1}, step {step})")
            volt = ar_["volt_win"]
            if volt is None or not np.array_equal(np.asarray(volt, dtype=np.float64), me.vols[c][lo:lo + W]):
                raise RuntimeError(f"detect call {n}: voltage window != series slice of (client {c + 1}, step {step})")
            det_map, next_rm, next_aci = out
            f_all, s_all = me.lvc[c]
            ent = policy_entry(me.policy, det_map, f_all[lo:lo + W], s_all[lo:lo + W], me.cals[c].thr)
            pm = PolicyMap(det_map, ent)
            for k_, v_ in det_map.items():                     # native entries are the very objects the original returned
                assert pm[k_] is v_
            me.cur = {"step": step, "client": c + 1, "win": win.copy(), "volt": np.asarray(volt, dtype=np.float64).copy(),
                      "mask": ent[1] > 0.0, "sev": ent[1].copy(), "lvc_flag": f_all[lo:lo + W].copy(), "client0": c,
                      "n_cons_flag": int((np.asarray(det_map[CONS_NAME][1]) > 0).sum()),
                      "n_quant_flag": int((np.asarray(det_map[Q_NAME][1]) > 0).sum())}
            return pm, next_rm, next_aci

        @functools.wraps(o_rep)
        def my_repair(*a, **k):
            cur = me.cur
            ar_ = sig_rep.bind(*a, **k)
            ar_.apply_defaults()
            ar_ = ar_.arguments
            if cur is None or not np.array_equal(np.asarray(ar_["win"], dtype=np.float64), cur["win"]):
                raise RuntimeError("repair call does not follow its detect call for the same window")
            m = np.asarray(ar_["anom_mask"], dtype=bool)
            sv = np.asarray(ar_["severity_scores"], dtype=np.float64)
            if not (np.array_equal(m, cur["mask"]) and np.array_equal(sv, cur["sev"])):
                raise RuntimeError("repair arguments differ from the policy mask / severity (repair_method_source path broken)")
            if me.policy == "LVC_RECON":
                cal = me.cals[cur["client0"]]
                out = lvc_recon_window(ar_["win"], m, cur["volt"], cal.a, cal.b)
            else:
                out = o_rep(*a, **k)
            rep, n_rep = out
            me.audit.append({"fl_step": cur["step"], "client": cur["client"], "n_policy_flag": int(m.sum()),
                             "n_rewritten_rows": int((np.asarray(rep) != np.asarray(ar_["win"])).sum()), "n_rep_reported": int(n_rep),
                             "n_cons_flag": cur["n_cons_flag"], "n_quant_flag": cur["n_quant_flag"],
                             "n_lvc_flag": int(cur["lvc_flag"].sum())})
            return out

        g["detect_enabled_methods"], g["repair_window_hybrid"] = my_detect, my_repair
        return self


# ------------------------------------------------------------------------------------------------ single run
def run_one(scenario: str, policy: str, seed: int, threads: int = ar._THREADS, force: bool = False, root: Path = C30,
            data_dir: Path = nl.DATA_DIR) -> dict:
    if scenario not in SCENARIOS or policy not in POLICIES:
        raise ValueError((scenario, policy))
    out_dir = job_dir(scenario, policy, seed, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    inputs = nl.verify_inputs(root, data_dir)
    ns = nl.load_native(c30_root=root, threads=threads)
    cfg0 = nl.make_config(ns, root, results_dir=out_dir / "native_outputs", seed=seed, data_dir=data_dir, run_control_validation=False)
    over: Dict[str, Any] = {}
    if policy != "CONS":
        over["repair_method_source"] = POLICY_KEY
    if policy == "LVC_RECON":
        over["max_repair_ratio"] = 1.0                       # no cap (the notebook repair is bypassed; recorder cap = full mask)
    cfg = dataclasses.replace(cfg0, **over) if over else cfg0
    ov = None if scenario == NOFAULT else load_verified_confirm_overlay(scenario)
    parts = {"v": STATUS_VERSION, "scenario": scenario, "policy": policy, "mode": MODE, "seed": seed, "cfg": nl.config_hash(cfg),
             "overlay": None if ov is None else ov["sha256_verified"], "cell": nl.CELL_SHA256,
             "threads": int(ns._loader_info["torch_threads_final"])}
    chash = ar._hash_parts(parts)
    prev = ar._read_json(status_path)
    if prev and prev.get("status") == "COMPLETE" and prev.get("config_hash") == chash and not force:
        print(f"[skip] {scenario} {policy} seed{seed}: COMPLETE")
        nl.unload(ns.__name__)
        return prev

    data_hashes = {k: v for k, v in inputs.items() if k not in (nl.CELL_NAME, nl.NOTEBOOK_NAME)}
    status: Dict[str, Any] = {
        "status_version": STATUS_VERSION, "status": "RUNNING", "scenario": scenario, "policy": policy, "mode": MODE, "seed": seed,
        "exploratory_policy": policy in EXPLORATORY, "experiment_id": f"c30-r1-20261124/confirm_fl/{scenario}/{policy}/seed{seed}",
        "start_utc": ar._now(), "config_hash": chash, "config_parts": parts, "config": nl.config_dump(cfg),
        "cell_sha256": nl.CELL_SHA256, "notebook_sha256": nl.NOTEBOOK_SHA256, "data_sha256": data_hashes, "versions": rn._versions(),
        "torch_threads": int(ns._loader_info["torch_threads_final"]), "loader": ns._loader_info,
        "env_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "exception": None, "target": "fh6000ens_energy_signalsbattery_value_64", "unit": "level units (undocumented)",
        "overlay_sha256": parts["overlay"], "freeze_file": "protocols/confirm_freeze.json",
        "freeze_file_sha256": hashlib.sha256(FREEZE.read_bytes()).hexdigest(),
    }
    ar._write_json(status_path, status)
    t0 = time.time()
    hooks: Optional[PolicyHooks] = None
    rec = None
    stdout_f = open(out_dir / "stdout.log", "w", encoding="utf-8")
    try:
        levels, volts = LV._load_clean(C29)
        cals = [LV.calibrate_loso(levels, volts, c) for c in range(3)]
        hooks = PolicyHooks(ns, policy, cals, win_len=cfg.window_size, max_steps=25).install()      # BEFORE the recorder: the recorder wraps these wrappers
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
                if not (np.array_equal(ov["clean_target"], sigs[0]) and np.array_equal(ov["clean_voltage"], vols[0])):
                    raise RuntimeError("overlay clean arrays differ from the V2 loader output for client 1")
                sigs[0], vols[0] = ov["target"].copy(), ov["voltage"].copy()
                np.savez_compressed(out_dir / "overlay.npz", **{k: ov[k] for k in (
                    "target", "voltage", "clean_target", "clean_voltage", "mask_effective", "mask_nominal")})
                status["overlay_meta"] = {k: ov["meta"][k] for k in ("scenario_id", "key", "family", "group", "set", "client",
                                                                    "windows", "params", "n_effective_target")}
            hooks.bind_series(sigs, vols)
            print(f"--- c30 confirm_fl | scenario={scenario} policy={policy} mode={MODE} seed={seed} threads={status['torch_threads']}")
            t_s = time.time()
            outputs = ns.run_streaming_fl_and_detection(sigs, voltage_signals=vols, mode=MODE, cfg=cfg, txt_log_file=None,
                                                        csv_writer=None, write_logs=False)
            status["runtime_stream_s"] = time.time() - t_s
        lstm_recs = outputs[4]
        status["summary"] = rn.summary_metrics(lstm_recs)
        status["artifacts"] = rn.write_artifacts(out_dir, ns, cfg, rec, outputs, sigs, vols, MODE, seed)
        if hooks.audit:
            pd.DataFrame(hooks.audit).to_parquet(out_dir / "policy_audit.parquet", index=False)
            status["policy_audit_rows"] = len(hooks.audit)
            if len(hooks.audit) != 75:
                raise RuntimeError(f"policy audit rows {len(hooks.audit)} != 75")
        status["status"] = "COMPLETE"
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
def run_pending(parallel: int = 3, budget: float = 440.0, est_run_s: float = 170.0, threads: int = ar._THREADS,
                limit: int = 0) -> Dict[str, Any]:
    """Foreground orchestrator: up to ``parallel`` child processes (one run each); starts a new run only if it can finish in
    ``budget`` seconds (estimated ``est_run_s``).  Returns counters; unfinished jobs stay pending (resumable)."""
    t0 = time.time()
    pending = [j for j in job_list() if not is_complete(j)]
    if limit:
        pending = pending[:limit]
    running: List[Tuple[Tuple[str, str, int], subprocess.Popen, float]] = []
    done, started = [], 0
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    while pending or running:
        for item in list(running):
            job, p, ts = item
            if p.poll() is not None:
                running.remove(item)
                done.append((job, p.returncode, time.time() - ts))
                print(f"[done] {job} rc={p.returncode} {time.time() - ts:.0f}s", flush=True)
        while pending and len(running) < parallel and (time.time() - t0) + est_run_s <= budget:
            job = pending.pop(0)
            cmd = [sys.executable, "-m", "agv_fl_security.detection.confirm_fl", "one", "--scenario", job[0], "--policy", job[1],
                   "--seed", str(job[2]), "--threads", str(threads), "--force"]
            lf = open(job_dir(*job).parent / f"launch_seed{job[2]}.log", "w") if job_dir(*job).parent.exists() else subprocess.DEVNULL
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            running.append((job, p, time.time()))
            started += 1
            print(f"[start] {job} (t={time.time() - t0:.0f}s)", flush=True)
        if not running:
            break
        time.sleep(2.0)
    return {"started": started, "finished": len(done), "failed": [d[0] for d in done if d[1] != 0],
            "still_pending": len([j for j in job_list() if not is_complete(j)]), "elapsed_s": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    o.add_argument("--policy", required=True, choices=list(POLICIES))
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, default=3)
    o.add_argument("--force", action="store_true")
    j = sub.add_parser("jobs")
    j.add_argument("--all", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--parallel", type=int, default=3)
    r.add_argument("--budget", type=float, default=440.0)
    r.add_argument("--est", type=float, default=170.0)
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "one":
        job_dir(a.scenario, a.policy, a.seed).mkdir(parents=True, exist_ok=True)
        st = run_one(a.scenario, a.policy, a.seed, a.threads, a.force)
        print(json.dumps({k: st.get(k) for k in ("status", "scenario", "policy", "seed", "wall_seconds")}, default=str))
        if st.get("status") == "FAILED":
            sys.exit(1)
    elif a.cmd == "jobs":
        n = 0
        for job in job_list():
            if a.all or not is_complete(job):
                print(*job)
                n += 1
        print(f"# {n} listed of {len(job_list())}")
    else:
        for job in job_list():
            job_dir(*job).parent.mkdir(parents=True, exist_ok=True)
        res = run_pending(a.parallel, a.budget, a.est, a.threads, a.limit)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
