"""FL-impact (G1/G2) and model-update-attack (G3) runs through the UNCHANGED native pipeline (Change 29).

    python -m agv_fl_security.injection.attack_runner one  --kind fl|update|control --key <scenario|attack|-> --mode M --seed S
    python -m agv_fl_security.injection.attack_runner batch --kind fl|update [--workers 3] [--budget-s 420]
    python -m agv_fl_security.injection.attack_runner summarize

Every run executes ``ns.run_streaming_fl_and_detection`` verbatim; only (a) the corrupted client-1 signals are passed in
(G1/G2) or (b) the attacker's submitted state dict is replaced inside ``_state_dict_weighted_avg`` (G3) through
wrappers of the notebook-namespace names (the notebook source is never edited).  The pass-through recorder
(``instrument.install``) captures per-window predictions of BOTH nets, which are scored against the CLEAN target.
Resumable: runs whose status.json is COMPLETE with the same config hash are skipped.
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv):
    n = 3
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(_THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import instrument as ins  # noqa: E402
from agv_fl_security.injection import native_loader as nl  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402

RUN_ROOT = nl.DEFAULT_RUN_ROOT
WIN = syn.WINDOW
SEQ = syn.SEQ_LEN
MODES = ("local_only", "fedavg", "fedprox_inv_loss")
EXCHANGE = ("fedavg", "fedprox_inv_loss")
FL_FAMILIES = ("spike_a8", "stuck_300", "dropout_0", "noise_sd2", "drift_p4")
FL_SEEDS = (42, 1042)
UPDATE_ATTACKS = ("signflip", "scaling", "inradius_bias")
ATTACKER = 2          # index of client 3
STATUS_VERSION = 1


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, d: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, default=str))
    tmp.replace(path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


# ------------------------------------------------------------------------------------------ directories
def fl_dir(key: str, mode: str, seed: int, fallback: bool = False) -> Path:
    sid = syn.scenario_id(key, "test", 1)
    return RUN_ROOT / "sensor_fault_results" / "fl_impact" / sid / mode / (f"seed{seed}" + ("_huberfb" if fallback else ""))


def upd_dir(attack: str, mode: str, seed: int) -> Path:
    return RUN_ROOT / "model_update_attack_results" / attack / mode / f"seed{seed}"


def control_dir(mode: str, seed: int) -> Path:
    return RUN_ROOT / "model_update_attack_results" / "_control_identity" / mode / f"seed{seed}"


# ------------------------------------------------------------------------------------ update attack hook
class UpdateAttack:
    """Replaces the attacker's submitted state (both nets) in ``_state_dict_weighted_avg`` of exchange modes."""

    def __init__(self, ns, kind: str, seed: int, orig_fed=None):
        from agv_fl_security.qa27 import attacks_upd
        self.ns, self.kind, self.seed, self.upd = ns, kind, seed, attacks_upd
        self.ctx: Optional[Dict[str, Any]] = None
        self.round = {"raw": 0, "rep": 0}
        self.log: List[Dict[str, Any]] = []
        self._sig = inspect.signature(orig_fed if orig_fed is not None else ns.federated_lstm_step)

    def install(self):
        ns = self.ns
        prev_fed, prev_avg = ns.__dict__["federated_lstm_step"], ns.__dict__["_state_dict_weighted_avg"]
        me = self

        def my_fed(*a, **k):
            b = me._sig.bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            if ar["mode"] in EXCHANGE:
                net = "raw" if int(ar["seed_offset"]) == 0 else "rep"
                me.round[net] += 1
                me.ctx = {"net": net, "global": {kk: v.detach().cpu().clone() for kk, v in ar["global_sd"].items()},
                          "window": np.array(ar["client_windows"][ATTACKER], copy=True), "cfg": ar["cfg"], "mode": ar["mode"]}
            else:
                me.ctx = None
            try:
                return prev_fed(*a, **k)
            finally:
                me.ctx = None

        def my_avg(weighted_items):
            if me.ctx is None:
                return prev_avg(weighted_items)
            items = list(weighted_items)
            items[ATTACKER] = (me._craft(items), items[ATTACKER][1])
            return prev_avg(items)

        ns.__dict__["federated_lstm_step"] = my_fed
        ns.__dict__["_state_dict_weighted_avg"] = my_avg
        return self

    # --- flat-vector helpers
    @staticmethod
    def _flat(sd, keys):
        import torch
        return torch.cat([sd[k].detach().cpu().double().reshape(-1) for k in keys]).numpy()

    @staticmethod
    def _unflat(vec, ref, keys):
        import torch
        out, i = {}, 0
        for k in keys:
            n = ref[k].numel()
            out[k] = torch.from_numpy(np.array(vec[i:i + n], copy=True)).reshape(ref[k].shape).to(ref[k].dtype)
            i += n
        return out

    def _bias_direction(self, keys) -> np.ndarray:
        """Gradient of the MEAN forecast (scaled units) w.r.t. all parameters on the attacker's own window (eval mode)."""
        import torch
        ns, ctx = self.ns, self.ctx
        rng_state = torch.get_rng_state()
        try:
            model = ns._build_forecast_model(ctx["cfg"])
            model.load_state_dict({kk: v.to(ns.DEVICE).float() for kk, v in ctx["global"].items()})
            model.eval()
            scaled, _, _ = ns._robust_fit_transform(ctx["window"])
            x, _ = ns._build_seq_tensors(scaled, seq_len=ctx["cfg"].lstm_seq_len)
            model.zero_grad(set_to_none=True)
            model(x.to(ns.DEVICE)).float().mean().backward()
            grads = {n: p.grad.detach().cpu().double().reshape(-1) for n, p in model.named_parameters()}
            return torch.cat([grads[kk] for kk in keys]).numpy()
        finally:
            torch.set_rng_state(rng_state)

    def _craft(self, items):
        ctx = self.ctx
        keys = sorted(ctx["global"].keys())
        G = self._flat(ctx["global"], keys)
        local = [self._flat(sd, keys) - G for sd, _ in items]
        d_own = local[ATTACKER]
        peers = [d for i, d in enumerate(local) if i != ATTACKER]
        rnd = self.round[ctx["net"]]
        if self.kind == "signflip":
            sub = self.upd.submit("signflip", d_own, peers, rnd, self.seed, sev=1.0)
        elif self.kind == "scaling":
            sub = self.upd.submit("scale", d_own, peers, rnd, self.seed, sev=10.0)
        elif self.kind == "inradius_bias":
            g = self._bias_direction(keys)
            u = g / max(float(np.linalg.norm(g)), 1e-12)
            sub = float(np.median([np.linalg.norm(p) for p in peers])) * u
        else:
            raise ValueError(self.kind)
        mean_p = np.mean(np.stack(peers), axis=0)
        cos = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))  # noqa: E731
        self.log.append({"net": ctx["net"], "round": rnd, "mode": ctx["mode"], "attack": self.kind,
                         "norm_honest_own": float(np.linalg.norm(d_own)), "norm_submitted": float(np.linalg.norm(sub)),
                         "norm_benign_median": float(np.median([np.linalg.norm(p) for p in peers])),
                         "norm_benign_1": float(np.linalg.norm(peers[0])), "norm_benign_2": float(np.linalg.norm(peers[1])),
                         "cos_submitted_vs_benign_mean": cos(sub, mean_p), "cos_honest_own_vs_benign_mean": cos(d_own, mean_p)})
        return self._unflat(G + sub, ctx["global"], keys)


# ------------------------------------------------------------------------------------------ metrics
def forecast_window_metrics(clean: np.ndarray, pred_raw: np.ndarray, pred_rep: np.ndarray, eff: np.ndarray) -> Dict[str, float]:
    """Forecast error vs the CLEAN target on rows >= seq_len; `unt` = rows not corrupted. Persistence = previous clean value."""
    v = np.arange(WIN) >= SEQ
    u = v & ~eff
    pers = np.zeros(WIN)
    pers[1:] = clean[:-1]
    m = lambda p, mask: float(np.mean((p[mask] - clean[mask]) ** 2)) if mask.any() else float("nan")  # noqa: E731
    return {"mse_raw_all": m(pred_raw, v), "mse_rep_all": m(pred_rep, v), "mse_raw_unt": m(pred_raw, u),
            "mse_rep_unt": m(pred_rep, u), "mse_persist_all": m(pers, v), "mse_persist_unt": m(pers, u),
            "n_valid": int(v.sum()), "n_unt": int(u.sum())}


def build_per_window(rec, lstm_records: List[dict], clean_sigs: np.ndarray, eff_by_client: Dict[int, np.ndarray],
                     active: List[str]) -> pd.DataFrame:
    nat = pd.DataFrame(lstm_records)
    rows = []
    for (s, c), r in sorted(rec.client_recs.items()):
        lo = (s - 1) * WIN
        clean = clean_sigs[c][lo:lo + WIN]
        eff = eff_by_client.get(c, np.zeros(len(clean_sigs[c]), dtype=bool))[lo:lo + WIN]
        me = r["masked_evals"]
        row = {"fl_step": s, "client": c + 1, "win_start": lo, "n_eff": int(eff.sum()), "injected": bool(eff.any())}
        row.update(forecast_window_metrics(clean, me[0]["pred"], me[1]["pred"], eff))
        rep_win = r["repair"]["rep_win"]
        v = np.arange(WIN) >= SEQ
        row["repair_mae_vs_clean_all"] = float(np.abs(rep_win - clean)[v].mean())
        row["repair_mae_vs_clean_on_eff"] = float(np.abs(rep_win - clean)[eff & v].mean()) if (eff & v).any() else float("nan")
        row["raw_mae_vs_clean_on_eff"] = float(np.abs(r["win"] - clean)[eff & v].mean()) if (eff & v).any() else float("nan")
        cons = r["methods"]["Local-Vol Corridor Consensus"]["score"] > 0
        row["consensus_n_flag"] = int(cons.sum())
        row["consensus_tp"] = int((cons & eff).sum())
        for mname in active:
            row["nflag__" + slug(mname)] = int((r["methods"][mname]["score"] > 0).sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    keep = ["fl_step", "client", "raw_net_pts", "raw_net_mse", "raw_net_mae", "rep_net_pts", "rep_net_mse", "rep_net_mae",
            "repaired_points", "epochs_net1", "epochs_net2", "is_prequential_oos"]
    nat = nat.rename(columns={"client": "client"})[keep]
    return df.merge(nat, on=["fl_step", "client"], how="left").rename(
        columns={"raw_net_mse": "native_raw_net_mse", "rep_net_mse": "native_rep_net_mse",
                 "raw_net_mae": "native_raw_net_mae", "rep_net_mae": "native_rep_net_mae"})


def state_distances(ckpts, run_root: Path, mode: str, seed: int, client_idx: int = 0) -> pd.DataFrame:
    """L2 distance of the (pre-update) state used at each window start to the native CLEAN run's state."""
    import torch
    d = nl.results_dir_for(run_root, mode, seed)
    ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)
    idx = {(int(r["client"]) - 1, int(r["win_start"]), r["net"]): r["hash"] for r in ck["index"]
           if r["kind"] == "pre_update_used_for_prediction"}

    def l2(a, b):
        return float(np.sqrt(sum(float(((a[k].double() - b[k].double()) ** 2).sum()) for k in a)))
    rows = []
    for start, (rsd, psd) in sorted(ckpts[client_idx].items()):
        rows.append({"client": client_idx + 1, "win_start": int(start),
                     "state_l2_raw_vs_clean": l2(rsd, ck["states"][idx[(client_idx, int(start), "raw")]]),
                     "state_l2_rep_vs_clean": l2(psd, ck["states"][idx[(client_idx, int(start), "rep")]])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- run core
def _config_hash(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def run_one(kind: str, key: str, mode: str, seed: int, huber_fallback: bool = False, force: bool = False,
            threads: int = _THREADS) -> dict:
    ref = syn.load_clean_reference(RUN_ROOT, threads=threads)
    clean_sig, clean_vol = ref["signals"], ref["voltages"]
    sigs = [clean_sig[c].copy() for c in range(3)]
    vols = [clean_vol[c].copy() for c in range(3)]
    eff_by_client: Dict[int, np.ndarray] = {}
    overlay_sha = None
    if kind == "fl":
        out_dir = fl_dir(key, mode, seed, huber_fallback)
        ov = syn.load_overlay(RUN_ROOT, syn.scenario_id(key, "test", 1))
        sigs[0], vols[0] = ov["target"].copy(), ov["voltage"].copy()
        eff_by_client[0] = ov["mask_effective"]
        overlay_sha = ov["meta"]["sha256"]
    elif kind == "update":
        out_dir = upd_dir(key, mode, seed)
        if mode not in EXCHANGE:
            raise ValueError("update attacks are N/A for local_only")
    elif kind == "control":
        out_dir = control_dir(mode, seed)
    else:
        raise ValueError(kind)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    ns = nl.load_native(run_root=RUN_ROOT, threads=threads)
    cfg = nl.make_config(ns, RUN_ROOT, results_dir=out_dir / "native_outputs", seed=seed, run_control_validation=False)
    parts = {"v": STATUS_VERSION, "kind": kind, "key": key, "mode": mode, "seed": seed, "cfg": nl.config_hash(cfg),
             "overlay": overlay_sha, "huber_fallback": huber_fallback,
             "clean_ref": ref["meta"]["sha256_signals"]}
    chash = _config_hash(parts)
    prev = _read_json(status_path)
    if prev and prev.get("state") == "COMPLETE" and prev.get("config_hash") == chash and not force:
        print(f"[skip] {kind} {key} {mode} seed{seed}: COMPLETE")
        return prev
    status = {"state": "RUNNING", "kind": kind, "key": key, "mode": mode, "seed": seed, "start_utc": _now(),
              "config_hash": chash, "config_parts": parts, "threads": threads, "exception": None,
              "huber_fallback": huber_fallback, "target": "fh6000ens_energy_signalsbattery_value_64",
              "unit": "level units (undocumented)"}
    _write_json(status_path, status)
    t0 = time.time()
    rec = ins.install(ns)
    attack = None
    safe = None
    try:
        if huber_fallback:
            from agv_fl_security.injection.screen import make_safe_huber
            safe = make_safe_huber(ns)
        if kind == "update":
            attack = UpdateAttack(ns, key, seed, orig_fed=rec.orig["federated_lstm_step"]).install()
        outputs = ns.run_streaming_fl_and_detection(sigs, voltage_signals=vols, mode=mode, cfg=cfg, txt_log_file=None,
                                                    csv_writer=None, write_logs=False)
        (masks, levels, thresh_mean, rep_signals, lstm_recs, ckpts, final_raw, final_rep) = outputs
        active = ns.get_active_methods(cfg)
        pw = build_per_window(rec, lstm_recs, clean_sig, eff_by_client, active)
        pw.to_parquet(out_dir / "per_window.parquet", index=False)
        sd = state_distances(ckpts, RUN_ROOT, mode, seed, 0)
        sd.to_parquet(out_dir / "state_distance.parquet", index=False)
        pd.DataFrame(rec.fl_rounds).to_parquet(out_dir / "fl_rounds.parquet", index=False)
        if attack is not None:
            pd.DataFrame(attack.log).to_parquet(out_dir / "update_log.parquet", index=False)
        status["huber_failures"] = 0 if safe is None else len(safe.failures)
        status["n_steps"] = int(pw.fl_step.max())
        status["state"] = "COMPLETE"
    except BaseException as e:  # noqa: BLE001
        status["state"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e)[:500], "traceback": traceback.format_exc()[-3000:]}
        print(f"[FAILED] {kind} {key} {mode} seed{seed}: {type(e).__name__}: {str(e)[:200]}")
    finally:
        status["end_utc"] = _now()
        status["runtime_total_s"] = time.time() - t0
        _write_json(status_path, status)
    return status


# ---------------------------------------------------------------------------------------------- batch
def job_list(kind: str) -> List[Tuple[str, str, str, int]]:
    if kind == "fl":
        return [("fl", f, m, s) for s in FL_SEEDS for m in MODES for f in FL_FAMILIES]
    if kind == "update":
        return [("update", a, m, s) for s in FL_SEEDS for m in EXCHANGE for a in UPDATE_ATTACKS]
    if kind == "control":
        return [("control", "-", "fedavg", 42)]
    raise ValueError(kind)


def _job_dir(job) -> Path:
    kind, key, mode, seed = job
    return {"fl": lambda: fl_dir(key, mode, seed), "update": lambda: upd_dir(key, mode, seed),
            "control": lambda: control_dir(mode, seed)}[kind]()


def _is_complete(job) -> bool:
    st = _read_json(_job_dir(job) / "status.json")
    return bool(st and st.get("state") == "COMPLETE")


def _is_failed_native_huber(job) -> Optional[dict]:
    st = _read_json(_job_dir(job) / "status.json")
    if st and st.get("state") == "FAILED" and st.get("exception") and "HuberRegressor" in st["exception"].get("msg", ""):
        return st
    return None


def batch(kinds: List[str], workers: int, budget_s: float, threads: int, fallback_on_huber: bool) -> None:
    jobs: List[Tuple[Any, ...]] = []
    for k in kinds:
        for j in job_list(k):
            if _is_failed_native_huber(j):
                if fallback_on_huber:
                    jobs.append(j + (True,))
                continue
            if not _is_complete(j):
                jobs.append(j + (False,))
    if fallback_on_huber:  # fallback variants whose native run FAILED earlier and have no complete fallback yet
        jobs = [j for j in jobs if not (j[-1] and _fb_complete(j[:4]))]
    print(f"[batch] {len(jobs)} runs pending")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    t0 = time.time()
    running: List[Tuple[subprocess.Popen, Tuple[Any, ...]]] = []
    queue = list(jobs)
    while queue or running:
        running = [(p, j) for (p, j) in running if p.poll() is None]
        while queue and len(running) < workers and time.time() - t0 < budget_s:
            j = queue.pop(0)
            kind, key, mode, seed, fb = j
            d = _job_dir(j[:4])
            d = Path(str(d) + "_huberfb") if fb else d
            d.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "agv_fl_security.injection.attack_runner", "one", "--kind", kind, "--key", key,
                   "--mode", mode, "--seed", str(seed), "--threads", str(threads)] + (["--huber-fallback"] if fb else [])
            log = open(d / "runner.log", "w")
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), j))
            print(f"[batch] start {kind} {key} {mode} s{seed} fb={fb} t={time.time() - t0:.0f}s")
        if time.time() - t0 >= budget_s and not running:
            break
        time.sleep(2.0)
    left = [j for j in queue]
    print(f"[batch] done in {time.time() - t0:.0f}s; not started (budget): {len(left)}")


def _fb_complete(job) -> bool:
    kind, key, mode, seed = job
    d = Path(str(_job_dir(job)) + "_huberfb")
    st = _read_json(d / "status.json")
    return bool(st and st.get("state") == "COMPLETE")


# ------------------------------------------------------------------------------------------ summaries
def native_clean_per_window(mode: str, seed: int, eff_by_client: Dict[int, np.ndarray], clean_sig: np.ndarray) -> pd.DataFrame:
    """Same per-window metrics for the native CLEAN run (predictions.npz), with the scenario's eff masks applied."""
    d = nl.results_dir_for(RUN_ROOT, mode, seed)
    p = np.load(d / "predictions.npz")
    nat = pd.read_parquet(d / "per_window.parquet")
    rows = []
    for si, s in enumerate(p["steps"]):
        for c in range(3):
            lo = (int(s) - 1) * WIN
            eff = eff_by_client.get(c, np.zeros(len(clean_sig[c]), dtype=bool))[lo:lo + WIN]
            assert np.array_equal(p["win"][si, c], clean_sig[c][lo:lo + WIN])
            row = {"fl_step": int(s), "client": c + 1, "n_eff": int(eff.sum()), "injected": bool(eff.any())}
            row.update(forecast_window_metrics(clean_sig[c][lo:lo + WIN], p["pred_raw"][si, c], p["pred_rep"][si, c], eff))
            r0 = nat[(nat.fl_step == s) & (nat.client == c + 1)].iloc[0]
            row["native_raw_net_mse"], row["native_rep_net_mse"] = float(r0.raw_net_mse), float(r0.rep_net_mse)
            rows.append(row)
    return pd.DataFrame(rows)


def _agg(df: pd.DataFrame, cols: List[str], prefix: str) -> Dict[str, float]:
    return {f"{prefix}{c}": float(df[c].mean()) if len(df) else float("nan") for c in cols}


METRIC_COLS = ["mse_raw_all", "mse_rep_all", "mse_raw_unt", "mse_rep_unt", "mse_persist_all", "native_raw_net_mse",
               "native_rep_net_mse"]


def summarize_fl(out_csv: Path) -> pd.DataFrame:
    ref = syn.load_clean_reference(RUN_ROOT)
    rows = []
    for (kind, key, mode, seed) in job_list("fl"):
        for fb in (False, True):
            d = fl_dir(key, mode, seed, fb)
            st = _read_json(d / "status.json")
            if st is None:
                if not fb:
                    rows.append({"scenario_id": syn.scenario_id(key, "test", 1), "key": key, "mode": mode, "seed": seed,
                                 "status": "NOT RUN", "reason": "not executed", "huber_fallback": False})
                continue
            base = {"scenario_id": syn.scenario_id(key, "test", 1), "key": key, "mode": mode, "seed": seed,
                    "status": st["state"], "reason": (st.get("exception") or {}).get("msg", ""), "huber_fallback": fb,
                    "runtime_s": st.get("runtime_total_s"), "artifact": str(d.relative_to(RUN_ROOT))}
            if st["state"] != "COMPLETE":
                rows.append(base)
                continue
            ov = syn.load_overlay(RUN_ROOT, syn.scenario_id(key, "test", 1))
            eff = {0: ov["mask_effective"]}
            pw = pd.read_parquet(d / "per_window.parquet")
            cl = native_clean_per_window(mode, seed, eff, ref["signals"])
            sdist = pd.read_parquet(d / "state_distance.parquet")
            for c in (1, 2, 3):
                a = pw[(pw.client == c) & (pw.fl_step >= 2)]
                b = cl[(cl.client == c) & (cl.fl_step >= 2)]
                row = dict(base, client=c, role="corrupted" if c == 1 else "benign", n_oos_windows=len(a),
                           huber_failures=st.get("huber_failures", 0))
                row.update(_agg(a, METRIC_COLS, "oos_"))
                row.update(_agg(b, METRIC_COLS, "clean_oos_"))
                if c == 1:
                    ai, bi = a[a.injected], b[b.injected]
                    an, bn = a[~a.injected], b[~b.injected]
                    row.update(_agg(ai, METRIC_COLS, "inj_"))
                    row.update(_agg(bi, METRIC_COLS, "clean_inj_"))
                    row.update(_agg(an, METRIC_COLS, "noninj_"))
                    row.update(_agg(bn, METRIC_COLS, "clean_noninj_"))
                    row["state_l2_raw_mean"] = float(sdist.state_l2_raw_vs_clean.mean())
                    row["state_l2_rep_mean"] = float(sdist.state_l2_rep_vs_clean.mean())
                for net in ("raw", "rep"):
                    bv = row[f"clean_oos_mse_{net}_all"]
                    row[f"ratio_mse_{net}_all"] = row[f"oos_mse_{net}_all"] / bv if bv > 0 else float("nan")
                # consensus in-pipeline detection on the corrupted client (injected windows)
                if c == 1:
                    ai2 = a[a.injected]
                    row["inpipeline_consensus_recall"] = float(ai2.consensus_tp.sum() / max(ai2.n_eff.sum(), 1))
                    row["inpipeline_consensus_flags"] = int(ai2.consensus_n_flag.sum())
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def summarize_update(out_csv: Path) -> pd.DataFrame:
    ref = syn.load_clean_reference(RUN_ROOT)
    rows = []
    for seed in FL_SEEDS:
        for mode in MODES:
            for attack in UPDATE_ATTACKS:
                base = {"attack": attack, "mode": mode, "seed": seed}
                if mode not in EXCHANGE:
                    rows.append(dict(base, status="N/A", reason="local_only has no parameter exchange (N/A, not zero)"))
                    continue
                d = upd_dir(attack, mode, seed)
                st = _read_json(d / "status.json")
                if st is None:
                    rows.append(dict(base, status="NOT RUN", reason="not executed"))
                    continue
                base.update(status=st["state"], reason=(st.get("exception") or {}).get("msg", ""),
                            runtime_s=st.get("runtime_total_s"), artifact=str(d.relative_to(RUN_ROOT)))
                if st["state"] != "COMPLETE":
                    rows.append(base)
                    continue
                pw = pd.read_parquet(d / "per_window.parquet")
                cl = native_clean_per_window(mode, seed, {}, ref["signals"])
                fr = pd.read_parquet(d / "fl_rounds.parquet")
                ul = pd.read_parquet(d / "update_log.parquet")
                sdist = pd.read_parquet(d / "state_distance.parquet")
                for c in (1, 2, 3):
                    a = pw[(pw.client == c) & (pw.fl_step >= 2)]
                    b = cl[(cl.client == c) & (cl.fl_step >= 2)]
                    row = dict(base, client=c, role="attacker" if c == 3 else "benign", n_oos_windows=len(a))
                    row.update(_agg(a, METRIC_COLS, "oos_"))
                    row.update(_agg(b, METRIC_COLS, "clean_oos_"))
                    for net in ("raw", "rep"):
                        bv = row[f"clean_oos_mse_{net}_all"]
                        row[f"damage_ratio_{net}_all"] = row[f"oos_mse_{net}_all"] / bv if bv > 0 else float("nan")
                        bv2 = row[f"clean_oos_native_{net}_net_mse"]
                        row[f"damage_ratio_native_{net}_net"] = row[f"oos_native_{net}_net_mse"] / bv2 if bv2 > 0 else float("nan")
                    if c == 1:
                        row["state_l2_raw_mean"] = float(sdist.state_l2_raw_vs_clean.mean())
                        row["state_l2_rep_mean"] = float(sdist.state_l2_rep_vs_clean.mean())
                    # attacker aggregation weight (normalised) averaged over rounds, per net; honest share = 1/3
                    w = fr[(fr.client == 3)]
                    for net in ("raw", "rep"):
                        row[f"attacker_weight_norm_mean_{net}"] = float(w[w.net == net].agg_weight_norm.mean())
                    clean_fr = _clean_weights(mode, seed)
                    if clean_fr is not None:
                        row["attacker_weight_norm_mean_clean_run_raw"] = clean_fr["raw"]
                        row["attacker_weight_norm_mean_clean_run_rep"] = clean_fr["rep"]
                    row["median_norm_submitted"] = float(ul.norm_submitted.median())
                    row["median_norm_honest_own"] = float(ul.norm_honest_own.median())
                    row["median_norm_benign"] = float(ul.norm_benign_median.median())
                    row["mean_cos_submitted_vs_benign"] = float(ul.cos_submitted_vs_benign_mean.mean())
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def _clean_weights(mode: str, seed: int) -> Optional[Dict[str, float]]:
    f = nl.results_dir_for(RUN_ROOT, mode, seed) / "fl_rounds.parquet"
    if not f.exists():
        return None
    fr = pd.read_parquet(f)
    w = fr[fr.client == 3]
    return {n: float(w[w.net == n].agg_weight_norm.mean()) for n in ("raw", "rep")}


def check_control(out_csv: Path) -> pd.DataFrame:
    """Identity run (no corruption, no attack) through the runner vs the native clean per_window metrics."""
    rows = []
    for (kind, key, mode, seed) in job_list("control"):
        d = control_dir(mode, seed)
        st = _read_json(d / "status.json")
        if not st or st["state"] != "COMPLETE":
            rows.append({"mode": mode, "seed": seed, "status": (st or {}).get("state", "NOT RUN")})
            continue
        a = pd.read_parquet(d / "per_window.parquet")
        b = pd.read_parquet(nl.results_dir_for(RUN_ROOT, mode, seed) / "per_window.parquet")
        m = a.merge(b, left_on=["fl_step", "client"], right_on=["fl_step", "client"], suffixes=("_run", "_nat"))
        for col in ("raw_net_mse", "rep_net_mse"):
            x, y = m[f"native_{col}"].to_numpy(), m[col].to_numpy()
            rows.append({"mode": mode, "seed": seed, "status": "COMPLETE", "metric": col,
                         "max_abs_diff": float(np.nanmax(np.abs(x - y))), "n": len(m), "identical": bool(np.array_equal(x, y, equal_nan=True))})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--kind", required=True, choices=["fl", "update", "control"])
    o.add_argument("--key", default="-")
    o.add_argument("--mode", required=True, choices=list(MODES))
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, default=3)
    o.add_argument("--huber-fallback", action="store_true")
    o.add_argument("--force", action="store_true")
    b = sub.add_parser("batch")
    b.add_argument("--kind", nargs="+", required=True, choices=["fl", "update", "control"])
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--budget-s", type=float, default=420)
    b.add_argument("--threads", type=int, default=3)
    b.add_argument("--fallback-on-huber", action="store_true")
    sub.add_parser("summarize")
    a = ap.parse_args(argv)
    if a.cmd == "one":
        st = run_one(a.kind, a.key, a.mode, a.seed, a.huber_fallback, a.force, a.threads)
        print(json.dumps({k: st.get(k) for k in ("state", "kind", "key", "mode", "seed", "runtime_total_s")}, default=str))
    elif a.cmd == "batch":
        batch(a.kind, a.workers, a.budget_s, a.threads, a.fallback_on_huber)
    else:
        out = RUN_ROOT / "sensor_fault_results"
        summarize_fl(out / "fl_impact_summary.csv")
        summarize_update(RUN_ROOT / "model_update_attack_results" / "update_attack_summary.csv")
        check_control(RUN_ROOT / "audits" / "attack_runner_clean_control.csv")


if __name__ == "__main__":
    main()
