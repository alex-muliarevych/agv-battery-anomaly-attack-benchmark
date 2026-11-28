"""FL impact under sensor faults (A5) and model-update poisoning G3 (B5) through the UNCHANGED V2 native pipeline.

    python -m agv_fl_security.detection.attack_runner one  --kind fl|update|diag|control --key K --mode M --seed S [--threads 3]
    python -m agv_fl_security.detection.attack_runner jobs --kind fl update diag control [--limit N]   # pending jobs, one per line

Every run executes ``ns.run_streaming_fl_and_detection`` from the verbatim, hash-verified V2 notebook cell with the
pass-through recorder of ``detection.instrument`` installed, and writes the same per-run artifact set as the native
runner (``runner_native.write_artifacts``: per_window.parquet, predictions.npz, windows.npz, per_method/, fl_rounds,
checkpoints.pt ...).  Only one thing differs per kind:

* ``fl``     client 1's TARGET (and voltage; the overlays leave voltage untouched) is replaced by a frozen Change 29 TEST
             overlay (hash verified against ``synthetic_freeze.json``).  Predictions of every network are later scored
             against the CLEAN target.  ``run_control_validation`` is off.
* ``update`` client 3 (index 2) replaces the state it submits to ``_state_dict_weighted_avg`` for EVERY network that
             exchanges parameters.  The notebook applies the 1.5 update-norm clamp in the CLIENT loop, so the injection
             point (the aggregation input) is AFTER that clamp: the attacker is not bound by it.  Networks:
             Net1 / Net2 in ``fedavg`` and ``fedprox_inv_loss``; Net3 (``canonical_server_fedavg_step``) in ALL three modes
             (it aggregates even in ``local_only``; there Net1 / Net2 have no exchange: N/A, never 0).
* ``diag``   ``update`` plus a DIAGNOSTIC (not native) server-side enforcement of the same 1.5 L2 clamp, relative to the
             current global state, on every submitted update before averaging (fedavg only).
* ``control`` identity "attack" (the attacker submits its own honest state through the full craft/unflatten path); must
             reproduce the clean native run bit-exactly.

The notebook source, ``.research-inputs`` and Change 29 files are never modified (Change 29 overlays are read only).
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv):
    n = 3
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
        elif a.startswith("--threads="):
            n = int(a.split("=", 1)[1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(_THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import native_loader as nl29  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.detection import instrument as ins  # noqa: E402
from agv_fl_security.detection import native_loader as nl  # noqa: E402
from agv_fl_security.detection import runner_native as rn  # noqa: E402

C30 = nl.DEFAULT_C30_ROOT
C29 = nl29.DEFAULT_RUN_ROOT                      # READ ONLY (overlays, freeze file)
MODES = nl.MODES
EXCHANGE = ("fedavg", "fedprox_inv_loss")
FL_FAMILIES = ("spike_a8", "stuck_300", "dropout_0", "noise_sd2", "drift_p4")
FL_SEEDS = (42, 1042)
UPDATE_ATTACKS = ("signflip", "scaling", "inradius_bias")
ATTACKER = 2                                      # index of client 3
SERVER_CLIP_RTOL = 1e-6                           # a submission is clipped only if its norm exceeds the bound by > this
STATUS_VERSION = 1
KINDS = ("fl", "update", "diag", "control")
NETS = ins.NETS                                   # ("net1_raw", "net2_rep", "net3_srv")
ATTACK_PARAMS = {"signflip": {"k": 1.0}, "scaling": {"lambda": 10.0},
                 "inradius_bias": {"norm": "median benign update norm of the round",
                                   "direction": "unit gradient of the mean forecast w.r.t. all parameters on the "
                                                "attacker's own window (global state, eval mode)"},
                 "identity": {}}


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
def job_dir(kind: str, key: str, mode: str, seed: int, root: Path = C30) -> Path:
    root = Path(root)
    if kind == "fl":
        return root / "sensor_attacks" / "fl_impact" / key / mode / f"seed{seed}"
    if kind == "update":
        return root / "update_attacks" / key / mode / f"seed{seed}"
    if kind == "diag":
        return root / "update_attacks" / "diagnostic_server_clip" / key / mode / f"seed{seed}"
    if kind == "control":
        return root / "update_attacks" / "_control_identity" / mode / f"seed{seed}"
    raise ValueError(kind)


def job_list(kinds: Tuple[str, ...] = KINDS) -> List[Tuple[str, str, str, int]]:
    jobs: List[Tuple[str, str, str, int]] = []
    for kind in kinds:
        if kind == "fl":
            jobs += [("fl", f, m, s) for s in FL_SEEDS for m in MODES for f in FL_FAMILIES]
        elif kind == "update":
            jobs += [("update", a, m, s) for s in FL_SEEDS for m in MODES for a in UPDATE_ATTACKS]
        elif kind == "diag":
            jobs += [("diag", a, "fedavg", s) for s in FL_SEEDS for a in UPDATE_ATTACKS]
        elif kind == "control":
            jobs += [("control", "identity", "fedavg", 42), ("control", "identity", "local_only", 42)]
        else:
            raise ValueError(kind)
    return jobs


def is_complete(job) -> bool:
    st = _read_json(job_dir(*job) / "status.json")
    return bool(st and st.get("status") == "COMPLETE")


# ------------------------------------------------------------------------------------ update attack hook
class UpdateAttack30:
    """Replaces the attacker's submission to ``_state_dict_weighted_avg`` for every network that exchanges parameters.

    Must be installed AFTER ``ins.install(ns)``: it wraps the recorder's wrappers, so the recorder observes exactly what
    the aggregator receives (post attack, post optional server clip).  It never touches RNG state (the bias gradient is
    computed with the CPU RNG state saved and restored; no sampling anywhere).
    """

    def __init__(self, ns, rec, kind: str, seed: int, server_clip: bool = False, attacker: int = ATTACKER):
        from agv_fl_security.qa27 import attacks_upd
        if kind not in ATTACK_PARAMS:
            raise ValueError(kind)
        self.ns, self.rec, self.kind, self.seed, self.upd = ns, rec, kind, seed, attacks_upd
        self.server_clip, self.attacker = server_clip, attacker
        self.ctx: Optional[Dict[str, Any]] = None
        self.round = {n: 0 for n in NETS}
        self.log: List[Dict[str, Any]] = []
        self._sig_fed = inspect.signature(rec.orig["federated_lstm_step"])
        self._sig_can = inspect.signature(rec.orig["canonical_server_fedavg_step"])

    # -- installation
    def install(self) -> "UpdateAttack30":
        g = self.ns.__dict__
        prev_fed, prev_can, prev_avg = g["federated_lstm_step"], g["canonical_server_fedavg_step"], g["_state_dict_weighted_avg"]
        me = self

        def my_fed(*a, **k):
            if me.rec.ctx != "stream":
                return prev_fed(*a, **k)
            b = me._sig_fed.bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            if ar["mode"] in EXCHANGE:
                net = ins.NET_BY_OFFSET[int(ar["seed_offset"])]
                me.round[net] += 1
                me.ctx = me._make_ctx(net, ar["global_sd"], ar["client_windows"], ar["cfg"], ar["mode"])
            else:
                me.ctx = None                         # local_only: no aggregation call for Net1/Net2 (N/A)
            try:
                return prev_fed(*a, **k)
            finally:
                me.ctx = None

        def my_can(*a, **k):
            if me.rec.ctx != "stream":
                return prev_can(*a, **k)
            b = me._sig_can.bind(*a, **k)
            b.apply_defaults()
            ar = b.arguments
            net = "net3_srv"
            me.round[net] += 1
            me.ctx = me._make_ctx(net, ar["server_global_sd"], ar["client_windows"], ar["cfg"], me.rec.stream_meta["mode"])
            try:
                return prev_can(*a, **k)
            finally:
                me.ctx = None

        def my_avg(weighted_items):
            if me.ctx is None:
                return prev_avg(weighted_items)
            items = list(weighted_items)
            items = me._attack_and_clip(items)
            return prev_avg(items)

        g["federated_lstm_step"], g["canonical_server_fedavg_step"], g["_state_dict_weighted_avg"] = my_fed, my_can, my_avg
        return self

    def _make_ctx(self, net, global_sd, client_windows, cfg, mode):
        return {"net": net, "global": {kk: v.detach().cpu().clone() for kk, v in global_sd.items()},
                "window": np.array(client_windows[self.attacker], copy=True), "cfg": cfg, "mode": mode}

    # -- flat-vector helpers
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
        cfg = ctx["cfg"]
        rng_state = torch.get_rng_state()
        try:
            model = ns._build_forecast_model(cfg)
            model.load_state_dict({kk: v.to(ns.DEVICE).float() for kk, v in ctx["global"].items()})
            model.eval()
            scaled, _, _ = ns._robust_fit_transform(ctx["window"], std_ratio_floor=cfg.robust_scale_std_ratio,
                                                    min_floor=cfg.robust_scale_min_floor)
            x, _ = ns._build_seq_tensors(scaled, seq_len=cfg.lstm_seq_len)
            model.zero_grad(set_to_none=True)
            model(x.to(ns.DEVICE)).float().mean().backward()
            grads = {n: p.grad.detach().cpu().double().reshape(-1) for n, p in model.named_parameters()}
            if set(grads) != set(keys):
                raise RuntimeError(f"parameter names {sorted(grads)} != state-dict keys {sorted(keys)}")
            return torch.cat([grads[kk] for kk in keys]).numpy()
        finally:
            torch.set_rng_state(rng_state)

    def _craft(self, G, d_own, peers, keys, rnd) -> np.ndarray:
        if self.kind == "signflip":
            return self.upd.submit("signflip", d_own, peers, rnd, self.seed, sev=1.0)
        if self.kind == "scaling":
            return self.upd.submit("scale", d_own, peers, rnd, self.seed, sev=10.0)
        if self.kind == "inradius_bias":
            g = self._bias_direction(keys)
            u = g / max(float(np.linalg.norm(g)), 1e-12)
            return float(np.median([np.linalg.norm(p) for p in peers])) * u
        if self.kind == "identity":
            return d_own.copy()
        raise ValueError(self.kind)

    def _attack_and_clip(self, items):
        ctx = self.ctx
        keys = sorted(ctx["global"].keys())
        G = self._flat(ctx["global"], keys)
        local = [self._flat(sd, keys) - G for sd, _ in items]
        A = self.attacker
        d_own = local[A]
        peers = [d for i, d in enumerate(local) if i != A]
        rnd = self.round[ctx["net"]]
        sub = self._craft(G, d_own, peers, keys, rnd)
        items[A] = (self._unflat(G + sub, ctx["global"], keys), items[A][1])
        net, step = ctx["net"], rnd
        self.rec.store_state(items[A][0], "attacker_submitted", net, step, A + 1)
        mean_p = np.mean(np.stack(peers), axis=0)

        def cos(a, b):
            return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))

        row = {"net": net, "round": rnd, "mode": ctx["mode"], "attack": self.kind, "server_clip": bool(self.server_clip),
               "norm_honest_own": float(np.linalg.norm(d_own)), "norm_submitted": float(np.linalg.norm(sub)),
               "norm_benign_1": float(np.linalg.norm(peers[0])), "norm_benign_2": float(np.linalg.norm(peers[1])),
               "norm_benign_median": float(np.median([np.linalg.norm(p) for p in peers])),
               "cos_submitted_vs_benign_mean": cos(sub, mean_p), "cos_honest_own_vs_benign_mean": cos(d_own, mean_p),
               "cos_submitted_vs_honest_own": cos(sub, d_own),
               "attacker_self_reported_weight_raw": float(items[A][1])}
        if self.server_clip:
            max_norm = float(ctx["cfg"].fl_max_update_norm)
            clip = self.rec.orig["_clamp_local_update"]          # original function: the recorder must not see this call
            for i, (sd, w) in enumerate(items):
                pre = float(np.linalg.norm(self._flat(sd, keys) - G))
                new_sd = sd
                bound = pre > max_norm * (1.0 + SERVER_CLIP_RTOL)
                if bound:
                    new_sd = clip(ctx["global"], sd, max_norm)
                    if i == A:
                        self.rec.store_state(new_sd, "attacker_submitted_after_server_clip", net, step, A + 1)
                post = float(np.linalg.norm(self._flat(new_sd, keys) - G))
                items[i] = (new_sd, w)
                tag = "att" if i == A else f"ben{1 + (i if i < A else i - 1)}"
                row[f"clip_{tag}_pre_norm"], row[f"clip_{tag}_post_norm"], row[f"clip_{tag}_bound"] = pre, post, bool(bound)
            row["server_clip_max_norm"] = max_norm
        w = np.array([float(x[1]) for x in items])
        wn = w / w.sum()
        row["w_attacker_norm"] = float(wn[A])
        for j, c in enumerate([i for i in range(len(items)) if i != A]):
            row[f"w_benign{j + 1}_norm"] = float(wn[c])
        self.log.append(row)
        return items


# --------------------------------------------------------------------------------------------- run core
def _hash_parts(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _freeze() -> dict:
    return json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())


def load_verified_overlay(family: str) -> Dict[str, Any]:
    """Change 29 TEST overlay for client 1, sha256-verified against ``synthetic_freeze.json`` (both the stored hash and a
    recomputation from the arrays)."""
    sid = syn.scenario_id(family, "test", 1)
    ov = syn.load_overlay(C29, sid)
    want = _freeze()["overlay_sha256"][sid]
    got = syn.overlay_sha256(ov)
    if got != want or ov["meta"]["sha256"] != want:
        raise RuntimeError(f"overlay {sid} sha256 mismatch: recomputed {got}, meta {ov['meta']['sha256']}, freeze {want}")
    ov["scenario_id"], ov["sha256_verified"] = sid, want
    return ov


def run_one(kind: str, key: str, mode: str, seed: int, threads: int = _THREADS, force: bool = False,
            root: Path = C30, data_dir: Path = nl.DATA_DIR) -> dict:
    if kind not in KINDS:
        raise ValueError(kind)
    if kind in ("diag",) and mode != "fedavg":
        raise ValueError("server-clip diagnostic is defined for fedavg only")
    out_dir = job_dir(kind, key, mode, seed, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    inputs = nl.verify_inputs(root, data_dir)
    ns = nl.load_native(c30_root=root, threads=threads)
    cfg = nl.make_config(ns, root, results_dir=out_dir / "native_outputs", seed=seed, data_dir=data_dir,
                         run_control_validation=False)
    ov = load_verified_overlay(key) if kind == "fl" else None
    attack_kind = {"update": key, "diag": key, "control": "identity"}.get(kind)
    parts = {"v": STATUS_VERSION, "kind": kind, "key": key, "mode": mode, "seed": seed, "cfg": nl.config_hash(cfg),
             "overlay": None if ov is None else ov["sha256_verified"], "cell": nl.CELL_SHA256,
             "attack": None if attack_kind is None else dict(ATTACK_PARAMS[attack_kind], kind=attack_kind),
             "server_clip": kind == "diag", "threads": int(ns._loader_info["torch_threads_final"])}
    chash = _hash_parts(parts)
    prev = _read_json(status_path)
    if prev and prev.get("status") == "COMPLETE" and prev.get("config_hash") == chash and not force:
        print(f"[skip] {kind} {key} {mode} seed{seed}: COMPLETE")
        nl.unload(ns.__name__)
        return prev

    data_hashes = {k: v for k, v in inputs.items() if k not in (nl.CELL_NAME, nl.NOTEBOOK_NAME)}
    status: Dict[str, Any] = {
        "status_version": STATUS_VERSION, "status": "RUNNING", "kind": kind, "key": key, "mode": mode, "seed": seed,
        "experiment_id": f"c30-r1-20261124/{kind}/{key}/{mode}/seed{seed}", "start_utc": _now(),
        "config_hash": chash, "config_parts": parts, "config": nl.config_dump(cfg), "cell_sha256": nl.CELL_SHA256,
        "notebook_sha256": nl.NOTEBOOK_SHA256, "data_sha256": data_hashes, "versions": rn._versions(),
        "torch_threads": int(ns._loader_info["torch_threads_final"]), "loader": ns._loader_info,
        "env_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "exception": None, "target": "fh6000ens_energy_signalsbattery_value_64", "unit": "level units (undocumented)",
        "attack": parts["attack"], "attacker_client": ATTACKER + 1 if attack_kind else None,
        "server_clip_diagnostic": kind == "diag", "overlay_sha256": parts["overlay"],
    }
    _write_json(status_path, status)
    t0 = time.time()
    rec = ins.install(ns)
    attack: Optional[UpdateAttack30] = None
    stdout_f = open(out_dir / "stdout.log", "w", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(rn._Tee(sys.stdout, stdout_f)):
            _b, _r, _t, signals, voltages, voltage_col, target_col, usable_len = ns.load_and_prepare_clients(cfg)
            sigs = [np.array(s, copy=True) for s in signals]
            vols = [np.array(v, copy=True) for v in voltages]
            ref_sha = hashlib.sha256(np.stack(sigs).astype(np.float64).tobytes()).hexdigest()
            status.update({"usable_len": int(usable_len), "voltage_col": voltage_col, "target_col": target_col,
                           "clean_signals_sha256": ref_sha, "clean_signals_equal_c29_reference":
                           ref_sha == _freeze()["clean_reference_sha256"]})
            if not status["clean_signals_equal_c29_reference"]:
                raise RuntimeError("V2 loader signals differ from the Change 29 clean reference")
            if ov is not None:
                if not (np.array_equal(ov["clean_target"], sigs[0]) and np.array_equal(ov["clean_voltage"], vols[0])):
                    raise RuntimeError("overlay clean arrays differ from the V2 loader output for client 1")
                sigs[0], vols[0] = ov["target"].copy(), ov["voltage"].copy()
                np.savez_compressed(out_dir / "overlay.npz", **{k: ov[k] for k in (
                    "target", "voltage", "clean_target", "clean_voltage", "mask_effective", "mask_nominal")})
                status["overlay_meta"] = {k: ov["meta"][k] for k in ("scenario_id", "key", "family", "group", "set",
                                                                    "client", "windows", "params", "n_effective_target")}
            if attack_kind is not None:
                attack = UpdateAttack30(ns, rec, attack_kind, seed, server_clip=(kind == "diag")).install()
            print(f"--- c30 attack_runner | kind={kind} key={key} mode={mode} seed={seed} threads={status['torch_threads']}")
            t_s = time.time()
            outputs = ns.run_streaming_fl_and_detection(sigs, voltage_signals=vols, mode=mode, cfg=cfg, txt_log_file=None,
                                                        csv_writer=None, write_logs=False)
            status["runtime_stream_s"] = time.time() - t_s
        lstm_recs = outputs[4]
        status["summary"] = rn.summary_metrics(lstm_recs)
        status["artifacts"] = rn.write_artifacts(out_dir, ns, cfg, rec, outputs, sigs, vols, mode, seed)
        if attack is not None:
            ul = pd.DataFrame(attack.log)
            ul.to_parquet(out_dir / "update_log.parquet", index=False)
            n_steps = status["artifacts"]["n_steps"]
            exp = (3 if mode in EXCHANGE else 1) * n_steps
            status["update_attack_calls"] = int(len(ul))
            status["update_attack_calls_expected"] = int(exp)
            status["update_attack_nets"] = sorted(ul.net.unique().tolist())
            if len(ul) != exp:
                raise RuntimeError(f"update attack calls {len(ul)} != expected {exp}")
        status["status"] = "COMPLETE"
    except BaseException as e:  # noqa: BLE001 - failed runs keep a status.json
        status["status"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e)[:800], "traceback": traceback.format_exc()[-4000:]}
        print(f"[FAILED] {kind} {key} {mode} seed{seed}: {type(e).__name__}: {str(e)[:300]}")
    finally:
        status["end_utc"] = _now()
        status["wall_seconds"] = time.time() - t0
        stdout_f.close()
        _write_json(status_path, status)
        rec.uninstall()
        nl.unload(ns.__name__)
    return status


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--kind", required=True, choices=list(KINDS))
    o.add_argument("--key", required=True)
    o.add_argument("--mode", required=True, choices=list(MODES))
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, default=3)
    o.add_argument("--force", action="store_true")
    j = sub.add_parser("jobs")
    j.add_argument("--kind", nargs="+", default=list(KINDS), choices=list(KINDS))
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--all", action="store_true", help="list COMPLETE jobs too")
    a = ap.parse_args(argv)
    if a.cmd == "one":
        st = run_one(a.kind, a.key, a.mode, a.seed, a.threads, a.force)
        print(json.dumps({k: st.get(k) for k in ("status", "kind", "key", "mode", "seed", "wall_seconds")}, default=str))
        if st.get("status") == "FAILED":
            sys.exit(1)
    else:
        n = 0
        for job in job_list(tuple(a.kind)):
            if a.all or not is_complete(job):
                print(*job)
                n += 1
                if a.limit and n >= a.limit:
                    break


if __name__ == "__main__":
    main()
