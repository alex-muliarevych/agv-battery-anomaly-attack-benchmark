"""Change 30 / A4: detection benchmark of the Final V2 notebook detectors on the Change 29 synthetic overlays.

LABEL: every number produced here is RETRO-WINDOW (the V2 detectors use whole-window statistics, centered rolling windows
and an in-sample AR fit; the decisions of a window exist only at its end).  The availability latency (window end - event
onset, in samples) is reported next to the detection delay.

Replay choice (mirrors Change 29 ``injection/screen.py`` exactly): the notebook's own ``lstm_window_predict_and_metrics`` is
applied to the (possibly CORRUPTED) window with the Net1 PRE-UPDATE checkpoint that the native ``local_only`` seed-42 run
had before training on that window (C29 used ``local_only`` seed 42 only), then the notebook's own ``detect_enabled_methods``
is called with ``volt_win`` = the voltage window of the scenario (corrupted voltage for the 2 voltage-only controls).
In V2 ``detect_enabled_methods`` ignores ``cal_errs``/``rm_state_thresh``/``aci_state_alpha`` (dead), so windows are
independent and the replay is order-free (checked by the clean-equivalence stage against the saved native per-method arrays).

Metrics come from the C29 code path (``injection.screen.window_metrics / aggregate_counts / level_rank_metrics /
knee_control``) imported, not re-implemented.

Stages: python -m agv_fl_security.detection.detect_bench --stage verify|clean|scenarios|assemble|parity|oldnew|figures
        [--threads 2] [--shard i/n] [--only sid ...]
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv, default=2):
    n = default
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(_THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import native_loader as nl29  # noqa: E402
from agv_fl_security.injection import screen as scr  # noqa: E402  (window_metrics, aggregate_counts, level_rank_metrics, knee_control)
from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.detection import native_loader as nl30  # noqa: E402

C30 = nl30.DEFAULT_C30_ROOT
C29 = nl29.DEFAULT_RUN_ROOT
DET = C30 / "detection"
WIN, NW = syn.WINDOW, syn.N_WINDOWS
CKPT_MODE, CKPT_SEED = "local_only", 42          # identical to C29 screen.py (CKPT_MODE, CKPT_SEED)
SETS = ("dev", "test")
slug = scr.slug

# Methods that the notebook's own code left byte-for-byte behaviour-identical (method_registry.csv, label UNCHANGED).
UNCHANGED = ["Median / MAD", "AR", "Quantile Thresholding", "Adaptive Trend-Deriv-Var", "Isolation Forest"]
MODIFIED = ["NMS", "Robust Dyn-Dur", "Local-Vol Corridor Consensus"]


# ------------------------------------------------------------------------------------------------ registry
def registry() -> pd.DataFrame:
    return pd.read_csv(C30 / "source_audit" / "method_registry.csv")


def registry_label(method: str) -> str:
    r = registry()
    row = r[r.method == method]
    return str(row.iloc[0]["implementation_label"]) if len(row) else "NEW"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- engine
class Engine30:
    """Verbatim V2 notebook namespace + native Net1 pre-update checkpoints (local_only, seed 42)."""

    def __init__(self, c30_root: Path = C30, threads: int = _THREADS, mode: str = CKPT_MODE, seed: int = CKPT_SEED):
        import torch
        self.c30_root = Path(c30_root)
        self.ns = nl30.load_native(self.c30_root, threads=threads)
        scratch = self.c30_root / "detection" / "_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.cfg = nl30.make_config(self.ns, self.c30_root, results_dir=scratch, seed=seed)
        self.cfg_nocap = dataclasses.replace(self.cfg, max_repair_ratio=1.0)   # DIAGNOSTIC copy (cap off)
        self.model = self.ns._build_forecast_model(self.cfg)
        self.methods: List[str] = self.ns.get_active_methods(self.cfg)
        self.run_dir = nl30.results_dir_for(self.c30_root, mode, seed)
        ck = torch.load(self.run_dir / "checkpoints.pt", map_location="cpu", weights_only=False)
        self.sd: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for r in ck["index"]:
            if r["net"] == "net1_raw" and r["kind"] == "notebook_checkpoint_pre_update":
                self.sd[(int(r["client"]) - 1, int(r["fl_step"]))] = ck["states"][r["hash"]]
        assert len(self.sd) == 75, len(self.sd)
        wz = np.load(self.run_dir / "windows.npz")
        self.raw, self.volt = wz["raw"], wz["voltage"]          # (25, 3, 600), exactly what the native loop passed

    def step(self, c0: int, w: int, win: np.ndarray, vwin: Optional[np.ndarray]) -> Dict[str, Any]:
        """One window (client c0 0-based, window w 1-based). Mirrors run_streaming_fl_and_detection l.2594-2606."""
        ns, cfg = self.ns, self.cfg
        win = ns._sanitize_1d(win).copy()
        vwin = None if vwin is None else ns._sanitize_1d(vwin).copy()
        pre_err, pre_pred, _ = ns.lstm_window_predict_and_metrics(
            win, self.sd[(c0, w)], cfg, eval_target=win, reusable_model=self.model)
        det_map, _, _ = ns.detect_enabled_methods(win, pre_err, cfg, None, rm_state_thresh=cfg.rm_init_thresh,
                                                  aci_state_alpha=cfg.aci_base_alpha, volt_win=vwin)
        ms = self.methods
        return {
            "level": np.stack([np.asarray(det_map[m][0], dtype=np.float64) for m in ms]),
            "score": np.stack([np.asarray(det_map[m][1], dtype=np.float64) for m in ms]),
            "thr": np.array([float(det_map[m][2]) for m in ms]),
            "pre_err": np.asarray(pre_err, dtype=np.float64), "pre_pred": np.asarray(pre_pred, dtype=np.float64),
        }


# ------------------------------------------------------------------------------------------------- verify
def stage_verify() -> None:
    DET.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())
    exp = freeze["overlay_sha256"]
    ref = syn.load_clean_reference(C29)
    v2_raw = np.load(nl30.results_dir_for(C30, CKPT_MODE, CKPT_SEED) / "windows.npz")
    v2_sig = [np.concatenate([v2_raw["raw"][j, i] for j in range(NW)]) for i in range(3)]
    v2_vol = [np.concatenate([v2_raw["voltage"][j, i] for j in range(NW)]) for i in range(3)]
    rows: List[Dict[str, Any]] = []
    for sid, want in exp.items():
        key, set_name, c1 = syn.parse_scenario_id(sid)
        spec = syn.SPEC_BY_KEY[key]
        ov = syn.load_overlay(C29, sid)
        meta = ov["meta"]
        sha_calc = syn.overlay_sha256(ov)
        rb = syn.build_overlay(spec, ref["signals"][c1 - 1], ref["voltages"][c1 - 1], syn.SETS[set_name], c1)
        sha_rb = syn.overlay_sha256(rb)
        mz = np.load(C29 / "attack_masks_eval_only" / f"{sid}.npz")
        tgt, clean, volt, cvolt = ov["target"], ov["clean_target"], ov["voltage"], ov["clean_voltage"]
        eff, nom = ov["mask_effective"], ov["mask_nominal"]
        effv = ov["mask_voltage_effective"]
        eff_is_diff = bool(np.array_equal(eff, tgt != clean))
        effv_is_diff = bool(np.array_equal(effv, volt != cvolt))
        inj = np.zeros(len(eff), dtype=bool)
        for w in meta["windows"]:
            inj[(w - 1) * WIN:w * WIN] = True
        per_w_eff = [int(eff[(w - 1) * WIN:w * WIN].sum()) for w in meta["windows"]]
        per_w_nom = [int(nom[(w - 1) * WIN:w * WIN].sum()) for w in meta["windows"]]
        per_w_effv = [int(effv[(w - 1) * WIN:w * WIN].sum()) for w in meta["windows"]]
        is_volt = spec.channel == "voltage"
        rows.append({
            "scenario_id": sid, "key": key, "family": spec.family, "channel": spec.channel, "set": set_name, "client": c1,
            "windows": "/".join(map(str, meta["windows"])), "n_windows": len(meta["windows"]),
            "sha_freeze": want, "sha_recomputed_from_file": sha_calc, "sha_in_meta": meta["sha256"],
            "ok_sha_vs_freeze": sha_calc == want, "ok_meta_sha": meta["sha256"] == want,
            "sha_rebuilt_from_generator": sha_rb, "ok_rebuild_vs_freeze": sha_rb == want,
            "mask_file_equal": bool(all(np.array_equal(mz[k], ov[k]) for k in mz.files)),
            "effective_equals_corrupted_ne_clean": effv_is_diff if is_volt else eff_is_diff,
            "target_untouched_if_voltage": bool(np.array_equal(tgt, clean)) if is_volt else True,
            "eff_outside_injected_windows": int((effv if is_volt else eff)[~inj].sum()),
            "n_effective": int((effv if is_volt else eff).sum()), "n_nominal": int(
                ov["mask_voltage_nominal"].sum() if is_volt else nom.sum()),
            "eff_subset_of_nominal": bool(((effv if is_volt else eff) & ~(ov["mask_voltage_nominal"] if is_volt else nom)).sum() == 0),
            "n_placements_zero_effective": int(sum(1 for x in (per_w_effv if is_volt else per_w_eff) if x == 0)),
            "per_window_effective": "/".join(map(str, per_w_effv if is_volt else per_w_eff)),
            "per_window_nominal": "/".join(map(str, per_w_nom)),
            "clean_equals_C29_reference": bool(np.array_equal(clean, ref["signals"][c1 - 1])
                                               and np.array_equal(cvolt, ref["voltages"][c1 - 1])),
            "clean_equals_V2_native_windows": bool(np.array_equal(clean, v2_sig[c1 - 1]) and np.array_equal(cvolt, v2_vol[c1 - 1])),
            "integer_valued": bool(np.all(tgt == np.rint(tgt))), "in_0_100": bool(tgt.min() >= 0 and tgt.max() <= 100),
        })
    df = pd.DataFrame(rows)
    df.to_csv(DET / "overlay_verification.csv", index=False)
    fam = df.groupby(["key", "family", "channel"], as_index=False).agg(
        n_scenarios=("scenario_id", "size"), n_effective=("n_effective", "sum"), n_nominal=("n_nominal", "sum"),
        placements=("n_windows", "sum"), placements_zero_effective=("n_placements_zero_effective", "sum"),
        all_sha_ok=("ok_sha_vs_freeze", "all"), all_rebuild_ok=("ok_rebuild_vs_freeze", "all"),
        all_eff_ok=("effective_equals_corrupted_ne_clean", "all"), all_subset=("eff_subset_of_nominal", "all"))
    fam["effective_over_nominal"] = fam.n_effective / fam.n_nominal.replace(0, np.nan)
    fam["effective_lt_nominal"] = fam.n_effective < fam.n_nominal
    fam.to_csv(DET / "overlay_verification_by_family.csv", index=False)
    idx_sha = sha256_file(C29 / "synthetic_overlays" / "index.csv")
    summary = {
        "n_scenarios": int(len(df)), "n_dev": int((df.set == "dev").sum()), "n_test": int((df.set == "test").sum()),
        "families": int(df.key.nunique()), "clients": sorted(df.client.unique().tolist()),
        "dev_windows": sorted({w for s in df[df.set == "dev"].windows for w in map(int, s.split("/"))}),
        "test_windows": sorted({w for s in df[df.set == "test"].windows for w in map(int, s.split("/"))}),
        "all_sha_equal_freeze": bool(df.ok_sha_vs_freeze.all()), "all_meta_sha_equal_freeze": bool(df.ok_meta_sha.all()),
        "all_rebuilt_from_generator_equal_freeze": bool(df.ok_rebuild_vs_freeze.all()),
        "all_mask_files_equal": bool(df.mask_file_equal.all()),
        "all_effective_equals_corrupted_ne_clean": bool(df.effective_equals_corrupted_ne_clean.all()),
        "all_effective_subset_of_nominal": bool(df.eff_subset_of_nominal.all()),
        "eff_outside_injected_windows_total": int(df.eff_outside_injected_windows.sum()),
        "clean_equals_C29_reference_all": bool(df.clean_equals_C29_reference.all()),
        "clean_equals_V2_native_windows_all": bool(df.clean_equals_V2_native_windows.all()),
        "index_csv_sha256": idx_sha, "index_csv_sha256_freeze": freeze["overlay_index_sha256"],
        "index_sha_ok": idx_sha == freeze["overlay_index_sha256"],
        "synthetic_py_sha256": sha256_file(Path(syn.__file__)), "synthetic_py_sha256_freeze": freeze["synthetic_py_sha256"],
        "families_effective_lt_nominal": fam[fam.effective_lt_nominal][["key", "n_effective", "n_nominal",
                                                                         "effective_over_nominal"]].to_dict("records"),
        "families_with_zero_effective_placements": fam[fam.placements_zero_effective > 0][
            ["key", "placements", "placements_zero_effective"]].to_dict("records"),
    }
    (DET / "overlay_verification_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1))
    print("effective<nominal:", summary["families_effective_lt_nominal"])
    print("zero-effective placements:", summary["families_with_zero_effective_placements"])


# --------------------------------------------------------------------------------------------------- clean
def load_clean_replay() -> Dict[str, np.ndarray]:
    z = np.load(DET / "clean_replay" / "clean_replay.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def stage_clean(eng: Engine30) -> None:
    out_dir = DET / "clean_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    M = len(eng.methods)
    level = np.zeros((3, NW, M, WIN))
    score = np.zeros((3, NW, M, WIN))
    thr = np.zeros((3, NW, M))
    pre_err = np.zeros((3, NW, WIN))
    pre_pred = np.zeros((3, NW, WIN))
    t0 = time.time()
    for c in range(3):
        for w in range(1, NW + 1):
            o = eng.step(c, w, eng.raw[w - 1, c], eng.volt[w - 1, c])
            level[c, w - 1], score[c, w - 1], thr[c, w - 1] = o["level"], o["score"], o["thr"]
            pre_err[c, w - 1], pre_pred[c, w - 1] = o["pre_err"], o["pre_pred"]
    print(f"clean replay {time.time() - t0:.1f}s")
    np.savez_compressed(out_dir / "clean_replay.npz", level=level, score=score, thr=thr, pre_err=pre_err,
                        pre_pred=pre_pred, methods=np.array(eng.methods))
    # --- equivalence with the SAVED native per-method arrays and predictions (bitwise)
    rows = []
    pm = eng.run_dir / "per_method"
    pr = np.load(eng.run_dir / "predictions.npz")
    for i, m in enumerate(eng.methods):
        z = np.load(pm / f"{slug(m)}.npz")
        for c in range(3):
            for w in range(1, NW + 1):
                nat_l, nat_s, nat_t = z["level"][w - 1, c], z["score"][w - 1, c], float(z["thr_scalar"][w - 1, c])
                rows.append({"client": c + 1, "window": w, "method": m,
                             "n_flag_replay": int((score[c, w - 1, i] > 0).sum()), "n_flag_native": int((nat_s > 0).sum()),
                             "flags_equal": bool(np.array_equal(score[c, w - 1, i] > 0, nat_s > 0)),
                             "level_bit_equal": bool(np.array_equal(level[c, w - 1, i], nat_l)),
                             "score_bit_equal": bool(np.array_equal(score[c, w - 1, i], nat_s)),
                             "thr_bit_equal": bool(thr[c, w - 1, i] == nat_t),
                             "max_abs_level_diff": float(np.max(np.abs(level[c, w - 1, i] - nat_l)))})
    eq = pd.DataFrame(rows)
    pe_eq = bool(np.array_equal(pre_err.transpose(1, 0, 2), pr["pre_abs_err_net1_raw"]))
    eq.to_csv(DET / "clean_equivalence_v2.csv", index=False)
    summ = {"cells": int(len(eq)), "flags_equal": int(eq.flags_equal.sum()), "level_bit_equal": int(eq.level_bit_equal.sum()),
            "score_bit_equal": int(eq.score_bit_equal.sum()), "thr_bit_equal": int(eq.thr_bit_equal.sum()),
            "pre_err_bit_equal_to_native_pre_abs_err_net1_raw": pe_eq,
            "max_abs_level_diff": float(eq.max_abs_level_diff.max()), "threads": _THREADS}
    (DET / "clean_equivalence_v2_summary.json").write_text(json.dumps(summ, indent=1))
    print("clean equivalence", summ)
    natural_and_knee(load_clean_replay(), eng.methods)


def natural_and_knee(clean: Dict[str, np.ndarray], methods: List[str]) -> None:
    score = clean["score"]                                   # (3, 25, M, 600)
    rows = []
    for i, m in enumerate(methods):
        flag = score[:, :, i] > 0                              # (3, 25, 600)
        scopes = {"all_w1_25": slice(0, 25), "oos_w2_25": slice(1, 25), "w2_20": slice(1, 20), "w21_25": slice(20, 25)}
        for scope, sl in scopes.items():
            for c in [None, 0, 1, 2]:
                f = flag[:, sl] if c is None else flag[c:c + 1, sl]
                rows.append({"method": m, "scope": scope, "client": 0 if c is None else c + 1,
                             "n_rows": int(f.size), "n_flags": int(f.sum()), "flags_per_1000_rows": float(1000.0 * f.mean())})
    nat = pd.DataFrame(rows)
    nat.to_csv(DET / "natural_fp_v2.csv", index=False)
    shim = types.SimpleNamespace(
        active=methods,
        clean_cache={(c, w): {"det_map": {m: (None, score[c, w - 1, i], None) for i, m in enumerate(methods)}}
                     for c in range(3) for w in range(1, NW + 1)})
    kn = scr.knee_control(shim, DET / "knee_control_v2.csv")          # C29 definition, imported
    # supplementary (rows-based) knee control, client 2: collapse tail = rows >= 14851 of the stitched series
    sup = []
    for i, m in enumerate(methods):
        f2 = (score[1, :, i] > 0).reshape(-1)
        tail = f2[14851:]
        base = f2[600:12000]
        sup.append({"method": m, "client": 2, "rate_tail_ge14851": float(tail.mean()), "n_tail": int(tail.size),
                    "rate_w2_20_rows": float(base.mean()),
                    "ratio_tail_over_w2_20": float(tail.mean() / base.mean()) if base.mean() > 0 else float("nan")})
    pd.DataFrame(sup).to_csv(DET / "knee_control_v2_tail_rows.csv", index=False)
    print(kn[["client", "method", "flag_rate_w2_20", "flag_rate_w21_25", "ratio_w21_25_over_w2_20"]].to_string())


# ----------------------------------------------------------------------------------------------- scenarios
def avail_latency_sum(eff: np.ndarray) -> Tuple[float, int]:
    """Availability latency (samples): window end - event onset, for every true event of the window (RETRO-WINDOW)."""
    ev = syn.effective_events(eff, 2)
    return float(sum(WIN - s for (s, e) in ev)), len(ev)


def run_scenario(eng: Engine30, sid: str, clean: Dict[str, np.ndarray], save: bool = True) -> Dict[str, Any]:
    ov = syn.load_overlay(C29, sid)
    meta = ov["meta"]
    c1 = meta["client"]
    c0 = c1 - 1
    wins = sorted(meta["windows"])
    M = len(eng.methods)
    arr = {k: [] for k in ("level", "score", "thr", "pre_err", "pre_pred")}
    det_rows, lvl_rows = [], []
    for w in wins:
        lo = (w - 1) * WIN
        o = eng.step(c0, w, ov["target"][lo:lo + WIN], ov["voltage"][lo:lo + WIN])
        for k in arr:
            arr[k].append(o[k])
        eff = ov["mask_effective"][lo:lo + WIN]
        lat_sum, _ = avail_latency_sum(eff)
        base = {"scenario_id": sid, "key": meta["key"], "family": meta["family"], "group": meta["group"],
                "channel": meta["channel"], "set": meta["set"], "client": c1, "window": w}
        for i, m in enumerate(eng.methods):
            flag = o["score"][i] > 0
            cflag = clean["score"][c0, w - 1, i] > 0
            row = scr.window_metrics(flag, eff, o["level"][i], cflag)
            row.update(base)
            row.update({"method": m, "n_flag_clean_twin_window": int(cflag.sum()),
                        "flag_changed_vs_clean_twin": int((flag != cflag).sum()), "avail_latency_sum": lat_sum,
                        "threshold": float(o["thr"][i])})
            det_rows.append(row)
            auc, ap = scr.level_rank_metrics(o["level"][i], eff)
            lvl_rows.append({**base, "method": m, "auroc_level": auc, "auprc_level": ap, "n_eff": int(eff.sum())})
    if save:
        pw = DET / "per_window"
        pw.mkdir(exist_ok=True)
        np.savez_compressed(pw / f"{sid}.npz", windows=np.array(wins), methods=np.array(eng.methods),
                            **{k: np.stack(v) for k, v in arr.items()})
    return {"det": det_rows, "lvl": lvl_rows}


def scenario_ids() -> List[str]:
    freeze = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())
    return list(freeze["overlay_sha256"].keys())


def stage_scenarios(eng: Engine30, shard: Optional[Tuple[int, int]], only: Optional[List[str]]) -> None:
    clean = load_clean_replay()
    ids = scenario_ids()
    if only:
        ids = [s for s in ids if s in only]
    if shard:
        i, n = shard
        ids = [s for k, s in enumerate(ids) if k % n == i]
    for set_name in SETS:
        (DET / f"_parts_{set_name}").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for sid in ids:
        _, set_name, _ = syn.parse_scenario_id(sid)
        f = DET / f"_parts_{set_name}" / f"{sid}.json"
        if f.exists():
            continue
        ts = time.time()
        res = run_scenario(eng, sid, clean)
        f.write_text(json.dumps(res))
        print(f"[{set_name}] {sid} {time.time() - ts:.1f}s", flush=True)
    print(f"shard done {time.time() - t0:.1f}s")


# ------------------------------------------------------------------------------------------------ assemble
def load_parts(set_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    det, lvl, missing = [], [], []
    for sid in scenario_ids():
        if syn.parse_scenario_id(sid)[1] != set_name:
            continue
        f = DET / f"_parts_{set_name}" / f"{sid}.json"
        if not f.exists():
            missing.append(sid)
            continue
        d = json.loads(f.read_text())
        det += d["det"]
        lvl += d["lvl"]
    return pd.DataFrame(det), pd.DataFrame(lvl), missing


def stage_assemble() -> None:
    for set_name in SETS:
        D, L, missing = load_parts(set_name)
        (DET / f"{set_name}_missing_scenarios.json").write_text(json.dumps(missing))
        if missing:
            print(f"[{set_name}] NOT RUN scenarios: {len(missing)}")
        if D.empty:
            continue
        D.to_csv(DET / f"{set_name}_detection_perwindow.csv", index=False)
        L.to_csv(DET / f"{set_name}_levelrank_perwindow.csv", index=False)
        T = D[D.channel == "target"]
        agg = scr.aggregate_counts(T, ["key", "family", "group", "method"])
        auc = L[L.channel == "target"].groupby(["key", "method"], as_index=False)[["auroc_level", "auprc_level"]].mean()
        agg = agg.merge(auc, on=["key", "method"], how="left")
        lat = T[T.method == T.method.iloc[0]].groupby("key", as_index=False)[["avail_latency_sum", "n_true_events"]].sum()
        lat["mean_avail_latency_samples"] = lat.avail_latency_sum / lat.n_true_events.replace(0, np.nan)
        agg = agg.merge(lat[["key", "mean_avail_latency_samples"]], on="key", how="left")
        agg["label"] = "RETRO-WINDOW"
        agg.to_csv(DET / f"{set_name}_detection.csv", index=False)
        aggc = scr.aggregate_counts(T, ["key", "family", "group", "method", "client"])
        aucc = L[L.channel == "target"].groupby(["key", "method", "client"], as_index=False)[["auroc_level", "auprc_level"]].mean()
        aggc.merge(aucc, on=["key", "method", "client"], how="left").to_csv(DET / f"{set_name}_detection_by_client.csv", index=False)
        scr.aggregate_counts(T, ["key", "method", "client", "window"]).to_csv(
            DET / f"{set_name}_detection_by_placement.csv", index=False)
        vol = D[D.channel == "voltage"]
        if len(vol):
            vol.groupby(["key", "method", "client"], as_index=False)[
                ["n_flag_total", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin"]].sum().to_csv(
                DET / f"{set_name}_voltage_only_effect.csv", index=False)
        print(f"[{set_name}] rows {len(D)} scenarios {D.scenario_id.nunique()} methods {D.method.nunique()}")


# -------------------------------------------------------------------------------------------------- parity
class Engine29Lite:
    """Glue only: the C29 verbatim namespace + the C29 native Net1 pre-update checkpoints, run without writing to C29."""

    def __init__(self, threads: int = _THREADS):
        import torch
        self.ns = nl29.load_native(run_root=C29, threads=threads)
        scratch = C30 / "detection" / "_scratch29"
        scratch.mkdir(parents=True, exist_ok=True)
        self.cfg = nl29.make_config(self.ns, C29, results_dir=scratch, seed=CKPT_SEED)
        self.model = self.ns._build_forecast_model(self.cfg)
        self.active = self.ns.get_active_methods(self.cfg)
        scr.make_safe_huber(self.ns)             # the same namespace-level guard C29 used (native crashes otherwise)
        d = nl29.results_dir_for(C29, CKPT_MODE, CKPT_SEED)
        ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)
        self.sd = {}
        for r in ck["index"]:
            if r["net"] == "raw" and r["kind"] == "pre_update_used_for_prediction":
                self.sd[(int(r["client"]) - 1, int(r["win_start"]))] = ck["states"][r["hash"]]
        assert len(self.sd) == 75

    def detect(self, c0: int, w: int, win: np.ndarray, vwin: np.ndarray):
        ns, cfg = self.ns, self.cfg
        pre_err, _, _ = ns.lstm_window_predict_and_metrics(win, self.sd[(c0, (w - 1) * WIN)], cfg, eval_target=win,
                                                           reusable_model=self.model)
        det_map, _, _ = ns.detect_enabled_methods(win, pre_err, cfg, None, rm_state_thresh=cfg.rm_init_thresh,
                                                  aci_state_alpha=cfg.aci_base_alpha, volt_win=vwin)
        return det_map


def stage_parity(shard: Optional[Tuple[int, int]] = None) -> None:
    """(a) bit-for-bit replay of the UNCHANGED detectors: C29 namespace vs the saved V2 per-window arrays on the SAME windows
    (clean windows + every DEV/TEST overlay window); (b) V2 recomputed counts vs the SAVED C29 per-window counts."""
    e29 = Engine29Lite()
    clean = load_clean_replay()
    methods = [str(m) for m in clean["methods"]]
    rows = []
    # clean windows
    for c in range(3):
        for w in range(1, NW + 1):
            dm = e29.detect(c, w, _f64(nl_clean_signal(c)[(w - 1) * WIN:w * WIN]),
                            _f64(nl_clean_voltage(c)[(w - 1) * WIN:w * WIN]))
            for m in UNCHANGED + MODIFIED:
                i = methods.index(m)
                rows.append(_parity_row("clean", f"clean_c{c + 1}", c + 1, w, m, dm[m], clean["level"][c, w - 1, i],
                                        clean["score"][c, w - 1, i], clean["thr"][c, w - 1, i]))
    for sid in scenario_ids():
        key, set_name, c1 = syn.parse_scenario_id(sid)
        ov = syn.load_overlay(C29, sid)
        z = np.load(DET / "per_window" / f"{sid}.npz")
        for k, w in enumerate(z["windows"]):
            lo = (int(w) - 1) * WIN
            dm = e29.detect(c1 - 1, int(w), _f64(ov["target"][lo:lo + WIN]),
                            _f64(ov["voltage"][lo:lo + WIN]))
            for m in UNCHANGED + MODIFIED:
                i = methods.index(m)
                rows.append(_parity_row(set_name, sid, c1, int(w), m, dm[m], z["level"][k, i], z["score"][k, i], z["thr"][k, i]))
        if (len(rows) // 8) % 40 == 0:
            print(f"parity {sid} rows {len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    df["label"] = df.method.map(lambda m: "UNCHANGED" if m in UNCHANGED else "MODIFIED")
    df.to_csv(DET / "parity_replay_windows.csv", index=False)
    summ = df.groupby(["method", "label"], as_index=False).agg(
        windows=("flags_equal", "size"), flags_bit_identical=("flags_equal", "sum"), level_bit_identical=("level_equal", "sum"),
        thr_bit_identical=("thr_equal", "sum"), score_bit_identical=("score_equal", "sum"),
        max_abs_level_diff=("max_abs_level_diff", "max"), mean_flag_hamming=("flag_hamming", "mean"),
        max_flag_hamming=("flag_hamming", "max"))
    summ.to_csv(DET / "parity_replay_summary.csv", index=False)
    print(summ.to_string())
    # (b) saved C29 per-window counts vs V2 recomputed counts, same (scenario, window, method)
    cmp_rows = []
    for set_name in SETS:
        c29 = pd.read_csv(C29 / "sensor_fault_results" / f"{set_name}_detection_perwindow.csv")
        v2, _, _ = load_parts(set_name)
        cols = ["tp", "fp", "fn", "tn", "n_flag_total", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin",
                "n_true_events", "n_events_hit", "n_pred_events"]
        mg = v2.merge(c29[["scenario_id", "window", "method"] + cols], on=["scenario_id", "window", "method"],
                      suffixes=("_v2", "_c29"))
        for m, g in mg.groupby("method"):
            eq = np.all([g[c + "_v2"].to_numpy() == g[c + "_c29"].to_numpy() for c in cols], axis=0)
            cmp_rows.append({"set": set_name, "method": m, "label": registry_label(m), "windows_compared": len(g),
                             "all_count_columns_equal": int(eq.sum()), "n_flag_total_equal": int((g.n_flag_total_v2 == g.n_flag_total_c29).sum())})
    pd.DataFrame(cmp_rows).to_csv(DET / "parity_vs_saved_c29_counts.csv", index=False)
    print(pd.DataFrame(cmp_rows).to_string())


def _f64(a: np.ndarray) -> np.ndarray:
    """C29 loop input: finite float64 copy (the C29 namespace has no _sanitize_1d)."""
    a = np.asarray(a, dtype=np.float64).copy()
    assert np.all(np.isfinite(a))
    return a


_CLEAN_REF: Dict[str, np.ndarray] = {}


def nl_clean_signal(c: int) -> np.ndarray:
    if not _CLEAN_REF:
        r = syn.load_clean_reference(C29)
        _CLEAN_REF["s"], _CLEAN_REF["v"] = r["signals"], r["voltages"]
    return _CLEAN_REF["s"][c]


def nl_clean_voltage(c: int) -> np.ndarray:
    nl_clean_signal(0)
    return _CLEAN_REF["v"][c]


def _parity_row(kind, sid, client, w, m, old, lvl2, sc2, thr2) -> Dict[str, Any]:
    lvl1, sc1, thr1 = np.asarray(old[0]), np.asarray(old[1]), float(old[2])
    f1, f2 = sc1 > 0, sc2 > 0
    return {"kind": kind, "scenario_id": sid, "client": client, "window": w, "method": m,
            "flags_equal": bool(np.array_equal(f1, f2)), "flag_hamming": int((f1 != f2).sum()),
            "level_equal": bool(np.array_equal(lvl1, lvl2)), "score_equal": bool(np.array_equal(sc1, sc2)),
            "thr_equal": bool(thr1 == float(thr2)), "max_abs_level_diff": float(np.max(np.abs(lvl1 - lvl2))),
            "n_flag_c29": int(f1.sum()), "n_flag_v2": int(f2.sum())}


# -------------------------------------------------------------------------------------------------- old/new
def old_vs_new(set_name: str) -> pd.DataFrame:
    """Side-by-side per (family, method): C29 saved result vs V2 result, with the registry label. Never unlabeled."""
    v2 = pd.read_csv(DET / f"{set_name}_detection.csv")
    c29 = pd.read_csv(C29 / "sensor_fault_results" / ("dev_screen.csv" if set_name == "dev" else "test_detection.csv"))
    cols = ["point_precision", "point_recall", "point_f1", "fpr_untouched", "fpr_untouched_clean_twin", "event_recall",
            "event_precision", "event_f1", "event_recall_clean_twin", "event_lift", "point_recall_clean_twin",
            "point_recall_lift", "mean_delay_s", "auroc_level", "auprc_level", "n_flag_total", "n_eff"]
    a = c29[["key", "family", "method"] + cols].rename(columns={c: c + "_c29" for c in cols})
    b = v2[["key", "family", "method"] + cols].rename(columns={c: c + "_v2" for c in cols})
    mg = a.merge(b, on=["key", "family", "method"], how="outer")
    reg = registry().set_index("method")["implementation_label"].to_dict()
    mg["label"] = mg.method.map(lambda m: reg.get(m, "NEW"))
    for c in ["point_f1", "event_f1", "event_lift", "point_recall_lift", "fpr_untouched", "point_recall"]:
        mg[c + "_delta_v2_minus_c29"] = mg[c + "_v2"] - mg[c + "_c29"]
    mg["set"] = set_name
    mg["comparable"] = mg.label.eq("UNCHANGED")
    mg.to_csv(DET / f"old_vs_new_{set_name}.csv", index=False)
    return mg


def stage_oldnew() -> None:
    for s in SETS:
        mg = old_vs_new(s)
        u = mg[mg.label == "UNCHANGED"]
        print(s, "UNCHANGED max |delta point_f1|", float(u.point_f1_delta_v2_minus_c29.abs().max()),
              "max |delta event_f1|", float(u.event_f1_delta_v2_minus_c29.abs().max()))


# ---------------------------------------------------------------------------------------------- sensitivity
SENS_RUNS = [(m, sd) for m in nl30.MODES for sd in nl30.SEEDS]


def compute_clean(eng: Engine30) -> Dict[str, np.ndarray]:
    M = len(eng.methods)
    out = {"level": np.zeros((3, NW, M, WIN)), "score": np.zeros((3, NW, M, WIN)), "thr": np.zeros((3, NW, M)),
           "pre_err": np.zeros((3, NW, WIN)), "pre_pred": np.zeros((3, NW, WIN))}
    for c in range(3):
        for w in range(1, NW + 1):
            o = eng.step(c, w, eng.raw[w - 1, c], eng.volt[w - 1, c])
            for k in out:
                out[k][c, w - 1] = o[k]
    return out


def stage_sens(mode: str, seed: int, force: bool = False) -> None:
    """LSTM-source sensitivity: same overlays, Net1 pre-update checkpoint of another (mode, seed) native V2 run (cfg.seed = seed).
    Written to detection/sensitivity/; the primary tables (local_only seed 42, as C29) are not touched."""
    out = DET / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{mode}_seed{seed}_detection_by_family.csv"
    if f.exists() and not force:
        return
    eng = Engine30(mode=mode, seed=seed)
    clean = compute_clean(eng)
    rows = []
    for sid in scenario_ids():
        res = run_scenario(eng, sid, clean, save=False)
        rows += res["det"]
    D = pd.DataFrame(rows)
    T = D[D.channel == "target"]
    parts = []
    for s_ in SETS:
        a = scr.aggregate_counts(T[T.set == s_], ["key", "family", "method"])
        a.insert(0, "set", s_)
        parts.append(a)
    g = pd.concat(parts)
    g.insert(0, "seed", seed)
    g.insert(0, "mode", mode)
    score = clean["score"]
    shim = types.SimpleNamespace(
        active=eng.methods,
        clean_cache={(c, w): {"det_map": {m: (None, score[c, w - 1, i], None) for i, m in enumerate(eng.methods)}}
                     for c in range(3) for w in range(1, NW + 1)})
    kn = scr.knee_control(shim, out / f"{mode}_seed{seed}_knee.csv")      # C29 definition, per client
    kn["mode"], kn["seed"] = mode, seed
    kn["natural_flags_per_1000_all"] = [1000.0 * float((score[r.client - 1, :, eng.methods.index(r.method)] > 0).mean()) for r in kn.itertuples()]
    kn[["mode", "seed", "client", "method", "ratio_w21_25_over_w2_20", "natural_flags_per_1000_all"]].to_csv(out / f"{mode}_seed{seed}_knee.csv", index=False)
    g.to_csv(f, index=False)
    print("sensitivity", mode, seed, "rows", len(g))


# ----------------------------------------------------------------------------------------------------- figures
SHORT = {"Median / MAD": "Median/MAD", "AR": "AR", "Quantile Thresholding": "Quantile", "NMS": "NMS",
         "Robust Dyn-Dur": "Dyn-Dur", "Adaptive Trend-Deriv-Var": "TDV", "Isolation Forest": "IsoForest",
         "Local-Vol Corridor Consensus": "Consensus"}
METHOD_ORDER = list(SHORT)
# reference categorical slots 1-8 (dataviz palette.md, light surface), fixed per method, never re-ordered
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
TARGET_FAMILIES = ["spike_a3", "spike_a8", "dropout_0", "stuck_60", "stuck_300", "missing_30", "missing_120", "noise_sd1",
                   "noise_sd2", "step_p5", "offset_p2", "drift_p4", "osc_a2p20", "replay_l2w"]
FIG_DIR = C30 / "figures" / "detection"
FIG_DATA = C30 / "figure_data" / "detection"


def mpl_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "regular", "axes.grid": False, "svg.fonttype": "none"})
    return plt


def save_fig(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")


def _cmaps():
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    seq2 = LinearSegmentedColormap.from_list("seq_orange", ["#fde6d8", "#f6b48f", "#eb6834", "#b8431a", "#7a2d0f"])
    div = LinearSegmentedColormap.from_list("div_red_blue", ["#e34948", "#f2a9a8", "#f0efec", "#9ec5f4", "#2a78d6"])
    return seq, seq2, div


def _annotate(ax, M: np.ndarray, norm, cmap, fmt="{:.2f}") -> None:
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=MUTED)
                continue
            r, g, b, _ = cmap(norm(v))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, color="#ffffff" if lum < 0.5 else INK)


def fig_heatmaps(set_name: str = "test") -> None:
    from matplotlib.colors import Normalize, TwoSlopeNorm
    plt = mpl_style()
    T = pd.read_csv(DET / f"{set_name}_detection.csv")
    T = T[T.key.isin(TARGET_FAMILIES)]
    panels = [("event_lift", "Event-recall lift over clean twin (pooled, clients 1+3)", "div", "{:+.2f}"),
              ("point_f1", "Point F1 (EFFECTIVE rows)", "seq", "{:.2f}"),
              ("fpr_untouched", "FPR on unchanged rows", "seq2", "{:.2f}")]
    seq, seq2, div = _cmaps()
    reg = {m: registry_label(m) for m in METHOD_ORDER}
    xl = [f"{SHORT[m]}\n({reg[m][:4]}.)" for m in METHOD_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharey=True)
    data_rows = []
    for ax, (col, title, kind, fmt) in zip(axes, panels):
        P = T.pivot(index="key", columns="method", values=col).reindex(index=TARGET_FAMILIES, columns=METHOD_ORDER)
        M = P.to_numpy(dtype=float)
        if kind == "div":
            norm, cmap = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0), div
        elif kind == "seq":
            norm, cmap = Normalize(vmin=0.0, vmax=1.0), seq
        else:
            norm, cmap = Normalize(vmin=0.0, vmax=max(0.5, float(np.nanmax(M)))), seq2
        ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        _annotate(ax, M, norm, cmap, fmt)
        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels(xl, fontsize=7.5)
        ax.set_yticks(range(len(TARGET_FAMILIES)))
        ax.set_yticklabels(TARGET_FAMILIES, fontsize=8)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        for fam in TARGET_FAMILIES:
            for m in METHOD_ORDER:
                data_rows.append({"metric": col, "family": fam, "method": m, "value": P.loc[fam, m]})
    fig.suptitle(f"Final V2 detectors on Change 29 synthetic faults ({set_name.upper()} placements, 10 per family) - RETRO-WINDOW, "
                 "Net1 pre-update LSTM errors (local_only, seed 42). Voltage-only controls: no target truth (see report).",
                 x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, FIG_DIR, f"heatmap_method_by_family_{set_name}")
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data_rows).to_csv(FIG_DATA / f"heatmap_method_by_family_{set_name}.csv", index=False)
    plt.close(fig)


def fig_fpr_lift(metric: str = "event_lift", set_name: str = "test") -> None:
    plt = mpl_style()
    from matplotlib.lines import Line2D
    T = pd.read_csv(DET / f"{set_name}_detection.csv")
    fams = [f for f in TARGET_FAMILIES]
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 11), sharex=True, sharey=True)
    rows = []
    for ax, fam in zip(axes.ravel(), fams + [None, None]):
        if fam is None:
            ax.axis("off")
            continue
        g = T[T.key == fam]
        for i, m in enumerate(METHOD_ORDER):
            r = g[g.method == m]
            if r.empty:
                continue
            x, y = float(r.fpr_untouched.iloc[0]), float(r[metric].iloc[0])
            ax.scatter([x], [y], s=60 if MARKERS[i] != "*" else 110, marker=MARKERS[i], color=SERIES[i], edgecolor=SURF,
                       linewidth=1.2, zorder=3)
            rows.append({"family": fam, "method": m, "fpr_untouched": x, metric: y})
        ax.axhline(0, color="#c3c2b7", lw=0.8, zorder=1)
        ax.axhline(0.07, color=MUTED, lw=0.6, ls=":", zorder=1)
        ax.set_title(fam, loc="left", fontsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[3, 0].set_xlabel("FPR on unchanged rows")
    for r in range(4):
        axes[r, 0].set_ylabel(("event" if metric == "event_lift" else "point") + "-recall lift")
    handles = [Line2D([0], [0], marker=MARKERS[i], color="w", markerfacecolor=SERIES[i], markeredgecolor=SURF, markersize=9 if MARKERS[i] != "*" else 13,
                      label=f"{SHORT[m]} ({registry_label(m)})") for i, m in enumerate(METHOD_ORDER)]
    fig.legend(handles=handles, loc="lower right", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.98, 0.04))
    fig.suptitle(f"FPR vs {'event' if metric == 'event_lift' else 'point'}-recall lift per family ({set_name.upper()}, pooled clients 1+3, RETRO-WINDOW). "
                 "Up-left is better; dotted line = 0.07 lift (the 'not detected' bar).", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, FIG_DIR, f"fpr_vs_{metric}_{set_name}")
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FIG_DATA / f"fpr_vs_{metric}_{set_name}.csv", index=False)
    plt.close(fig)


def fig_natural() -> None:
    """Natural staircase (client 1) and the client-2 end-of-discharge knee with V2 Consensus flags + flag-rate per window."""
    plt = mpl_style()
    clean = load_clean_replay()
    ms = [str(m) for m in clean["methods"]]
    ci = ms.index("Local-Vol Corridor Consensus")
    qi = ms.index("Quantile Thresholding")
    z = np.load(nl30.results_dir_for(C30, CKPT_MODE, CKPT_SEED) / "windows.npz")
    raw = z["raw"]                                              # (25, 3, 600)
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.9], hspace=0.5, wspace=0.18)
    data = []
    # (a) client 1 natural window 10 ; (b) client 2 windows 21-25 stitched
    ax = fig.add_subplot(gs[0, 0])
    w, c = 10, 0
    x = np.arange(600)
    ax.plot(x, raw[w - 1, c], color=INK2, lw=1.1, drawstyle="steps-post", label="level (raw)")
    fl = clean["score"][c, w - 1, ci] > 0
    ax.scatter(x[fl], raw[w - 1, c][fl], s=14, color=SERIES[7], zorder=3, label=f"Consensus flag ({int(fl.sum())}/600)")
    fq = clean["score"][c, w - 1, qi] > 0
    ax.scatter(x[fq], raw[w - 1, c][fq] + 0.35, s=14, marker="v", color=SERIES[0], zorder=3, label=f"Quantile flag ({int(fq.sum())})")
    ax.set_title("(a) client 1, window 10 - natural staircase, NO injection", loc="left")
    ax.set_xlabel("row in window"); ax.set_ylabel("level")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    data += [{"panel": "a", "row": int(i), "level": float(raw[w - 1, c][i]), "consensus_flag": bool(fl[i]), "quantile_flag": bool(fq[i])} for i in x]
    ax = fig.add_subplot(gs[0, 1])
    w, c = 22, 1
    ax.plot(x, raw[w - 1, c], color=INK2, lw=1.1, drawstyle="steps-post", label="level (raw)")
    fl = clean["score"][c, w - 1, ci] > 0
    ax.scatter(x[fl], raw[w - 1, c][fl], s=14, color=SERIES[7], zorder=3, label=f"Consensus flag ({int(fl.sum())}/600)")
    ax.set_title("(b) client 2, window 22 - discharge region before the collapse, NO injection", loc="left")
    ax.set_xlabel("row in window"); ax.set_ylabel("level")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    # (c) knee: stitched windows 21-25 client 2
    ax = fig.add_subplot(gs[1, :])
    lo = 20 * WIN
    xs = np.arange(5 * WIN) + lo
    sig = np.concatenate([raw[k, 1] for k in range(20, 25)])
    ax.plot(xs, sig, color=INK2, lw=1.0, drawstyle="steps-post", label="level (raw), client 2 windows 21-25")
    fl = np.concatenate([clean["score"][1, k, ci] > 0 for k in range(20, 25)])
    ax.scatter(xs[fl], sig[fl], s=9, color=SERIES[7], zorder=3, label=f"Consensus flags ({int(fl.sum())}/{fl.size} rows)")
    fq = np.concatenate([clean["score"][1, k, qi] > 0 for k in range(20, 25)])
    ax.scatter(xs[fq], sig[fq] + 1.2, s=9, marker="v", color=SERIES[0], zorder=3, label=f"Quantile flags ({int(fq.sum())})")
    ax.axvspan(14851, 15000, color="#eda100", alpha=0.18, lw=0, label="collapse tail (row >= 14851, target <= 10)")
    for k in range(21, 26):
        ax.axvline((k - 1) * WIN, color=GRID, lw=0.7)
    ax.set_title("(c) client 2 end-of-discharge knee (windows 21-25), V2 flags, NO injection", loc="left")
    ax.set_xlabel("row in stitched series"); ax.set_ylabel("level")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    data += [{"panel": "c", "row": int(i), "level": float(v), "consensus_flag": bool(f), "quantile_flag": bool(q)}
             for i, v, f, q in zip(xs, sig, fl, fq)]
    # (d) flag rate per window, per client, Consensus and Quantile
    for k, (mi, nm) in enumerate([(ci, "Consensus"), (qi, "Quantile")]):
        ax = fig.add_subplot(gs[2, k])
        for c, col in enumerate(["#2a78d6", "#eb6834", "#1baf7a"]):
            rate = (clean["score"][c, :, mi] > 0).mean(axis=1)
            ax.plot(np.arange(1, NW + 1), rate, color=col, lw=1.6, marker="o", ms=3.5, label=f"client {c + 1}")
            data += [{"panel": f"d_{nm}", "client": c + 1, "window": int(w), "flag_rate": float(r)} for w, r in zip(range(1, NW + 1), rate)]
        ax.axvspan(20.5, 25.5, color="#eda100", alpha=0.12, lw=0)
        ax.set_title(f"(d) {nm}: flag rate per window, clean data", loc="left")
        ax.set_xlabel("window (1 = warm-up with untrained Net1)"); ax.set_ylabel("flagged rows / 600")
        ax.set_ylim(bottom=0)
        ax.grid(True, color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8)
    for a in fig.axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Final V2 on natural (un-injected) data: staircase and the client-2 discharge knee - RETRO-WINDOW", x=0.01, ha="left",
                 fontsize=10.5, color=INK2, y=0.96)
    save_fig(fig, FIG_DIR, "natural_staircase_and_knee")
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(FIG_DATA / "natural_staircase_and_knee.csv", index=False)
    plt.close(fig)


def stage_figures() -> None:
    fig_heatmaps("test")
    fig_heatmaps("dev")
    fig_fpr_lift("event_lift", "test")
    fig_fpr_lift("point_recall_lift", "test")
    fig_natural()
    print("figures ->", FIG_DIR)


# ------------------------------------------------------------------------------------------------------ report 07
def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}", index: bool = True) -> str:
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        cells = []
        for v in r.tolist():
            if isinstance(v, (float, np.floating)):
                cells.append("n/a" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def matrix(df: pd.DataFrame, col: str, fam=TARGET_FAMILIES, fmt: str = "{:.2f}") -> str:
    P = df.pivot(index="key", columns="method", values=col).reindex(index=fam, columns=METHOD_ORDER)
    P.columns = [SHORT[m] for m in P.columns]
    P.index.name = "family"
    return md_table(P, fmt)


def _spread(set_name: str) -> pd.DataFrame:
    pl = pd.read_csv(DET / f"{set_name}_detection_by_placement.csv")
    g = pl.groupby(["key", "method"]).agg(point_f1_mean=("point_f1", "mean"), point_f1_sd=("point_f1", "std"),
                                          point_f1_min=("point_f1", "min"), point_f1_max=("point_f1", "max"),
                                          event_recall_min=("event_recall", "min"), event_recall_max=("event_recall", "max"),
                                          n_placements=("window", "size")).reset_index()
    g.to_csv(DET / f"{set_name}_placement_spread.csv", index=False)
    return g


def _best_table(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in TARGET_FAMILIES:
        g = T[T.key == k].copy()
        g["m"] = g.method.map(SHORT)
        a = g.sort_values(["event_lift", "point_f1", "m"], ascending=[False, False, True]).iloc[0]
        ties = g[np.isclose(g.event_lift, a.event_lift)].m.tolist()
        b = g.sort_values(["point_f1", "event_lift", "m"], ascending=[False, False, True]).iloc[0]
        r = {"family": k, "best event-lift": f"{a.m} {a.event_lift:+.2f}" + (f" (tie: {len(ties)} methods)" if len(ties) > 1 else ""),
             "  its FPR / pF1": f"{a.fpr_untouched:.2f} / {a.point_f1:.2f}", "best point-F1": f"{b.m} {b.point_f1:.2f}",
             "  its FPR / ev-lift": f"{b.fpr_untouched:.2f} / {b.event_lift:+.2f}"}
        for m in ["Local-Vol Corridor Consensus", "Quantile Thresholding", "NMS", "Robust Dyn-Dur"]:
            x = g[g.method == m].iloc[0]
            r[SHORT[m] + " (ev-lift / pF1 / FPR)"] = f"{x.event_lift:+.2f} / {x.point_f1:.2f} / {x.fpr_untouched:.2f}"
        rows.append(r)
    return pd.DataFrame(rows).set_index("family")


def _sens_summary() -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    fs = sorted((DET / "sensitivity").glob("*_detection_by_family.csv"))
    parts = [pd.read_csv(f) for f in fs]
    S = pd.concat(parts)
    S = S[(S.set == "test") & S.key.isin(TARGET_FAMILIES)]
    rng = S.groupby(["key", "method"]).agg(ev_min=("event_lift", "min"), ev_max=("event_lift", "max"),
                                           pf_min=("point_f1", "min"), pf_max=("point_f1", "max"),
                                           n_runs=("mode", "size")).reset_index()
    rng["ev_range"] = rng.ev_max - rng.ev_min
    rng["pf_range"] = rng.pf_max - rng.pf_min
    per_m = rng.groupby("method").agg(max_event_lift_range=("ev_range", "max"), max_point_f1_range=("pf_range", "max"),
                                      runs=("n_runs", "max")).reset_index()
    per_m["label"] = per_m.method.map(registry_label)
    per_m["method"] = per_m.method.map(SHORT)
    per_m = per_m.set_index("method").reindex([SHORT[m] for m in METHOD_ORDER])
    rng.to_csv(DET / "sensitivity_ranges_test.csv", index=False)
    return per_m, rng, len(fs)


def stage_report07() -> None:
    ver = pd.read_csv(DET / "overlay_verification_by_family.csv")
    vs = json.loads((DET / "overlay_verification_summary.json").read_text())
    ceq = json.loads((DET / "clean_equivalence_v2_summary.json").read_text())
    T = pd.read_csv(DET / "test_detection.csv")
    Dv = pd.read_csv(DET / "dev_detection.csv")
    nat = pd.read_csv(DET / "natural_fp_v2.csv")
    knee = pd.read_csv(DET / "knee_control_v2.csv")
    tail = pd.read_csv(DET / "knee_control_v2_tail_rows.csv")
    par = pd.read_csv(DET / "parity_replay_summary.csv")
    parc = pd.read_csv(DET / "parity_vs_saved_c29_counts.csv")
    vt = pd.read_csv(DET / "test_voltage_only_effect.csv")
    vd = pd.read_csv(DET / "dev_voltage_only_effect.csv")
    v29 = pd.read_csv(C29 / "sensor_fault_results" / "test_voltage_only_effect.csv")
    spread = _spread("test")
    _spread("dev")
    best = _best_table(T)
    sens_m, sens_rng, n_sens = _sens_summary()
    ovn = pd.read_csv(DET / "old_vs_new_test.csv")
    ovd = pd.read_csv(DET / "old_vs_new_dev.csv")

    # undetected families
    mx = T[T.key.isin(TARGET_FAMILIES)].groupby("key").agg(max_event_lift=("event_lift", "max"), max_point_recall_lift=("point_recall_lift", "max"))
    undet_event = [k for k in TARGET_FAMILIES if mx.loc[k, "max_event_lift"] <= 0.07]
    undet_point = [k for k in TARGET_FAMILIES if mx.loc[k, "max_point_recall_lift"] <= 0.07]
    undet_both = [k for k in TARGET_FAMILIES if k in undet_event and k in undet_point]
    # table of max lifts with who
    mxr = []
    for k in TARGET_FAMILIES:
        g = T[T.key == k]
        a = g.loc[g.event_lift.idxmax()]
        b = g.loc[g.point_recall_lift.idxmax()]
        mxr.append({"family": k, "max event-lift (method, FPR)": f"{a.event_lift:+.2f} ({SHORT[a.method]}, {a.fpr_untouched:.2f})",
                    "max point-recall-lift (method, FPR)": f"{b.point_recall_lift:+.3f} ({SHORT[b.method]}, {b.fpr_untouched:.2f})",
                    "no method <= 0.07 (event / point / both)": f"{'Y' if k in undet_event else '-'} / {'Y' if k in undet_point else '-'} / {'Y' if k in undet_both else '-'}"})
    # natural FP table
    nf = nat[(nat.client == 0)].pivot(index="method", columns="scope", values="flags_per_1000_rows").reindex(METHOD_ORDER)
    nf.index = [SHORT[m] for m in nf.index]
    nf.index.name = "method"
    nfc = nat[(nat.scope == "oos_w2_25") & (nat.client > 0)].pivot(index="method", columns="client", values="flags_per_1000_rows").reindex(METHOD_ORDER)
    nfc.index = [SHORT[m] for m in nfc.index]
    nfc.columns = [f"client {c} (w2-25)" for c in nfc.columns]
    nfc.index.name = "method"
    k2 = knee[knee.client == 2].set_index("method").reindex(METHOD_ORDER)
    kt = tail.set_index("method").reindex(METHOD_ORDER)
    kn = pd.DataFrame({"flag rate w2-20": k2.flag_rate_w2_20.values, "flag rate w21-25": k2.flag_rate_w21_25.values,
                       "ratio w21-25 / w2-20 (C29 definition)": k2.ratio_w21_25_over_w2_20.values,
                       "tail rows >= 14851 rate": kt.rate_tail_ge14851.values,
                       "tail ratio vs w2-20 rows": kt.ratio_tail_over_w2_20.values}, index=[SHORT[m] for m in METHOD_ORDER])
    kn.index.name = "method (client 2)"
    kn_other = knee.pivot(index="method", columns="client", values="ratio_w21_25_over_w2_20").reindex(METHOD_ORDER)
    kn_other.index = [SHORT[m] for m in kn_other.index]
    kn_other.columns = [f"client {c}" for c in kn_other.columns]
    kn_other.index.name = "ratio w21-25 / w2-20"
    volt = pd.concat([vd.assign(set="dev"), vt.assign(set="test")]).groupby(["set", "key", "method"], as_index=False).flag_changed_vs_clean_twin.sum()
    volt = volt.pivot_table(index=["set", "key"], columns="method", values="flag_changed_vs_clean_twin", aggfunc="sum").reindex(columns=METHOD_ORDER)
    volt.columns = [SHORT[m] for m in volt.columns]
    v29t = v29.groupby(["key", "method"]).flag_changed_vs_clean_twin.sum().unstack()
    v29t = v29t.loc[:, v29t.sum() > 0]
    # parity table
    par_t = par.copy()
    par_t["method"] = par_t.method.map(SHORT)
    par_t = par_t[["method", "label", "windows", "flags_bit_identical", "level_bit_identical", "thr_bit_identical", "max_abs_level_diff",
                   "max_flag_hamming"]].set_index("method")
    parc_t = parc.assign(method=parc.method.map(SHORT)).set_index(["set", "method"])[["label", "windows_compared", "all_count_columns_equal"]]
    # old vs new side-by-side (long: only the metrics, per family x method, labelled)
    def oldnew_tab(o: pd.DataFrame, meth: List[str], cols=("event_lift", "point_f1", "fpr_untouched")) -> str:
        rows = []
        for k in TARGET_FAMILIES:
            r = {"family": k}
            for m in meth:
                x = o[(o.key == k) & (o.method == m)].iloc[0]
                r[f"{SHORT[m]} C29 -> V2 [{x.label}]"] = " / ".join(
                    f"{x[c + '_c29']:+.2f}->{x[c + '_v2']:+.2f}" if c == "event_lift" else f"{x[c + '_c29']:.2f}->{x[c + '_v2']:.2f}" for c in cols)
            rows.append(r)
        return md_table(pd.DataFrame(rows).set_index("family"))

    removed = registry()
    removed = removed[(removed.enabled_c29) & (~removed.enabled_v2)].method.tolist()
    c29_best_tbl = []
    for k in TARGET_FAMILIES:
        g = ovn[ovn.key == k].dropna(subset=["event_lift_c29"])
        a = g.sort_values(["event_lift_c29", "point_f1_c29"], ascending=[False, False]).iloc[0]
        b = g.sort_values("point_f1_c29", ascending=False).iloc[0]
        g2 = g.dropna(subset=["event_lift_v2"])
        a2 = g2.sort_values(["event_lift_v2", "point_f1_v2"], ascending=[False, False]).iloc[0]
        b2 = g2.sort_values("point_f1_v2", ascending=False).iloc[0]
        c29_best_tbl.append({"family": k, "C29 best event-lift (13)": f"{a.method} {a.event_lift_c29:+.2f} [{a.label}]",
                             "V2 best event-lift (8)": f"{SHORT[a2.method]} {a2.event_lift_v2:+.2f} [{a2.label}]",
                             "C29 best point-F1": f"{b.method} {b.point_f1_c29:.2f} [{b.label}]",
                             "V2 best point-F1": f"{SHORT[b2.method]} {b2.point_f1_v2:.2f} [{b2.label}]"})
    uchg = ovn[ovn.label == "UNCHANGED"]
    lat = T.groupby("key").mean_avail_latency_samples.first().reindex(TARGET_FAMILIES)
    lat_t = pd.DataFrame({"mean availability latency (samples)": lat.values,
                          "mean first-flag delay, Consensus (s)": T[T.method == "Local-Vol Corridor Consensus"].set_index("key").mean_delay_s.reindex(TARGET_FAMILIES).values,
                          "mean first-flag delay, Quantile (s)": T[T.method == "Quantile Thresholding"].set_index("key").mean_delay_s.reindex(TARGET_FAMILIES).values},
                         index=TARGET_FAMILIES)
    lat_t.index.name = "family"
    vtab = ver.copy()
    vtab["effective/nominal"] = vtab.effective_over_nominal
    eq_fams = vtab[~vtab.effective_lt_nominal].key.tolist()
    vtab = vtab[vtab.effective_lt_nominal][["key", "channel", "placements", "n_effective", "n_nominal", "effective/nominal",
                                            "placements_zero_effective"]].set_index("key")
    vtab.index.name = "family"
    ovall = pd.read_csv(DET / "overlay_verification.csv")
    zero_by_set = {}
    for _, r in ovall.iterrows():
        z = sum(1 for x in str(r.per_window_effective).split("/") if x == "0")
        if z:
            zero_by_set[(r["key"], r["set"])] = zero_by_set.get((r["key"], r["set"]), 0) + z

    L: List[str] = []
    A = L.append
    A("# 07 - Final V2 detector comparison on the Change 29 synthetic faults (DRAFT for review)\n")
    A("Run `c30-r1-20261124`, work package A4 (detection). **Label for every number below: RETRO-WINDOW** "
      "(V2 detectors use whole-window median/MAD/quantiles, centered rolling windows and an in-sample AR fit; the decisions for a window exist only at its end).\n")
    A("Code: `src/agv_fl_security/detection/detect_bench.py` (metrics imported unchanged from `injection/screen.py`: `window_metrics`, `aggregate_counts`, "
      "`level_rank_metrics`, `knee_control`). Data: `detection/` (per-window rows, aggregated CSVs, per-window level/score/threshold arrays in `detection/per_window/<scenario>.npz`). "
      "Figures: `figures/detection/` (PNG+SVG), data in `figure_data/detection/`.\n")
    A("## 0. Scope, replay choice and deviations from the brief\n")
    A(f"* **Method count.** V2 enables **{len(METHOD_ORDER) - 1} base detectors + Local-Vol Corridor Consensus = {len(METHOD_ORDER)} methods** "
      f"(`ns.get_active_methods`, `source_audit/method_registry.csv`): {', '.join(SHORT[m] for m in METHOD_ORDER)}. The brief said '8 base methods + Consensus' / '9 methods'; "
      "the code and the registry give 8 in total, and all tables here carry exactly these 8.")
    A("* **Replay (mirrors C29 `screen.py`).** For each window the notebook's `lstm_window_predict_and_metrics(win, ckpt, cfg, eval_target=win)` gives the absolute errors "
      "of the V2 Net1 **pre-update** prediction (checkpoint kind `notebook_checkpoint_pre_update`, `net1_raw`, client c, fl_step w of "
      "`native_v2/runs/local_only/seed42/checkpoints.pt`); then the notebook's own `detect_enabled_methods(win, pre_err, cfg, ..., volt_win)` is called. "
      "**C29 used one source only (`CKPT_MODE, CKPT_SEED = local_only, 42`), mirrored here.** The checkpoint was trained on the CLEAN history and is applied to the corrupted window "
      "(a proxy: a real run would train on corrupted history - measured in A5). Sensitivity to this choice over all 9 native V2 runs: section 9.")
    A("* `volt_win` is the voltage window of the scenario passed exactly as the native loop does (`_sanitize_1d` copy); for the two voltage-only control families it is the CORRUPTED voltage and the target window is the clean one.")
    A("* In V2 `detect_enabled_methods` does not read `cal_errs`, `rm_state_thresh`, `aci_state_alpha` (dead arguments; unit test `test_v2_detectors_ignore_dead_state_arguments`), "
      "so windows are independent and the replay needs no carried state (C29 had to replay all 25 windows sequentially).")
    A("* Truth = EFFECTIVE mask (corrupted != clean after rounding/clipping/ffill). TEST = windows {5, 10, 15, 20, 23} x clients {1, 3} = 10 placements per family (pooled counts; per-placement rows are saved). "
      "DEV = windows {3, 8, 13, 18} x clients {1, 3} = 8 placements.")
    A("* 'Lift' = value minus the same detector's value on the CLEAN twin of the same window (natural alarms). Families are called *not detected* when the best of the 8 methods has lift <= 0.07 (C29 criterion).\n")
    A("## 1. Overlay and mask verification (C29 overlays, read-only)\n")
    A(f"* {vs['n_scenarios']} scenarios ({vs['n_dev']} DEV + {vs['n_test']} TEST), {vs['families']} families, clients {vs['clients']}, DEV windows {vs['dev_windows']}, TEST windows {vs['test_windows']}.")
    A(f"* sha256 of every `overlay.npz` recomputed with `syn.overlay_sha256` equals `synthetic_freeze.json` `overlay_sha256`: **{vs['all_sha_equal_freeze']}** (64/64); the `sha256` stored in each `meta.json` equals the freeze: {vs['all_meta_sha_equal_freeze']}; "
      f"`index.csv` sha256 equals `overlay_index_sha256`: {vs['index_sha_ok']}; `synthetic.py` sha256 equals the freeze: {vs['synthetic_py_sha256'] == vs['synthetic_py_sha256_freeze']}.")
    A(f"* Re-generating every overlay from the C29 generator code (`syn.build_overlay` on the clean reference) reproduces the frozen sha256: **{vs['all_rebuilt_from_generator_equal_freeze']}** (64/64).")
    A(f"* EFFECTIVE masks equal `corrupted != clean` exactly in all 64 scenarios ({vs['all_effective_equals_corrupted_ne_clean']}; voltage-only: `voltage != clean_voltage`, target untouched); "
      f"`attack_masks_eval_only/*.npz` equal the masks inside the overlays: {vs['all_mask_files_equal']}; effective is a subset of nominal: {vs['all_effective_subset_of_nominal']}; "
      f"effective rows outside the injected windows: {vs['eff_outside_injected_windows_total']}; clean arrays equal the C29 clean reference ({vs['clean_equals_C29_reference_all']}) and the windows the V2 native loop passed ({vs['clean_equals_V2_native_windows_all']}).\n")
    A("Families where EFFECTIVE < NOMINAL rows (the injection leaves part of the intended rows unchanged on a flat/integer staircase; truth always uses effective rows):\n")
    A(md_table(vtab, "{:.3f}") + "\n")
    A("All other families have effective == nominal: " + ", ".join(eq_fams) + ".\n")
    A(f"Placements with **zero** effective rows (no truth event; they still count for FPR): " + ", ".join(
        f"{d['key']} {d['placements_zero_effective']}/{d['placements']}" for d in vs["families_with_zero_effective_placements"]) +
      ". By set: " + ", ".join(f"{k[0]} {k[1].upper()} {v}" for k, v in sorted(zero_by_set.items())) +
      ". Event metrics of these placements are undefined (they add no true event), so stuck_60/missing_30 pooled event numbers rest on fewer events than placements.\n")
    A("## 2. Clean-window equivalence of the replay (V2 code vs the saved native run)\n")
    A(f"All 3 clients x 25 windows x 8 methods = {ceq['cells']} cells: flags equal {ceq['flags_equal']}, level arrays bit-identical {ceq['level_bit_equal']}, score arrays bit-identical {ceq['score_bit_equal']}, "
      f"thresholds bit-identical {ceq['thr_bit_equal']}; replayed `pre_err` bit-identical to the native `pre_abs_err_net1_raw` of `predictions.npz`: {ceq['pre_err_bit_equal_to_native_pre_abs_err_net1_raw']} "
      f"(torch threads {ceq['threads']}). File: `detection/clean_equivalence_v2.csv`.\n")
    A("## 3. TEST results per family and method (pooled clients 1+3, 10 placements; RETRO-WINDOW)\n")
    for col, title, fmt in [("event_lift", "Event-recall lift over the clean twin", "{:+.2f}"), ("point_recall_lift", "Point-recall lift over the clean twin", "{:+.3f}"),
                            ("point_f1", "Point F1 (EFFECTIVE rows)", "{:.2f}"), ("point_recall", "Coverage = point recall on effective rows", "{:.2f}"),
                            ("fpr_untouched", "FPR on unchanged rows of the injected windows", "{:.2f}"), ("event_f1", "Event F1 (inflated by whole-window events)", "{:.2f}"),
                            ("mean_delay_s", "Mean first-flag delay (s) over hit events (negative = flag within the +-2 tolerance before the first effective row)", "{:+.1f}"),
                            ("auroc_level", "Mean per-window AUROC of the continuous level (diagnostic; levels are not comparable across detectors)", "{:.2f}")]:
        A(f"### {title}\n")
        A(matrix(T, col, fmt=fmt) + "\n")
    A("### Availability latency (RETRO-WINDOW): window end - event onset, in samples (= seconds)\n")
    A(md_table(lat_t, "{:.1f}") + "\n")
    A("A decision for an event is available only at the window end, i.e. after the latency in the first column on average, independently of the detector; the other columns are the within-window first-flag delays.\n")
    A("## 4. Best methods per family (TEST)\n")
    A("Best by event-recall lift (ties broken by point-F1, then name) and by point-F1, with FPR; and the four methods the brief names (event-lift / point-F1 / FPR).\n")
    A(md_table(best) + "\n")
    A("**Families where no method detects above natural alarms (best lift <= 0.07)**, with the largest lifts and the method that reaches them:\n")
    A(md_table(pd.DataFrame(mxr).set_index("family")) + "\n")
    A(f"* event-recall lift <= 0.07 for all 8 methods: {', '.join(undet_event)}.\n* point-recall lift <= 0.07 for all 8 methods: {', '.join(undet_point)}.\n* both: {', '.join(undet_both) or 'none'}.")
    A("* Reading the exceptions: `step_p5` event-lift +0.40 is Median/MAD at FPR 0.85 (MAD collapses to 1e-4 when >= 50% of the window equals the median, so almost every non-median row is flagged); "
      "`missing_30` point-recall-lift +0.26 is also Median/MAD (FPR 0.20); neither is a usable detection. Event-recall lift moves in steps of 0.1 (10 true events per family; fewer for stuck_60/missing_30), so +0.10 (replay, IsoForest) is a single event. Quantile's +0.20 on step/offset means 2 more events (of 10) are hit than in the clean twin, at FPR 0.02-0.03.\n")
    A("## 5. DEV results (8 placements; selection set for Phase B - not used for any choice here)\n")
    for col, title, fmt in [("event_lift", "Event-recall lift (DEV)", "{:+.2f}"), ("point_f1", "Point F1 (DEV)", "{:.2f}"), ("fpr_untouched", "FPR on unchanged rows (DEV)", "{:.2f}")]:
        A(f"### {title}\n")
        A(matrix(Dv, col, fmt=fmt) + "\n")
    A("## 6. Per-placement spread (TEST; point-F1 over the 10 placements)\n")
    sp = spread[spread.method.isin(["Local-Vol Corridor Consensus", "Quantile Thresholding", "NMS", "Robust Dyn-Dur"])].copy()
    sp["pF1 mean (sd) [min, max]"] = sp.apply(lambda r: f"{r.point_f1_mean:.2f} ({0 if np.isnan(r.point_f1_sd) else r.point_f1_sd:.2f}) [{r.point_f1_min:.2f}, {r.point_f1_max:.2f}]", axis=1)
    spt = sp.pivot(index="key", columns="method", values="pF1 mean (sd) [min, max]").reindex(index=TARGET_FAMILIES, columns=["Local-Vol Corridor Consensus", "Quantile Thresholding", "NMS", "Robust Dyn-Dur"])
    spt.columns = [SHORT[m] for m in spt.columns]
    spt.index.name = "family"
    A(md_table(spt) + "\n")
    A("All 8 methods and all placements: `detection/test_placement_spread.csv`, `detection/test_detection_by_placement.csv`; per client: `detection/test_detection_by_client.csv`.\n")
    A("## 7. Natural false positives, client-2 knee, voltage-only controls\n")
    A("### 7.1 Natural false positives (no injection): flagged rows per 1000 rows, all 25 windows x 3 clients (RETRO-WINDOW)\n")
    A(md_table(nf, "{:.1f}") + "\n")
    A("`all_w1_25` includes the warm-up window 1 (untrained Net1 = persistence-like LSTM errors); `oos_w2_25` excludes it; `w2_20` / `w21_25` pool windows; client 0 = pooled over the 3 clients. Per client (w2-25):\n")
    A(md_table(nfc, "{:.1f}") + "\n")
    A("### 7.2 Client-2 discharge knee (no injection), ratio exactly as C29 `knee_control` defines it\n")
    A("`ratio = mean per-window flag rate of windows 21-25 / of windows 2-20` (`injection.screen.knee_control` imported). Supplementary rows-based ratio: flag rate on the collapse tail (rows >= 14851, target <= 10) over the rate on rows of windows 2-20.\n")
    A(md_table(kn, "{:.3f}") + "\n")
    A("Same ratio for the three clients:\n")
    A(md_table(kn_other, "{:.2f}") + "\n")
    A("### 7.3 Voltage-only controls: number of row flags that changed versus the clean twin (sum over placements)\n")
    A(md_table(volt, "{:.0f}") + "\n")
    cons_total = int(volt["Consensus"].sum())
    others_total = int(volt.drop(columns=["Consensus"]).to_numpy().sum())
    A(f"Only the Consensus regime gate reads the voltage; all other methods show exactly 0 changes ({others_total} in total, as required). Consensus changed {cons_total} row flag(s) in total over DEV+TEST. "
      f"For comparison C29 Consensus changed {int(v29t.get('Local-Vol Corridor Consensus', pd.Series([0])).sum())} (TEST, volt_5000). Voltage spikes of +-5/10 V therefore do not move the V2 decisions on the target.\n")
    A("## 8. Old vs new (Change 29 -> Final V2)\n")
    A("### 8.1 Parity replay of the UNCHANGED detectors (bit-for-bit)\n")
    A("The C29 verbatim namespace (with the same Huber ridge guard C29 used) is run on the SAME windows (75 clean windows + all 288 DEV/TEST overlay windows) with its own Net1 checkpoints; the V2 saved per-window arrays are compared. "
      "'UNCHANGED' = behaviour identical per `method_registry.csv`.\n")
    A(md_table(par_t, "{:.3g}") + "\n")
    A("The five UNCHANGED detectors reproduce C29 **bit-identically** (flags, level arrays, scores, thresholds: 363/363 windows each). The three MODIFIED methods differ, as the registry predicts (different vote set, fixed Dyn-Dur parameters, NMS source, new LSTM input scale). "
      "Second check against the SAVED C29 per-window count columns (tp, fp, fn, tn, n_flag_total, clean-twin counts, events):\n")
    A(md_table(parc_t) + "\n")
    A(f"Max |delta| of aggregated point-F1 / event-F1 between C29 and V2 over the UNCHANGED methods, all families, DEV and TEST: "
      f"{float(uchg.point_f1_delta_v2_minus_c29.abs().max()):.1e} / {float(uchg.event_f1_delta_v2_minus_c29.abs().max()):.1e}.\n")
    A("### 8.2 Side-by-side per family (TEST): C29 13 detectors vs V2 8 methods\n")
    A(f"Removed in V2 (enabled in C29, no V2 counterpart; **REMOVED**, never paired with a V2 number): {', '.join(removed)}. "
      "Every pair below carries its registry label; UNCHANGED pairs are identical by construction (a check, not a result); MODIFIED pairs are different algorithms under one name.\n")
    A(md_table(pd.DataFrame(c29_best_tbl).set_index("family")) + "\n")
    A("Cells: `event_lift / point_F1 / FPR` as `C29->V2`.\n")
    A("**MODIFIED methods (TEST)**\n")
    A(oldnew_tab(ovn, ["Local-Vol Corridor Consensus", "Robust Dyn-Dur", "NMS"]) + "\n")
    A("**UNCHANGED methods (TEST; must be identical)**\n")
    A(oldnew_tab(ovn, ["Quantile Thresholding", "Median / MAD", "AR"]) + "\n")
    A("**MODIFIED methods (DEV)**\n")
    A(oldnew_tab(ovd, ["Local-Vol Corridor Consensus", "Robust Dyn-Dur", "NMS"]) + "\n")
    A("Full per-family x method x metric tables with deltas: `detection/old_vs_new_test.csv`, `detection/old_vs_new_dev.csv` (column `label`; `comparable` = UNCHANGED only).\n")
    A("## 9. Sensitivity to the LSTM source (9 native V2 runs; exploratory)\n")
    A(f"The primary tables use local_only seed 42 (as C29). The same overlays were re-run with the Net1 pre-update checkpoints of all {n_sens} native V2 runs "
      "(3 modes x 3 seeds incl. the primary one; `cfg.seed` = the run seed, which also changes the Isolation Forest seed); the sensitivity pipeline reproduces the primary TEST counts exactly for local_only seed 42 (checked). "
      "Largest range over the 14 target families of the TEST pooled metric (max - min over the 9 runs):\n")
    A(md_table(sens_m, "{:.3f}") + "\n")
    A("Methods without an LSTM term (Median/MAD, AR, Quantile, NMS, TDV in V2) change only if the seed changes (Isolation Forest). Dyn-Dur and Consensus depend on the LSTM errors. Per family and method: `detection/sensitivity_ranges_test.csv`.\n")
    kfs = sorted((DET / "sensitivity").glob("*_knee.csv"))
    if kfs:
        K = pd.concat([pd.read_csv(f) for f in kfs])
        K = K[K.client == 2].groupby("method").agg(ratio_min=("ratio_w21_25_over_w2_20", "min"), ratio_max=("ratio_w21_25_over_w2_20", "max"),
                                                    natural_min=("natural_flags_per_1000_all", "min"), natural_max=("natural_flags_per_1000_all", "max")).reindex(METHOD_ORDER)
        K.index = [SHORT[m] for m in K.index]
        K.index.name = "method (client 2 knee, 9 runs)"
        A("Natural (un-injected) behaviour across the 9 LSTM sources: client-2 knee ratio (C29 definition) and natural flags per 1000 rows (client 2, all windows):\n")
        A(md_table(K, "{:.2f}") + "\n")
        K.to_csv(DET / "sensitivity_knee_ranges.csv")
    A("## 10. Limitations and surprises\n")
    A("* **RETRO-WINDOW only**: nothing here is online/pointwise-causal. Availability latency equals the time to the window end (mean 259-525 samples by family).")
    A("* **Single AGV, 3 sessions, 10 TEST placements per family**: pooled counts, no CIs here (hierarchical statistics are a later stage). TEST was already observed for Olena's C29 detectors.")
    A("* **Synthetic injections only**: all accuracies concern injected rows (EFFECTIVE truth); the natural flags are alarm rates, not accuracy.")
    A("* **LSTM proxy**: checkpoints trained on clean history applied to corrupted windows; section 9 bounds the dependence on the checkpoint, not the training-on-corrupted-history effect (A5).")
    A("* **Fixed-rate and degenerate behaviour (V2 code facts, visible in the tables)**: Quantile flags only rows outside the window q05/q95 (11.8 per 1000 natural rows on the staircase) which is why it wins spike/dropout families; "
      "Median/MAD flags 200 per 1000 natural rows and collapses (FPR 0.85) on `step_p5`; Isolation Forest flags up to 6% of every window by construction (53.8 per 1000 natural rows here).")
    A("* **Stuck/missing/drift/offset/replay/step**: see section 4 - no method separates them from the natural staircase alarms; stuck/missing lifts are negative (the held value removes natural staircase alarms).")
    A("* **What the REMOVED detectors had (C29, TEST, qualified)**: on the quiet G2 families (drift/offset/replay/step/osc) only Huber Regression showed an event-lift (+0.40 to +0.50, i.e. 4-5 more events of 10 than natural alarms, at FPR 0.07-0.13, point-recall-lift <= 0.09) and "
      "Robbins-Monro on step (+0.50 at FPR 0.90, a degenerate flag-everything case). Static Conformal, ACI and Diff Corridor had event-lift 0.00 and obtained their point-F1 (0.3-0.7) with FPR 0.2-0.4. V2 contains no replacement for the Huber-type residual detector (section 8.2).\n")
    out = C30 / "reports" / "07_DETECTOR_COMPARISON_V2.md"
    out.write_text("\n".join(L))
    print("wrote", out, len("\n".join(L)))


# ------------------------------------------------------------------------------------------------------- cli
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["verify", "clean", "scenarios", "assemble", "parity", "oldnew", "figures", "sens", "report07"])
    ap.add_argument("--threads", type=int, default=_THREADS)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mode", default=CKPT_MODE)
    ap.add_argument("--seed", type=int, default=CKPT_SEED)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    shard = None
    if a.shard:
        i, n = a.shard.split("/")
        shard = (int(i), int(n))
    DET.mkdir(parents=True, exist_ok=True)
    if a.stage == "verify":
        stage_verify()
    elif a.stage == "clean":
        stage_clean(Engine30(threads=a.threads))
    elif a.stage == "scenarios":
        stage_scenarios(Engine30(threads=a.threads), shard, a.only)
    elif a.stage == "assemble":
        stage_assemble()
    elif a.stage == "parity":
        stage_parity(shard)
    elif a.stage == "oldnew":
        stage_oldnew()
    elif a.stage == "figures":
        stage_figures()
    elif a.stage == "sens":
        stage_sens(a.mode, a.seed, a.force)
    elif a.stage == "report07":
        stage_report07()


if __name__ == "__main__":
    main()
