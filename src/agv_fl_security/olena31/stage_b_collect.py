"""Change 31 / Stage B collector: per-window forecast tables from the run directories written by ``olena31.stage_b``.

Works on PARTIAL results (only COMPLETE runs contribute rows; every status.json found is listed in ``runs``).  No notebook / torch
import: only numpy / pandas and the Change 30 metric primitives (``fl_impact_stats.window_mse``, ``persistence_pred``,
``window_sets``), so the numbers are comparable with Change 30.

Per (scenario, policy, seed, client, fl_step) row of ``windows``:

  * ``mse_net{1,2,3}`` / ``mae_net{1,2,3}``: forecast of Net1 (raw input), Net2 (repaired input, own training data), Net3 (server
    FedAvg) against the CLEAN target on the valid rows 30..599 of the window (as Change 30); ``mse_net1_on_rep`` / ``mse_net2_on_raw``
    are the two cross evaluations of the notebook;
  * persistence y(t-1): ``*_pers_input`` on the raw/corrupted window fed to Net1, ``*_pers_clean`` on the clean series (oracle),
    ``*_pers_rep`` on the repaired window fed to Net2 / Net3;
  * input / repair quality: ``n_eff`` (effective corrupted rows of the attacked client), ``mae_input_all`` / ``mae_rep_all`` over
    all 600 rows, ``mae_input_on_eff`` / ``mae_rep_on_eff``, ``n_changed``, ``n_changed_on_eff``, ``n_changed_not_eff``;
  * window-set flags (protocol section 6): ``in_INJ`` (attacked client, the 5 injected windows), ``in_NEXT`` (attacked client, the window
    after each injected one, if not itself injected), ``in_ALL`` (attacked client, OOS steps 2-25), ``in_BENIGN`` (the other clients,
    OOS steps 2-25), ``in_OOS`` (every client, OOS; the only flag that is set for ``nofault`` runs, where ``attacked_client`` = 0);
  * paired no-fault references (NaN when that run is not complete yet): ``ref_raw_<m>`` (RAW policy, nofault, same seed / client /
    window = the common untouched clean reference), ``ref_cons_<m>`` (CONS nofault = native clean) and ``ref_own_<m>`` (same policy,
    nofault) for m in mse_net{1,2,3}, mae_net{1,2,3};
  * audit counts of the policy for that window (``n_q_flag``, ``n_lvc_flag``, ``n_overlap_q_lvc``, ``n_lvc_implausible_v``,
    ``n_recon``, ``n_native_mask``, ``n_native_repaired``, ``n_audit_changed``).

Other outputs: ``fl_rounds_summary`` (per run, net, round: loss, update-norm, clamp statistics over clients and for the attacked client),
``policy_audit_agg`` (per run and client sums over the 25 windows), ``runs`` (one row per status.json).  All as parquet + CSV in
``<out_root>/_collected/``.

    python -m agv_fl_security.olena31.stage_b_collect [--out-root C31/stage_b] [--workers 4]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.olena30 import fl_impact_stats as fis

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "research_artifacts" / "olena-new-benchmark"
C31 = BENCH / "change31-quantile-lvc"
C29 = BENCH / "r1-20261122"
STAGE_B = C31 / "stage_b"
WIN, SEQ, N_STEPS = fis.WIN, fis.SEQ, 25
NETS = ("net1", "net2", "net3")
NET_KEYS = {"net1": "pred_net1_raw", "net2": "pred_net2_rep", "net3": "pred_net3_srv"}
REF_METRICS = [f"{m}_{n}" for m in ("mse", "mae") for n in NETS]
AUDIT_COLS = ("n_q_flag", "n_lvc_flag", "n_overlap_q_lvc", "n_lvc_implausible_v", "n_recon", "n_native_mask", "n_native_repaired")


def load_clean_reference(c29: Path = C29) -> np.ndarray:
    z = np.load(Path(c29) / "synthetic_overlays" / "_clean_reference.npz", allow_pickle=False)
    return z["signals"].astype(np.float64)


def window_mae(pred: np.ndarray, clean: np.ndarray) -> float:
    """MAE of ``pred`` vs the clean target on the valid rows (>= SEQ); same row set as ``fis.window_mse``."""
    v = np.arange(len(clean)) >= SEQ
    return float(np.mean(np.abs(np.asarray(pred, dtype=np.float64)[v] - np.asarray(clean, dtype=np.float64)[v])))


def _rd(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _dir_bytes(d: Path) -> int:
    tot = 0
    for root, _dirs, files in os.walk(d):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def run_row(d: Path, st: dict) -> Dict[str, Any]:
    exc = st.get("exception") or {}
    return {"scenario": st.get("scenario"), "family": st.get("family"), "attacked_client": st.get("attacked_client") or 0,
            "policy": st.get("policy"), "seed": st.get("seed"), "source": st.get("source"), "status": st.get("status"),
            "wall_seconds": st.get("wall_seconds"), "runtime_stream_s": st.get("runtime_stream_s"), "torch_threads": st.get("torch_threads"),
            "overlay_sha256": st.get("overlay_sha256"), "routing_sha256": st.get("routing_sha256"), "config_hash": st.get("config_hash"),
            "policy_audit_rows": st.get("policy_audit_rows"), "start_utc": st.get("start_utc"), "end_utc": st.get("end_utc"),
            "checkpoints_deleted": (st.get("checkpoints_pt") or {}).get("deleted"),
            "checkpoints_sha256": (st.get("checkpoints_pt") or {}).get("sha256"),
            "exception_type": exc.get("type"), "exception_msg": exc.get("msg"), "dir": str(d), "disk_bytes": _dir_bytes(d)}


def process_run(d: Path, clean_sig: np.ndarray) -> Dict[str, Any]:
    """All tables of one COMPLETE run directory (raises on a malformed run)."""
    d = Path(d)
    st = _rd(d / "status.json")
    scenario, policy, seed = st["scenario"], st["policy"], int(st["seed"])
    att = st.get("attacked_client") or 0                        # 1-based, 0 = no attacked client (nofault)
    p = np.load(d / "predictions.npz")
    w = np.load(d / "windows.npz")
    eff_all = None
    if (d / "overlay.npz").exists() and att:
        eff_all = np.load(d / "overlay.npz")["mask_effective"]
    inj = [int(x) for x in ((st.get("overlay_meta") or {}).get("windows") or [])]
    sets = fis.window_sets(inj) if att else {"ALL": [], "INJ": [], "NEXT": []}
    audit = pd.read_parquet(d / "policy_audit.parquet")
    a_idx = audit.set_index(["fl_step", "client"])
    steps = [int(s) for s in p["steps"]]
    rows: List[Dict[str, Any]] = []
    for si, s in enumerate(steps):
        lo = (s - 1) * WIN
        for c in range(p["pred_net1_raw"].shape[1]):
            cl = c + 1
            clean = clean_sig[c][lo:lo + WIN]
            inp = np.asarray(p["target_raw_window"][si, c], dtype=np.float64)
            rep = np.asarray(w["repaired"][si, c], dtype=np.float64)
            is_att = bool(att) and cl == att
            e = eff_all[lo:lo + WIN] if (is_att and eff_all is not None) else np.zeros(WIN, dtype=bool)
            oos = s >= 2
            row = {"scenario": scenario, "family": st.get("family"), "attacked_client": att, "policy": policy, "seed": seed, "fl_step": s,
                   "client": cl, "is_attacked": is_att, "oos": oos, "n_eff": int(e.sum()), "n_eff_valid": int((e & (np.arange(WIN) >= SEQ)).sum()),
                   "in_INJ": bool(is_att and s in sets["INJ"]), "in_NEXT": bool(is_att and s in sets["NEXT"]),
                   "in_ALL": bool(is_att and s in sets["ALL"]), "in_BENIGN": bool(att and not is_att and oos), "in_OOS": bool(oos)}
            for n in NETS:
                pr = p[NET_KEYS[n]][si, c]
                row[f"mse_{n}"] = fis.window_mse(pr, clean)
                row[f"mae_{n}"] = window_mae(pr, clean)
            row["mse_net1_on_rep"] = fis.window_mse(p["pred_net1_on_rep"][si, c], clean)
            row["mse_net2_on_raw"] = fis.window_mse(p["pred_net2_on_raw"][si, c], clean)
            for tag, x in (("pers_input", inp), ("pers_clean", clean), ("pers_rep", rep)):
                px = fis.persistence_pred(x)
                row[f"mse_{tag}"] = fis.window_mse(px, clean)
                row[f"mae_{tag}"] = window_mae(px, clean)
            ch = rep != inp
            row.update({"mae_input_all": float(np.abs(inp - clean).mean()), "mae_rep_all": float(np.abs(rep - clean).mean()),
                        "n_changed": int(ch.sum()), "n_changed_on_eff": int((ch & e).sum()), "n_changed_not_eff": int((ch & ~e).sum()),
                        "mae_input_on_eff": float(np.abs(inp - clean)[e].mean()) if e.any() else float("nan"),
                        "mae_rep_on_eff": float(np.abs(rep - clean)[e].mean()) if e.any() else float("nan")})
            ar_ = a_idx.loc[(s, cl)]
            for k in AUDIT_COLS:
                row[k] = int(ar_[k])
            row["n_audit_changed"] = int(ar_["n_changed"])
            rows.append(row)
    win_df = pd.DataFrame(rows)

    fr = pd.read_parquet(d / "fl_rounds.parquet")
    g = []
    for (net, step), x in fr.groupby(["net", "fl_step"]):
        r = {"scenario": scenario, "policy": policy, "seed": seed, "attacked_client": att, "net": net, "fl_step": int(step),
             "mean_train_loss": float(x.train_loss.mean()), "max_train_loss": float(x.train_loss.max()),
             "mean_pre_clamp_norm": float(x.pre_clamp_norm.mean()), "max_pre_clamp_norm": float(x.pre_clamp_norm.max()),
             "n_clamp_applied": int(x.clamp_applied.fillna(False).astype(bool).sum()), "n_clients": int(len(x))}
        xa = x[x.client == att] if att else x.iloc[0:0]
        r.update({"train_loss_att": float(xa.train_loss.iloc[0]) if len(xa) else float("nan"),
                  "pre_clamp_norm_att": float(xa.pre_clamp_norm.iloc[0]) if len(xa) else float("nan"),
                  "clamp_applied_att": bool(xa.clamp_applied.iloc[0]) if len(xa) and pd.notna(xa.clamp_applied.iloc[0]) else None,
                  "agg_weight_norm_att": float(xa.agg_weight_norm.iloc[0]) if len(xa) else float("nan")})
        g.append(r)
    fl_df = pd.DataFrame(g)

    agg = audit.groupby("client").agg(**{f"sum_{k}": (k, "sum") for k in AUDIT_COLS}, sum_n_changed=("n_changed", "sum"),
                                      n_windows=("fl_step", "count"), n_windows_changed=("n_changed", lambda v: int((v > 0).sum()))).reset_index()
    agg.insert(0, "seed", seed)
    agg.insert(0, "policy", policy)
    agg.insert(0, "scenario", scenario)
    agg["attacked_client"] = att
    return {"windows": win_df, "fl": fl_df, "audit": agg, "run": run_row(d, st)}


def _proc(args: Tuple[str, np.ndarray]) -> Dict[str, Any]:
    d, clean = args
    try:
        return process_run(Path(d), clean)
    except Exception as e:  # noqa: BLE001 - a malformed run must not stop the collection
        st = _rd(Path(d) / "status.json") or {}
        r = run_row(Path(d), st)
        r["status"] = "COLLECT_ERROR"
        r["exception_type"], r["exception_msg"] = type(e).__name__, str(e)[:300]
        return {"run": r}


def add_references(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the paired no-fault references (see module docstring); NaN where the reference run is not available."""
    if df.empty:
        return df
    nf = df[df.scenario == "nofault"]
    key = ["seed", "client", "fl_step"]
    out = df
    for tag, pol in (("raw", "RAW"), ("cons", "CONS")):
        ref = nf[nf.policy == pol][key + REF_METRICS].rename(columns={m: f"ref_{tag}_{m}" for m in REF_METRICS})
        out = out.merge(ref, on=key, how="left")
    own = nf[key + ["policy"] + REF_METRICS].rename(columns={m: f"ref_own_{m}" for m in REF_METRICS})
    return out.merge(own, on=key + ["policy"], how="left")


def collect(out_root: Path = STAGE_B, workers: int = 4, c29: Path = C29) -> Dict[str, Any]:
    out_root = Path(out_root)
    clean = load_clean_reference(c29)
    dirs = sorted(p.parent for p in out_root.glob("*/*/seed*/status.json"))
    todo, runs = [], []
    for d in dirs:
        st = _rd(d / "status.json") or {}
        if st.get("status") == "COMPLETE":
            todo.append(str(d))
        else:
            runs.append(run_row(d, st))
    results: List[Dict[str, Any]] = []
    if workers > 1 and len(todo) > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_proc, [(d, clean) for d in todo], chunksize=4))
    else:
        results = [_proc((d, clean)) for d in todo]
    wins = [r["windows"] for r in results if "windows" in r]
    fls = [r["fl"] for r in results if "fl" in r]
    auds = [r["audit"] for r in results if "audit" in r]
    runs += [r["run"] for r in results]
    out = out_root / "_collected"
    out.mkdir(parents=True, exist_ok=True)
    tabs = {"windows": add_references(pd.concat(wins, ignore_index=True)) if wins else pd.DataFrame(),
            "fl_rounds_summary": pd.concat(fls, ignore_index=True) if fls else pd.DataFrame(),
            "policy_audit_agg": pd.concat(auds, ignore_index=True) if auds else pd.DataFrame(),
            "runs": pd.DataFrame(runs)}
    for name, t in tabs.items():
        if len(t):
            t.to_parquet(out / f"{name}.parquet", index=False)
            t.to_csv(out / f"{name}.csv", index=False)
    r = tabs["runs"]
    info = {"n_status_files": int(len(r)), "n_complete": int((r.status == "COMPLETE").sum()) if len(r) else 0,
            "n_collect_error": int((r.status == "COLLECT_ERROR").sum()) if len(r) else 0,
            "n_failed": int((r.status == "FAILED").sum()) if len(r) else 0, "n_running": int((r.status == "RUNNING").sum()) if len(r) else 0,
            "n_window_rows": int(len(tabs["windows"])), "out_dir": str(out),
            "complete_by_scenario_policy": {} if not len(r) else {f"{k[0]}|{k[1]}": int(v) for k, v in
                                                                  r[r.status == "COMPLETE"].groupby(["scenario", "policy"]).size().items()}}
    (out / "collect_info.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(STAGE_B))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    info = collect(Path(a.out_root), a.workers)
    print(json.dumps({k: v for k, v in info.items() if k != "complete_by_scenario_policy"}, indent=1))


if __name__ == "__main__":
    main()
