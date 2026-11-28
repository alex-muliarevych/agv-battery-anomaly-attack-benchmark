"""Change 31 / Stage B code checks that must pass BEFORE any confirmation run (outputs only under ``C31/dev_check/``).

    python -m agv_fl_security.correction.stage_b_check regression [--parallel 4] [--threads 3]
    python -m agv_fl_security.correction.stage_b_check smoke      [--parallel 5] [--threads 3]
    python -m agv_fl_security.correction.stage_b_check compare --new DIR --old DIR      # one pairwise comparison (debug)

``regression`` (writes ``C31/dev_check/stage_b_regression/regression.json``):
  (i)  CONS ``nofault`` seed 42 through ``stage_b`` vs the Change 30 native clean ``fedavg`` seed-42 run (predictions, windows,
       per-window metrics bit-identical);
  (ii) source ``c30confirm``, ``drift_p4__c1``, seed 42: QUANT, H5T, LVCR through ``stage_b`` vs the Change 30 ``confirm_fl`` QUANT,
       H5T, LVC_RECON runs (LVCR == LVC_RECON only if the plausibility guard never activates; the audit is checked).
``smoke`` (writes ``C31/dev_check/stage_b_smoke/smoke.json``): all 8 POLICIES_B on the DEV overlay ``step_p5__c1`` and C31 + ORACLE on
  ``step_p5__c3`` (seed 42), plus (devextra) volt_step_1150 / mixed_step_spike on client 1 for the voltage / mixed code paths.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.correction import stage_b as sb

C31, C30 = sb.C31, sb.C30
CHECK = C31 / "dev_check"
REG_ROOT = CHECK / "stage_b_regression"
SMOKE_ROOT = CHECK / "stage_b_smoke"
# columns of per_window.parquet that legitimately differ between two bit-identical forecasting runs:
EXPECTED_DIFF_COLS = {"t_step_s": "wall-clock time of the step",
                      "n_capped_mask": "recorder cap of the diagnostic mask (the C30 LVC_RECON config had max_repair_ratio=1.0)",
                      "n_changed_not_flagged": "derived from the recorder's capped mask (see n_capped_mask)"}


def _maxdiff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0 if a.shape == b.shape else float("inf")
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


def _eq(a: np.ndarray, b: np.ndarray) -> Tuple[bool, float]:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        same = bool(np.array_equal(a, b, equal_nan=True))
        return same, _maxdiff(a, b)
    same = bool(np.array_equal(a, b))
    return same, 0.0 if same else float("inf")


def compare_npz(new: Path, old: Path) -> Dict[str, Any]:
    zn, zo = np.load(new), np.load(old)
    kn, ko = set(zn.files), set(zo.files)
    out: Dict[str, Any] = {"keys_new_only": sorted(kn - ko), "keys_old_only": sorted(ko - kn), "n_keys_compared": 0, "differing": {}}
    for k in sorted(kn & ko):
        same, dmax = _eq(zn[k], zo[k])
        out["n_keys_compared"] += 1
        if not same:
            out["differing"][k] = {"max_abs_diff": dmax}
    out["identical"] = not out["differing"] and not out["keys_new_only"] and not out["keys_old_only"]
    return out


def compare_per_window(new: Path, old: Path) -> Dict[str, Any]:
    a, b = pd.read_parquet(new), pd.read_parquet(old)
    cols = [c for c in a.columns if c in b.columns]
    out: Dict[str, Any] = {"n_rows": [int(len(a)), int(len(b))], "n_columns_compared": len(cols),
                           "columns_new_only": sorted(set(a.columns) - set(b.columns)), "columns_old_only": sorted(set(b.columns) - set(a.columns)),
                           "differing_columns": {}, "expected_difference_columns": {}}
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            same = bool(np.array_equal(x.astype(np.float64), y.astype(np.float64), equal_nan=True))
            dmax = _maxdiff(x, y)
        else:
            same = bool((x == y).all()) if len(x) == len(y) else False
            dmax = 0.0 if same else float("inf")
        if not same:
            (out["expected_difference_columns"] if c in EXPECTED_DIFF_COLS else out["differing_columns"])[c] = {"max_abs_diff": dmax}
    out["identical_excluding_expected"] = not out["differing_columns"] and len(a) == len(b)
    out["identical_all_columns"] = out["identical_excluding_expected"] and not out["expected_difference_columns"]
    return out


def compare_runs(new: Path, old: Path) -> Dict[str, Any]:
    new, old = Path(new), Path(old)
    pred = compare_npz(new / "predictions.npz", old / "predictions.npz")
    win = compare_npz(new / "windows.npz", old / "windows.npz")
    pw = compare_per_window(new / "per_window.parquet", old / "per_window.parquet")
    fwd = {"raw": win["differing"].get("raw"), "voltage": win["differing"].get("voltage"), "repaired": win["differing"].get("repaired")}
    diag_keys = sorted(k for k in win["differing"] if k not in ("raw", "voltage", "repaired"))
    return {"new": str(new), "old": str(old), "predictions": pred, "windows": win, "per_window": pw,
            "forecast_relevant_windows_identical": all(v is None for v in fwd.values()),
            "windows_diagnostic_keys_differing": diag_keys,
            "BIT_IDENTICAL_FORECASTS": bool(pred["identical"] and all(v is None for v in fwd.values()) and pw["identical_excluding_expected"])}


def _status(d: Path) -> dict:
    return json.loads((Path(d) / "status.json").read_text())


def run_batch(jobs: List[sb.Job], out_root: Path, source: str, parallel: int, threads: int, force: bool = False) -> Dict[str, Any]:
    out_root = Path(out_root)
    if force:
        for j in jobs:
            st = sb.job_dir(out_root, *j) / "status.json"
            if st.exists():
                st.unlink()
    t0 = time.time()
    res = sb.orchestrate(jobs, out_root, source, parallel, threads, budget=0.0, poll=2.0, max_retries=0)
    res["batch_wall_s"] = time.time() - t0
    return res


# ------------------------------------------------------------------------------------------------------ regression
def regression(parallel: int = 4, threads: int = 3, force: bool = False) -> Dict[str, Any]:
    src = "c30confirm"
    jobs: List[sb.Job] = [(sb.NOFAULT, "CONS", 42), ("drift_p4__c1", "QUANT", 42), ("drift_p4__c1", "H5T", 42), ("drift_p4__c1", "LVCR", 42)]
    batch = run_batch(jobs, REG_ROOT, src, parallel, threads, force)
    out: Dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "threads": threads, "parallel": parallel,
                           "source_for_overlays": src, "batch": batch, "routing_sha256": sb.routing_sha256()}
    comps = {"i_CONS_nofault_seed42_vs_C30_native_clean_fedavg_seed42":
             (sb.job_dir(REG_ROOT, sb.NOFAULT, "CONS", 42), C30 / "native_v2" / "runs" / "fedavg" / "seed42"),
             "ii_QUANT_drift_p4_c1_seed42_vs_C30_confirm_fl_QUANT":
             (sb.job_dir(REG_ROOT, "drift_p4__c1", "QUANT", 42), C30 / "sensor_attacks" / "confirm_fl" / "drift_p4" / "QUANT" / "seed42"),
             "ii_H5T_drift_p4_c1_seed42_vs_C30_confirm_fl_H5T":
             (sb.job_dir(REG_ROOT, "drift_p4__c1", "H5T", 42), C30 / "sensor_attacks" / "confirm_fl" / "drift_p4" / "H5T" / "seed42"),
             "ii_LVCR_drift_p4_c1_seed42_vs_C30_confirm_fl_LVC_RECON":
             (sb.job_dir(REG_ROOT, "drift_p4__c1", "LVCR", 42), C30 / "sensor_attacks" / "confirm_fl" / "drift_p4" / "LVC_RECON" / "seed42")}
    for name, (new, old) in comps.items():
        try:
            st = _status(new)
            if st.get("status") != "COMPLETE":
                out[name] = {"error": f"new run status {st.get('status')}: {st.get('exception')}"}
                continue
            c = compare_runs(new, old)
            c["new_threads"] = st.get("torch_threads")
            c["old_threads"] = _status(old).get("torch_threads")
            c["new_wall_seconds"] = st.get("wall_seconds")
            out[name] = c
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    # LVCR vs LVC_RECON: plausibility guard activity (LVCR == LVC_RECON only if the guard never activates)
    try:
        a = pd.read_parquet(sb.job_dir(REG_ROOT, "drift_p4__c1", "LVCR", 42) / "policy_audit.parquet")
        out["lvcr_guard"] = {"sum_n_lvc_flag": int(a.n_lvc_flag.sum()), "sum_n_lvc_implausible_v": int(a.n_lvc_implausible_v.sum()),
                             "sum_n_recon": int(a.n_recon.sum()), "guard_active": bool(a.n_lvc_implausible_v.sum() > 0),
                             "note": "LVCR equals C30 LVC_RECON iff sum_n_lvc_implausible_v == 0"}
    except Exception as e:  # noqa: BLE001
        out["lvcr_guard"] = {"error": f"{type(e).__name__}: {e}"}
    keys = [k for k in out if k.startswith(("i_", "ii_"))]
    out["all_bit_identical"] = bool(all(isinstance(out[k], dict) and out[k].get("BIT_IDENTICAL_FORECASTS") for k in keys) and len(keys) == 4)
    REG_ROOT.mkdir(parents=True, exist_ok=True)
    (REG_ROOT / "regression.json").write_text(json.dumps(out, indent=1, default=str))
    return out


# ------------------------------------------------------------------------------------------------------ smoke
def smoke_jobs() -> List[Tuple[sb.Job, str]]:
    jobs: List[Tuple[sb.Job, str]] = [((("step_p5__c1"), p, 42), "dev") for p in sb.rt.POLICIES_B]
    jobs += [(("step_p5__c3", p, 42), "dev") for p in ("C31", "ORACLE")]
    jobs += [(("volt_step_1150__c1", p, 42), "devextra") for p in ("RAW", "QUANT", "C31", "VREC")]
    jobs += [(("mixed_step_spike__c1", p, 42), "devextra") for p in ("QUANT", "C31")]
    return jobs


def _audit(d: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(d) / "policy_audit.parquet")


def check_invariants(policy: str, a: pd.DataFrame) -> Dict[str, bool]:
    """Policy invariants on the audit rows of ONE run (all windows, all clients)."""
    ben, att = a[~a.attacked], a[a.attacked]
    ok: Dict[str, bool] = {"75_rows": len(a) == 75}
    if policy == "RAW":
        ok["no_row_changed"] = bool((a.n_changed == 0).all())
    elif policy == "CONS":
        ok["mask_equals_consensus_flags"] = bool((a.n_native_mask == a.n_cons_flag).all() and (a.n_recon == 0).all())
    elif policy == "QUANT":
        ok["mask_equals_quantile_flags"] = bool((a.n_native_mask == a.n_q_flag).all() and (a.n_recon == 0).all())
    elif policy == "LVCR":
        ok["recon_equals_lvc_flags_minus_implausible"] = bool((a.n_recon == a.n_lvc_flag - a.n_lvc_implausible_v).all())
        ok["no_native_repair"] = bool((a.n_native_mask == 0).all())
    elif policy == "H5T":
        ok["mask_is_union_q_lvc"] = bool((a.n_native_mask >= np.maximum(a.n_q_flag, a.n_lvc_flag)).all()
                                         and (a.n_native_mask <= a.n_q_flag + a.n_lvc_flag - a.n_overlap_q_lvc).all() and (a.n_recon == 0).all())
    elif policy == "C31":
        ok["recon_equals_lvc_flags_minus_implausible"] = bool((a.n_recon == a.n_lvc_flag - a.n_lvc_implausible_v).all())
        ok["native_mask_is_q_minus_overlap"] = bool((a.n_native_mask <= a.n_q_flag).all() and (a.n_native_mask >= a.n_q_flag - a.n_overlap_q_lvc).all())
    elif policy == "VREC":
        ok["recon_rows_gt_0_and_changed_le_recon"] = bool((a.n_recon > 0).all() and (a.n_changed <= a.n_recon).all())
    elif policy == "ORACLE":
        ok["benign_clients_untouched"] = bool((ben.n_changed == 0).all() and (ben.n_native_mask == 0).all() and (ben.n_truth_visible == 0).all())
        ok["mask_equals_effective_truth_on_attacked"] = bool((att.n_native_mask == att.n_eff_target).all())
        ok["changed_only_on_effective_rows"] = bool((a.n_changed_not_eff == 0).all())
    return ok


def smoke(parallel: int = 5, threads: int = 3, force: bool = False, part: str = "all") -> Dict[str, Any]:
    """``part`` = dev | devextra | all (each part is resumable; the report covers every run found, MISSING runs are listed)."""
    jobs_src = smoke_jobs()
    t0 = time.time()
    batches: Dict[str, Any] = {}
    for src in ("dev", "devextra"):
        if part in ("all", src):
            js = [j for j, s in jobs_src if s == src]
            batches[src] = run_batch(js, SMOKE_ROOT, src, parallel, threads, force)
    out: Dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parallel": parallel, "threads": threads,
                           "batches": batches, "total_wall_s": time.time() - t0, "runs": {}, "checks": {}}
    runs: Dict[str, Dict[str, Any]] = {}
    for (sc, p, s), src in jobs_src:
        d = sb.job_dir(SMOKE_ROOT, sc, p, s)
        try:
            st = _status(d)
        except Exception:
            runs[f"{sc}|{p}|{s}"] = {"status": "MISSING"}
            continue
        r = {"status": st.get("status"), "source": src, "wall_seconds": st.get("wall_seconds"), "runtime_stream_s": st.get("runtime_stream_s"),
             "audit_rows": st.get("policy_audit_rows"), "exception": (st.get("exception") or {}).get("msg"),
             "disk_mb": round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6, 2) if d.exists() else None}
        if st.get("status") == "COMPLETE":
            a = _audit(d)
            r["invariants"] = check_invariants(p, a)
            r["audit_attacked_clients_changed_rows"] = int(a[a.attacked].n_changed.sum())
            r["audit_benign_clients_changed_rows"] = int(a[~a.attacked].n_changed.sum())
            r["audit_benign_recon_rows"] = int(a[~a.attacked].n_recon.sum())
            r["audit_benign_native_mask_rows"] = int(a[~a.attacked].n_native_mask.sum())
            r["audit_benign_lvc_implausible"] = int(a[~a.attacked].n_lvc_implausible_v.sum())
            r["audit_attacked_n_eff_target"] = int(a[a.attacked].n_eff_target.sum())
            r["audit_attacked_changed_on_eff"] = int(a[a.attacked].n_changed_on_eff.sum())
            r["audit_attacked_changed_not_eff"] = int(a[a.attacked].n_changed_not_eff.sum())
        runs[f"{sc}|{p}|{s}"] = r
    out["runs"] = runs
    # Net1 (raw input) identical across the policies of the same (scenario, seed)
    net1: Dict[str, Any] = {}
    for sc in sorted({j[0] for j, _ in jobs_src}):
        ps = [(p, sb.job_dir(SMOKE_ROOT, sc, p, 42)) for (s2, p, _), _src in jobs_src if s2 == sc]
        ps = [(p, d) for p, d in ps if (d / "status.json").exists() and _status(d).get("status") == "COMPLETE"]
        if len(ps) < 2:
            continue
        ref_p, ref_d = ps[0]
        zr = np.load(ref_d / "predictions.npz")
        pw_ref = pd.read_parquet(ref_d / "per_window.parquet")
        res = {}
        for p, d in ps[1:]:
            z = np.load(d / "predictions.npz")
            pw = pd.read_parquet(d / "per_window.parquet")
            keys = ["pred_net1_raw", "abs_err_net1_raw", "pre_pred_net1_raw", "pre_abs_err_net1_raw", "target_raw_window"]
            same = {k: bool(np.array_equal(z[k], zr[k])) for k in keys}
            same["per_window_raw_net_mse"] = bool(np.array_equal(pw.raw_net_mse.to_numpy(), pw_ref.raw_net_mse.to_numpy()))
            # sanity: the repaired-input networks DO differ between policies (the comparison is not vacuous)
            same["net2_differs_from_reference_policy"] = bool(not np.array_equal(z["pred_net2_rep"], zr["pred_net2_rep"]))
            res[p] = same
        net1[sc] = {"reference_policy": ref_p, "per_policy": res,
                    "net1_identical_all": bool(all(v[k] for v in res.values() for k in v if k != "net2_differs_from_reference_policy"))}
    out["net1_identical_across_policies"] = net1
    all_inv = all(all(r.get("invariants", {}).values()) for r in runs.values() if r.get("status") == "COMPLETE")
    out["checks"] = {"all_runs_complete": bool(all(r.get("status") == "COMPLETE" for r in runs.values())),
                     "all_audits_75_rows": bool(all(r.get("audit_rows") == 75 for r in runs.values() if r.get("status") == "COMPLETE")),
                     "net1_identical_across_policies": bool(all(v["net1_identical_all"] for v in net1.values())) if net1 else None,
                     "all_policy_invariants_hold": bool(all_inv)}
    wall = [r["wall_seconds"] for r in runs.values() if r.get("wall_seconds")]
    out["timing"] = {"n_runs": len(wall), "mean_run_wall_s": float(np.mean(wall)) if wall else None, "max_run_wall_s": float(np.max(wall)) if wall else None,
                     "min_run_wall_s": float(np.min(wall)) if wall else None}
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    (SMOKE_ROOT / "smoke.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("regression")
    r.add_argument("--parallel", type=int, default=4)
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--force", action="store_true")
    s = sub.add_parser("smoke")
    s.add_argument("--parallel", type=int, default=5)
    s.add_argument("--threads", type=int, default=3)
    s.add_argument("--force", action="store_true")
    s.add_argument("--part", default="all", choices=["all", "dev", "devextra"])
    c = sub.add_parser("compare")
    c.add_argument("--new", required=True)
    c.add_argument("--old", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "regression":
        o = regression(a.parallel, a.threads, a.force)
        print(json.dumps({k: (v.get("BIT_IDENTICAL_FORECASTS") if isinstance(v, dict) and "BIT_IDENTICAL_FORECASTS" in v else v)
                          for k, v in o.items() if k not in ("batch",)}, indent=1, default=str))
    elif a.cmd == "smoke":
        o = smoke(a.parallel, a.threads, a.force, a.part)
        print(json.dumps({"checks": o["checks"], "timing": o["timing"], "net1": {k: v["net1_identical_all"] for k, v in o["net1_identical_across_policies"].items()}},
                         indent=1, default=str))
    else:
        print(json.dumps(compare_runs(Path(a.new), Path(a.old)), indent=1, default=str))


if __name__ == "__main__":
    main()
