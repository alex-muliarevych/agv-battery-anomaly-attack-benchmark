"""Parity of a native replication run (seed 42 only) against the notebook's embedded text outputs.

The embedded outputs contain, for the primary seed 42 only: per-step per-client printed metrics
(5 decimals) and the final per-method anomaly counts per mode.  Everything else printed in the
notebook is aggregated over 3 seeds and is NOT comparable with a single run.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from agv_fl_security.injection import native_loader as nl

STEP_RE = re.compile(r"\[(?P<mode>\w+) \| .*?Крок #(?P<step>\d+) \((?P<phase>[^)]*)\)\] -> (?P<rest>.*)")
CL_RE = re.compile(
    r"C(?P<c>\d) \(rep=(?P<rep>\d+), ep=(?P<e1>\d+)/(?P<e2>\d+)\): 1-ша\[з аном\., clean_pts=(?P<n1>\d+)\]: "
    r"MSE=(?P<mse1>\S+), MAE=(?P<mae1>\S+), R²=(?P<r21>[^\s|]+) \| 2-га\[відновл\., clean_pts=(?P<n2>\d+)\]: "
    r"MSE=(?P<mse2>\S+), MAE=(?P<mae2>\S+), R²=(?P<r22>[^\s|]+)")


def _f(x):
    return float("nan") if x == "nan" else float(x.rstrip(","))


def parse_embedded_steps(text: str, mode: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m or m["mode"] != mode:
            continue
        for cm in CL_RE.finditer(m["rest"]):
            d = cm.groupdict()
            rows.append({"fl_step": int(m["step"]), "client": int(d["c"]), "repaired_points": int(d["rep"]),
                         "epochs_net1": int(d["e1"]), "epochs_net2": int(d["e2"]),
                         "raw_net_pts": int(d["n1"]), "raw_net_mse": _f(d["mse1"]), "raw_net_mae": _f(d["mae1"]), "raw_net_r2": _f(d["r21"]),
                         "rep_net_pts": int(d["n2"]), "rep_net_mse": _f(d["mse2"]), "rep_net_mae": _f(d["mae2"]), "rep_net_r2": _f(d["r22"])})
    return pd.DataFrame(rows)


def parse_embedded_counts(text: str, mode: str) -> pd.DataFrame:
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(f"Підсумкова кількість виявлених аномалій ({mode},"):
            hdr = lines[i + 1]
            body = lines[i + 2:i + 5]
            break
    else:
        raise ValueError(f"no embedded counts for {mode}")
    names = ["Median / MAD", "AR", "Huber Regression", "Static Conformal Prediction", "Quantile Thresholding", "NMS",
             "Robust Dyn-Dur", "Robbins-Monro Adaptive", "Adaptive Conformal (ACI)", "Adaptive Trend-Deriv-Var",
             "Diff Corridor Hybrid", "Isolation Forest", "Local-Vol Corridor Consensus", "UNION"]
    rows = []
    for ln in body:
        tok = ln.split()
        nums = [int(t) for t in tok[-14:]]
        rows.append({"client": int(tok[-15]), **dict(zip(names, nums))})
    return pd.DataFrame(rows)


def compare(run_dir: Path, mode: str, out_csv: Path, run_root: Path = nl.DEFAULT_RUN_ROOT):
    text = (nl.snapshot_dir(run_root) / "cell0_outputs.txt").read_text(encoding="utf-8")
    emb = parse_embedded_steps(text, mode)
    ours = pd.read_parquet(Path(run_dir) / "per_window.parquet")
    rows = []
    # per-step metrics
    for _, e in emb.iterrows():
        o = ours[(ours.fl_step == e.fl_step) & (ours.client == e.client)].iloc[0]
        for k in ("repaired_points", "epochs_net1", "epochs_net2", "raw_net_pts", "rep_net_pts",
                  "raw_net_mse", "raw_net_mae", "raw_net_r2", "rep_net_mse", "rep_net_mae", "rep_net_r2"):
            ev, ov = float(e[k]), float(o[k])
            rows.append(_row("step_metric", f"step{int(e.fl_step):02d}_c{int(e.client)}_{k}", ev, ov, k))
    # counts
    ec = parse_embedded_counts(text, mode)
    counts = pd.read_csv(Path(run_dir) / "native_outputs" / "anomaly_counts.csv")
    union_col = [c for c in counts.columns if c.startswith("Усього")][0]
    for _, e in ec.iterrows():
        o = counts[counts["Клієнт"] == f"Client {int(e.client)}"].iloc[0]
        for m in ec.columns[1:]:
            ov = o[union_col] if m == "UNION" else o[m]
            rows.append(_row("count", f"c{int(e.client)}_{m}", float(e[m]), float(ov), m))
    df = pd.DataFrame(rows)
    df.insert(0, "mode", mode)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _row(kind, key, ev, ov, field):
    both_nan = np.isnan(ev) and np.isnan(ov)
    ad = 0.0 if both_nan else abs(ov - ev)
    rd = 0.0 if both_nan else ad / max(abs(ev), 1e-12)
    # embedded metrics are printed with 5 decimals (R2 4 decimals when finite); counts/ints are exact
    if kind == "count" or field in ("repaired_points", "epochs_net1", "epochs_net2", "raw_net_pts", "rep_net_pts"):
        tol = 0.0
    elif field.endswith("_r2"):
        tol = 5e-5 + 1e-12
    else:
        tol = 5e-6 + 1e-12
    return {"kind": kind, "key": key, "field": field, "embedded": ev, "ours": ov, "abs_diff": ad, "rel_diff": rd,
            "match_at_print_precision": bool(both_nan or ad <= tol)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="local_only")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = compare(Path(a.run_dir), a.mode, Path(a.out))
    for kind, g in df.groupby("kind"):
        print(kind, len(g), "exact/print-precision matches:", int(g.match_at_print_precision.sum()))
