"""Aggregate the 9 native (mode, seed) runs and compare with the notebook's embedded summary tables.

Replicates the notebook's ``lstm_summary`` aggregation (main(), l.2954-2972): OOS records only
(is_prequential_oos), grouped by mode/client, mean over windows x seeds.  Embedded values are parsed
from the frozen ``cell0_outputs.txt``; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from . import native_loader as nl
from . import parity

MODES = ("local_only", "fedavg", "fedprox_inv_loss")
SEEDS = (42, 1042, 2042)
SUMMARY_COLS = ["net1_oos_mse", "net1_oos_mae", "net1_oos_r2", "net2_oos_mse", "net2_oos_mae", "net2_oos_r2",
                "mean_delta_mse", "total_repaired_pts", "avg_epochs_net1", "avg_epochs_net2"]


def load_per_window(run_root: Path) -> pd.DataFrame:
    frames = []
    for m in MODES:
        for s in SEEDS:
            p = nl.results_dir_for(run_root, m, s) / "per_window.parquet"
            if p.exists():
                frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


def native_summary(pw: pd.DataFrame) -> pd.DataFrame:
    oos = pw[pw["is_prequential_oos"] == True]  # noqa: E712 - same filter as the notebook
    return (oos.groupby(["fl_mode", "client"], as_index=False)
            .agg(n_seeds=("seed", "nunique"), oos_records=("fl_step", "count"),
                 avg_epochs_net1=("epochs_net1", "mean"), avg_epochs_net2=("epochs_net2", "mean"),
                 total_repaired_pts=("repaired_points", "sum"),
                 net1_oos_mse=("raw_net_mse", "mean"), net1_oos_mae=("raw_net_mae", "mean"),
                 net1_oos_r2=("raw_net_r2", "mean"), net2_oos_mse=("rep_net_mse", "mean"),
                 net2_oos_mae=("rep_net_mae", "mean"), net2_oos_r2=("rep_net_r2", "mean"),
                 mean_delta_mse=("delta_mse_rep_minus_raw", "mean")))


def parse_embedded_summary(text: str) -> pd.DataFrame:
    rows = []
    hdr = None
    for line in text.splitlines():
        toks = line.split()
        if toks[:3] == ["fl_mode", "fl_exchange", "client"]:
            hdr = toks
            continue
        if hdr and toks and toks[0] in MODES and len(toks) == len(hdr):
            rows.append(dict(zip(hdr, toks)))
        elif hdr and toks and toks[0] not in MODES:
            hdr = None
    df = pd.DataFrame(rows).drop_duplicates(subset=["fl_mode", "client"])
    for c in df.columns:
        if c != "fl_mode":
            df[c] = pd.to_numeric(df[c])
    return df


def compare_summary(ours: pd.DataFrame, emb: pd.DataFrame) -> pd.DataFrame:
    m = ours.merge(emb, on=["fl_mode", "client"], suffixes=("_ours", "_emb"))
    out = []
    for _, r in m.iterrows():
        for c in SUMMARY_COLS:
            e, o = float(r[f"{c}_emb"]), float(r[f"{c}_ours"])
            out.append({"fl_mode": r.fl_mode, "client": int(r.client), "field": c, "embedded": e, "ours": o,
                        "abs_diff": abs(o - e), "rel_diff": abs(o - e) / max(abs(e), 1e-12)})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(nl.DEFAULT_RUN_ROOT))
    a = ap.parse_args(argv)
    run_root = Path(a.run_root)
    out = run_root / "raw_replication" / "native" / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    pw = load_per_window(run_root)
    pw.to_parquet(out / "per_window_all.parquet", index=False)
    ours = native_summary(pw)
    ours.to_csv(out / "native_oos_summary_ours.csv", index=False)
    text = (nl.snapshot_dir(run_root) / "cell0_outputs.txt").read_text(encoding="utf-8")
    emb = parse_embedded_summary(text)
    emb.to_csv(out / "native_oos_summary_embedded.csv", index=False)
    cmp_ = compare_summary(ours, emb)
    cmp_.to_csv(out / "native_oos_summary_parity.csv", index=False)
    for m in MODES:  # step-level + count parity for the primary seed of every mode
        parity.compare(nl.results_dir_for(run_root, m, 42), m, run_root / "audits" / f"parity_{m}_seed42.csv", run_root)
    pd.set_option("display.width", 220)
    piv = cmp_.pivot_table(index=["fl_mode", "client"], columns="field", values=["embedded", "ours"])
    print(piv[[("embedded", "net1_oos_mse"), ("ours", "net1_oos_mse"), ("embedded", "net2_oos_mse"),
               ("ours", "net2_oos_mse")]].round(6).to_string())


if __name__ == "__main__":
    main()
