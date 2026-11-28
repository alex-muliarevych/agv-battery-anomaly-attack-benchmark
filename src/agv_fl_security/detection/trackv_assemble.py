"""Assemble Track V part files into tables (Change 30, Phase B2).  python -m agv_fl_security.detection.trackv_assemble"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agv_fl_security.detection import trackv as TV

OUT = TV.OUT
PARTS = TV.PARTS
KEYS = ["scenario", "group", "set", "method", "cal", "truth"]


def load_parts() -> Dict[str, object]:
    det: List[dict] = []
    fc_rows: List[dict] = []
    fcw_rows: List[dict] = []
    chg_rows: List[dict] = []
    nat_rows: List[dict] = []
    gates: Dict[str, dict] = {}
    parity: Dict[str, dict] = {}
    runtimes: Dict[str, List[float]] = {}
    inst_s: List[float] = []
    for f in sorted(PARTS.glob("c*_*.json")):
        d = json.loads(f.read_text())
        if f.name.endswith("_natural.json"):
            nat_rows += d["rows"]
            gates[f.name.split("_")[0]] = d["gates"]
            parity[f.name.split("_")[0]] = d["parity"]
        elif "_timings_" in f.name:
            for m, v in d["median_s_per_1000_rows"].items():
                runtimes.setdefault(m, []).append(v)
        else:
            meta, fc = d["meta"], d["fc"]
            det += d["det"]
            inst_s.append(d["seconds"])
            base = {"client": meta["client"], "set": meta["set"], "scenario": meta["scenario"], "group": meta["group"]}
            for arm, a in fc["arms"].items():
                fc_rows.append({**base, "arm": arm, "n_rows": fc["n_rows"], "mae_attacked": a["mae_attacked"],
                                "mae_clean": a["mae_clean"], "persistence_mae": fc["persistence_mae"]})
                for w, v in a["per_window_attacked"].items():
                    fcw_rows.append({**base, "arm": arm, "window": int(w), "n_rows": fc["per_window"][w], "mae_attacked": v,
                                     "mae_clean": a["per_window_clean"][w], "persistence_mae": a["persistence_per_window"][w]})
            for w, info in meta["per_window"].items():
                chg_rows.append({**base, "window": int(w), **{f"n_changed_{k}": v for k, v in info["n_changed"].items()},
                                 "shim_whole_window": info.get("shim"), "block_s_eff": info.get("block_s_eff"), "seed": info["seed"]})
    return dict(det=pd.DataFrame(det), fc=pd.DataFrame(fc_rows), fcw=pd.DataFrame(fcw_rows), chg=pd.DataFrame(chg_rows),
                nat=pd.DataFrame(nat_rows), gates=gates, parity=parity, runtimes=runtimes, inst_s=inst_s)


def aggregate_detection(det: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    from agv_fl_security.injection import screen as scr
    pooled = scr.aggregate_counts(det, KEYS)
    auc = det.groupby(KEYS, as_index=False)[["auroc_level", "auprc_level"]].mean()
    pooled = pooled.merge(auc, on=KEYS, how="left")
    by_client = scr.aggregate_counts(det, KEYS + ["client"])
    by_window = scr.aggregate_counts(det, ["scenario", "set", "method", "cal", "truth", "client", "window"])
    return {"pooled": pooled, "by_client": by_client, "by_window": by_window}


def aggregate_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    """Pool over clients (row-weighted): MAE attacked / clean, excess, persistence."""
    g = fc.assign(w_att=fc.mae_attacked * fc.n_rows, w_cln=fc.mae_clean * fc.n_rows, w_per=fc.persistence_mae * fc.n_rows)
    p = g.groupby(["scenario", "group", "set", "arm"], as_index=False).agg(n_rows=("n_rows", "sum"), w_att=("w_att", "sum"),
                                                                           w_cln=("w_cln", "sum"), w_per=("w_per", "sum"))
    p["mae_attacked"] = p.w_att / p.n_rows
    p["mae_clean"] = p.w_cln / p.n_rows
    p["persistence_mae"] = p.w_per / p.n_rows
    p["excess_mv"] = p.mae_attacked - p.mae_clean
    return p.drop(columns=["w_att", "w_cln", "w_per"])


def main() -> None:
    P = load_parts()
    OUT.mkdir(parents=True, exist_ok=True)
    det = P["det"]
    det.to_csv(OUT / "trackv_detection_perwindow.csv", index=False)
    agg = aggregate_detection(det)
    for k, df in agg.items():
        df.to_csv(OUT / f"trackv_detection_{k}.csv", index=False)
    P["nat"].to_csv(OUT / "trackv_natural_clean.csv", index=False)
    P["fc"].to_csv(OUT / "trackv_forecast_instances.csv", index=False)
    P["fcw"].to_csv(OUT / "trackv_forecast_perwindow.csv", index=False)
    fc_pool = aggregate_forecast(P["fc"])
    fc_pool.to_csv(OUT / "trackv_forecast_summary.csv", index=False)
    P["chg"].to_csv(OUT / "trackv_effective_changed_rows.csv", index=False)
    (OUT / "trackv_gate_parameters.json").write_text(json.dumps({"gates": P["gates"], "parity_refit_vs_rcx8_fold": P["parity"]}, indent=1))
    rt = {m: {"median_s_per_1000_rows": float(np.median(v)), "n_processes": len(v)} for m, v in P["runtimes"].items()}
    rt["_instance_seconds_median"] = float(np.median(P["inst_s"])) if P["inst_s"] else float("nan")
    (OUT / "trackv_runtime.json").write_text(json.dumps(rt, indent=1))
    print("detection rows", len(det), "scenarios", det.scenario.nunique(), "forecast rows", len(P["fc"]))


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
