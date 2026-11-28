"""EXPLORATORY: ungated reconstruction from a median-filtered voltage (VFILT15) vs VREC, C31 and QUANT.

Plan (written before the run): ``results/3-correction/exploratory/voltage_filter/PLAN.md``.  Post hoc on the final
confirmation set; nothing here changes the Change 31 verdicts.  Reads the point-wise Stage A arrays written by
``scripts/reproduce.sh`` and the clean reference; before anything is written it re-derives the saved VREC outputs and
the published Stage D numbers of VREC, C31 and QUANT, and stops on a mismatch.

    python -m agv_fl_security.correction.explore_vfilter
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from agv_fl_security.correction import routing

REPO = Path(__file__).resolve().parents[3]
C31 = REPO / "results" / "3-correction"
OUT = C31 / "exploratory" / "voltage_filter"
POINTWISE = C31 / "stage_a" / "pointwise"
CAL = REPO / "results" / "2-detection" / "our_methods" / "lvc" / "calibration.csv"
CLEAN = REPO / "results" / "1-injection" / "synthetic_overlays" / "_clean_reference.npz"
WIN, VALID_FROM, FILTER_LEN = 600, 30, 15
KNEE_CLIENT, KNEE_WINDOWS = 2, range(21, 26)
PUBLISHED = ("QUANT", "C31", "VREC")


def calibrations() -> Dict[int, tuple]:
    c = pd.read_csv(CAL)
    c = c[c.variant == "LVC"]
    return {int(r.client): (float(r.a), float(r.b)) for r in c.itertuples()}


def median_filtered(v: np.ndarray) -> np.ndarray:
    """Trailing (causal) median over FILTER_LEN samples within the window."""
    return pd.Series(np.asarray(v, dtype=np.float64)).rolling(FILTER_LEN, min_periods=1).median().to_numpy()


def vrec(x: np.ndarray, v: np.ndarray, a: float, b: float) -> np.ndarray:
    return routing.reconstruct(x, routing.v_plausible(v, a, b), v, a, b)


def scenario_rows(cal: Dict[int, tuple]) -> pd.DataFrame:
    rows: List[dict] = []
    files = sorted(POINTWISE.glob("*__confirm31__c*.npz"))
    assert len(files) == 63, len(files)
    valid = np.arange(WIN) >= VALID_FROM
    for f in files:
        key, _, client = f.stem.split("__")
        a, b = cal[int(client[1:])]
        z = np.load(f, allow_pickle=False)
        voltage_fault = key.startswith("volt_")
        for i in range(len(z["windows"])):
            x, v, cln = z["x"][i], z["volt"][i], z["clean"][i]
            E = (z["eff_v"][i] if voltage_fault else z["eff_t"][i]).astype(bool)
            outs = {p: z["out__" + p][i] for p in PUBLISHED}
            mine = vrec(x, v, a, b)
            if not np.array_equal(mine, outs["VREC"]):
                raise RuntimeError(f"{f.name} window {i}: recomputed VREC differs from the saved output")
            outs["VFILT15"] = vrec(x, median_filtered(v), a, b)
            on, off = E & valid, ~E & valid
            for p, rep in outs.items():
                err = np.abs(rep - cln)
                rows.append({"key": key, "channel": "voltage" if voltage_fault else "target", "client": int(client[1:]),
                             "policy": p, "n_on": int(on.sum()), "sae_on": float(err[on].sum()),
                             "n_off": int(off.sum()), "sae_off": float(err[off].sum()),
                             "n_changed_off": int(((rep != x) & off).sum())})
    return pd.DataFrame(rows)


def by_type(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby(["key", "channel", "policy"], sort=False)[["n_on", "sae_on", "n_off", "sae_off", "n_changed_off"]].sum()
    g["mae_on_evaluation_rows"] = g.sae_on / g.n_on
    g["mae_on_other_rows"] = g.sae_off / g.n_off
    g["changed_other_rows_per_1000"] = 1000.0 * g.n_changed_off / g.n_off
    return g.reset_index()


def clean_series(cal: Dict[int, tuple]) -> pd.DataFrame:
    z = np.load(CLEAN)
    rows = []
    for c0 in range(3):
        a, b = cal[c0 + 1]
        y, v = z["signals"][c0].astype(np.float64), z["voltages"][c0].astype(np.float64)
        for w in range(1, len(y) // WIN + 1):
            sl = slice((w - 1) * WIN, w * WIN)
            x, vw = y[sl], v[sl]
            for p, rep in (("VREC", vrec(x, vw, a, b)), ("VFILT15", vrec(x, median_filtered(vw), a, b))):
                rows.append({"client": c0 + 1, "window": w, "policy": p, "n_rows": WIN, "n_changed": int((rep != x).sum()),
                             "sae_vs_clean": float(np.abs(rep - x).sum())})
    d = pd.DataFrame(rows)
    out = []
    for scope, s in (("all_3x25", d), ("c2_knee_w21_25", d[(d.client == KNEE_CLIENT) & d.window.isin(KNEE_WINDOWS)])):
        g = s.groupby("policy", sort=False)[["n_rows", "n_changed", "sae_vs_clean"]].sum().reset_index()
        g["rows_changed_per_1000"] = 1000.0 * g.n_changed / g.n_rows
        g["mae_vs_clean_all_rows"] = g.sae_vs_clean / g.n_rows
        g.insert(0, "scope", scope)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def validate(types: pd.DataFrame, clean: pd.DataFrame) -> Dict[str, float]:
    pub = pd.read_csv(C31 / "statistics" / "descriptive_repair.csv")
    pub = pub[pub.policy.isin(PUBLISHED)].assign(mae=lambda d: d.sae_on_corrupted / d.n_on_corrupted)
    m = types.merge(pub[["key", "policy", "mae"]], on=["key", "policy"])
    assert len(m) == 21 * len(PUBLISHED), len(m)
    dev_types = float((m.mae_on_evaluation_rows - m.mae).abs().max())
    pc = pd.read_csv(C31 / "statistics" / "descriptive_clean_series.csv")
    pc = pc[(pc.policy == "VREC") & pc.scope.isin(["all_3x25", "c2_knee_w21_25"])]
    mc = clean[clean.policy == "VREC"].merge(pc[["scope", "rows_changed_per_1000", "mae_vs_clean_all_rows"]], on="scope",
                                             suffixes=("", "_pub"))
    assert len(mc) == 2, len(mc)
    dev_clean = float(max((mc.rows_changed_per_1000 - mc.rows_changed_per_1000_pub).abs().max(),
                          (mc.mae_vs_clean_all_rows - mc.mae_vs_clean_all_rows_pub).abs().max()))
    if dev_types > 1e-9 or dev_clean > 1e-9:
        raise RuntimeError(f"published numbers not reproduced: types {dev_types:.3g}, clean series {dev_clean:.3g}")
    return {"max_abs_deviation_correction_error": dev_types, "max_abs_deviation_clean_series": dev_clean}


def main() -> None:
    cal = calibrations()
    types = by_type(scenario_rows(cal))
    clean = clean_series(cal)
    check = validate(types, clean)
    OUT.mkdir(parents=True, exist_ok=True)
    types.to_csv(OUT / "correction_by_type.csv", index=False, float_format="%.6g")
    clean.to_csv(OUT / "clean_series.csv", index=False, float_format="%.6g")
    (OUT / "validation.json").write_text(json.dumps({**check, "saved_VREC_outputs_reproduced": True,
                                                     "filter": f"trailing median, {FILTER_LEN} samples"}, indent=1))
    piv = types.pivot_table(index="key", columns="policy", values="mae_on_evaluation_rows", sort=False)
    print(piv[["QUANT", "C31", "VREC", "VFILT15"]].round(3).to_string())
    print(clean.round(3).to_string())
    print(check)


if __name__ == "__main__":
    main()
