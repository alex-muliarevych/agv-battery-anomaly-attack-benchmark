"""Change 30 / B3: DEV-only screen of the predeclared hybrid detectors (union of row flags).

Frozen design (NOT re-decided here): ``protocols/hybrid_predeclare.md`` + ``protocols/hybrid_rule_interpretation.md``.
A hybrid's row flag is the logical OR of its components' row flags, computed per window on the same rows; the hybrid's
clean twin is the OR of the components' clean-twin flags.  Metrics: ``olena29.screen.window_metrics / aggregate_counts``
(imported, one metric code path with Change 29 and every other Change 30 table).

Data scope: Change 29 DEV windows (3, 8, 13, 18) of clients 1 and 3, plus the natural clean series (all 25 windows x 3
clients, no injection) and the client-2 knee (windows 21-25).  TEST windows (5, 10, 15, 20, 23) and the CONFIRM set are
never read; ``assert_dev_windows`` guards every window loop.

Tracks (never pooled):
  T  target channel (Olena's task): components Quantile, Consensus (Olena Final V2 flags saved by ``detect_bench``) and LVC
     (``lvc.py``, LOSO), hybrids H5T = Quantile | LVC and H7T = Consensus | LVC.  (H9 / H10 are repair policies on the same
     flag sets and are therefore the same detectors as H7T / H5T on detection.)
  V  sensor channels: components Quantile-on-V, Consensus-on-V (Olena V2 on the voltage window, no LSTM), RCX8-union
     (``rcx_evidence`` v | cs | wh) and the VG8 current-speed gate (q99), LOSO "as frozen" calibration; hybrids
     H5 = Quantile-on-V | RCX8, H6 = Quantile-on-V | VG8, H7 = Consensus-on-V | RCX8, H8 = Consensus-on-V | VG8.

Per-row flags of Track V are not stored by ``trackv.py``; they are recomputed with its code (same seeds / generators) and
checked to reproduce the saved per-window counts and natural flag counts exactly (``verification_components.csv``).

Stages:  python -m agv_fl_security.olena30.hybrid_screen --stage trackT | trackV --client k | assemble | all-check
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
C29 = REPO / "research_artifacts" / "olena-new-benchmark" / "r1-20261122"
HY = C30 / "hybrids"
SCRATCH = HY / "_scratch"
TV_PARTS_SAVED = C30 / "our_methods" / "trackv" / "_parts"

WIN = 600
NW = 25
DEV_WINDOWS = (3, 8, 13, 18)
TEST_WINDOWS = (5, 10, 15, 20, 23)
KNEE_WINDOWS = (21, 22, 23, 24, 25)         # client 2, C29 knee definition
KNEE_CLIENT0 = 1
N_ROWS = NW * WIN
EPS = 1e-9

Q_NAME = "Quantile Thresholding"
CONS_NAME = "Local-Vol Corridor Consensus"

COUNT_COLS = ["n_eff", "tp", "fp", "fn", "tn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events",
              "n_pred_events_true", "delay_sum", "n_delay", "n_flag_total", "n_untouched", "n_flag_untouched",
              "n_flag_untouched_clean_twin", "tp_clean_twin"]

# ---------------------------------------------------------------------------------------------- candidate definitions
TRACKS: Dict[str, Dict[str, Any]] = {
    "T": {"components": ["Quantile", "Consensus", "LVC"],
          "hybrids": {"H5T": ("Quantile", "LVC"), "H7T": ("Consensus", "LVC")},
          "policy_aliases": {"H10": "H5T", "H9": "H7T"}},
    "V": {"components": ["Quantile-on-V", "Consensus-on-V", "RCX8-union", "VG8-gate"],
          "hybrids": {"H5": ("Quantile-on-V", "RCX8-union"), "H6": ("Quantile-on-V", "VG8-gate"),
                      "H7": ("Consensus-on-V", "RCX8-union"), "H8": ("Consensus-on-V", "VG8-gate")},
          "policy_aliases": {}},
}
# saved-output names of the Track V components (trackv.py): (method, cal) in trackv_detection_perwindow / c{k}_natural.json
V_SAVED = {"Quantile-on-V": ("olena_v2:" + Q_NAME, "none"), "Consensus-on-V": ("olena_v2:" + CONS_NAME, "none"),
           "RCX8-union": ("rcx_union", "loso"), "VG8-gate": ("vg8_cs99", "loso")}
TV_SCENARIO_ROLE = {"oblivious": "rule", "heavy": "rule", "mild": "rule", "adaptive": "adaptive"}


def candidates(track: str) -> List[Tuple[str, Tuple[str, ...], str]]:
    """[(name, component tuple, kind)] - components first, then hybrids (stable order)."""
    t = TRACKS[track]
    return [(c, (c,), "component") for c in t["components"]] + [(h, tuple(p), "hybrid") for h, p in t["hybrids"].items()]


def union_flags(flags: Sequence[np.ndarray]) -> np.ndarray:
    """Logical OR of equally long boolean row-flag arrays."""
    out = np.zeros(len(flags[0]), dtype=bool)
    for f in flags:
        f = np.asarray(f)
        assert f.shape == out.shape, (f.shape, out.shape)
        out |= f.astype(bool)
    return out


def assert_dev_windows(windows: Sequence[int]) -> None:
    ws = [int(w) for w in windows]
    assert all(w in DEV_WINDOWS for w in ws), f"non-DEV window requested: {ws}"
    assert not (set(ws) & set(TEST_WINDOWS)), f"TEST window requested: {ws}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidate_window_rows(track: str, comp_att: Dict[str, np.ndarray], comp_clean: Dict[str, np.ndarray], eff: np.ndarray,
                          base: Dict[str, Any], truth: str) -> List[Dict[str, Any]]:
    """window_metrics of every component and hybrid on ONE window (hybrid flags = OR of component flags, same for the twin)."""
    from agv_fl_security.olena29 import screen as scr
    rows = []
    for name, parts, kind in candidates(track):
        f = union_flags([comp_att[p] for p in parts])
        cf = union_flags([comp_clean[p] for p in parts])
        r = scr.window_metrics(f, eff, f.astype(float), cf)
        r.update(base)
        r.update(method=name, kind=kind, truth=truth, n_flag_clean_twin_window=int(cf.sum()),
                 flag_changed_vs_clean_twin=int((f != cf).sum()))
        rows.append(r)
    return rows


def compare_counts(mine: pd.DataFrame, saved: pd.DataFrame, keys: List[str]) -> Dict[str, Any]:
    """Exact comparison of the window_metrics count columns of two per-window tables on ``keys`` (outer join)."""
    m = mine[keys + COUNT_COLS].merge(saved[keys + COUNT_COLS], on=keys, how="outer", suffixes=("", "_saved"), indicator=True)
    both = m[m["_merge"] == "both"]
    n_equal = 0
    max_diff = 0.0
    for _, r in both.iterrows():
        d = [abs(float(r[c]) - float(r[c + "_saved"])) for c in COUNT_COLS]
        if max(d) == 0.0:
            n_equal += 1
        max_diff = max(max_diff, max(d))
    return {"n_mine": int(len(mine)), "n_saved": int(len(saved)), "n_cells_compared": int(len(both)), "n_equal": int(n_equal),
            "n_only_mine": int((m["_merge"] == "left_only").sum()), "n_only_saved": int((m["_merge"] == "right_only").sum()),
            "max_abs_count_diff": float(max_diff),
            "all_equal": bool(n_equal == len(both) and (m["_merge"] == "both").all())}


# ================================================================================================ Track T
def build_track_t() -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Per-window candidate rows of Track T (DEV overlays only) and the natural component flags; writes nothing."""
    from agv_fl_security.olena29 import synthetic as syn
    from agv_fl_security.olena30 import lvc as LV
    DET = C30 / "detection"
    clean = np.load(DET / "clean_replay" / "clean_replay.npz", allow_pickle=False)
    methods = [str(m) for m in clean["methods"]]
    qi, ci = methods.index(Q_NAME), methods.index(CONS_NAME)
    cscore = clean["score"]                                   # (3, 25, M, 600): clean replay, no injection
    levels, volts = LV._load_clean(C29)
    cals = [LV.calibrate_loso(levels, volts, c) for c in range(3)]
    lvc_clean = [LV.flags(levels[c], volts[c], cals[c])[0] for c in range(3)]
    idx = pd.read_csv(C29 / "synthetic_overlays" / "index.csv")
    idx = idx[idx["set"] == "dev"].reset_index(drop=True)      # DEV rows only; nothing else is used from the index
    assert len(idx) == 32 and set(idx["set"]) == {"dev"}
    rows: List[Dict[str, Any]] = []
    for r in idx.itertuples():
        sid = r.scenario_id
        key, set_name, c1 = syn.parse_scenario_id(sid)
        assert set_name == "dev" and "__dev__" in sid, sid
        c0 = c1 - 1
        ov = syn.load_overlay(C29, sid)
        wins = sorted(int(w) for w in ov["meta"]["windows"])
        assert_dev_windows(wins)
        assert tuple(wins) == DEV_WINDOWS, (sid, wins)
        z = np.load(DET / "per_window" / f"{sid}.npz", allow_pickle=False)
        zw = [int(w) for w in z["windows"]]
        assert zw == wins and [str(m) for m in z["methods"]] == methods, sid
        lvc_att, _ = LV.flags(ov["target"], ov["voltage"], cals[c0])
        for wi, w in enumerate(wins):
            lo = (w - 1) * WIN
            sl = slice(lo, lo + WIN)
            comp_att = {"Quantile": z["score"][wi, qi] > 0, "Consensus": z["score"][wi, ci] > 0, "LVC": lvc_att[sl]}
            comp_clean = {"Quantile": cscore[c0, w - 1, qi] > 0, "Consensus": cscore[c0, w - 1, ci] > 0, "LVC": lvc_clean[c0][sl]}
            base = {"scenario_id": sid, "key": key, "family": r.family, "group": r.group, "channel": r.channel, "set": "dev",
                    "client": c1, "window": w}
            rows += candidate_window_rows("T", comp_att, comp_clean, ov["mask_effective"][sl], base, "target")
            if r.channel == "voltage":      # voltage-only controls: additionally scored on the voltage-effective mask
                rows += candidate_window_rows("T", comp_att, comp_clean, ov["mask_voltage_effective"][sl], base, "voltage")
    df = pd.DataFrame(rows)
    # --- natural clean flags (all 25 windows x 3 clients, no injection): component flags per client
    nat = {"Quantile": np.stack([(cscore[c, :, qi] > 0).reshape(-1) for c in range(3)]),
           "Consensus": np.stack([(cscore[c, :, ci] > 0).reshape(-1) for c in range(3)]),
           "LVC": np.stack(lvc_clean)}
    return df, nat


def run_track_t() -> Dict[str, Any]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    df, nat = build_track_t()
    df.to_csv(HY / "dev_perwindow_trackT.csv", index=False)
    np.savez_compressed(SCRATCH / "natural_T.npz", **nat)
    ver = verify_track_t(df, nat)
    print(json.dumps(ver, indent=1, default=str))
    return ver


def verify_track_t(df: pd.DataFrame, nat: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Recomputed component counts vs the saved per-window counts (detect_bench / lvc) and natural / knee counts."""
    DET = C30 / "detection"
    out: Dict[str, Any] = {}
    keys = ["scenario_id", "window"]
    tgt = df[(df.truth == "target")]
    sv = pd.read_csv(DET / "dev_detection_perwindow.csv")
    sv = sv[sv["set"] == "dev"]
    for comp, saved_name in (("Quantile", Q_NAME), ("Consensus", CONS_NAME)):
        out[f"perwindow_{comp}"] = compare_counts(tgt[tgt.method == comp], sv[sv.method == saved_name], keys)
    lv = pd.read_csv(C30 / "our_methods" / "lvc" / "lvc_detection_perwindow.csv")
    lv = lv[(lv["set"] == "dev") & (lv.method == "LVC")]
    out["perwindow_LVC_target_truth"] = compare_counts(tgt[tgt.method == "LVC"], lv[lv.truth == "target"], keys)
    vm = df[(df.truth == "voltage") & (df.method == "LVC")]
    out["perwindow_LVC_voltage_truth"] = compare_counts(vm, lv[(lv.truth == "voltage") & (lv.channel == "voltage")], keys)
    # natural flag counts per client (all 25 windows) and knee rate (client 2, windows 21-25)
    nfp = pd.read_csv(DET / "natural_fp_v2.csv")
    nfp = nfp[nfp.scope == "all_w1_25"]
    kn = pd.read_csv(DET / "knee_control_v2.csv")
    lsum = pd.read_csv(C30 / "our_methods" / "lvc" / "natural_clean_summary.csv")
    lsum = lsum[lsum.variant == "LVC"]
    nat_ok, knee_ok, cells = True, True, 0
    for comp, saved_name in (("Quantile", Q_NAME), ("Consensus", CONS_NAME), ("LVC", None)):
        for c in range(3):
            n_mine = int(nat[comp][c].sum())
            if saved_name is not None:
                n_saved = int(nfp[(nfp.method == saved_name) & (nfp.client == c + 1)].n_flags.iloc[0])
                kr_saved = float(kn[(kn.client == c + 1) & (kn.method == saved_name)].flag_rate_w21_25.iloc[0])
            else:
                n_saved = int(lsum[lsum.client == c + 1].n_flag.iloc[0])
                kr_saved = float(lsum[lsum.client == c + 1].flag_rate_w21_25.iloc[0])
            kr_mine = float(nat[comp][c].reshape(NW, WIN)[20:25].mean())
            cells += 1
            nat_ok &= (n_mine == n_saved)
            knee_ok &= abs(kr_mine - kr_saved) < 1e-12
    out["natural_counts"] = {"cells": cells, "all_equal": bool(nat_ok)}
    out["knee_rates"] = {"cells": cells, "all_equal": bool(knee_ok)}
    ok = all(v["all_equal"] for v in out.values())
    out["all_equal"] = bool(ok)
    rows = [{"track": "T", "check": k, **{kk: vv for kk, vv in v.items()}} for k, v in out.items() if isinstance(v, dict)]
    pd.DataFrame(rows).to_csv(HY / "_scratch" / "verification_T.csv", index=False)
    return out


# ================================================================================================ Track V
def run_track_v(k: int, budget_s: float = 540.0, only: Optional[List[str]] = None) -> None:
    """Recompute Track V component row flags of client k with trackv.py's own code; clients 1 and 3 get the DEV scenarios."""
    from agv_fl_security.olena30 import trackv as TV
    t0 = time.time()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    pdir = SCRATCH / "trackV_parts"
    pdir.mkdir(exist_ok=True)
    jobs = [key for key in TV.SCEN] if k in TV.FAULT_CLIENTS else []
    if only:
        jobs = [j for j in jobs if j in only]
    todo = [j for j in jobs if not (pdir / f"c{k}_dev_{j}.json").exists()]
    need_nat = not (SCRATCH / f"natural_V_c{k}.npz").exists()
    if not todo and not need_nat:
        print(f"[c{k}] nothing to do")
        return
    olena = TV.OlenaV(1)
    ctx = TV.make_ctx(k, olena, need_fc=False)
    print(f"[c{k}] ctx ready {time.time() - t0:.1f}s", flush=True)
    if need_nat:
        nat = {}
        for comp, (m, cal) in V_SAVED.items():
            if m.startswith("olena_v2:"):
                f = np.concatenate([ctx.clean_v2[w][m[len("olena_v2:"):]][1] for w in range(1, NW + 1)])
            else:
                f = np.asarray(ctx.clean_flags[cal][m], dtype=bool)
            assert f.shape == (N_ROWS,), (comp, f.shape)
            nat[comp] = f.astype(bool)
        np.savez_compressed(SCRATCH / f"natural_V_c{k}.npz", **nat)
        print(f"[c{k}] natural flags saved", flush=True)
    specs = TV.adaptive_specs()
    for key in todo:
        if time.time() - t0 > budget_s:
            print(f"[c{k}] budget reached; rerun to resume", flush=True)
            break
        ts = time.time()
        inst = TV.build_instance(ctx.s, k, "dev", key, jf=ctx.jf, specs=specs)
        assert_dev_windows(inst.windows)
        assert tuple(inst.windows) == DEV_WINDOWS
        sv = TV.view(ctx.s, inst)
        fl = TV.gate_flags(sv, ctx.gb["loso"])
        eff_union = inst.eff["union"][TV.LO0:TV.LO0 + TV.N_ROWS]
        eff_v = inst.eff["V"][TV.LO0:TV.LO0 + TV.N_ROWS]
        rows: List[Dict[str, Any]] = []
        group = TV.SCEN[key]["group"]
        role = TV_SCENARIO_ROLE[TV.SCEN[key]["kind"]]
        for w in inst.windows:
            lo = (w - 1) * WIN
            sl = slice(lo, lo + WIN)
            att = olena.run(inst.v[TV.LO0 + lo:TV.LO0 + lo + WIN])
            comp_att = {"Quantile-on-V": att[Q_NAME][1], "Consensus-on-V": att[CONS_NAME][1],
                        "RCX8-union": fl["rcx_union"][sl], "VG8-gate": fl["vg8_cs99"][sl]}
            comp_clean = {"Quantile-on-V": ctx.clean_v2[w][Q_NAME][1], "Consensus-on-V": ctx.clean_v2[w][CONS_NAME][1],
                          "RCX8-union": ctx.clean_flags["loso"]["rcx_union"][sl], "VG8-gate": ctx.clean_flags["loso"]["vg8_cs99"][sl]}
            base = {"client": k, "set": "dev", "scenario": key, "group": group, "role": role, "window": w}
            for truth, eff in (("union", eff_union[sl]), ("V", eff_v[sl])):
                rows += candidate_window_rows("V", comp_att, comp_clean, eff, base, truth)
        (pdir / f"c{k}_dev_{key}.json").write_text(json.dumps({"rows": rows}, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"[c{k}] {key} {time.time() - ts:.1f}s", flush=True)


def load_track_v_rows() -> pd.DataFrame:
    from agv_fl_security.olena30 import trackv as TV
    rows = []
    for k in TV.FAULT_CLIENTS:
        for key in TV.SCEN:
            f = SCRATCH / "trackV_parts" / f"c{k}_dev_{key}.json"
            if not f.exists():
                raise FileNotFoundError(f"Track V part missing: {f.name} (run --stage trackV --client {k})")
            rows += json.loads(f.read_text())["rows"]
    df = pd.DataFrame(rows)
    assert set(df["set"]) == {"dev"} and set(df.window) == set(DEV_WINDOWS)
    return df


def verify_track_v(df: pd.DataFrame, nat: Dict[int, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """Recomputed component counts vs the saved ``trackv.py`` per-window parts (DEV parts only) and natural counts."""
    from agv_fl_security.olena30 import trackv as TV
    saved_rows = []
    for k in TV.FAULT_CLIENTS:
        for key in TV.SCEN:
            d = json.loads((TV_PARTS_SAVED / f"c{k}_dev_{key}.json").read_text())
            saved_rows += d["det"]                                   # 'fc' (forecast) is not read
    sv = pd.DataFrame(saved_rows)
    assert set(sv["set"]) == {"dev"}
    keys = ["client", "scenario", "window", "truth"]
    out: Dict[str, Any] = {}
    for comp, (m, cal) in V_SAVED.items():
        mine = df[df.method == comp]
        sub = sv[(sv.method == m) & (sv.cal == cal)]
        out[f"perwindow_{comp}"] = compare_counts(mine, sub, keys)
    nat_ok, cells, w_ok = True, 0, True
    for k in (1, 2, 3):
        nd = json.loads((TV_PARTS_SAVED / f"c{k}_natural.json").read_text())["rows"]
        for comp, (m, cal) in V_SAVED.items():
            row = [r for r in nd if r["method"] == m and r["cal"] == cal][0]
            f = nat[k][comp]
            cells += 1
            nat_ok &= (int(f.sum()) == int(row["n_flag"]))
            rates = f.reshape(NW, WIN).mean(axis=1)
            w_ok &= all(abs(rates[w - 1] - row[f"w{w}"]) < 1e-12 for w in range(1, NW + 1))
    out["natural_counts"] = {"cells": cells, "all_equal": bool(nat_ok)}
    out["natural_window_rates_and_knee"] = {"cells": cells, "all_equal": bool(w_ok)}
    out["all_equal"] = bool(all(v["all_equal"] for v in out.values()))
    rows = [{"track": "V", "check": kk, **vv} for kk, vv in out.items() if isinstance(vv, dict)]
    pd.DataFrame(rows).to_csv(SCRATCH / "verification_V.csv", index=False)
    return out


# ================================================================================================ assembly
def natural_table(track: str, nat: Dict[Any, Dict[str, np.ndarray]]) -> pd.DataFrame:
    """Flags per 1000 rows per client / pooled; knee (client 2, windows 21-25) flag rate; w2-20 rate.

    ``nat[client0][component]`` = bool[15000] for track V (dict keyed by client 1..3); track T gives arrays (3, 15000)."""
    rows = []
    for name, parts, kind in candidates(track):
        per_client = {}
        for c in (1, 2, 3):
            if track == "T":
                f = union_flags([nat[p][c - 1] for p in parts])
            else:
                f = union_flags([nat[c][p] for p in parts])
            per_client[c] = f
        pooled = np.concatenate([per_client[c] for c in (1, 2, 3)])
        for c in (0, 1, 2, 3):
            f = pooled if c == 0 else per_client[c]
            n_win = (3 if c == 0 else 1) * NW
            rate_w = f.reshape(n_win, WIN).mean(axis=1).reshape(-1, NW)
            row = {"track": track, "method": name, "kind": kind, "client": c, "n_rows": int(f.size), "n_flags": int(f.sum()),
                   "flags_per_1000_rows": 1000.0 * float(f.mean()), "flag_rate": float(f.mean()),
                   "flag_rate_w2_20": float(rate_w[:, 1:20].mean()), "flag_rate_w21_25": float(rate_w[:, 20:25].mean())}
            if c == 2:
                row["knee_flag_rate_client2_w21_25"] = float(per_client[2].reshape(NW, WIN)[20:25].mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    return df


def per_family_table(track: str, df: pd.DataFrame, fam_col: str, role_col: str) -> pd.DataFrame:
    """C29 aggregate_counts pooled over clients and DEV windows per (family, role, truth, method)."""
    from agv_fl_security.olena29 import screen as scr
    keep = df.copy()
    g = scr.aggregate_counts(keep, [role_col, "truth", fam_col, "method", "kind"])
    g.insert(0, "track", track)
    g = g.rename(columns={fam_col: "family", role_col: "role", "mean_delay_s": "mean_delay_rows"})
    cols = ["track", "role", "truth", "family", "method", "kind", "n_windows", "n_eff", "n_true_events", "n_events_hit",
            "n_events_hit_clean_twin", "event_recall", "event_recall_clean_twin", "event_lift", "point_recall",
            "point_recall_clean_twin", "point_recall_lift", "point_precision", "point_f1", "fpr_untouched", "mean_delay_rows",
            "n_flag_total", "n_untouched", "n_flag_untouched"]
    return g[cols]


def macro_table(pf: pd.DataFrame, nat: pd.DataFrame) -> pd.DataFrame:
    """Macro means over families (families with >= 1 true event for the event / point-recall metrics, all for FPR)."""
    rows = []
    for (track, role, truth, method, kind), g in pf.groupby(["track", "role", "truth", "method", "kind"], sort=False):
        ev = g[g.n_true_events > 0]
        n_all = nat[(nat.track == track) & (nat.method == method) & (nat.client == 0)].iloc[0]
        kn = nat[(nat.track == track) & (nat.method == method) & (nat.client == 2)].iloc[0]
        pooled_untouched = g.n_untouched.sum()
        rows.append({
            "track": track, "role": role, "truth": truth, "method": method, "kind": kind,
            "n_families": int(g.family.nunique()), "n_families_with_events": int(ev.family.nunique()),
            "mean_event_lift": float(ev.event_lift.mean()) if len(ev) else np.nan,
            "mean_event_recall": float(ev.event_recall.mean()) if len(ev) else np.nan,
            "mean_point_recall_lift": float(ev.point_recall_lift.mean()) if len(ev) else np.nan,
            "mean_point_precision": float(ev.point_precision.mean()) if len(ev) else np.nan,
            "mean_point_recall": float(ev.point_recall.mean()) if len(ev) else np.nan,
            "mean_point_f1": float(ev.point_f1.mean()) if len(ev) else np.nan,
            "mean_fpr_untouched_macro": float(g.fpr_untouched.mean()),
            "pooled_fpr_untouched": float(g.n_flag_untouched.sum() / pooled_untouched) if pooled_untouched else np.nan,
            "mean_delay_rows": float(ev.mean_delay_rows.mean()) if ev.mean_delay_rows.notna().any() else np.nan,
            "natural_flags_per_1000_rows_pooled": float(n_all.flags_per_1000_rows),
            "natural_flags_per_1000_c1": float(nat[(nat.track == track) & (nat.method == method) & (nat.client == 1)].iloc[0].flags_per_1000_rows),
            "natural_flags_per_1000_c2": float(kn.flags_per_1000_rows),
            "natural_flags_per_1000_c3": float(nat[(nat.track == track) & (nat.method == method) & (nat.client == 3)].iloc[0].flags_per_1000_rows),
            "knee_flag_rate_client2_w21_25": float(kn.knee_flag_rate_client2_w21_25),
        })
    return pd.DataFrame(rows)


def family_sets(track: str, pf: pd.DataFrame, primary: bool = True) -> Tuple[List[str], List[str]]:
    """(families for criterion 1, role set for the DEV unchanged-row FPR)."""
    pr = pf[(pf.track == track) & (pf.truth == ("target" if track == "T" else "union"))]
    roles_rule = ["rule"]
    roles_all = ["rule", "control", "adaptive"]
    roles = roles_rule if primary else roles_all
    fams = sorted(pr[pr.role.isin(roles_rule) & (pr.n_true_events > 0)].family.unique())
    return fams, roles


def evaluate_rule(track: str, pf: pd.DataFrame, nat: pd.DataFrame, variant: str = "primary") -> pd.DataFrame:
    """Selection rule of hybrid_predeclare.md / hybrid_rule_interpretation.md, criteria (1)-(3), per hybrid.

    variant 'primary':  families = rule families; FPR over the rule families' DEV windows.
    variant 'sens_all_scenarios': criterion-1 families = rule families + (T: nothing extra / V: adaptive A-E);
                                  FPR over every DEV scenario of the track (T: + 2 voltage-only controls, V: + adaptive).
    """
    truth = "target" if track == "T" else "union"
    pr = pf[(pf.track == track) & (pf.truth == truth)]
    rule_roles = ["rule"] if variant == "primary" else (["rule"] if track == "T" else ["rule", "adaptive"])
    fpr_roles = ["rule"] if variant == "primary" else (["rule", "control"] if track == "T" else ["rule", "adaptive"])
    fams = sorted(pr[pr.role.isin(rule_roles) & (pr.n_true_events > 0) & (pr.method == TRACKS[track]["components"][0])].family.unique())
    lift = pr[pr.family.isin(fams)].pivot_table(index="family", columns="method", values="event_lift")

    def natf(m, client=0, col="flag_rate"):
        return float(nat[(nat.track == track) & (nat.method == m) & (nat.client == client)].iloc[0][col])

    def devfpr(m):
        g = pr[(pr.method == m) & pr.role.isin(fpr_roles)]
        return float(g.n_flag_untouched.sum() / g.n_untouched.sum())

    def crit(h: str, ref: str) -> Dict[str, Any]:
        """Criteria (1)-(3) of hybrid ``h`` against the comparator component ``ref``."""
        gain = lift[h] - lift[ref]
        n_gain = int((gain >= 0.10 - EPS).sum())
        n_loss = int((gain < -0.05 - EPS).sum())
        nat_h, nat_r = natf(h), natf(ref)
        dev_h, dev_r = devfpr(h), devfpr(ref)
        kn_h, kn_r = natf(h, 2, "knee_flag_rate_client2_w21_25"), natf(ref, 2, "knee_flag_rate_client2_w21_25")
        kn_thr = max(1.5 * kn_r, kn_r + 0.01)
        c1 = bool(n_gain >= 2 and n_loss == 0)
        c2a, c2b = bool(nat_h <= nat_r + 0.01 + EPS), bool(dev_h <= dev_r + 0.01 + EPS)
        c3 = bool(kn_h <= kn_thr + EPS)
        return {"gain": gain, "n_gain": n_gain, "n_loss": n_loss, "c1": c1, "nat_h": nat_h, "nat_r": nat_r, "dev_h": dev_h, "dev_r": dev_r,
                "c2a": c2a, "c2b": c2b, "kn_h": kn_h, "kn_r": kn_r, "kn_thr": kn_thr, "c3": c3, "passes": bool(c1 and c2a and c2b and c3)}

    rows = []
    for h, parts in TRACKS[track]["hybrids"].items():
        comps = list(parts)
        mean_lift = {c: float(lift[c].mean()) for c in comps}
        # best component: higher DEV mean event-recall lift over the track's families; ties: lower natural clean flag rate
        best = sorted(comps, key=lambda c: (-round(mean_lift[c], 12), natf(c)))[0]
        other = [c for c in comps if c != best][0]
        k, d = crit(h, best), crit(h, other)
        gain = k["gain"]
        rows.append({
            "track": track, "variant": variant, "hybrid": h, "components": " | ".join(comps), "best_component": best,
            "other_component": other, "n_rule_families": len(fams),
            "mean_lift_hybrid": float(lift[h].mean()), "mean_lift_best": mean_lift[best], "mean_lift_other": mean_lift[other],
            "mean_lift_gain_vs_best": float(gain.mean()),
            "n_families_gain_ge_0.10": k["n_gain"],
            "families_gain_ge_0.10": ";".join(f"{f}:{gain[f]:+.3f}" for f in fams if gain[f] >= 0.10 - EPS),
            "n_families_loss_gt_0.05": k["n_loss"],
            "families_loss_gt_0.05": ";".join(f"{f}:{gain[f]:+.3f}" for f in fams if gain[f] < -0.05 - EPS),
            "max_gain": float(gain.max()), "min_gain": float(gain.min()),
            "crit1_event_lift": k["c1"],
            "natural_fpr_hybrid": k["nat_h"], "natural_fpr_best": k["nat_r"], "natural_delta": k["nat_h"] - k["nat_r"],
            "crit2a_natural": k["c2a"],
            "dev_fpr_hybrid": k["dev_h"], "dev_fpr_best": k["dev_r"], "dev_delta": k["dev_h"] - k["dev_r"], "crit2b_dev_unchanged": k["c2b"],
            "crit2_clean_fpr": bool(k["c2a"] and k["c2b"]),
            "knee_rate_hybrid": k["kn_h"], "knee_rate_best": k["kn_r"], "knee_threshold": k["kn_thr"], "crit3_knee": k["c3"],
            "passes_rule": k["passes"],
            # DIAGNOSTIC ONLY (not the rule): the same criteria against the OTHER component of the union
            "diag_other_n_gain_ge_0.10": d["n_gain"], "diag_other_n_loss_gt_0.05": d["n_loss"], "diag_other_crit1": d["c1"],
            "diag_other_natural_delta": d["nat_h"] - d["nat_r"], "diag_other_dev_delta": d["dev_h"] - d["dev_r"],
            "diag_other_crit2": bool(d["c2a"] and d["c2b"]), "diag_other_knee_rate": d["kn_r"], "diag_other_crit3": d["c3"],
            "diag_other_passes": d["passes"],
        })
    return pd.DataFrame(rows)


def shortlist(rule: pd.DataFrame) -> Dict[str, List[str]]:
    """<= 2 per track.  Rank (not fixed by the predeclaration beyond 'ties: lower clean FPR, then simpler rule'): the
    criterion-1 quantity (mean DEV event-lift gain over the best component) descending; ties: lower natural clean FPR, then
    name (all hybrids are 2-component unions: equal complexity)."""
    out: Dict[str, List[str]] = {}
    for track, g in rule[rule.variant == "primary"].groupby("track"):
        ok = g[g.passes_rule].copy()
        ok["_k"] = list(zip(-ok.mean_lift_gain_vs_best.round(9), ok.natural_fpr_hybrid.round(9), ok.hybrid))
        out[track] = [r.hybrid for r in ok.sort_values("_k").head(2).itertuples()]
    for t in TRACKS:
        out.setdefault(t, [])
    return out


# ------------------------------------------------------------------------------------------------ provenance
def input_files(track_v_clients: Sequence[int] = (1, 2, 3)) -> List[Path]:
    from agv_fl_security.olena30 import trackv as TV
    fs: List[Path] = [C30 / "protocols" / n for n in ("hybrid_predeclare.md", "hybrid_rule_interpretation.md", "protocol-c30.md")]
    det = C30 / "detection"
    idx = pd.read_csv(C29 / "synthetic_overlays" / "index.csv")
    dev_ids = list(idx[idx["set"] == "dev"].scenario_id)
    fs += [det / "per_window" / f"{s}.npz" for s in dev_ids]
    fs += [det / "clean_replay" / "clean_replay.npz", det / "dev_detection_perwindow.csv", det / "natural_fp_v2.csv",
           det / "knee_control_v2.csv"]
    lv = C30 / "our_methods" / "lvc"
    fs += [lv / "lvc_detection_perwindow.csv", lv / "natural_clean_summary.csv"]
    fs += [TV_PARTS_SAVED / f"c{k}_dev_{key}.json" for k in TV.FAULT_CLIENTS for key in TV.SCEN]
    fs += [TV_PARTS_SAVED / f"c{k}_natural.json" for k in track_v_clients]
    fs += [C29 / "synthetic_overlays" / "index.csv", C29 / "synthetic_overlays" / "_clean_reference.npz"]
    for s in dev_ids:
        fs += [C29 / "synthetic_overlays" / s / "overlay.npz", C29 / "synthetic_overlays" / s / "meta.json"]
    fs += [REPO / "data" / "My_Datasets_3client" / f"out_client{i}.csv" for i in (1, 2, 3)]
    fs += [TV.EVAL3, TV.FROZEN3, C30 / "native_notebook_snapshot" / "cell1_source.py"]
    return fs


def code_files() -> List[Path]:
    src = REPO / "src" / "agv_fl_security"
    return [src / "olena30" / n for n in ("hybrid_screen.py", "lvc.py", "trackv.py", "native_loader.py")] + \
           [src / "olena29" / n for n in ("screen.py", "synthetic.py")] + [REPO / "tests" / "test_olena30_hybrid.py"]


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------------ markdown
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "PASS" if v else "fail"
        if isinstance(v, (float, np.floating)):
            return "n/a" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def write_md(path: Path, pf: pd.DataFrame, macro: pd.DataFrame, nat: pd.DataFrame, rule: pd.DataFrame, sens: pd.DataFrame,
             sl: Dict[str, List[str]], ver: Dict[str, Any], discrepancies: List[str]) -> None:
    L: List[str] = []
    L.append("# Change 30 / B3 - DEV screen of the predeclared hybrid detectors\n")
    L.append("Frozen rule: `protocols/hybrid_predeclare.md` + `protocols/hybrid_rule_interpretation.md`. DEV only (C29 DEV windows 3, 8, 13, 18, clients 1 and 3) "
             "+ natural clean series (25 windows x 3 clients) + client-2 knee (windows 21-25). No TEST / CONFIRM data read. Hybrid = OR of component row "
             "flags (clean twin = OR of component clean twins); metrics = `olena29.screen.window_metrics / aggregate_counts`. Labels: Track T LVC `CAUSAL-POINT`, "
             "Olena V2 `RETRO-WINDOW`; Track V RCX8/VG8 gates causal residuals, Olena-on-V `RETRO-WINDOW`. Tracks are never pooled.\n")
    L.append("Reading caveat: the C29 event metric counts a flag up to 2 rows after an event end as a hit. A detector that flags only the return step of a slow "
             "drift/bump gets event lift 1.00 with delay = event length and point-F1 about 0 (RCX8 on S3/S4/ADA_D). Point-F1 and delay are printed next to event lift below.\n")
    L.append("## 1. Verdicts (primary rule)\n")
    L.append(f"Shortlist: Track T = {sl['T'] or 'EMPTY'}, Track V = {sl['V'] or 'EMPTY'}.\n")
    show = ["track", "hybrid", "best_component", "mean_lift_hybrid", "mean_lift_best", "n_families_gain_ge_0.10", "n_families_loss_gt_0.05", "crit1_event_lift",
            "natural_fpr_hybrid", "natural_fpr_best", "dev_fpr_hybrid", "dev_fpr_best", "crit2_clean_fpr", "knee_rate_hybrid", "knee_rate_best", "knee_threshold",
            "crit3_knee", "passes_rule"]
    L.append(md_table(rule[show], "{:.4f}") + "\n")
    L.append("Gain per family (hybrid minus best component, event-recall lift): gains >= +0.10 and losses > 0.05 listed per hybrid.\n")
    for _, r in rule.iterrows():
        L.append(f"- {r['track']} {r['hybrid']} (best component {r['best_component']}, other {r['other_component']}; mean lift {r['mean_lift_hybrid']:.3f} vs "
                 f"{r['mean_lift_best']:.3f}): gains >= 0.10: {r['families_gain_ge_0.10'] or 'none'}; losses > 0.05: {r['families_loss_gt_0.05'] or 'none'}")
    L.append("")
    dg = ["track", "hybrid", "other_component", "mean_lift_other", "diag_other_n_gain_ge_0.10", "diag_other_n_loss_gt_0.05", "diag_other_crit1",
          "diag_other_natural_delta", "diag_other_dev_delta", "diag_other_crit2", "diag_other_knee_rate", "diag_other_crit3", "diag_other_passes"]
    L.append("Diagnostic only (NOT the rule): the same criteria against the OTHER component of each union (the rule compares with the best component only; "
             "this shows which verdicts depend on the best-component definition).\n")
    L.append(md_table(rule[dg], "{:.4f}") + "\n")
    L.append("Policies H9 / H10 are repair/forecast policies on the same flag sets: on detection H9 = H7T and H10 = H5T (not screened separately).\n")
    L.append("## 2. Sensitivity of the verdict to the family / FPR scope\n")
    show2 = ["track", "hybrid", "variant", "n_rule_families", "mean_lift_gain_vs_best", "n_families_gain_ge_0.10", "n_families_loss_gt_0.05", "crit1_event_lift",
             "dev_fpr_hybrid", "dev_fpr_best", "crit2b_dev_unchanged", "passes_rule"]
    L.append(md_table(pd.concat([rule, sens])[show2].sort_values(["track", "hybrid", "variant"]), "{:.4f}") + "\n")
    L.append("## 3. Macro means per candidate (rule families; event lift / point-recall lift / point P / R / F1 / unchanged-row FPR / delay)\n")
    for track, truth in (("T", "target"), ("V", "union")):
        m = macro[(macro.track == track) & (macro.role == "rule") & (macro.truth == truth)]
        cols = ["method", "kind", "n_families_with_events", "mean_event_lift", "mean_point_recall_lift", "mean_point_precision", "mean_point_recall",
                "mean_point_f1", "pooled_fpr_untouched", "mean_delay_rows", "natural_flags_per_1000_rows_pooled", "knee_flag_rate_client2_w21_25"]
        L.append(f"### Track {track} (truth = {truth})\n")
        L.append(md_table(m[cols]) + "\n")
        extra = macro[(macro.track == track) & (macro.role != "rule") & (macro.truth == truth)]
        if len(extra):
            L.append(f"Reported separately, excluded from the rule ({', '.join(sorted(extra.role.unique()))}):\n")
            L.append(md_table(extra[["role"] + cols]) + "\n")
    L.append("## 4. Per family: event lift / point-F1 / delay (rows) / unchanged-row FPR\n")
    for track, truth in (("T", "target"), ("V", "union")):
        p = pf[(pf.track == track) & (pf.truth == truth)]
        meths = [n for n, _, _ in candidates(track)]
        rows = []
        for (role, fam), g in p.groupby(["role", "family"], sort=False):
            r = {"role": role, "family": fam, "events": int(g.n_true_events.iloc[0])}
            for m in meths:
                x = g[g.method == m].iloc[0]
                d = "n/a" if np.isnan(x.mean_delay_rows) else f"{x.mean_delay_rows:.1f}"
                pf1 = "n/a" if np.isnan(x.point_f1) else f"{x.point_f1:.2f}"
                lf = "n/a" if np.isnan(x.event_lift) else f"{x.event_lift:+.2f}"
                r[m] = f"{lf} / {pf1} / {d} / {x.fpr_untouched:.3f}"
            rows.append(r)
        L.append(f"### Track {track}\n")
        L.append(md_table(pd.DataFrame(rows)) + "\n")
    L.append("## 5. Natural clean flags per 1000 rows (25 windows x 3 clients, no injection) and knee flag rate (client 2, windows 21-25)\n")
    nn = nat.copy()
    piv = nn.pivot_table(index=["track", "method", "kind"], columns="client", values="flags_per_1000_rows", sort=False)
    piv.columns = ["pooled", "client 1", "client 2", "client 3"]
    kn = nn[nn.client == 2].set_index(["track", "method", "kind"])["knee_flag_rate_client2_w21_25"]
    piv = piv.join(kn).reset_index()
    L.append(md_table(piv) + "\n")
    L.append("## 6. Input checks\n")
    L.append("Recomputed component counts vs the saved per-window counts (exact equality of the 17 count columns): "
             + "; ".join(f"{t}: {'ALL EQUAL' if v['all_equal'] else 'MISMATCH'}" for t, v in ver.items()) + ".\n")
    if discrepancies:
        L.append("Discrepancies / interpretation notes:\n")
        L += [f"- {d}" for d in discrepancies]
        L.append("")
    path.write_text("\n".join(L))


# ------------------------------------------------------------------------------------------------ assemble
def assemble() -> Dict[str, Any]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    t_df = pd.read_csv(HY / "dev_perwindow_trackT.csv")
    v_df = load_track_v_rows()
    assert set(t_df.window) == set(DEV_WINDOWS) and set(v_df.window) == set(DEV_WINDOWS)
    assert not (set(t_df.window) | set(v_df.window)) & set(TEST_WINDOWS)
    assert set(t_df["set"]) == {"dev"} and all("__dev__" in s for s in t_df.scenario_id)
    # ---- natural flags
    nt = np.load(SCRATCH / "natural_T.npz")
    nat_T = {k: nt[k] for k in nt.files}
    nat_V = {}
    for k in (1, 2, 3):
        z = np.load(SCRATCH / f"natural_V_c{k}.npz")
        nat_V[k] = {c: z[c] for c in z.files}
    nat = pd.concat([natural_table("T", nat_T), natural_table("V", nat_V)], ignore_index=True)
    ver = {"T": verify_track_t(t_df, nat_T), "V": verify_track_v(v_df, nat_V)}
    # ---- per-family
    t_df = t_df.assign(role=np.where(t_df.channel == "voltage", "control", "rule"))
    pf_T = per_family_table("T", t_df, "key", "role")
    pf_V = per_family_table("V", v_df, "scenario", "role")
    pf = pd.concat([pf_T, pf_V], ignore_index=True)
    # Track T control families: the voltage-mask rows are only meaningful for the controls; target-channel families have
    # truth 'target' only.  Track V truth 'V' rows are secondary (the rule uses the union of changed channels).
    pf.to_csv(HY / "dev_screen_per_family.csv", index=False)
    macro = macro_table(pf, nat)
    macro.to_csv(HY / "dev_screen_summary.csv", index=False)
    nat.to_csv(HY / "dev_natural_fp.csv", index=False)
    # ---- rule
    prim = pd.concat([evaluate_rule("T", pf, nat), evaluate_rule("V", pf, nat)], ignore_index=True)
    sens = pd.concat([evaluate_rule("T", pf, nat, "sens_all_scenarios"), evaluate_rule("V", pf, nat, "sens_all_scenarios")], ignore_index=True)
    sl = shortlist(prim)
    alias_rows = []
    for track, t in TRACKS.items():
        for pol, h in t["policy_aliases"].items():
            r = prim[(prim.track == track) & (prim.hybrid == h)].iloc[0].to_dict()
            r.update(hybrid=f"{pol} (policy of {h})", variant="alias_not_screened_separately")
            alias_rows.append(r)
    rule_out = pd.concat([prim, sens, pd.DataFrame(alias_rows)], ignore_index=True)
    rule_out["shortlisted"] = [(r.variant == "primary" and r.hybrid in sl[r.track]) for r in rule_out.itertuples()]
    rule_out.to_csv(HY / "rule_evaluation.csv", index=False)
    discrepancies = [
        "Rule-family count: both protocol texts say 'the 18 predeclared oblivious + honest scenarios' for Track V, but the oblivious (S1-S9, 9) and honest "
        "(SH2, SH3, H1, H2, 4) scenarios are 13; 18 = 13 + the 5 adaptive families A-E, which the same texts exclude from the rule. The primary rule therefore "
        "uses the 13 non-adaptive scenarios; the 18-scenario variant (adaptive included) is reported as `sens_all_scenarios`.",
        "Track V truth = union of the rows changed in any channel (as in report 12); the V-channel-mask rows are kept in the per-family CSV (truth = V) but "
        "are not used by the rule.",
        "VG8 gate = the current-speed gate only (`vg8_cs99`, LOSO q99); the variant with the wheel gate (`vg8_cs99_wh`) is not a predeclared component and is not used.",
        "Criterion (2) DEV FPR: primary = unchanged rows of the rule families' DEV windows (pooled); `sens_all_scenarios` adds the 2 voltage-only controls (T) / the "
        "5 adaptive families (V). Natural FPR = flags / rows pooled over 25 windows x 3 clients.",
        "Shortlist ranking when more than 2 hybrids pass is not fixed by the predeclaration; implemented as: larger mean event-lift gain over the best component, "
        "then lower natural clean FPR, then name.",
    ]
    write_md(HY / "DEV_SCREEN.md", pf, macro, nat, rule_out[rule_out.variant == "primary"].rename(columns=lambda c: c),
             rule_out[rule_out.variant == "sens_all_scenarios"], sl, ver, discrepancies)
    freeze = write_freeze(rule_out, sl, ver, discrepancies)
    return {"shortlist": sl, "verification": ver, "freeze": freeze}


def write_freeze(rule_out: pd.DataFrame, sl: Dict[str, List[str]], ver: Dict[str, Any], discrepancies: List[str]) -> Dict[str, Any]:
    prim = rule_out[rule_out.variant == "primary"]
    rule_numbers = {}
    for _, r in prim.iterrows():
        rule_numbers[f"{r.track}:{r.hybrid}"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()
                                                 if k not in ("track", "hybrid", "variant")}
    inputs = {rel(p): sha256_file(p) for p in input_files()}
    code = {rel(p): sha256_file(p) for p in code_files()}
    outputs = {rel(HY / n): sha256_file(HY / n) for n in ("dev_screen_per_family.csv", "dev_screen_summary.csv", "dev_natural_fp.csv",
                                                           "rule_evaluation.csv", "dev_perwindow_trackT.csv")}
    best = {f"{r.track}:{r.hybrid}": r.best_component for r in prim.itertuples()}
    freeze = {
        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": "Change 30 / B3 DEV screen of predeclared hybrid detectors",
        "shortlist": {"track_T": sl["T"], "track_V": sl["V"]},
        "shortlist_note": "empty list = no hybrid of that track passed criteria (1)-(3); then the strongest simple baseline is the final candidate "
                          "and the hybrid verdict for that track is NO-GO (hybrid_predeclare.md).",
        "policies_on_same_flag_sets": {"H10": "policy on H5T (Quantile | LVC): native repair on Quantile flags, flag-only for LVC",
                                       "H9": "policy on H7T (Consensus | LVC): native repair on Consensus flags, LVC-only flags not rewritten"},
        "best_component_per_candidate": best,
        "rule_numbers": rule_numbers,
        "ranking_rule_if_more_than_two_pass": "mean event-lift gain over best component (desc), then natural clean FPR (asc), then name",
        "discrepancies_and_interpretations": discrepancies,
        "verification_recomputed_vs_saved_counts": {t: v["all_equal"] for t, v in ver.items()},
        "data_scope_statement": "No TEST window (5, 10, 15, 20, 23) and no CONFIRM-set file were read or evaluated. Only the Change 29 DEV windows "
                                "(3, 8, 13, 18) of clients 1 and 3, the natural clean windows (all 25 windows x 3 clients, no injection) and the client-2 knee "
                                "(windows 21-25, no injection) were used. Saved Track T / Track V component outputs were read from DEV per-window files / DEV parts only; "
                                "the two shared CSVs that also hold TEST rows (C29 synthetic_overlays/index.csv, our_methods/lvc/lvc_detection_perwindow.csv) were "
                                "filtered to set == dev immediately after loading and no TEST row was evaluated or aggregated.",
        "inputs_sha256": inputs, "code_sha256": code, "outputs_sha256": outputs,
    }
    (C30 / "protocols" / "hybrid_freeze.json").write_text(json.dumps(freeze, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return freeze


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["trackT", "trackV", "assemble"])
    ap.add_argument("--client", type=int, default=1)
    ap.add_argument("--budget-s", type=float, default=540.0)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    HY.mkdir(parents=True, exist_ok=True)
    if a.stage == "trackT":
        run_track_t()
    elif a.stage == "trackV":
        run_track_v(a.client, a.budget_s, a.only)
    else:
        r = assemble()
        print(json.dumps({"shortlist": r["shortlist"], "verification": {t: v["all_equal"] for t, v in r["verification"].items()}}, indent=1))


if __name__ == "__main__":
    main()
