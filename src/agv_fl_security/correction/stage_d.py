"""Change 31 / Stage D: statistics and verdict (protocol sections 6-7 and 11).  Implements EXACTLY the tests of section 7 with the estimators of
section 11.1, the missing-data rule of 11.2, the dual block length and the LOCO fragility label of 11.3 and the freeze enforcement of 11.4.

Inputs
  --stage-a-dir   Stage A output: ``repair_perwindow.csv`` (per scenario / client / window / policy sums), ``detection_perwindow.csv``,
                  ``clean_series_perwindow.csv`` (full clean series, 3 x 25 windows x policy).
  --stage-b-dir   Stage B root (or its ``_collected`` folder): ``windows.parquet`` / ``windows.csv`` of ``stage_b_collect``.
Outputs (``--out``): ``hypothesis_tests.csv`` (one row per test component), ``verdict.json``, ``descriptive_*.csv`` (no verdict attached),
``STAGE_D_SUMMARY.md``.

Modes: ``confirm31`` (calls ``freeze_guard.require`` first; a missing required cell makes a test INCOMPLETE, section 11.2) and ``dev`` (the
same code on whatever cells exist; every output is labelled DEV-ONLY and no verdict is produced).

Statistics (section 6 Stage D + 11.1/11.3): every interval test is computed with block length L = 3 (A30-1) AND L = 1; 2000 draws; a fresh
``numpy.random.default_rng(31031)`` per test (the draw plan is cached per design size: identical to a fresh generator); a replicate draws
seeds with replacement and, for each client (stratum) independently, ONE circular moving-block draw over that client's window positions,
shared by all drawn seeds and by every column / family / policy of the test (joint draws).  The draw sequence is the one of
``detection.stats_blocks.block_boot_ci`` (``_block_draw`` is reused).  Positions are the design positions (5 INJ windows or 24 OOS windows);
cells that are zero-effective (repair tests) or absent are dropped inside a replicate.  Ratios are ratios of resampled cell means (numerator
and denominator drawn jointly).  A test PASSES only if its criterion holds under BOTH block lengths.  Comparisons are exact in IEEE arithmetic
(no tolerance).  LOCO / per-client point estimates are recomputed for every test; the verdict is labelled FRAGILE if any leave-one-client-out
subset reverses a passed point-estimate criterion of a mandatory test (A1, B1, C1, C2).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.detection.stats_blocks import _block_draw
from agv_fl_security.correction import freeze_guard as fg

# ------------------------------------------------------------------------------------------------ constants (protocol sections 5-7, 11)
RNG_SEED = 31031
N_BOOT = 2000
BLOCKS = (3, 1)
ALPHA = 0.05
SEQ = 30
ROWS_PER_WINDOW = 600 - SEQ
CONFIRM_CLIENTS = (1, 2, 3)
CONFIRM_WINDOWS = (4, 9, 14, 19, 24)
CONFIRM_SEEDS = (42, 1042, 2042)
OOS_WINDOWS = tuple(range(2, 26))
CLEAN_WINDOWS = tuple(range(1, 26))
PRIMARY = ("spike_a3", "spike_a8", "dropout_0", "step_p5", "offset_p2", "drift_p4")
PERSISTENT = ("step_p5", "offset_p2", "drift_p4")
ABRUPT = ("spike_a3", "spike_a8", "dropout_0")
VOLT_PERSISTENT = ("volt_step_1150", "volt_offset_460", "volt_drift_920")
POL_B = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE")
RI_COMPARATORS = ("RAW", "CONS", "QUANT", "LVCR", "H5T")
MANDATORY = ("A1", "B1", "C1", "C2")
GROUPS = ("A1", "A2", "B1", "B2", "C1", "C2", "C3", "D1", "D2", "DET", "S")
HYPOTHESES = {"H31-A": ("A1", "A2"), "H31-B": ("B1", "B2"), "H31-C": ("C1", "C2", "C3"), "H31-D": ("D1", "D2")}
RECALL_MIN = 0.90
SETS = ("INJ", "NEXT", "ALL", "BENIGN")
NETS = (1, 2, 3)


@dataclass(frozen=True)
class Design:
    mode: str = "confirm31"
    clients: Tuple[int, ...] = CONFIRM_CLIENTS
    inj: Tuple[int, ...] = CONFIRM_WINDOWS
    seeds: Tuple[int, ...] = CONFIRM_SEEDS
    oos: Tuple[int, ...] = OOS_WINDOWS
    clean_windows: Tuple[int, ...] = CLEAN_WINDOWS

    @property
    def strict(self) -> bool:
        return self.mode == "confirm31"

    @property
    def label(self) -> str:
        return "CONFIRM31" if self.strict else "DEV-ONLY"


# ================================================================================================= bootstrap engine
@dataclass(frozen=True)
class Plan:
    block: int
    n_boot: int
    seed_idx: np.ndarray                    # (B, S) indices of the drawn seeds
    win_idx: Tuple[np.ndarray, ...]         # per client (stratum): (B, W) indices of the drawn window positions


_PLAN_CACHE: Dict[Tuple, Plan] = {}


def make_plan(n_seeds: int, n_wins: Sequence[int], block: int, n_boot: int = N_BOOT, rng_seed: int = RNG_SEED) -> Plan:
    """The draw sequence of ``stats_blocks.block_boot_ci``: per replicate one seed draw with replacement, then for each client (sorted)
    one circular block draw over its windows.  A fresh ``default_rng(rng_seed)`` is used per distinct design size (cached)."""
    key = (int(n_seeds), tuple(int(n) for n in n_wins), int(block), int(n_boot), int(rng_seed))
    if key not in _PLAN_CACHE:
        rng = np.random.default_rng(rng_seed)
        pool = np.arange(n_seeds)
        seed_idx = np.empty((n_boot, n_seeds), dtype=np.int64)
        win_idx = [np.empty((n_boot, n), dtype=np.int64) for n in n_wins]
        for b in range(n_boot):
            seed_idx[b] = rng.choice(pool, size=n_seeds, replace=True)
            for ci, n in enumerate(n_wins):
                win_idx[ci][b] = _block_draw(n, rng, block)
        _PLAN_CACHE[key] = Plan(block, n_boot, seed_idx, tuple(win_idx))
    return _PLAN_CACHE[key]


def point_means(cols: np.ndarray) -> np.ndarray:
    """Mean over the cells where EVERY column is finite; cols: (K, S, C, W)."""
    fin = np.all(np.isfinite(cols), axis=0)
    n = int(fin.sum())
    if n == 0:
        return np.full(cols.shape[0], np.nan)
    return np.where(fin[None], cols, 0.0).sum(axis=(1, 2, 3)) / n


def replicate_means(cols: np.ndarray, plan: Plan) -> np.ndarray:
    """(B, K) means of the drawn cells (cells with a non-finite column are dropped from the replicate); NaN if no cell is left."""
    K, S, C, W = cols.shape
    fin = np.all(np.isfinite(cols), axis=0)
    vals = np.where(fin[None], cols, 0.0)
    B = plan.seed_idx.shape[0]
    acc = np.zeros((B, K))
    cnt = np.zeros(B)
    si = plan.seed_idx[:, :, None]
    for c in range(C):
        wi = plan.win_idx[c][:, None, :]
        acc += vals[:, si, c, wi].sum(axis=(2, 3)).T
        cnt += fin[si, c, wi].sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / np.where(cnt > 0, cnt, np.nan)[:, None]


def _ci(draws: np.ndarray) -> Tuple[float, float, int]:
    d = np.asarray(draws, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.quantile(d, [ALPHA / 2, 1 - ALPHA / 2])
    return float(lo), float(hi), int(len(d))


# ------------------------------------------------------------------------------------------------ cells
@dataclass
class Cube:
    names: List[str]
    cols: np.ndarray                      # (K, S, C, W), NaN where absent / excluded
    seeds: List[Any]
    clients: List[Any]
    windows: List[Any]
    expected: np.ndarray                  # (S, C, W)
    present: np.ndarray                   # (S, C, W): every column finite
    excluded: np.ndarray                  # (S, C, W): zero-effective cells (repair tests)

    @property
    def n_present(self) -> int:
        return int(self.present.sum())

    @property
    def n_expected(self) -> int:
        return int(self.expected.sum())

    @property
    def n_excluded(self) -> int:
        return int(self.excluded.sum())

    @property
    def missing(self) -> np.ndarray:
        return self.expected & ~self.present & ~self.excluded

    @property
    def n_missing(self) -> int:
        return int(self.missing.sum())

    def missing_detail(self, limit: int = 12) -> str:
        idx = np.argwhere(self.missing)
        s = [f"seed{self.seeds[i]}/c{self.clients[j]}/w{self.windows[k]}" for i, j, k in idx[:limit]]
        return ";".join(s) + (f";... +{len(idx) - limit}" if len(idx) > limit else "")


def build_cube(frame: pd.DataFrame, names: Sequence[str], seeds: Sequence[Any], clients: Sequence[Any], windows: Sequence[Any],
               strict: bool, excl_col: str = "_excl") -> Cube:
    """Cube of cell values from a long frame (keys seed / client / window).  strict: the axes are the design axes and every cell of the
    grid is expected; otherwise (DEV) the axes are the values present and only present cells are expected."""
    names = list(names)
    fr = frame.copy()
    if excl_col not in fr.columns:
        fr[excl_col] = False
    if len(fr) and fr.duplicated(["seed", "client", "window"]).any():
        raise ValueError("duplicate (seed, client, window) cells in a Stage D frame")
    if not strict:
        seeds = sorted(fr.seed.unique()) if len(fr) else []
        clients = sorted(fr.client.unique()) if len(fr) else []
        windows = sorted(fr.window.unique()) if len(fr) else []
    seeds, clients, windows = list(seeds), list(clients), list(windows)
    S, C, W = len(seeds), len(clients), len(windows)
    cols = np.full((len(names), S, C, W), np.nan)
    excluded = np.zeros((S, C, W), dtype=bool)
    if len(fr) and S and C and W:
        si = fr.seed.map({v: i for i, v in enumerate(seeds)})
        ci = fr.client.map({v: i for i, v in enumerate(clients)})
        wi = fr.window.map({v: i for i, v in enumerate(windows)})
        ok = (si.notna() & ci.notna() & wi.notna()).to_numpy()
        f = fr[ok]
        si_, ci_, wi_ = (x[ok].astype(int).to_numpy() for x in (si, ci, wi))
        arr = f[names].to_numpy(dtype=np.float64).T.copy()
        ex = f[excl_col].to_numpy(dtype=bool)
        arr[:, ex] = np.nan
        cols[:, si_, ci_, wi_] = arr
        excluded[si_[ex], ci_[ex], wi_[ex]] = True
    present = np.all(np.isfinite(cols), axis=0) if len(names) else np.zeros((S, C, W), dtype=bool)
    expected = np.ones((S, C, W), dtype=bool) if strict else (present | excluded)
    return Cube(names, cols, seeds, clients, windows, expected, present, excluded)


# ------------------------------------------------------------------------------------------------ evaluation of one cube / statistic
def _scalar(x: Any) -> float:
    return float(np.asarray(x, dtype=np.float64).reshape(-1)[0]) if np.size(x) else float("nan")


def evaluate_cube(cube: Cube, stat: Callable[[np.ndarray], np.ndarray], n_boot: int = N_BOOT) -> Dict[str, Any]:
    """Point estimate, percentile CIs under L = 3 and L = 1, LOCO and per-client point estimates of ``stat`` (a function of the vector of
    cell means ``m[..., K]``)."""
    K, S, C, W = cube.cols.shape
    ev: Dict[str, Any] = {"est": float("nan")}
    for L in BLOCKS:
        ev.update({f"lo_L{L}": float("nan"), f"hi_L{L}": float("nan"), f"nboot_valid_L{L}": 0})
    for c in CONFIRM_CLIENTS:
        ev[f"loco_drop_c{c}"] = float("nan")
        ev[f"client_c{c}"] = float("nan")
    if cube.n_present == 0 or S == 0 or C == 0 or W == 0:
        return ev
    with np.errstate(all="ignore"):
        ev["est"] = _scalar(stat(point_means(cube.cols)))
        for L in BLOCKS:
            plan = make_plan(S, [W] * C, L, n_boot)
            lo, hi, nv = _ci(stat(replicate_means(cube.cols, plan)))
            ev[f"lo_L{L}"], ev[f"hi_L{L}"], ev[f"nboot_valid_L{L}"] = lo, hi, nv
        for j, c in enumerate(cube.clients):
            keep = [i for i in range(C) if i != j]
            if c in CONFIRM_CLIENTS:
                ev[f"loco_drop_c{c}"] = _scalar(stat(point_means(cube.cols[:, :, keep, :]))) if keep else float("nan")
                ev[f"client_c{c}"] = _scalar(stat(point_means(cube.cols[:, :, [j], :])))
    return ev


@dataclass(frozen=True)
class Crit:
    text: str
    ci_ok: Callable[[float, float], bool]
    point_ok: Callable[[float], bool]
    est_ok: Optional[Callable[[float], bool]] = None


CRIT = {
    "A1": Crit("est <= 0.50 and upper < 0.75", lambda lo, hi: hi < 0.75, lambda e: e <= 0.50, lambda e: e <= 0.50),
    "A2": Crit("est <= 0.80 and upper < 0.90", lambda lo, hi: hi < 0.90, lambda e: e <= 0.80, lambda e: e <= 0.80),
    "B1": Crit("upper <= +0.25", lambda lo, hi: hi <= 0.25, lambda e: e <= 0.25),
    "B2": Crit("upper <= 1.10", lambda lo, hi: hi <= 1.10, lambda e: e <= 1.10),
    "C1": Crit("upper <= 1.10", lambda lo, hi: hi <= 1.10, lambda e: e <= 1.10),
    "C3": Crit("upper < 1.0", lambda lo, hi: hi < 1.0, lambda e: e < 1.0),
    "D1": Crit("upper < 1.0", lambda lo, hi: hi < 1.0, lambda e: e < 1.0),
    "D2": Crit("upper <= 1.10", lambda lo, hi: hi <= 1.10, lambda e: e <= 1.10),
    "S": Crit("SAFE iff upper <= 0.25", lambda lo, hi: hi <= 0.25, lambda e: e <= 0.25),
}


def _fin(x: Any) -> bool:
    return x is not None and bool(np.isfinite(x))


def judge(ev: Dict[str, Any], crit: Crit) -> Dict[str, Any]:
    """Pass flags per block length, the combined flag (both must pass) and the LOCO reversal of the point-estimate criterion.  A LOCO value
    that is undefined (no estimable cell left) is not counted as a reversal."""
    nan = float("nan")
    est = ev.get("est", nan)
    out: Dict[str, Any] = {}
    for L in BLOCKS:
        lo, hi = ev.get(f"lo_L{L}", nan), ev.get(f"hi_L{L}", nan)
        out[f"pass_L{L}"] = None if not (_fin(est) and _fin(lo) and _fin(hi)) else bool(
            crit.ci_ok(lo, hi) and (crit.est_ok is None or crit.est_ok(est)))
    out["pass_both"] = None if (out["pass_L3"] is None or out["pass_L1"] is None) else bool(out["pass_L3"] and out["pass_L1"])
    out["point_ok"] = bool(crit.point_ok(est)) if _fin(est) else None
    defined = [ev.get(f"loco_drop_c{c}", nan) for c in CONFIRM_CLIENTS]
    defined = [v for v in defined if _fin(v)]
    out["loco_reversed"] = bool(out["point_ok"] and any(not crit.point_ok(v) for v in defined))
    return out


COLUMNS = ["label", "test_id", "group", "hypothesis", "role", "mandatory", "family", "comparator", "net", "statistic", "criterion", "est",
           "lo_L3", "hi_L3", "lo_L1", "hi_L1", "pass_est_point", "pass_L3", "pass_L1", "pass_both", "status", "status_reason",
           "n_cells_expected", "n_cells_used", "n_cells_excluded_zero_eff", "n_zero_eff_cells_kept", "n_rows", "n_missing", "missing_detail",
           "loco_drop_c1", "loco_drop_c2", "loco_drop_c3", "client_c1", "client_c2", "client_c3", "loco_reversed", "nboot_valid_L3",
           "nboot_valid_L1", "n_boot", "rng_seed", "note"]
HYP_OF = {"A1": "H31-A", "A2": "H31-A", "B1": "H31-B", "B2": "H31-B", "C1": "H31-C", "C2": "H31-C", "C3": "H31-C", "D1": "H31-D",
          "D2": "H31-D"}


def make_row(design: Design, *, test_id: str, group: str, family: str = "", comparator: str = "", net: Optional[int] = None,
             statistic: str = "", role: str = "verdict", crit: Optional[Crit] = None, ev: Optional[Dict[str, Any]] = None,
             cube: Optional[Cube] = None, n_rows: Optional[float] = None, n_zero_eff_kept: Optional[int] = None, note: str = "",
             n_boot: int = N_BOOT) -> Dict[str, Any]:
    ev = ev or {}
    row: Dict[str, Any] = {c: float("nan") for c in COLUMNS}
    row.update({"label": design.label, "test_id": test_id, "group": group, "hypothesis": HYP_OF.get(group, ""), "role": role,
                "mandatory": group in MANDATORY, "family": family, "comparator": comparator, "net": net, "statistic": statistic,
                "criterion": crit.text if crit else "", "n_boot": n_boot, "rng_seed": RNG_SEED, "note": note,
                "status_reason": "", "missing_detail": ""})
    row.update({k: v for k, v in ev.items() if k in COLUMNS})
    if cube is not None:
        row.update({"n_cells_expected": cube.n_expected, "n_cells_used": cube.n_present, "n_cells_excluded_zero_eff": cube.n_excluded,
                    "n_missing": cube.n_missing, "missing_detail": cube.missing_detail()})
    if n_rows is not None:
        row["n_rows"] = n_rows
    if n_zero_eff_kept is not None:
        row["n_zero_eff_cells_kept"] = n_zero_eff_kept
    if crit is not None and ev:
        j = judge(ev, crit)
        row.update({"pass_est_point": j["point_ok"], "pass_L3": j["pass_L3"], "pass_L1": j["pass_L1"], "pass_both": j["pass_both"],
                    "loco_reversed": j["loco_reversed"]})
    row["status"], row["status_reason"] = _status(design, row, cube)
    return row


def _status(design: Design, row: Dict[str, Any], cube: Optional[Cube]) -> Tuple[str, str]:
    if row.get("role") == "report":
        return "REPORTED", ("no verdict attached" if (cube is None or cube.n_present) else "no cell")
    if cube is not None and design.strict and cube.n_missing > 0:
        return "INCOMPLETE", f"{cube.n_missing} required cell(s) missing"
    if cube is not None and cube.n_present == 0:
        return ("INCOMPLETE", "no estimable cell") if design.strict else ("NO_DATA", "no cell in the DEV data")
    if row["pass_both"] is None or (isinstance(row["pass_both"], float) and np.isnan(row["pass_both"])):
        return ("INCOMPLETE", "statistic not estimable") if design.strict else ("NO_DATA", "statistic not estimable")
    return ("PASS" if bool(row["pass_both"]) else "FAIL"), ""


# ================================================================================================= Stage A tests (repair)
def sa_frame(rep: pd.DataFrame, family: str, policies: Sequence[str], channel: Optional[str] = None) -> pd.DataFrame:
    """Per (client, window) cell of ``family``: sae_<policy> = sum |repaired - clean| over the E rows (>= 30), n = their number
    (EFFECTIVE rows; for the voltage controls the V-EFFECTIVE rows).  seed is constant (Stage A has no seed dimension)."""
    d = rep[(rep.key == family) & rep.policy.isin(list(policies))]
    if channel is not None:
        d = d[d.channel == channel]
    cols = ["seed", "client", "window", "n"] + [f"sae_{p}" for p in policies] + ["_excl"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    sae = d.pivot_table(index=["client", "window"], columns="policy", values="sae_on_corrupted", aggfunc="first")
    n = d.pivot_table(index=["client", "window"], columns="policy", values="n_on_corrupted", aggfunc="first")
    if (n.max(axis=1) != n.min(axis=1)).any():
        raise ValueError(f"{family}: n_on_corrupted differs between policies in a cell")
    fr = pd.DataFrame({"n": n.max(axis=1)}).reset_index()
    fr.insert(0, "seed", 0)
    for p in policies:
        fr[f"sae_{p}"] = fr.set_index(["client", "window"]).index.map(sae[p]) if p in sae.columns else np.nan
    fr["_excl"] = (fr.n == 0)
    return fr[cols]


def _sa_cube(rep: pd.DataFrame, design: Design, family: str, policies: Sequence[str], channel: Optional[str] = None) -> Cube:
    fr = sa_frame(rep, family, policies, channel)
    return build_cube(fr, [f"sae_{p}" for p in policies] + ["n"], (0,), design.clients, design.inj, design.strict)


def _n_rows_sa(cube: Cube) -> float:
    i = cube.names.index("n")
    v = cube.cols[i][cube.present]
    return float(np.nansum(v))


def test_a1(rep: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for f in PERSISTENT:
        for X in ("QUANT", "CONS"):
            cube = _sa_cube(rep, design, f, ("C31", X))
            ev = evaluate_cube(cube, lambda m: m[..., 0] / m[..., 1], n_boot)
            note = "voltage-assisted C31 vs a target-only comparator (information-asymmetric); expected for any voltage-based reconstruction"
            out.append(make_row(design, test_id=f"A1:{f}:C31/{X}", group="A1", family=f, comparator=X, statistic="sum|err| C31 / sum|err| X on EFFECTIVE rows",
                                crit=CRIT["A1"], ev=ev, cube=cube, n_rows=_n_rows_sa(cube), note=note, n_boot=n_boot))
    return out


def test_b1(rep: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for f in ABRUPT:
        cube = _sa_cube(rep, design, f, ("C31", "QUANT"))
        ev = evaluate_cube(cube, lambda m: (m[..., 0] - m[..., 1]) / m[..., 2], n_boot)
        i0, i1 = 0, 1
        pres = cube.present
        ident = bool(pres.any() and np.array_equal(cube.cols[i0][pres], cube.cols[i1][pres]))
        note = ("IDENTITY by construction: C31 == QUANT on every used cell (LVC cannot fire on isolated spikes)" if ident
                else "C31 differs from QUANT on at least one cell")
        out.append(make_row(design, test_id=f"B1:{f}:C31-QUANT", group="B1", family=f, comparator="QUANT",
                            statistic="(sum|err| C31 - sum|err| QUANT) / n on EFFECTIVE rows [levels]", crit=CRIT["B1"], ev=ev, cube=cube,
                            n_rows=_n_rows_sa(cube), note=note, n_boot=n_boot))
    return out


def _sa_cube_B1(rep: pd.DataFrame, design: Design, family: str, channel: Optional[str] = None) -> Cube:
    fr = sa_frame(rep, family, ("C31", "QUANT"), channel)
    return build_cube(fr, ["sae_C31", "sae_QUANT", "n"], (0,), design.clients, design.inj, design.strict)


def test_s(rep: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for f in VOLT_PERSISTENT:
        cube = _sa_cube_B1(rep, design, f, channel="voltage")
        ev = evaluate_cube(cube, lambda m: (m[..., 0] - m[..., 1]) / m[..., 2], n_boot)
        out.append(make_row(design, test_id=f"S:{f}:C31-QUANT", group="S", family=f, comparator="QUANT",
                            statistic="level MAE damage (C31 - QUANT) over V-corrupted rows [levels]", crit=CRIT["S"], ev=ev, cube=cube,
                            n_rows=_n_rows_sa(cube), note="voltage-trust safety boundary (predeclared; expected UNSAFE); not part of GO/CONDITIONAL GO",
                            n_boot=n_boot))
    return out


# ================================================================================================= Stage B tests (forecasting)
FC_KEY = ["seed", "client", "window"]


def fc_frame(win: pd.DataFrame, family: str, policy: str, wset: str, cols: Sequence[str]) -> pd.DataFrame:
    """Cells (seed, client-stratum, window) of one (family, policy, window set).  Stratum = the ATTACKED client of the scenario
    ``<family>__c<k>``; no-fault cells use the client itself.  BENIGN = per (seed, attacked client, step) the mean over the two other clients."""
    cols = list(cols)
    d = win[win.policy == policy]
    if family == "nofault":
        d = d[(d.scenario == "nofault") & d.in_OOS.astype(bool)]
        out = d[["seed", "client", "fl_step"] + cols].rename(columns={"fl_step": "window"})
    else:
        d = d[d.family == family]
        if wset in ("INJ", "NEXT", "ALL"):
            d = d[d["in_" + wset].astype(bool)]
            out = d[["seed", "client", "fl_step"] + cols].rename(columns={"fl_step": "window"})
        elif wset == "BENIGN":
            d = d[d.in_BENIGN.astype(bool)]
            out = d.groupby(["seed", "attacked_client", "fl_step"], as_index=False)[cols].mean().rename(
                columns={"attacked_client": "client", "fl_step": "window"})
        else:
            raise ValueError(wset)
    return out.reset_index(drop=True)


def _wins(design: Design, wset: str) -> Sequence[int]:
    if wset == "INJ":
        return design.inj
    if wset == "NEXT":
        return tuple(w + 1 for w in design.inj)
    return design.oos


def _zero_eff_kept(win: pd.DataFrame, family: str, policy: str) -> int:
    d = win[(win.family == family) & (win.policy == policy) & win.in_INJ.astype(bool)]
    if d.empty or "n_eff_valid" not in d.columns:
        return 0
    g = d.groupby(["client", "fl_step"]).n_eff_valid.max()
    return int((g == 0).sum())


def forecast_ratio(win: pd.DataFrame, design: Design, family: str, num: str, den: str, net: int, wset: str = "INJ") -> Tuple[Cube, Dict[str, Any]]:
    cn = f"mse_net{net}"
    a = fc_frame(win, family, num, wset, [cn]).rename(columns={cn: "num"})
    b = fc_frame(win, family, den, wset, [cn]).rename(columns={cn: "den"})
    fr = a.merge(b, on=FC_KEY, how="outer")
    cube = build_cube(fr, ["num", "den"], design.seeds, design.clients, _wins(design, wset), design.strict)
    return cube, {"rows": float(cube.n_present * ROWS_PER_WINDOW)}


def test_forecast_family(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for net, grp, role in ((2, "A2", "verdict"), (3, "A2", "replication")):
        for f in PERSISTENT:
            for X in ("QUANT", "CONS"):
                cube, aux = forecast_ratio(win, design, f, "C31", X, net)
                ev = evaluate_cube(cube, lambda m: m[..., 0] / m[..., 1], n_boot)
                tid = f"A2:{f}:C31/{X}" if net == 2 else f"A2-NET3:{f}:C31/{X}"
                out.append(make_row(design, test_id=tid, group=grp if net == 2 else "A2_NET3", family=f, comparator=X, net=net,
                                    statistic=f"mean Net{net} MSE C31 / mean Net{net} MSE X (INJ cells)", role=role, crit=CRIT["A2"], ev=ev,
                                    cube=cube, n_rows=aux["rows"], n_zero_eff_kept=_zero_eff_kept(win, f, "C31"),
                                    note="forecasting contribution vs target-only repair; NOT a claim of superiority over persistence" +
                                         ("" if net == 2 else "; Net3 replication, no verdict attached"), n_boot=n_boot))
    for f in ABRUPT:
        cube, aux = forecast_ratio(win, design, f, "C31", "QUANT", 2)
        ev = evaluate_cube(cube, lambda m: m[..., 0] / m[..., 1], n_boot)
        pres = cube.present
        ident = bool(pres.any() and np.array_equal(cube.cols[0][pres], cube.cols[1][pres]))
        out.append(make_row(design, test_id=f"B2:{f}:C31/QUANT", group="B2", family=f, comparator="QUANT", net=2,
                            statistic="mean Net2 MSE C31 / mean Net2 MSE QUANT (INJ cells)", crit=CRIT["B2"], ev=ev, cube=cube, n_rows=aux["rows"],
                            n_zero_eff_kept=_zero_eff_kept(win, f, "C31"),
                            note=("IDENTITY by construction: C31 and QUANT forecasts are bit-identical on every cell" if ident else ""), n_boot=n_boot))
    return out


def test_nofault(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for grp, X in (("C1", "RAW"), ("D1", "VREC")):
        cube, aux = forecast_ratio(win, design, "nofault", "C31", X, 2, "OOS")
        ev = evaluate_cube(cube, lambda m: m[..., 0] / m[..., 1], n_boot)
        out.append(make_row(design, test_id=f"{grp}:nofault:C31/{X}", group=grp, family="nofault", comparator=X, net=2,
                            statistic="mean Net2 MSE C31 / mean Net2 MSE X, no-fault OOS steps 2-25", crit=CRIT[grp], ev=ev, cube=cube,
                            n_rows=aux["rows"], note=("C1 replicates already-observed clean runs (QUANT-like behaviour)" if grp == "C1" else
                                                      "D1: gated reconstruction vs ungated voltage reconstruction on untouched data"), n_boot=n_boot))
    return out


def ri_cube(win: pd.DataFrame, design: Design, policies: Sequence[str], families: Sequence[str] = PRIMARY) -> Cube:
    """Joint cube for RI: columns ``<policy>|<family>`` = Net2 INJ MSE and ``ref`` = RAW no-fault Net2 MSE of the same (seed, client, window)."""
    fr: Optional[pd.DataFrame] = None
    ref_parts = []
    for f in families:
        for p in policies:
            x = fc_frame(win, f, p, "INJ", ["mse_net2", "ref_raw_mse_net2"])
            ref_parts.append(x[FC_KEY + ["ref_raw_mse_net2"]])
            x = x[FC_KEY + ["mse_net2"]].rename(columns={"mse_net2": f"{p}|{f}"})
            fr = x if fr is None else fr.merge(x, on=FC_KEY, how="outer")
    if fr is None:
        fr = pd.DataFrame(columns=FC_KEY)
    refs = pd.concat(ref_parts, ignore_index=True) if ref_parts else pd.DataFrame(columns=FC_KEY + ["ref_raw_mse_net2"])
    refs = refs.groupby(FC_KEY, as_index=False)["ref_raw_mse_net2"].first().rename(columns={"ref_raw_mse_net2": "ref"})
    fr = fr.merge(refs, on=FC_KEY, how="outer")
    names = [f"{p}|{f}" for f in families for p in policies] + ["ref"]
    for n in names:
        if n not in fr.columns:
            fr[n] = np.nan
    return build_cube(fr, names, design.seeds, design.clients, design.inj, design.strict)


def ri_stat(names: Sequence[str], num_pol: str, den_pol: Optional[str], families: Sequence[str] = PRIMARY) -> Callable[[np.ndarray], np.ndarray]:
    """RI_p = exp(mean_f log(M_{p,f} / M_ref)) with M = mean over cells; statistic RI_num / RI_den (RI_num alone if ``den_pol`` is None)."""
    ix = {n: i for i, n in enumerate(names)}
    ref = ix["ref"]
    a = [ix[f"{num_pol}|{f}"] for f in families]
    b = [ix[f"{den_pol}|{f}"] for f in families] if den_pol else None

    def ri(m: np.ndarray, idx: List[int]) -> np.ndarray:
        return np.exp(np.mean(np.log(m[..., idx] / m[..., ref][..., None]), axis=-1))

    return (lambda m: ri(m, a) / ri(m, b)) if b else (lambda m: ri(m, a))


def test_ri(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    out = []
    for grp, X in [("C3", x) for x in RI_COMPARATORS] + [("D2", "VREC")]:
        cube = ri_cube(win, design, ("C31", X))
        stat = ri_stat(cube.names, "C31", X)
        ev = evaluate_cube(cube, stat, n_boot)
        kept = sum(_zero_eff_kept(win, f, "C31") for f in PRIMARY)
        out.append(make_row(design, test_id=f"{grp}:RI_C31/RI_{X}", group=grp, family="6 primary families", comparator=X, net=2,
                            statistic="RI_C31 / RI_X (geometric mean over families of mean Net2 INJ MSE / mean RAW-nofault MSE; joint draws)",
                            crit=CRIT[grp], ev=ev, cube=cube, n_rows=float(cube.n_present * ROWS_PER_WINDOW * len(PRIMARY)), n_zero_eff_kept=kept,
                            note=("same-information baseline (ungated voltage reconstruction)" if grp == "D2" else ""), n_boot=n_boot))
    return out


def test_volt_b(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> List[Dict[str, Any]]:
    """Secondary report (no verdict): Stage B ``volt_step_1150`` Net2 C31 / QUANT on INJ."""
    if not (win.family == "volt_step_1150").any():
        return []
    cube, aux = forecast_ratio(win, design, "volt_step_1150", "C31", "QUANT", 2)
    ev = evaluate_cube(cube, lambda m: m[..., 0] / m[..., 1], n_boot)
    return [make_row(design, test_id="S_B:volt_step_1150:C31/QUANT", group="S_B", family="volt_step_1150", comparator="QUANT", net=2,
                     statistic="mean Net2 MSE C31 / QUANT (INJ), voltage-compromise secondary", role="report", crit=None, ev=ev, cube=cube,
                     n_rows=aux["rows"], note="secondary report, no verdict", n_boot=n_boot)]


# ================================================================================================= deterministic tests (C2, detection)
def _clean_sums(clean: pd.DataFrame, pol: str, drop: Optional[int] = None, only: Optional[int] = None) -> Tuple[float, float, int]:
    d = clean[clean.policy == pol]
    if drop is not None:
        d = d[d.client != drop]
    if only is not None:
        d = d[d.client == only]
    n = float(d.n_rows.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    return 1000.0 * float(d.n_changed.sum()) / n, float(d.sae_vs_clean.sum()) / n, int(len(d))


def test_c2(clean: pd.DataFrame, design: Design) -> List[Dict[str, Any]]:
    out = []
    exp_n = len(CONFIRM_CLIENTS) * len(design.clean_windows)
    specs = [("C2a", "rows changed per 1000 (C31 - QUANT)", 1.0, 0), ("C2b", "MAE vs clean over all rows (C31 - QUANT) [levels]", 0.005, 1)]
    for tid, stat_txt, thr, k in specs:
        c31, q = _clean_sums(clean, "C31"), _clean_sums(clean, "QUANT")
        n_present = min(c31[2], q[2])
        n_expected = exp_n if design.strict else n_present
        miss = max(n_expected - n_present, 0)
        est = c31[k] - q[k] if n_present else float("nan")
        ev: Dict[str, Any] = {"est": est}
        for L in BLOCKS:
            ev.update({f"lo_L{L}": est, f"hi_L{L}": est})
        for c in CONFIRM_CLIENTS:
            a, b = _clean_sums(clean, "C31", drop=c), _clean_sums(clean, "QUANT", drop=c)
            ev[f"loco_drop_c{c}"] = a[k] - b[k] if (a[2] and b[2]) else float("nan")
            a, b = _clean_sums(clean, "C31", only=c), _clean_sums(clean, "QUANT", only=c)
            ev[f"client_c{c}"] = a[k] - b[k] if (a[2] and b[2]) else float("nan")
        crit = Crit(f"deterministic: est <= {thr}", lambda lo, hi, t=thr: hi <= t, lambda e, t=thr: e <= t, lambda e, t=thr: e <= t)
        ok = None if not _fin(est) else bool(est <= thr)
        j = judge(ev, crit)
        row = make_row(design, test_id=f"{tid}:C31-QUANT", group="C2", family="full clean series 3x25", comparator="QUANT", statistic=stat_txt,
                       crit=crit, ev=ev, n_rows=float(n_present * 600), note="deterministic (no bootstrap); " +
                       ("IDENTITY: C31 equals QUANT on the clean series" if (_fin(est) and est == 0.0) else "C31 differs from QUANT"), n_boot=0)
        row.update({"n_cells_expected": n_expected, "n_cells_used": n_present, "n_missing": miss, "pass_L3": ok, "pass_L1": ok, "pass_both": ok,
                    "pass_est_point": j["point_ok"], "loco_reversed": j["loco_reversed"], "rng_seed": float("nan")})
        row["status"], row["status_reason"] = (("INCOMPLETE", f"{miss} clean window(s) missing") if (design.strict and miss > 0) else
                                               (("INCOMPLETE" if design.strict else "NO_DATA", "no clean series") if n_present == 0 else
                                                ("PASS" if ok else "FAIL", "")))
        out.append(row)
    return out


def test_detection(det: pd.DataFrame, clean: pd.DataFrame, design: Design) -> List[Dict[str, Any]]:
    out = []
    d = det[(det.channel == "target") & (det.truth == "target")]
    exp_cells = len(design.clients) * len(design.inj)
    for method, fams in (("LVC", PERSISTENT), ("QUANT", ABRUPT)):
        for f in fams:
            x = d[(d.key == f) & (d.method == method)]
            n_true, n_hit = float(x.n_true_events.sum()), float(x.n_events_hit.sum())
            rec = n_hit / n_true if n_true > 0 else float("nan")
            miss = max(exp_cells - len(x), 0) if design.strict else 0
            ok = None if not _fin(rec) else bool(rec >= RECALL_MIN)
            row = make_row(design, test_id=f"DET:{method}:{f}", group="DET", family=f, comparator=method, statistic="event recall (event-weighted pool)",
                           crit=Crit("event recall >= 0.90", lambda lo, hi: True, lambda e: e >= RECALL_MIN), ev={"est": rec}, n_rows=n_true,
                           note="descriptive confirmation of Change 30; deterministic", n_boot=0)
            row.update({"n_cells_expected": exp_cells if design.strict else len(x), "n_cells_used": len(x), "n_missing": miss,
                        "pass_L3": ok, "pass_L1": ok, "pass_both": ok, "rng_seed": float("nan")})
            row["status"], row["status_reason"] = (("INCOMPLETE", f"{miss} cell(s) missing") if miss else
                                                   (("INCOMPLETE" if design.strict else "NO_DATA", "no events") if ok is None else
                                                    ("PASS" if ok else "FAIL", "")))
            out.append(row)
    c = clean[clean.policy == "C31"]
    exp_w = len(CONFIRM_CLIENTS) * len(design.clean_windows)
    if "n_c31_added_to_quant" in c.columns:
        added, which = float(c.n_c31_added_to_quant.sum()), "|M_R minus M_Q|"
    else:
        added, which = float((c.n_lvc_flag - c.n_overlap_q_lvc).sum()), "|M_L minus M_Q| (upper bound; column n_c31_added_to_quant absent)"
    miss = max(exp_w - len(c), 0) if design.strict else 0
    ok = None if not len(c) else bool(added == 0)
    row = make_row(design, test_id="DET:natural_flags_added_to_QUANT", group="DET", family="full clean series 3x25", comparator="QUANT",
                   statistic=f"natural flags the C31 flag set adds to QUANT: {which}", crit=Crit("== 0", lambda lo, hi: True, lambda e: e == 0),
                   ev={"est": added if len(c) else float("nan")}, n_rows=float(len(c) * 600), note="deterministic", n_boot=0)
    row.update({"n_cells_expected": exp_w if design.strict else len(c), "n_cells_used": len(c), "n_missing": miss, "pass_L3": ok, "pass_L1": ok,
                "pass_both": ok, "rng_seed": float("nan")})
    row["status"], row["status_reason"] = (("INCOMPLETE", f"{miss} window(s) missing") if miss else
                                           (("INCOMPLETE" if design.strict else "NO_DATA", "no clean series") if ok is None else
                                            ("PASS" if ok else "FAIL", "")))
    out.append(row)
    return out


# ================================================================================================= verdict
def group_status(tests: pd.DataFrame, group: str, design: Design) -> str:
    sub = tests[(tests.group == group) & (tests.role == "verdict")]
    if sub.empty:
        return "INCOMPLETE" if design.strict else "NO_DATA"
    st = set(sub.status)
    if "INCOMPLETE" in st:
        return "INCOMPLETE"
    if "NO_DATA" in st:
        return "NO_DATA"
    return "PASS" if st == {"PASS"} else "FAIL"


def hyp_status(gs: Dict[str, str], comps: Sequence[str]) -> str:
    s = [gs[c] for c in comps]
    if any(x == "INCOMPLETE" for x in s):
        return "INCOMPLETE"
    if any(x == "NO_DATA" for x in s):
        return "NO_DATA"
    return "PASS" if all(x == "PASS" for x in s) else "FAIL"


def decide(tests: pd.DataFrame, design: Design) -> Dict[str, Any]:
    gs = {g: group_status(tests, g, design) for g in GROUPS}
    hs = {h: hyp_status(gs, comps) for h, comps in HYPOTHESES.items()}
    mand = {g: gs[g] for g in MANDATORY}
    failed = {g: sorted(tests[(tests.group == g) & (tests.status == "FAIL")].test_id) for g in GROUPS}
    lr = tests.loco_reversed.map(lambda v: bool(v) if isinstance(v, (bool, np.bool_)) else False)
    frag = sorted(tests[tests.group.isin(MANDATORY) & (tests.role == "verdict") & lr].test_id)
    frag_other = sorted(tests[~tests.group.isin(MANDATORY) & (tests.role == "verdict") & lr].test_id)
    fragile = bool(frag)
    if any(v == "INCOMPLETE" for v in mand.values()):
        overall = "INCOMPLETE"
    elif any(v == "FAIL" for v in mand.values()):
        overall = "NO-GO"
    elif all(v == "PASS" for v in mand.values()):
        rest = [gs[g] for g in ("A2", "B2", "C3", "D1", "D2")]
        overall = "GO" if all(v == "PASS" for v in rest) else "CONDITIONAL GO"
    else:
        overall = "INCOMPLETE"
    if not design.strict:
        overall_out = "DEV-ONLY (no verdict)"
    else:
        overall_out = overall
    comp = lambda *g: ("INCOMPLETE" if any(gs[x] == "INCOMPLETE" for x in g) else ("NO_DATA" if any(gs[x] == "NO_DATA" for x in g) else  # noqa: E731
                                                                                       ("SUPPORTED" if all(gs[x] == "PASS" for x in g) else "NOT SUPPORTED")))
    det = {"PASS": "REPLICATED", "FAIL": "NOT REPLICATED", "INCOMPLETE": "INCOMPLETE", "NO_DATA": "NO_DATA"}[gs["DET"]]
    saf = {"PASS": "SAFE", "FAIL": "UNSAFE under voltage-channel compromise", "INCOMPLETE": "INCOMPLETE", "NO_DATA": "NO_DATA"}[gs["S"]]
    suit = comp(*MANDATORY)
    suit_out = {"SUPPORTED": "ESTABLISHED", "INCOMPLETE": "INCOMPLETE", "NO_DATA": "NO_DATA"}.get(suit, "NOT ESTABLISHED")
    separate = {
        "detection": det,
        "repair": comp("A1", "B1"),
        "forecasting": comp("A2", "B2", "C3"),
        "clean_utility": comp("C1", "C2"),
        "gating_vs_VREC": comp("D1", "D2"),
        "voltage_trust_safety": saf,
        "offline_window_suitability": suit_out,
        "causal_online_suitability": "NOT ESTABLISHED (not tested: the C31 Quantile / native branch is RETRO-WINDOW; a causal C31 was not evaluated)",
    }
    if not design.strict:                                          # DEV: nothing here is a verdict
        separate = {k: f"DEV-ONLY {v}" for k, v in separate.items()}
    label = overall + (" [FRAGILE]" if fragile and overall != "INCOMPLETE" else "")
    sentence = (f"Overall {label}. H31-D (gated vs ungated voltage reconstruction): {hs['H31-D']}. Voltage-trust safety S: {saf}. "
                "A repair or forecasting contribution is not a claim of superiority over persistence; causal online suitability is NOT ESTABLISHED.")
    return {"label": design.label, "mode": design.mode, "overall": overall_out, "overall_if_confirmatory": overall if design.strict else None,
            "overall_label": label if design.strict else "DEV-ONLY", "fragile": fragile, "fragile_mandatory_tests": frag,
            "loco_reversed_nonmandatory_tests": frag_other, "mandatory": mand, "groups": gs, "hypotheses": hs, "separate_verdicts": separate,
            "failed_components": {g: v for g, v in failed.items() if v}, "sentence": sentence if design.strict else "DEV-ONLY: no verdict.",
            "rules": {"missing_data": "any INCOMPLETE of A1/B1/C1/C2 -> overall INCOMPLETE (protocol 11.2); other INCOMPLETE components count as not supported",
                      "dual_block_length": "a test passes only if it passes under L=3 and L=1 (11.3)", "rng_seed": RNG_SEED, "n_boot": N_BOOT}}


# ================================================================================================= descriptive tables (no verdict attached)
def _div(a: Any, b: Any) -> Any:
    with np.errstate(all="ignore"):
        return np.where(np.asarray(b, dtype=float) != 0, np.asarray(a, dtype=float) / np.where(np.asarray(b, dtype=float) == 0, 1, b), np.nan)


def desc_repair(rep: pd.DataFrame, by_client: bool = False) -> pd.DataFrame:
    keys = ["key", "channel", "policy"] + (["client"] if by_client else [])
    sums = [c for c in ("n_on_corrupted", "sae_on_corrupted", "sse_on_corrupted", "sae_before_on_corrupted", "sse_before_on_corrupted",
                        "n_on_untouched", "sae_on_untouched", "n_changed", "n_changed_on_corrupted", "n_changed_but_uncorrupted",
                        "n_recon", "n_native_repaired", "n_masked_after_cap", "n_q_flag", "n_cons_flag", "n_lvc_flag", "n_lvc_implausible_v",
                        "sae_all_after", "n_valid", "n_changed_target_rows", "n_changed_but_untouched_target") if c in rep.columns]
    g = rep.groupby(keys, sort=False).agg(**{c: (c, "sum") for c in sums}, n_cells=("window", "size"),
                                         n_cells_zero_effective=("n_on_corrupted", lambda s: int((s == 0).sum()))).reset_index()
    g["mae_before"] = _div(g.sae_before_on_corrupted, g.n_on_corrupted)
    g["mae_after"] = _div(g.sae_on_corrupted, g.n_on_corrupted)
    g["rmse_before"] = np.sqrt(_div(g.sse_before_on_corrupted, g.n_on_corrupted))
    g["rmse_after"] = np.sqrt(_div(g.sse_on_corrupted, g.n_on_corrupted))
    g["removal_fraction"] = 1.0 - _div(g.sae_on_corrupted, g.sae_before_on_corrupted)
    g["mae_untouched_rows"] = _div(g.sae_on_untouched, g.n_on_untouched)
    return g


def desc_detection(det: pd.DataFrame) -> pd.DataFrame:
    sums = ["n_eff", "tp", "fp", "fn", "tn", "n_true_events", "n_events_hit", "n_events_hit_clean_twin", "n_pred_events", "n_pred_events_true",
            "delay_sum", "n_delay", "n_flag_total", "n_untouched", "n_flag_untouched", "n_flag_untouched_clean_twin", "tp_clean_twin"]
    g = det.groupby(["key", "channel", "truth", "method"], sort=False)[sums].sum().reset_index()
    g["n_windows"] = det.groupby(["key", "channel", "truth", "method"], sort=False).size().values
    g["point_precision"] = _div(g.tp, g.tp + g.fp)
    g["point_recall"] = _div(g.tp, g.tp + g.fn)
    g["fpr_untouched"] = _div(g.n_flag_untouched, g.n_untouched)
    g["event_recall"] = _div(g.n_events_hit, g.n_true_events)
    g["event_precision"] = _div(g.n_pred_events_true, g.n_pred_events)
    g["event_recall_clean_twin"] = _div(g.n_events_hit_clean_twin, g.n_true_events)
    g["event_lift"] = g.event_recall - g.event_recall_clean_twin
    g["mean_delay_rows"] = _div(g.delay_sum, g.n_delay)
    return g


def desc_clean_series(clean: pd.DataFrame) -> pd.DataFrame:
    knee = clean["knee_window"].astype(bool) if "knee_window" in clean.columns else ((clean.client == 2) & (clean.window >= 21))
    scopes = {"all_3x25": clean, "c1": clean[clean.client == 1], "c2": clean[clean.client == 2], "c3": clean[clean.client == 3],
              "c2_knee_w21_25": clean[knee], "c2_non_knee_w1_20": clean[(clean.client == 2) & ~knee]}
    sums = [c for c in ("n_rows", "n_changed", "sae_vs_clean", "n_recon", "n_native_repaired", "n_q_flag", "n_cons_flag", "n_lvc_flag",
                        "n_overlap_q_lvc", "n_lvc_implausible_v", "n_c31_added_to_quant", "n_lvc_not_in_quant") if c in clean.columns]
    out = []
    for sc, d in scopes.items():
        if d.empty:
            continue
        g = d.groupby("policy", sort=False)[sums].sum().reset_index()
        g["n_windows"] = d.groupby("policy", sort=False).size().values
        g["rows_changed_per_1000"] = 1000.0 * _div(g.n_changed, g.n_rows)
        g["mae_vs_clean_all_rows"] = _div(g.sae_vs_clean, g.n_rows)
        for ref in ("RAW", "CONS", "QUANT"):
            r = g[g.policy == ref]
            if len(r):
                g[f"rows_changed_per_1000_minus_{ref}"] = g.rows_changed_per_1000 - float(r.rows_changed_per_1000.iloc[0])
                g[f"mae_minus_{ref}"] = g.mae_vs_clean_all_rows - float(r.mae_vs_clean_all_rows.iloc[0])
        g.insert(0, "scope", sc)
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def desc_voltage_stage_a(rep: pd.DataFrame) -> pd.DataFrame:
    d = rep[rep.channel == "voltage"]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["key", "policy"], sort=False).agg(n_cells=("window", "size"), n_v_corrupted_rows=("n_on_corrupted", "sum"),
                                                     sae_vcorrupt=("sae_on_corrupted", "sum"), sae_all=("sae_all_after", "sum"),
                                                     n_valid=("n_valid", "sum"), n_changed_target_rows=("n_changed_target_rows", "sum")).reset_index()
    g["level_mae_on_vcorrupted_rows"] = _div(g.sae_vcorrupt, g.n_v_corrupted_rows)
    g["level_mae_all_valid_rows"] = _div(g.sae_all, g.n_valid)
    for ref in ("C31", "QUANT", "VREC"):
        r = g[g.policy == ref].set_index("key").level_mae_on_vcorrupted_rows
        g[f"mae_vcorrupt_minus_{ref}"] = g.level_mae_on_vcorrupted_rows - g.key.map(r)
    return g


def boot_group(frame: pd.DataFrame, names: Sequence[str], stats: Dict[str, Callable[[np.ndarray], np.ndarray]], design: Design,
               wins: Sequence[int], n_boot: int) -> Tuple[Dict[str, Dict[str, float]], Cube]:
    cube = build_cube(frame, names, design.seeds, design.clients, wins, design.strict)
    nan = float("nan")
    res = {k: {"est": nan, "lo_L3": nan, "hi_L3": nan, "lo_L1": nan, "hi_L1": nan} for k in stats}
    if cube.n_present == 0:
        return res, cube
    K, S, C, W = cube.cols.shape
    with np.errstate(all="ignore"):
        m = point_means(cube.cols)
        for k, fn in stats.items():
            res[k]["est"] = _scalar(fn(m))
        for L in BLOCKS:
            M = replicate_means(cube.cols, make_plan(S, [W] * C, L, n_boot))
            for k, fn in stats.items():
                lo, hi, _ = _ci(fn(M))
                res[k][f"lo_L{L}"], res[k][f"hi_L{L}"] = lo, hi
    return res, cube


def _ix(names: Sequence[str]) -> Dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def desc_forecast(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> Dict[str, pd.DataFrame]:
    """Forecasting descriptives with CIs (L = 3 and L = 1): absolute Net1/2/3 MSE and ratios vs the common clean reference (RAW no-fault), CONS
    no-fault and the policy's own no-fault run, per family x policy x window set; pairwise C31 / X ratios; Net2/Net3 vs persistence."""
    mse_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    pers_rows: List[Dict[str, Any]] = []
    client_rows: List[Dict[str, Any]] = []
    fams = sorted(f for f in win.family.dropna().unique())
    pols_all = [p for p in POL_B if p in set(win.policy)]
    families = [("nofault", ("OOS",))] + [(f, SETS) for f in fams]
    for fam, sets in families:
        sub = win[(win.scenario == "nofault")] if fam == "nofault" else win[win.family == fam]
        pols = [p for p in pols_all if p in set(sub.policy)]
        for wset in sets:
            wins = design.oos if wset == "OOS" else _wins(design, wset)
            frames: Dict[str, pd.DataFrame] = {}
            for p in pols:
                cols = [f"mse_net{n}" for n in NETS] + [f"ref_raw_mse_net{n}" for n in NETS] + [f"ref_cons_mse_net{n}" for n in NETS] + \
                       [f"ref_own_mse_net{n}" for n in NETS] + ["mse_pers_input", "mse_pers_rep", "mse_pers_clean"]
                frames[p] = fc_frame(win, fam, p, wset, cols)
            for p in pols:
                fr = frames[p]
                for net in NETS:
                    if net == 1 and p != "RAW":
                        continue                                   # Net1 consumes the raw input: identical for every policy
                    mse, rraw, rcons, rown = (f"mse_net{net}", f"ref_raw_mse_net{net}", f"ref_cons_mse_net{net}", f"ref_own_mse_net{net}")
                    # one cube per statistic: a missing reference run must not drop the cells of the absolute MSE (nor of the other ratios)
                    r0, cube = boot_group(fr, [mse], {"mse": lambda m: m[..., 0]}, design, wins, n_boot)
                    parts = [r0]
                    for tag, ref in (("ratio_vs_RAW_nofault", rraw), ("ratio_vs_CONS_nofault", rcons), ("ratio_vs_own_nofault", rown)):
                        rr, _c = boot_group(fr, [mse, ref], {tag: lambda m: m[..., 0] / m[..., 1]}, design, wins, n_boot)
                        parts.append(rr)
                    row = {"label": design.label, "family": fam, "window_set": wset, "policy": p if net != 1 else "(raw input; policy independent)",
                           "net": net, "n_cells": cube.n_present, "n_rows": cube.n_present * ROWS_PER_WINDOW}
                    for part in parts:
                        for k, v in part.items():
                            for kk, vv in v.items():
                                row[f"{k}_{kk}"] = vv
                    mse_rows.append(row)
                if wset in ("INJ", "ALL") and fam != "nofault":
                    names = ["mse_net2", "mse_net3", "mse_pers_input", "mse_pers_rep", "mse_pers_clean"]
                    st = {}
                    for n in (2, 3):
                        a = 0 if n == 2 else 1
                        st[f"net{n}_vs_persistence_same_input"] = (lambda m, a=a: m[..., a] / m[..., 2])
                        st[f"net{n}_vs_persistence_after_repair"] = (lambda m, a=a: m[..., a] / m[..., 3])
                        st[f"net{n}_vs_persistence_clean_oracle"] = (lambda m, a=a: m[..., a] / m[..., 4])
                    r, cube = boot_group(fr, names, st, design, wins, n_boot)
                    row = {"label": design.label, "family": fam, "window_set": wset, "policy": p, "n_cells": cube.n_present}
                    for k, v in r.items():
                        for kk, vv in v.items():
                            row[f"{k}_{kk}"] = vv
                    pers_rows.append(row)
                if wset in ("INJ", "NEXT", "ALL") and fam != "nofault":
                    for c, g in fr.groupby("client"):
                        row = {"label": design.label, "family": fam, "window_set": wset, "policy": p, "attacked_client": int(c), "n_cells": len(g)}
                        for n in (2, 3):
                            row[f"mean_mse_net{n}"] = float(g[f"mse_net{n}"].mean())
                            row[f"ratio_vs_RAW_nofault_net{n}"] = float(g[f"mse_net{n}"].mean() / g[f"ref_raw_mse_net{n}"].mean())
                        client_rows.append(row)
            if "C31" in pols and len(pols) > 1 and fam != "nofault":
                names, fr = [], None
                for p in pols:
                    for n in (2, 3):
                        x = frames[p][FC_KEY + [f"mse_net{n}"]].rename(columns={f"mse_net{n}": f"{p}|{n}"})
                        fr = x if fr is None else fr.merge(x, on=FC_KEY, how="outer")
                        names.append(f"{p}|{n}")
                ix = _ix(names)
                for n in (2, 3):
                    for X in pols:
                        if X == "C31":
                            continue
                        r, cube = boot_group(fr, [f"C31|{n}", f"{X}|{n}"], {"r": lambda m: m[..., 0] / m[..., 1]}, design, wins, n_boot)
                        row = {"label": design.label, "family": fam, "window_set": wset, "net": n, "numerator": "C31", "denominator": X,
                               "n_cells": cube.n_present}
                        row.update({f"ratio_{k}": v for k, v in r["r"].items()})
                        pair_rows.append(row)
    return {"forecast_mse": pd.DataFrame(mse_rows), "forecast_pairwise": pd.DataFrame(pair_rows), "forecast_persistence": pd.DataFrame(pers_rows),
            "forecast_per_client": pd.DataFrame(client_rows)}


def desc_ri(win: pd.DataFrame, design: Design, n_boot: int = N_BOOT) -> pd.DataFrame:
    pols = [p for p in POL_B if p in set(win.policy)]
    rows = []
    if "C31" not in pols:
        return pd.DataFrame()
    cube = ri_cube(win, design, pols)
    nan = float("nan")
    specs = [(p, None) for p in pols] + [("C31", x) for x in pols if x != "C31"] + [("VREC", x) for x in pols if x not in ("VREC",) and "VREC" in pols]
    for num, den in specs:
        if cube.n_present == 0:
            ev = {"est": nan, "lo_L3": nan, "hi_L3": nan, "lo_L1": nan, "hi_L1": nan}
        else:
            ev = evaluate_cube(cube, ri_stat(cube.names, num, den), n_boot)
        rows.append({"label": design.label, "statistic": f"RI_{num}" + (f"/RI_{den}" if den else ""), "numerator": num, "denominator": den or "",
                     "n_cells": cube.n_present, **{k: ev[k] for k in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")}})
    return pd.DataFrame(rows)


def desc_pipeline_repair(win: pd.DataFrame) -> pd.DataFrame:
    d = win[win.in_INJ.astype(bool) & (win.n_eff > 0)]
    if d.empty:
        return pd.DataFrame()
    d = d.assign(_w_in=d.mae_input_on_eff * d.n_eff, _w_rep=d.mae_rep_on_eff * d.n_eff)
    g = d.groupby(["family", "policy"], sort=False).agg(n_cells=("fl_step", "size"), n_eff=("n_eff", "sum"), w_in=("_w_in", "sum"), w_rep=("_w_rep", "sum"),
                                                        n_changed_on_eff=("n_changed_on_eff", "sum"),
                                                        n_changed_not_eff=("n_changed_not_eff", "sum")).reset_index()
    g["mae_input_on_eff_rows"] = _div(g.w_in, g.n_eff)
    g["mae_repaired_on_eff_rows"] = _div(g.w_rep, g.n_eff)
    g["removal_fraction"] = 1.0 - _div(g.w_rep, g.w_in)
    return g.drop(columns=["w_in", "w_rep"])


# ================================================================================================= orchestration
def _read_table(base: Path, stem: str) -> Optional[pd.DataFrame]:
    for sub in ("", "_collected"):
        for ext in (".parquet", ".csv"):
            p = Path(base) / sub / f"{stem}{ext}" if sub else Path(base) / f"{stem}{ext}"
            if p.exists():
                return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    return None


def load_stage_a(d: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = Path(d)
    out = []
    for stem in ("repair_perwindow", "detection_perwindow", "clean_series_perwindow"):
        p = d / f"{stem}.csv"
        out.append(pd.read_csv(p) if p.exists() else pd.DataFrame())
    return out[0], out[1], out[2]


def load_stage_b(d: Path) -> pd.DataFrame:
    w = _read_table(Path(d), "windows")
    if w is None:
        return pd.DataFrame()
    for c in ("in_INJ", "in_NEXT", "in_ALL", "in_BENIGN", "in_OOS", "is_attacked", "oos"):
        if c in w.columns:
            w[c] = w[c].astype(bool)
    return w


def write_csv(df: pd.DataFrame, path: Path, label: str) -> None:
    df = df.copy()
    if "label" in df.columns:
        df = df.drop(columns=["label"])
    df.insert(0, "label", label)
    df.to_csv(path, index=False)


def _pf(x: Any) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def _fmt(x: Any, nd: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}g}" if isinstance(x, (float, np.floating)) else str(x))


def write_summary(path: Path, design: Design, tests: pd.DataFrame, verdict: Dict[str, Any], desc: Dict[str, pd.DataFrame], inputs: Dict[str, Any]) -> None:
    L = []
    banner = ("DEV-ONLY: this run uses DEV / smoke data; no output of it is a confirmatory result or a verdict." if not design.strict
              else "CONFIRM31 Stage D (protocol v1.2 sections 7 and 11).")
    L += [f"# Stage D summary ({design.label})", "", f"**{banner}**", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; rng seed {RNG_SEED}, "
          f"{N_BOOT} draws, block lengths {BLOCKS}; inputs: {json.dumps(inputs, default=str)}", ""]
    L += ["## Verdict", ""]
    L += [f"- Overall: **{verdict['overall']}**" + (f" (label: {verdict['overall_label']})" if design.strict else " (DEV data: no confirmatory meaning)"),
          f"- FRAGILE (a leave-one-client-out subset reverses a passed mandatory point-estimate criterion): {verdict['fragile']} {verdict['fragile_mandatory_tests']}",
          f"- Mandatory components: {verdict['mandatory']}", f"- Hypotheses: {verdict['hypotheses']}", f"- Groups: {verdict['groups']}", ""]
    L += ["### Separate verdicts", ""] + [f"- {k}: {v}" for k, v in verdict["separate_verdicts"].items()] + ["", f"> {verdict['sentence']}", ""]
    L += ["## Hypothesis tests", "", "| test | est | CI L=3 | CI L=1 | criterion | pass L3 / L1 / both | status | cells (used/expected, excl 0-eff, missing) | LOCO reversed | note |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tests.iterrows():
        L.append(f"| {r.test_id} | {_fmt(r.est)} | [{_fmt(r.lo_L3)}, {_fmt(r.hi_L3)}] | [{_fmt(r.lo_L1)}, {_fmt(r.hi_L1)}] | {r.criterion} | "
                 f"{_pf(r.pass_L3)} / {_pf(r.pass_L1)} / {_pf(r.pass_both)} | {r.status} | {_fmt(r.n_cells_used)}/{_fmt(r.n_cells_expected)}, {_fmt(r.n_cells_excluded_zero_eff)}, {_fmt(r.n_missing)} | "
                 f"{r.loco_reversed if isinstance(r.loco_reversed, (bool, np.bool_)) else ''} | {str(r.note)[:90]} |")
    L += ["", "## Disclosures (protocol 11.5)", "",
          "- B1/B2 on spike_a3 and spike_a8, C2 and the natural-flag clause are identities by construction (see the note column: verified, not assumed); H31-B is evidenced by dropout_0 only.",
          "- A1 is information-asymmetric (voltage-assisted C31 vs target-only QUANT / CONS) and expected for any voltage-based reconstruction; LVCR and VREC are the same-information references.",
          "- Channel access: RAW, QUANT read the level only; CONS the level (+ voltage regime gate); LVC_NATIVE, H5T read level + voltage for detection; LVCR, C31, VREC, UNION_RECON, ORACLE_RECON write voltage-derived levels; ORACLE* read the truth mask.",
          "- Intervals are conditional on these three sessions and 5 windows each; L=3 blocks over windows five apart are narrower than iid (R1-F5); the dual-L rule is the pre-registered remedy.",
          "- CIs for forecasting tests use seeds as training replicates on the same windows (never extra units).", ""]
    rp = desc.get("repair")
    if rp is not None and len(rp):
        d = rp[rp.channel == "target"]
        pv = d.pivot_table(index="key", columns="policy", values="mae_after", aggfunc="first")
        cols = [p for p in POL_B if p in pv.columns]
        L += ["## Descriptive: repair MAE on EFFECTIVE rows (levels; pooled over cells; no verdict attached)", "",
              "| family | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k in [f for f in list(PRIMARY) + sorted(set(pv.index) - set(PRIMARY)) if f in pv.index]:
            L.append(f"| {k} | " + " | ".join(_fmt(pv.loc[k, c], 3) for c in cols) + " |")
        L.append("")
    fm = desc.get("forecast_mse")
    if fm is not None and len(fm):
        d = fm[(fm.window_set == "INJ") & (fm.net == 2) & (fm.family != "nofault")]
        pv = d.pivot_table(index="family", columns="policy", values="ratio_vs_RAW_nofault_est", aggfunc="first")
        cols = [p for p in POL_B if p in pv.columns]
        L += ["## Descriptive: Net2 MSE on INJ windows relative to the common clean reference (RAW no-fault); CIs in descriptive_forecast_mse.csv", "",
              "| family | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k in pv.index:
            L.append(f"| {k} | " + " | ".join(_fmt(pv.loc[k, c], 3) for c in cols) + " |")
        L.append("")
    L += ["All other descriptive tables (`descriptive_*.csv`) carry no verdict.", ""]
    path.write_text("\n".join(L) + "\n")


def run(stage_a_dir: Path, stage_b_dir: Path, out: Path, mode: str = "confirm31", n_boot: int = N_BOOT, descriptive: bool = True) -> Dict[str, Any]:
    design = Design(mode=mode)
    if design.strict:
        fg.require(fg.FREEZE)                                      # protocol 11.4: refuse on any code / protocol drift
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep, det, clean = load_stage_a(stage_a_dir)
    win = load_stage_b(stage_b_dir)
    inputs = {"stage_a_dir": str(stage_a_dir), "stage_b_dir": str(stage_b_dir), "n_repair_rows": int(len(rep)), "n_detection_rows": int(len(det)),
              "n_clean_rows": int(len(clean)), "n_stage_b_window_rows": int(len(win)),
              "code_fingerprint": fg.current_fingerprint() if design.strict else None}
    runs = _read_table(Path(stage_b_dir), "runs")
    if runs is not None and len(runs):
        inputs["stage_b_runs_by_status"] = {str(k): int(v) for k, v in runs.status.value_counts().items()}
    rows: List[Dict[str, Any]] = []
    if len(rep):
        rows += test_a1(rep, design, n_boot) + test_b1(rep, design, n_boot) + test_s(rep, design, n_boot)
    elif design.strict:
        raise SystemExit("Stage A repair_perwindow.csv is missing or empty")
    if len(win):
        rows += test_forecast_family(win, design, n_boot) + test_nofault(win, design, n_boot) + test_ri(win, design, n_boot) + test_volt_b(win, design, n_boot)
    if len(clean):
        rows += test_c2(clean, design)
    if len(det) or len(clean):
        rows += test_detection(det if len(det) else pd.DataFrame(columns=["channel", "truth", "key", "method", "n_true_events", "n_events_hit"]),
                               clean if len(clean) else pd.DataFrame(columns=["policy", "n_lvc_flag", "n_overlap_q_lvc"]), design)
    for r in rows:                                                  # an INCOMPLETE test carries no pass flags (the status is authoritative)
        if r["status"] == "INCOMPLETE":
            r["pass_L3"] = r["pass_L1"] = r["pass_both"] = None
    tests = pd.DataFrame(rows, columns=COLUMNS)
    verdict = decide(tests, design)
    verdict["inputs"] = inputs
    verdict["seconds_hypothesis_tests"] = round(time.time() - t0, 1)
    write_csv(tests, out / "hypothesis_tests.csv", design.label)
    desc: Dict[str, pd.DataFrame] = {}
    if descriptive and len(rep):
        desc["repair"] = desc_repair(rep)
        desc["repair_by_client"] = desc_repair(rep, by_client=True)
        desc["voltage_controls_stage_a"] = desc_voltage_stage_a(rep)
    if descriptive and len(det):
        desc["detection"] = desc_detection(det)
    if descriptive and len(clean):
        desc["clean_series"] = desc_clean_series(clean)
    if descriptive and len(win):
        desc.update(desc_forecast(win, design, n_boot))
        desc["robustness_index"] = desc_ri(win, design, n_boot)
        desc["pipeline_repair"] = desc_pipeline_repair(win)
    for k, t in desc.items():
        if t is not None and len(t):
            write_csv(t, out / f"descriptive_{k}.csv", design.label)
    verdict["seconds_total"] = round(time.time() - t0, 1)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    write_summary(out / "STAGE_D_SUMMARY.md", design, tests, verdict, desc, inputs)
    return verdict


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Change 31 Stage D (statistics + verdict)")
    ap.add_argument("--stage-a-dir", required=True)
    ap.add_argument("--stage-b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=["confirm31", "dev"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="only for tests; the pre-registered value is 2000 (confirm31 mode refuses any other value)")
    a = ap.parse_args(argv)
    if a.mode == "confirm31" and a.n_boot != N_BOOT:
        raise SystemExit(f"[stage_d] REFUSED: confirm31 mode requires --n-boot {N_BOOT} (pre-registered)")
    try:
        v = run(Path(a.stage_a_dir), Path(a.stage_b_dir), Path(a.out), a.mode, a.n_boot)
    except (fg.FreezeMismatch, FileNotFoundError) as e:
        raise SystemExit(f"[stage_d] REFUSED: {e}")
    print(json.dumps({k: v[k] for k in ("label", "overall", "overall_label", "fragile", "groups", "hypotheses", "separate_verdicts")}, indent=1, default=str))


if __name__ == "__main__":
    main()
