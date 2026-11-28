"""Change 30 / A2-A3: forecasting analysis of the Final V2 native runs (clean-data baselines, spikes, statistics).

Everything here is derived from the SAVED native artefacts (``windows.npz``, ``predictions.npz``, ``per_window.parquet``,
``fl_rounds.parquet``, ``checkpoints.pt``); nothing is retrained.  Evaluation labels:

* RETRO-WINDOW  - the native evaluation (window-wide robust scaling, right-anchor repair, same-window masks).
* CAUSAL-POINT  - see ``causal_eval.py`` (trailing-raw-window scaling, raw input).

Common evaluation set: rows 30..599 of every window, RAW target (``ALL_ROWS``).  Persistence is y[t-1].
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.olena30 import native_loader as nl

C30 = nl.DEFAULT_C30_ROOT
C29 = nl.REPO_ROOT / "research_artifacts" / "olena-new-benchmark" / "r1-20261122"
RUNS = C30 / "native_v2" / "runs"
C29_NATIVE = C29 / "raw_replication" / "native"
DATA_DIR = nl.DATA_DIR

MODES = nl.MODES
SEEDS = nl.SEEDS
CLIENTS = (1, 2, 3)
SEQ = 30
WLEN = 600
NSTEPS = 25
OOS_STEPS = tuple(range(2, NSTEPS + 1))          # step 1 is the warm-up window (random-init nets)
ALL_ROWS = np.arange(SEQ, WLEN)                  # 570 rows
KNEE_MV = 38000.0                                # client-2 discharge knee threshold on the voltage window [mV]
BOOT_SEED = 30030
BOOT_DRAWS = 2000

NETS = ("net1", "net2", "net3")
BASELINES = ("persist", "med5", "rangef")
PREDICTORS = NETS + BASELINES
NET_KEYS = {"net1": ("pred_net1_raw", "raw", "ev_net1_raw"),
            "net2": ("pred_net2_rep", "repaired", "ev_net2_rep"),
            "net3": ("pred_net3_srv", "repaired", "ev_net3_srv")}
NET_HASH = {"net1": "hash_state_net1_raw", "net2": "hash_state_net2_rep", "net3": "hash_state_net3_srv"}
NET_LOSS_COL = {"net1": "train_loss_net1", "net2": "train_loss_net2", "net3": "train_loss_net3"}

FC_DIR = C30 / "forecasting"
CLEAN_DIR = C30 / "clean_data"
STAT_DIR = C30 / "statistics"
FIG_DIR = C30 / "figures" / "forecasting"
FIGDATA_DIR = C30 / "figure_data" / "forecasting"


# ------------------------------------------------------------------------------------------------ run loading
@dataclass
class V2Run:
    mode: str
    seed: int
    pw: pd.DataFrame          # per_window sorted by (fl_step, client)
    z: Dict[str, np.ndarray]  # predictions.npz
    w: Dict[str, np.ndarray]  # windows.npz
    fr: pd.DataFrame          # fl_rounds
    ci: pd.DataFrame          # checkpoint_index

    @property
    def dir(self) -> Path:
        return RUNS / self.mode / f"seed{self.seed}"


def run_dir(mode: str, seed: int, root: Path = C30) -> Path:
    return Path(root) / "native_v2" / "runs" / mode / f"seed{seed}"


def load_v2_run(mode: str, seed: int, root: Path = C30) -> V2Run:
    d = run_dir(mode, seed, root)
    pw = pd.read_parquet(d / "per_window.parquet").sort_values(["fl_step", "client"]).reset_index(drop=True)
    z = dict(np.load(d / "predictions.npz"))
    w = dict(np.load(d / "windows.npz"))
    fr = pd.read_parquet(d / "fl_rounds.parquet")
    ci = pd.read_parquet(d / "checkpoint_index.parquet")
    return V2Run(mode, seed, pw, z, w, fr, ci)


def load_states(mode: str, seed: int, root: Path = C30) -> Dict[str, Dict]:
    import torch
    return torch.load(run_dir(mode, seed, root) / "checkpoints.pt", map_location="cpu")["states"]


def load_c29_run(mode: str, seed: int, root: Path = C29_NATIVE) -> V2Run:
    """C29 counterpart in the same container (arrays renamed to the V2 keys; no windows.npz in C29)."""
    d = Path(root) / mode / f"seed{seed}"
    pw = pd.read_parquet(d / "per_window.parquet").sort_values(["fl_step", "client"]).reset_index(drop=True)
    p = dict(np.load(d / "predictions.npz"))
    z = {"target_raw_window": p["win"], "pred_net1_raw": p["pred_raw"], "pred_net2_rep": p["pred_rep"]}
    w = {"raw": p["win"], "voltage": p["volt"], "repaired": p["rep_win"], "clean_mask": p["clean_mask"],
         "repair_mask_after_cap": p["capped_mask"]}
    fr = pd.read_parquet(d / "fl_rounds.parquet")
    ci = pd.read_parquet(d / "checkpoint_index.parquet")
    return V2Run(mode, seed, pw, z, w, fr, ci)


def read_timestamps(data_dir: Path = DATA_DIR) -> Dict[int, pd.DatetimeIndex]:
    """Timestamps of the 15000 evaluated rows per client (same sort / NaT drop / trim as the notebook loader)."""
    out = {}
    for c in CLIENTS:
        ts = pd.to_datetime(pd.read_csv(Path(data_dir) / f"out_client{c}.csv", header=None, usecols=[0])[0], errors="coerce")
        ts = ts.dropna().sort_values().reset_index(drop=True).iloc[1000:1000 + NSTEPS * WLEN].reset_index(drop=True)
        out[c] = pd.DatetimeIndex(ts)
    return out


# ------------------------------------------------------------------------------------------------ baselines
def persistence_pred(y: np.ndarray) -> np.ndarray:
    p = np.empty(len(y), dtype=np.float64)
    p[0] = y[0]
    p[1:] = y[:-1]
    return p


def median5_pred(y: np.ndarray) -> np.ndarray:
    """Change-29 'median5': rolling median of the last 5 values (identical to olena29.variants.median5_pred)."""
    n = len(y)
    p = persistence_pred(y)
    if n > 5:
        sw = np.lib.stride_tricks.sliding_window_view(np.asarray(y, dtype=np.float64), 5)
        p[5:] = np.median(sw[: n - 5], axis=1)
    return p


def diff_scale(y: np.ndarray) -> float:
    d = np.diff(np.asarray(y, dtype=np.float64))
    if len(d) == 0:
        return 1.0
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med)))
    if mad > 1e-9:
        return mad
    sd = float(np.std(d))
    return sd if sd > 1e-9 else 1.0


def rangefilter_pred(y: np.ndarray, scale: float, k: float = 4.0, release: int = 5) -> np.ndarray:
    """Change-29 'range filter' (identical to olena29.variants.rangefilter_pred; k=4, release=5)."""
    n = len(y)
    out = np.empty(n, dtype=np.float64)
    a = float(y[0])
    out[0] = a
    rej = 0
    thr = k * scale
    for t in range(1, n):
        out[t] = a
        v = float(y[t])
        if abs(v - a) <= thr:
            a = v
            rej = 0
        else:
            rej += 1
            if rej >= release:
                a = v
                rej = 0
    return out


# ------------------------------------------------------------------------------------------------ metrics
def row_sets(clean_mask: np.ndarray, trans_mask: np.ndarray, volt: np.ndarray) -> Dict[str, np.ndarray]:
    """Index sets (all subsets of rows 30..599) used for every predictor of one window."""
    t = np.arange(len(clean_mask))
    ge = t >= SEQ
    clean = np.where(clean_mask & ge)[0]
    if len(clean) == 0:                      # native fallback: all rows
        clean = ALL_ROWS
    trans = np.where(trans_mask & ge)[0]
    plateau = np.where(~trans_mask & ge)[0]
    knee = np.where((volt < KNEE_MV) & ge)[0]
    return {"all": ALL_ROWS, "clean": clean, "trans": trans, "plateau": plateau, "knee": knee}


def _mse(e: np.ndarray) -> float:
    return float(np.mean(e * e)) if len(e) else float("nan")


def pred_metrics(y: np.ndarray, p: np.ndarray, sets: Dict[str, np.ndarray]) -> Dict[str, float]:
    e_all = p[ALL_ROWS] - y[ALL_ROWS]          # signed forecast error (pred - target)
    a = np.abs(e_all)
    out = {
        "n_all": int(len(ALL_ROWS)),
        "mse_all": _mse(e_all),
        "mae_all": float(np.mean(a)),
        "bias_all": float(np.mean(e_all)),
        "q95_abs": float(np.quantile(a, 0.95)),
        "q99_abs": float(np.quantile(a, 0.99)),
        "max_abs": float(np.max(a)),
        "mse_clean": _mse(p[sets["clean"]] - y[sets["clean"]]),
        "bias_clean": float(np.mean(p[sets["clean"]] - y[sets["clean"]])),
        "n_clean": int(len(sets["clean"])),
        "mse_trans": _mse(p[sets["trans"]] - y[sets["trans"]]),
        "n_trans": int(len(sets["trans"])),
        "mse_plateau": _mse(p[sets["plateau"]] - y[sets["plateau"]]),
        "n_plateau": int(len(sets["plateau"])),
        "mse_knee": _mse(p[sets["knee"]] - y[sets["knee"]]),
        "n_knee": int(len(sets["knee"])),
    }
    return out


def window_predictions(run: V2Run, step: int, client: int, prev_raw: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    k, c = step - 1, client - 1
    out = {n: run.z[NET_KEYS[n][0]][k, c] for n in NETS}
    y = run.z["target_raw_window"][k, c]
    out["persist"] = persistence_pred(y)
    out["med5"] = median5_pred(y)
    pv = y if prev_raw is None else prev_raw
    out["rangef"] = rangefilter_pred(y, diff_scale(pv))
    return out


def build_cells(modes: Sequence[str] = MODES, seeds: Sequence[int] = SEEDS, root: Path = C30,
                steps: Iterable[int] = OOS_STEPS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Long table (one row per mode x seed x client x step x predictor) and the window-info table."""
    long_rows: List[Dict] = []
    win_rows: List[Dict] = []
    for mode in modes:
        for seed in seeds:
            run = load_v2_run(mode, seed, root)
            y_all = run.z["target_raw_window"]
            if not np.array_equal(y_all, run.w["raw"]):
                raise RuntimeError("target_raw_window != windows.raw")
            pw = run.pw.set_index(["fl_step", "client"])
            for step in steps:
                for client in CLIENTS:
                    k, c = step - 1, client - 1
                    y = y_all[k, c]
                    prev = y_all[k - 1, c] if step > 1 else None
                    sets = row_sets(run.w["clean_mask"][k, c], run.w["transition_mask"][k, c], run.w["voltage"][k, c])
                    preds = window_predictions(run, step, client, prev)
                    rec = pw.loc[(step, client)]
                    prev_rec = pw.loc[(step - 1, client)]
                    info = dict(mode=mode, seed=seed, client=client, step=step, win_start=int(rec["win_start"]),
                                repaired_points=int(rec["repaired_points"]), repaired_points_prev=int(prev_rec["repaired_points"]),
                                target_var_all=float(np.var(y[ALL_ROWS])), target_var_clean=float(np.var(y[sets["clean"]])),
                                target_var_recorded=float(rec["target_var"]),
                                target_min=float(y.min()), target_max=float(y.max()), target_mean=float(y.mean()),
                                n_levels_all=int(len(np.unique(y[ALL_ROWS]))),
                                min_voltage=float(run.w["voltage"][k, c].min()),
                                knee_window=bool(client == 2 and run.w["voltage"][k, c].min() < KNEE_MV),
                                raw_scale=float(rec["ev_net1_raw__scale_used"]), rep_scale=float(rec["ev_net2_rep__scale_used"]),
                                net3_scale=float(rec["ev_net3_srv__scale_used"]),
                                train_loss_net1=float(rec["train_loss_net1"]), train_loss_net2=float(rec["train_loss_net2"]),
                                train_loss_net3=float(rec["train_loss_net3"]),
                                pers_clean_recorded=float(rec["pers_clean_mse"]), pers_all_recorded=float(rec["pers_all_valid_mse"]))
                    win_rows.append(info)
                    for pn, p in preds.items():
                        m = pred_metrics(y, p, sets)
                        long_rows.append(dict(mode=mode, seed=seed, client=client, step=step, predictor=pn, **m))
    long = pd.DataFrame(long_rows)
    win = pd.DataFrame(win_rows)
    return long, win


def check_against_recorded(run: V2Run) -> pd.DataFrame:
    """Recompute the native metrics from the saved predictions and compare with the recorded fields (max abs diff)."""
    rows = []
    for step in OOS_STEPS:
        for client in CLIENTS:
            k, c = step - 1, client - 1
            y = run.z["target_raw_window"][k, c]
            sets = row_sets(run.w["clean_mask"][k, c], run.w["transition_mask"][k, c], run.w["voltage"][k, c])
            rec = run.pw[(run.pw.fl_step == step) & (run.pw.client == client)].iloc[0]
            row = dict(mode=run.mode, seed=run.seed, step=step, client=client)
            for n in NETS:
                p = run.z[NET_KEYS[n][0]][k, c]
                ev = NET_KEYS[n][2]
                row[f"{n}_all_diff"] = abs(_mse(p[ALL_ROWS] - y[ALL_ROWS]) - rec[f"{ev}__all_valid_mse"])
                row[f"{n}_clean_diff"] = abs(_mse(p[sets["clean"]] - y[sets["clean"]]) - rec[f"{ev}__mse"])
                tm = rec[f"{ev}__transition_mse"]
                mine = _mse(p[sets["trans"]] - y[sets["trans"]])
                row[f"{n}_trans_diff"] = 0.0 if (np.isnan(tm) and np.isnan(mine)) else abs(mine - tm)
            pers = persistence_pred(y)
            row["pers_all_diff"] = abs(_mse(pers[ALL_ROWS] - y[ALL_ROWS]) - rec["pers_all_valid_mse"])
            row["pers_clean_diff"] = abs(_mse(pers[sets["clean"]] - y[sets["clean"]]) - rec["pers_clean_mse"])
            row["n_clean_diff"] = abs(len(sets["clean"]) - int(rec["n_clean_mask_valid"])) if int(rec["n_clean_mask_valid"]) else 0
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ bootstrap
def hier_indices(n_seeds: int, n_win: int, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED):
    """Seed-level then window-level resampling indices (shared by all paired quantities of one cell)."""
    rng = np.random.default_rng(seed)
    si = rng.integers(0, n_seeds, size=(draws, n_seeds))
    wi = rng.integers(0, n_win, size=(draws, n_seeds, n_win))
    return si, wi


def boot_mean_draws(M: np.ndarray, si: np.ndarray, wi: np.ndarray) -> np.ndarray:
    """M: (n_seeds, n_win) per-window values (NaN = window without that quantity, skipped).

    Returns the bootstrap distribution of the grand mean over the resampled windows.
    """
    valid = np.isfinite(M)
    if valid.all():
        return M[si[:, :, None], wi].mean(axis=(1, 2))
    v0 = np.where(valid, M, 0.0)
    num = v0[si[:, :, None], wi].sum(axis=(1, 2))
    den = valid[si[:, :, None], wi].sum(axis=(1, 2)).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci_row(est: float, draws: np.ndarray) -> Dict[str, float]:
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0:
        return dict(est=est, lo=float("nan"), hi=float("nan"), n_draws=0)
    return dict(est=est, lo=float(np.quantile(draws, 0.025)), hi=float(np.quantile(draws, 0.975)), n_draws=int(len(draws)))


def cube(df: pd.DataFrame, value: str, predictor: str, mode: str, clients: Sequence[int]) -> np.ndarray:
    """(n_seeds, n_windows) array for one cell; windows ordered by (client, step), identical for every predictor."""
    d = df[(df["mode"] == mode) & (df["predictor"] == predictor) & (df["client"].isin(list(clients)))]
    d = d.sort_values(["seed", "client", "step"])
    seeds = sorted(d["seed"].unique())
    return np.stack([d[d["seed"] == s][value].to_numpy(dtype=np.float64) for s in seeds])


def paired_vs_reference(df: pd.DataFrame, predictor: str, reference: str, value: str, mode: str,
                        clients: Sequence[int]) -> Dict[str, float]:
    """Paired difference (predictor - reference) and ratio of grand means with hierarchical-bootstrap CIs."""
    A = cube(df, value, predictor, mode, clients)
    B = cube(df, value, reference, mode, clients)
    if A.shape != B.shape:
        raise RuntimeError("unpaired shapes")
    si, wi = hier_indices(A.shape[0], A.shape[1])
    dA, dB = boot_mean_draws(A, si, wi), boot_mean_draws(B, si, wi)
    mA, mB = float(np.nanmean(A)), float(np.nanmean(B))
    diff = ci_row(mA - mB, dA - dB)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ci_row(mA / mB if mB != 0 else float("nan"), dA / dB)
    est = ci_row(mA, dA)
    return {"mean": est["est"], "mean_lo": est["lo"], "mean_hi": est["hi"],
            "ref_mean": mB,
            "diff": diff["est"], "diff_lo": diff["lo"], "diff_hi": diff["hi"],
            "ratio": ratio["est"], "ratio_lo": ratio["lo"], "ratio_hi": ratio["hi"],
            "n_seeds": int(A.shape[0]), "n_windows_per_seed": int(A.shape[1])}


def boot_ragged(values_by_seed: Sequence[np.ndarray], draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    """Hierarchical bootstrap for strata whose window sets differ between seeds (pooled mean of resampled windows)."""
    rng = np.random.default_rng(seed)
    S = len(values_by_seed)
    out = np.full(draws, np.nan)
    for b in range(draws):
        tot, cnt = 0.0, 0
        for s in rng.integers(0, S, size=S):
            v = values_by_seed[s]
            if len(v) == 0:
                continue
            idx = rng.integers(0, len(v), size=len(v))
            tot += float(v[idx].sum())
            cnt += len(v)
        if cnt:
            out[b] = tot / cnt
    return out


# ------------------------------------------------------------------------------------------------ io helpers
def save_table(df: pd.DataFrame, path_no_ext: Path, parquet: bool = True) -> None:
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(path_no_ext) + ".csv", index=False, float_format="%.17g")
    if parquet:
        df.to_parquet(str(path_no_ext) + ".parquet", index=False)


def jdump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ summary tables
SUMMARY_METRICS = ("mse_all", "mse_plateau", "mse_trans", "mse_clean", "bias_all", "q95_abs", "q99_abs", "max_abs")
SCOPES = [(m, c) for m in MODES for c in (1, 2, 3, "ALL")]


def _scope_clients(c) -> Tuple[int, ...]:
    return CLIENTS if c == "ALL" else (int(c),)


def summary_table(long: pd.DataFrame, metrics: Sequence[str] = SUMMARY_METRICS) -> pd.DataFrame:
    """Mean of every predictor per scope with hierarchical-bootstrap CI, plus the paired difference / ratio against persistence."""
    d = long[long.step >= 2]
    rows = []
    for mode, c in SCOPES:
        cl = _scope_clients(c)
        for metric in metrics:
            for pred in PREDICTORS:
                r = paired_vs_reference(d, pred, "persist", metric, mode, cl)
                rows.append(dict(mode=mode, client=str(c), predictor=pred, metric=metric,
                                 label="RETRO-WINDOW (native)" if pred in NETS else "baseline (causal-point)", **r))
    return pd.DataFrame(rows)


def knee_table(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Client-2 knee windows (V < 38000 mV somewhere in the window) versus the other client-2 windows."""
    d = long[(long.client == 2) & (long.step >= 2)].merge(
        win[["mode", "seed", "client", "step", "knee_window", "min_voltage"]], on=["mode", "seed", "client", "step"])
    rows = []
    for mode in MODES:
        for knee in (True, False):
            sub = d[(d["mode"] == mode) & (d.knee_window == knee)]
            for pred in PREDICTORS:
                s = sub[sub.predictor == pred]
                vals = [g["mse_all"].to_numpy() for _, g in s.groupby("seed")]
                dv = boot_ragged(vals)
                ref = sub[sub.predictor == "persist"]
                rv = [g["mse_all"].to_numpy() for _, g in ref.groupby("seed")]
                dr = boot_ragged(rv)
                est = float(s["mse_all"].mean())
                ci = ci_row(est, dv)
                # paired difference vs persistence on identical windows
                dd = [(g["mse_all"].to_numpy() - r["mse_all"].to_numpy()) for (_, g), (_, r) in zip(s.groupby("seed"), ref.groupby("seed"))]
                dif = ci_row(float(np.mean(np.concatenate(dd))), boot_ragged(dd))
                rows.append(dict(mode=mode, knee_window=knee, predictor=pred, n_windows_per_seed=int(len(vals[0])),
                                 steps=str(sorted(sub.step.unique().tolist())) if knee else "", mean_mse_all=est, lo=ci["lo"], hi=ci["hi"],
                                 diff_vs_persist=dif["est"], diff_lo=dif["lo"], diff_hi=dif["hi"],
                                 mean_mse_knee_rows=float(s["mse_knee"].mean()), n_knee_rows_per_window=float(s["n_knee"].mean())))
    return pd.DataFrame(rows)


def strata_table(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Does Net2 behave differently after repair-heavy windows?  Terciles (pooled over all OOS windows) of the repaired-point
    count of the current and of the previous window; paired differences per stratum, ragged hierarchical bootstrap."""
    w = win.copy()
    out = []
    piv = long[long.step >= 2].pivot_table(index=["mode", "seed", "client", "step"], columns="predictor", values="mse_all").reset_index()
    w = w.merge(piv, on=["mode", "seed", "client", "step"])
    for var in ("repaired_points", "repaired_points_prev"):
        q1, q2 = np.quantile(w[var], [1 / 3, 2 / 3])
        w[f"{var}_stratum"] = np.where(w[var] <= q1, "low", np.where(w[var] <= q2, "mid", "high"))
        for mode in MODES:
            for strat in ("low", "mid", "high", "all"):
                sub = w[(w["mode"] == mode)] if strat == "all" else w[(w["mode"] == mode) & (w[f"{var}_stratum"] == strat)]
                if len(sub) == 0:
                    continue
                for label, a, b in (("net2-net1", "net2", "net1"), ("net2-persist", "net2", "persist"), ("net1-persist", "net1", "persist"),
                                    ("net3-persist", "net3", "persist"), ("net3-net2", "net3", "net2")):
                    dd = [(g[a] - g[b]).to_numpy() for _, g in sub.groupby("seed")]
                    ci = ci_row(float(np.mean(np.concatenate(dd))), boot_ragged(dd))
                    out.append(dict(mode=mode, stratify_by=var, stratum=strat, edges=f"<= {q1:.1f} | <= {q2:.1f}", n_windows=int(len(sub)),
                                    mean_repaired_points=float(sub[var].mean()), contrast=label, diff=ci["est"], lo=ci["lo"], hi=ci["hi"],
                                    mean_net1=float(sub["net1"].mean()), mean_net2=float(sub["net2"].mean()),
                                    mean_net3=float(sub["net3"].mean()), mean_persist=float(sub["persist"].mean())))
    return pd.DataFrame(out)


def spike_frequency_table(flag_all: pd.DataFrame) -> pd.DataFrame:
    """Counts / rates of criterion (i), (ii) and their union per mode, client, network (24 OOS windows x 3 seeds per cell)."""
    d = flag_all.copy()
    d["any"] = d.crit_i | d.crit_ii
    g = d.groupby(["mode", "client", "predictor"]).agg(n_windows=("any", "size"), n_crit_i=("crit_i", "sum"), n_crit_ii=("crit_ii", "sum"),
                                                       n_any=("any", "sum")).reset_index()
    g["rate_any"] = g["n_any"] / g["n_windows"]
    return g


def persistence_zero_audit(long: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Why persistence clean-mask MSE is exactly 0: share of windows with pers_clean == 0 and with constant clean targets."""
    pers = long[(long.predictor == "persist") & (long.step >= 2)].merge(win[["mode", "seed", "client", "step", "target_var_clean", "n_levels_all"]],
                                                                         on=["mode", "seed", "client", "step"])
    g = pers.groupby(["mode", "client"]).agg(n_windows=("mse_clean", "size"), frac_pers_clean_exactly_zero=("mse_clean", lambda s: float((s == 0.0).mean())),
                                             frac_clean_target_constant=("target_var_clean", lambda s: float((s == 0.0).mean())),
                                             mean_pers_clean_mse=("mse_clean", "mean"), max_pers_clean_mse=("mse_clean", "max"),
                                             mean_n_clean=("n_clean", "mean")).reset_index()
    return g
