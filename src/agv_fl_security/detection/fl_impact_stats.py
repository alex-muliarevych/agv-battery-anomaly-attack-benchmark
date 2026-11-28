"""Statistics, summaries and figure data for A5 (FL impact under sensor faults) and B5 (G3 update poisoning), Change 30.

Everything is computed from the per-run artifacts written by ``attack_runner`` (predictions.npz, windows.npz,
per_method/*.npz, per_window.parquet, fl_rounds.parquet, update_log.parquet, checkpoints.pt) and the clean V2 baselines
``native_v2/runs/<mode>/seed<seed>/``.  Conventions:

* forecast error = MSE of the network prediction against the CLEAN target, all valid rows (30..599) of a window;
  out-of-sample (OOS) = prequential windows 2..25 (window 1 is scored by the random initial state and is excluded);
* ratio = mean over a window set of the attacked run's window MSE / mean over the SAME windows of the clean V2 run of
  the same mode and seed (paired);
* uncertainty: hierarchical bootstrap, seeds first (resampled with replacement), then windows within each drawn seed
  (2000 draws, ``numpy.random.default_rng(30030)``).  With 2 seeds the intervals are optimistic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SEQ = 30
WIN = 600
OOS_STEPS = tuple(range(2, 26))
NETS = ("net1_raw", "net2_rep", "net3_srv")
NSHORT = {"net1_raw": "net1", "net2_rep": "net2", "net3_srv": "net3"}
BOOT_SEED = 30030
N_BOOT = 2000
SEEDS = (42, 1042)
MODES = ("local_only", "fedavg", "fedprox_inv_loss")
CONS_FILE = "local_vol_corridor_consensus.npz"


# ------------------------------------------------------------------------------------------ primitives
def window_mse(pred: np.ndarray, clean: np.ndarray, rows: Optional[np.ndarray] = None) -> float:
    """MSE of ``pred`` vs the clean target on valid rows (>= SEQ), optionally restricted to the boolean ``rows``."""
    v = np.arange(len(clean)) >= SEQ
    if rows is not None:
        v = v & rows
    if not v.any():
        return float("nan")
    d = np.asarray(pred, dtype=np.float64)[v] - np.asarray(clean, dtype=np.float64)[v]
    return float(np.mean(d * d))


def persistence_pred(x: np.ndarray) -> np.ndarray:
    """Persistence forecast: value at t is x[t-1] (row 0 unused)."""
    p = np.zeros(len(x), dtype=np.float64)
    p[1:] = np.asarray(x, dtype=np.float64)[:-1]
    return p


def window_sets(inj_steps: Iterable[int], steps: Sequence[int] = OOS_STEPS) -> Dict[str, List[int]]:
    """Window sets (1-based fl_step) used for the persistence analysis of a corruption placed in ``inj_steps``."""
    steps = list(steps)
    inj = sorted(s for s in set(inj_steps) if s in steps)
    out: Dict[str, List[int]] = {"ALL": steps, "INJ": inj, "NONINJ": [s for s in steps if s not in inj]}
    if inj:
        first, last = inj[0], inj[-1]
        out["PRE"] = [s for s in steps if s < first]
        out["POST_NONINJ"] = [s for s in steps if s > first and s not in inj]
        out["NEXT"] = [s + 1 for s in inj if (s + 1) in steps and (s + 1) not in inj]
        out["AFTER_LAST"] = [s for s in steps if s > last]
    else:
        out.update({"PRE": [], "POST_NONINJ": [], "NEXT": [], "AFTER_LAST": []})
    return out


def hier_bootstrap_ratio(att: Sequence[np.ndarray], cln: Sequence[np.ndarray], n_boot: int = N_BOOT,
                         seed: int = BOOT_SEED) -> Tuple[float, float]:
    """95 % interval of  sum(att)/sum(cln)  under a hierarchical bootstrap (seeds, then windows within each drawn seed).

    ``att[i]`` / ``cln[i]`` hold the paired per-window values of seed i (equal lengths; units are windows).
    """
    A = np.stack([np.asarray(a, dtype=np.float64) for a in att])
    C = np.stack([np.asarray(c, dtype=np.float64) for c in cln])
    S, W = A.shape
    rng = np.random.default_rng(seed)
    si = rng.integers(0, S, size=(n_boot, S))
    wi = rng.integers(0, W, size=(n_boot, S, W))
    a = A[si[:, :, None], wi]
    c = C[si[:, :, None], wi]
    r = a.sum(axis=(1, 2)) / c.sum(axis=(1, 2))
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


# --------------------------------------------------------------------------------------------- loaders
def read_status(d: Path) -> Optional[dict]:
    try:
        return json.loads((Path(d) / "status.json").read_text())
    except Exception:
        return None


def is_complete(d: Path) -> bool:
    st = read_status(d)
    return bool(st and st.get("status") == "COMPLETE")


def clean_signals(c30: Path, mode: str = "fedavg", seed: int = 42) -> np.ndarray:
    """(3, 15000) clean target series from the clean V2 run (identical for every mode/seed)."""
    w = np.load(Path(c30) / "native_v2" / "runs" / mode / f"seed{seed}" / "windows.npz")
    raw = w["raw"]                                                  # [step, client, point]
    return np.concatenate([raw[s] for s in range(raw.shape[0])], axis=1)


def clean_run_dir(c30: Path, mode: str, seed: int) -> Path:
    return Path(c30) / "native_v2" / "runs" / mode / f"seed{seed}"


def per_window_table(run_dir: Path, clean_sig: np.ndarray, eff: Optional[np.ndarray] = None,
                     eff_client: int = 1) -> pd.DataFrame:
    """One row per (fl_step, client): forecast MSE of every network vs the CLEAN target + diagnostics.

    ``eff`` = boolean (15000,) effective-corruption mask of client ``eff_client`` (1-based), or None (no corruption).
    For the corrupted client the consensus detection / native repair against the effective mask is summarised too.
    """
    d = Path(run_dir)
    p = np.load(d / "predictions.npz")
    w = np.load(d / "windows.npz")
    pw = pd.read_parquet(d / "per_window.parquet")
    cons = np.load(d / "per_method" / CONS_FILE)["score"] if (d / "per_method" / CONS_FILE).exists() else None
    steps = [int(s) for s in p["steps"]]
    rows = []
    for si, s in enumerate(steps):
        lo = (s - 1) * WIN
        for c in range(p["pred_net1_raw"].shape[1]):
            clean = clean_sig[c][lo:lo + WIN]
            inp = p["target_raw_window"][si, c]                      # window as fed to the system (corrupted for client 1)
            e = (eff[lo:lo + WIN] if (eff is not None and c == eff_client - 1) else np.zeros(WIN, dtype=bool))
            row = {"fl_step": s, "client": c + 1, "n_eff": int(e.sum()), "n_eff_valid": int((e & (np.arange(WIN) >= SEQ)).sum()),
                   "injected": bool(e.any())}
            for net in NETS:
                pr = p[f"pred_{net}"][si, c]
                row[f"mse_{NSHORT[net]}"] = window_mse(pr, clean)
                row[f"mse_{NSHORT[net]}_eff"] = window_mse(pr, clean, e) if e.any() else float("nan")
                row[f"mse_{NSHORT[net]}_unt"] = window_mse(pr, clean, ~e)
            row["mse_pers_clean"] = window_mse(persistence_pred(clean), clean)
            row["mse_pers_input"] = window_mse(persistence_pred(inp), clean)
            row["input_mae_vs_clean"] = float(np.abs(inp - clean).mean())
            # native repair / detection of the corrupted rows
            rep, raw_in = w["repaired"][si, c], w["raw"][si, c]
            capped = w["repair_mask_after_cap"][si, c]
            row["n_repair_mask"] = int(capped.sum())
            row["n_changed"] = int((rep != raw_in).sum())
            if cons is not None:
                flags = cons[si, c] > 0
                row["n_cons_flag"] = int(flags.sum())
                row["n_cons_flag_on_eff"] = int((flags & e).sum())
            if e.any():
                row["n_repair_mask_on_eff"] = int((capped & e).sum())
                row["n_changed_on_eff"] = int(((rep != raw_in) & e).sum())
                row["n_improved_on_eff"] = int((np.abs(rep - clean) < np.abs(raw_in - clean))[e].sum())
                row["n_restored_on_eff"] = int((np.abs(rep - clean) <= 0.5)[e].sum())
                row["mae_input_on_eff"] = float(np.abs(raw_in - clean)[e].mean())
                row["mae_repaired_on_eff"] = float(np.abs(rep - clean)[e].mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    keep = ["fl_step", "client", "repaired_points", "epochs_true_net1", "epochs_true_net2", "epochs_true_net3",
            "train_loss_net1", "train_loss_net2", "train_loss_net3", "ev_net1_raw__scale_used", "ev_net2_rep__scale_used",
            "ev_net3_srv__scale_used", "pre_clamp_norm_net1", "pre_clamp_norm_net2", "pre_clamp_norm_net3"]
    keep = [k for k in keep if k in pw.columns]
    return df.merge(pw[keep], on=["fl_step", "client"], how="left")


# ----------------------------------------------------------------------------------------- ratio engine
def pair_tables(att: pd.DataFrame, cln: pd.DataFrame) -> pd.DataFrame:
    """Join an attacked per-window table with the clean one (same mode/seed) on (fl_step, client).

    Every numeric column of the clean table is attached with the suffix ``__clean``.
    """
    cols = [c for c in cln.columns if c not in ("fl_step", "client") and pd.api.types.is_numeric_dtype(cln[c])]
    c2 = cln[["fl_step", "client"] + cols].rename(columns={c: c + "__clean" for c in cols})
    return att.merge(c2, on=["fl_step", "client"], how="inner")


def _unit_values(paired: pd.DataFrame, clients: Sequence[int], metric: str, steps: Sequence[int]):
    """Per-step (a, c): mean over ``clients`` of the attacked / clean window MSE; unit = step (block over clients)."""
    sub = paired[paired.client.isin(clients) & paired.fl_step.isin(steps)]
    g = sub.groupby("fl_step")
    a = g[metric].mean().reindex(list(steps)).to_numpy()
    c = g[metric + "__clean"].mean().reindex(list(steps)).to_numpy()
    return a, c


def ratio_cells(paired_by_seed: Dict[int, pd.DataFrame], groups: Dict[str, Sequence[int]], metrics: Dict[str, str],
                sets: Dict[str, List[int]], bootstrap: bool = True) -> List[dict]:
    """Rows: per seed and pooled ratio (+ bootstrap CI) for every (group, metric, window set)."""
    out: List[dict] = []
    for gname, clients in groups.items():
        for mname, mcol in metrics.items():
            for sname, steps in sets.items():
                if not steps:
                    continue
                per_seed_a, per_seed_c = [], []
                for sd in sorted(paired_by_seed):
                    a, c = _unit_values(paired_by_seed[sd], clients, mcol, steps)
                    per_seed_a.append(a)
                    per_seed_c.append(c)
                    out.append({"seed": str(sd), "group": gname, "metric": mname, "set": sname, "n_windows": len(steps),
                                "mse_att": float(np.nanmean(a)), "mse_clean": float(np.nanmean(c)),
                                "ratio": float(np.nanmean(a) / np.nanmean(c)) if np.nanmean(c) > 0 else float("nan"),
                                "ci_lo": float("nan"), "ci_hi": float("nan")})
                A, C = np.concatenate(per_seed_a), np.concatenate(per_seed_c)
                row = {"seed": "pooled", "group": gname, "metric": mname, "set": sname, "n_windows": len(steps),
                       "mse_att": float(np.nanmean(A)), "mse_clean": float(np.nanmean(C)),
                       "ratio": float(np.nanmean(A) / np.nanmean(C)) if np.nanmean(C) > 0 else float("nan"),
                       "ci_lo": float("nan"), "ci_hi": float("nan")}
                if bootstrap and len(per_seed_a) >= 1 and np.isfinite(A).all() and np.isfinite(C).all() and C.sum() > 0:
                    row["ci_lo"], row["ci_hi"] = hier_bootstrap_ratio(per_seed_a, per_seed_c)
                out.append(row)
    return out


# ================================================================================================ state distance
def load_after_states(run_dir: Path, client: int = 1) -> Dict[Tuple[str, int], Dict]:
    """{(net, fl_step): state dict after the round} for ``client`` (global state in exchange rounds, own state otherwise)."""
    import torch
    d = Path(run_dir)
    ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)
    fr = pd.read_parquet(d / "fl_rounds.parquet")
    fr = fr[fr.client == client]
    return {(r.net, int(r.fl_step)): ck["states"][r.local_hash_after] for r in fr.itertuples()}


def state_distance_table(att_dir: Path, cln_states: Dict[Tuple[str, int], Dict], client: int = 1) -> pd.DataFrame:
    """L2 distance between the attacked and the clean run's client state after every round, per network."""
    a = load_after_states(att_dir, client)
    rows = []
    for (net, step), sd in sorted(a.items()):
        c = cln_states[(net, step)]
        l2 = float(np.sqrt(sum(float(((sd[k].double() - c[k].double()) ** 2).sum()) for k in sd)))
        rows.append({"net": net, "fl_step": step, "state_l2_vs_clean": l2})
    return pd.DataFrame(rows)


# ================================================================================================ A5: FL impact
FL_GROUPS = {"c1_corrupted": [1], "benign_c2c3": [2, 3], "c2": [2], "c3": [3]}
FL_METRICS = {"net1": "mse_net1", "net2": "mse_net2", "net3": "mse_net3", "pers_input": "mse_pers_input",
              "pers_clean": "mse_pers_clean"}


def _paths():
    from agv_fl_security.detection import attack_runner as ar
    return ar


def fl_paired(c30: Path) -> Tuple[Dict[Tuple[str, str, int], pd.DataFrame], pd.DataFrame, np.ndarray]:
    """Paired per-window tables for all complete FL-impact runs + run-status table."""
    ar = _paths()
    cs = clean_signals(c30)
    clean_cache: Dict[Tuple[str, int], pd.DataFrame] = {}
    paired: Dict[Tuple[str, str, int], pd.DataFrame] = {}
    status_rows = []
    for fam in ar.FL_FAMILIES:
        eff = ar.load_verified_overlay(fam)["mask_effective"]
        for mode in ar.MODES:
            for seed in ar.FL_SEEDS:
                d = ar.job_dir("fl", fam, mode, seed, c30)
                s = read_status(d)
                status_rows.append({"kind": "fl", "key": fam, "mode": mode, "seed": seed,
                                    "status": (s or {}).get("status", "NOT RUN"),
                                    "wall_seconds": (s or {}).get("wall_seconds"),
                                    "exception": ((s or {}).get("exception") or {}).get("msg", ""),
                                    "overlay_sha256": (s or {}).get("overlay_sha256"),
                                    "checks_ok": all(((s or {}).get("artifacts") or {}).get("checks", {}).values())
                                    if s and s.get("artifacts") else False})
                if not is_complete(d):
                    continue
                att = per_window_table(d, cs, eff)
                if (mode, seed) not in clean_cache:
                    clean_cache[(mode, seed)] = per_window_table(clean_run_dir(c30, mode, seed), cs, None)
                p = pair_tables(att, clean_cache[(mode, seed)])
                p.insert(0, "seed", seed)
                p.insert(0, "mode", mode)
                p.insert(0, "family", fam)
                paired[(fam, mode, seed)] = p
    return paired, pd.DataFrame(status_rows), cs


def build_fl_impact(c30: Optional[Path] = None, write: bool = True) -> Dict[str, pd.DataFrame]:
    ar = _paths()
    c30 = Path(c30 or ar.C30)
    out = c30 / "sensor_attacks"
    paired, status, cs = fl_paired(c30)
    allp = pd.concat(paired.values(), ignore_index=True)
    checks: Dict[str, object] = {"n_complete": int(len(paired)), "n_expected": 30}

    # ---- sanity: windows before the first corruption are bit-identical to the clean run (all clients, all nets)
    pre_max = []
    for (fam, mode, seed), p in paired.items():
        first = int(p[(p.client == 1) & p.injected].fl_step.min())
        q = p[p.fl_step < first]
        for n in ("net1", "net2", "net3"):
            pre_max.append(float(np.abs(q[f"mse_{n}"] - q[f"mse_{n}__clean"]).max()))
    checks["pre_injection_windows_max_abs_diff"] = max(pre_max)
    lo = allp[(allp["mode"] == "local_only") & allp.client.isin([2, 3])]
    checks["local_only_benign_net1_net2_max_abs_diff"] = float(max(np.abs(lo.mse_net1 - lo.mse_net1__clean).max(),
                                                                    np.abs(lo.mse_net2 - lo.mse_net2__clean).max()))

    # ---- ratio summary (long form)
    rows = []
    for fam in ar.FL_FAMILIES:
        for mode in ar.MODES:
            pbs = {sd: paired[(fam, mode, sd)] for sd in ar.FL_SEEDS if (fam, mode, sd) in paired}
            if not pbs:
                continue
            first = pbs[min(pbs)]
            inj = sorted(first[(first.client == 1) & first.injected].fl_step.unique().tolist())
            sets = window_sets(inj)
            for r in ratio_cells(pbs, FL_GROUPS, FL_METRICS, sets):
                r.update(family=fam, mode=mode)
                rows.append(r)
    summ = pd.DataFrame(rows)
    summ = summ[["family", "mode", "seed", "group", "metric", "set", "n_windows", "mse_att", "mse_clean", "ratio", "ci_lo",
                 "ci_hi"]]

    # ---- consensus detection / native repair of the corrupted rows (client 1, injected windows)
    cr = []
    for (fam, mode, seed), p in paired.items():
        q = p[(p.client == 1) & p.injected]
        n_eff = int(q.n_eff.sum())
        w = q.n_eff.to_numpy(dtype=float)
        cr.append({"family": fam, "mode": mode, "seed": seed, "n_injected_windows": len(q), "n_eff_rows": n_eff,
                   "consensus_flagged_eff": int(q.n_cons_flag_on_eff.sum()),
                   "consensus_recall_eff": float(q.n_cons_flag_on_eff.sum() / max(n_eff, 1)),
                   "repair_mask_on_eff": int(q.n_repair_mask_on_eff.sum()),
                   "changed_on_eff": int(q.n_changed_on_eff.sum()),
                   "improved_on_eff": int(q.n_improved_on_eff.sum()), "restored_within_0p5_on_eff": int(q.n_restored_on_eff.sum()),
                   "missed_eff_rows": int(n_eff - q.n_cons_flag_on_eff.sum()),
                   "mae_input_vs_clean_on_eff": float(np.average(q.mae_input_on_eff, weights=w)),
                   "mae_repaired_vs_clean_on_eff": float(np.average(q.mae_repaired_on_eff, weights=w)),
                   "cons_flags_total_inj_windows": int(q.n_cons_flag.sum()),
                   "cons_flags_total_inj_windows_clean_run": int(q.n_cons_flag__clean.sum()),
                   "changed_total_inj_windows": int(q.n_changed.sum()),
                   "changed_total_inj_windows_clean_run": int(q.n_changed__clean.sum())})
    consensus = pd.DataFrame(cr)

    # ---- state distance (client 1, all nets) vs the clean run
    sd_rows = []
    cln_state_cache: Dict[Tuple[str, int], Dict] = {}
    for (fam, mode, seed), p in paired.items():
        if (mode, seed) not in cln_state_cache:
            cln_state_cache[(mode, seed)] = load_after_states(clean_run_dir(c30, mode, seed), 1)
        t = state_distance_table(ar.job_dir("fl", fam, mode, seed, c30), cln_state_cache[(mode, seed)], 1)
        t.insert(0, "seed", seed), t.insert(0, "mode", mode), t.insert(0, "family", fam)
        sd_rows.append(t)
    sdist = pd.concat(sd_rows, ignore_index=True)

    res = {"summary": summ, "status": status, "consensus_repair": consensus, "per_window": allp, "state_distance": sdist,
           "checks": checks}
    res["vs_c29"] = fl_vs_c29(summ, allp)
    res["diagnosis_fedprox_dropout"] = None
    if write:
        out.mkdir(parents=True, exist_ok=True)
        summ.to_csv(out / "fl_impact_summary.csv", index=False)
        status.to_csv(out / "fl_impact_run_status.csv", index=False)
        consensus.to_csv(out / "fl_impact_consensus_repair.csv", index=False)
        sdist.to_csv(out / "fl_impact_state_distance.csv", index=False)
        allp.to_parquet(out / "fl_impact_per_window.parquet", index=False)
        res["vs_c29"].to_csv(out / "fl_impact_vs_c29.csv", index=False)
        (out / "fl_impact_checks.json").write_text(json.dumps(checks, indent=2))
    return res


def fl_vs_c29(summ: pd.DataFrame, allp: pd.DataFrame) -> pd.DataFrame:
    """Per (family, mode, seed, client): V2 ratio (net1/net2/net3, all OOS windows) next to the Change 29 ratio."""
    ar = _paths()
    c29 = pd.read_csv(ar.C29 / "sensor_fault_results" / "fl_impact_summary.csv")
    c29 = c29[(c29.huber_fallback == False) & (c29.status == "COMPLETE")]  # noqa: E712
    rows = []
    for (fam, mode, seed), q in allp.groupby(["family", "mode", "seed"]):
        qq = q[q.fl_step >= 2]
        for c in (1, 2, 3):
            x = qq[qq.client == c]
            r = {"family": fam, "mode": mode, "seed": seed, "client": c}
            for n in ("net1", "net2", "net3"):
                r[f"v2_{n}_ratio"] = float(x[f"mse_{n}"].mean() / x[f"mse_{n}__clean"].mean())
                r[f"v2_{n}_mse"] = float(x[f"mse_{n}"].mean())
                r[f"v2_{n}_mse_clean_run"] = float(x[f"mse_{n}__clean"].mean())
            m = c29[(c29.key == fam) & (c29["mode"] == mode) & (c29.seed == seed) & (c29.client == c)]
            if len(m):
                m = m.iloc[0]
                r.update({"c29_net1_ratio": float(m.ratio_mse_raw_all), "c29_net2_ratio": float(m.ratio_mse_rep_all),
                          "c29_net1_mse": float(m.oos_mse_raw_all), "c29_net2_mse": float(m.oos_mse_rep_all),
                          "c29_net1_mse_clean_run": float(m.clean_oos_mse_raw_all),
                          "c29_net2_mse_clean_run": float(m.clean_oos_mse_rep_all)})
                if c == 1:
                    r["c29_consensus_recall_inj"] = float(m.inpipeline_consensus_recall)
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- fedprox x dropout diagnosis
def diagnose_dropout(c30: Optional[Path] = None, paired: Optional[Dict] = None, counterfactual: bool = True,
                     write: bool = True) -> Dict[str, pd.DataFrame]:
    """Why does Net2/Net3 under fedprox_inv_loss show a far larger dropout_0 damage than under fedavg / local_only?"""
    ar = _paths()
    c30 = Path(c30 or ar.C30)
    if paired is None:
        paired, _, _ = fl_paired(c30)
    cs = clean_signals(c30)
    eff = ar.load_verified_overlay("dropout_0")["mask_effective"]
    win_rows, miss_rows = [], []
    for mode in ar.MODES:
        for seed in ar.FL_SEEDS:
            p = paired[("dropout_0", mode, seed)]
            d = ar.job_dir("fl", "dropout_0", mode, seed, c30)
            fr = pd.read_parquet(d / "fl_rounds.parquet")
            frc = pd.read_parquet(clean_run_dir(c30, mode, seed) / "fl_rounds.parquet")
            cons = np.load(d / "per_method" / CONS_FILE)
            win = np.load(d / "windows.npz")
            pred = np.load(d / "predictions.npz")
            q = p[(p.client == 1) & (p.fl_step >= 2)]
            for r in q.itertuples():
                w2 = fr[(fr.fl_step == r.fl_step) & (fr.net == "net2_rep") & (fr.client == 1)].iloc[0]
                w2c = frc[(frc.fl_step == r.fl_step) & (frc.net == "net2_rep") & (frc.client == 1)].iloc[0]
                missed = int(r.n_eff - r.n_cons_flag_on_eff) if r.injected else 0
                win_rows.append({
                    "mode": mode, "seed": seed, "fl_step": r.fl_step, "injected": bool(r.injected), "n_eff": int(r.n_eff),
                    "consensus_flagged_eff": int(r.n_cons_flag_on_eff) if r.injected else 0, "missed_eff_rows": missed,
                    "repair_mask_on_eff": int(r.n_repair_mask_on_eff) if r.injected else 0,
                    "n_repair_mask_total": int(r.n_repair_mask), "n_repair_mask_total_clean_run": int(r.n_repair_mask__clean),
                    "mse_net2": r.mse_net2, "mse_net2_clean_run": r.mse_net2__clean, "mse_net3": r.mse_net3,
                    "mse_net3_clean_run": r.mse_net3__clean, "mse_net1": r.mse_net1, "mse_net1_clean_run": r.mse_net1__clean,
                    "net2_eval_scale": getattr(r, "ev_net2_rep__scale_used"), "net2_eval_scale_clean_run": getattr(r, "ev_net2_rep__scale_used__clean"),
                    "net2_train_loss": r.train_loss_net2, "net2_train_loss_clean_run": r.train_loss_net2__clean,
                    "net2_agg_weight_client1": float(w2.agg_weight_norm), "net2_agg_weight_client1_clean_run": float(w2c.agg_weight_norm),
                    "net2_pre_clamp_norm_client1": float(w2.pre_clamp_norm), "net2_pre_clamp_norm_client1_clean_run": float(w2c.pre_clamp_norm)})
                if missed > 0:
                    si, lo = r.fl_step - 1, (r.fl_step - 1) * WIN
                    e = eff[lo:lo + WIN]
                    score, lvl = cons["score"][si, 0], cons["level"][si, 0]
                    thr = cons["thr_level_idx"][si, 0] if "thr_level_idx" in cons.files else None
                    clean = cs[0][lo:lo + WIN]
                    for i in np.flatnonzero(e & ~(score > 0)):
                        row = {"mode": mode, "seed": seed, "fl_step": r.fl_step, "local_row": int(i), "raw": float(win["raw"][si, 0, i]),
                               "clean": float(clean[i]), "repaired": float(win["repaired"][si, 0, i]),
                               "consensus_level": float(lvl[i]), "consensus_threshold": None if thr is None else float(thr[i]),
                               "consensus_score": float(score[i])}
                        for n in NETS:
                            err = (pred[f"pred_{n}"][si, 0] - clean) ** 2
                            row[f"sqerr_{NSHORT[n]}_window"] = float(err[SEQ:].sum())
                            row[f"sqerr_{NSHORT[n]}_next30_rows"] = float(err[i + 1:i + 31].sum())
                        miss_rows.append(row)
    wins = pd.DataFrame(win_rows)
    miss = pd.DataFrame(miss_rows)
    res = {"windows": wins, "missed_rows": miss}
    # contribution of the missed-row windows to the all-OOS ratio
    ratio_rows = []
    for (mode, seed), g in wins.groupby(["mode", "seed"]):
        for n in ("net2", "net3"):
            tot = g[f"mse_{n}"].mean() / g[f"mse_{n}_clean_run"].mean()
            ex = g[g.missed_eff_rows == 0]
            ratio_rows.append({"mode": mode, "seed": seed, "net": n, "ratio_all_oos": float(tot),
                               "n_windows_with_missed_rows": int((g.missed_eff_rows > 0).sum()),
                               "ratio_excluding_missed_windows": float(ex[f"mse_{n}"].mean() / ex[f"mse_{n}_clean_run"].mean()),
                               "share_of_excess_mse_from_missed_windows": float(
                                   (g[g.missed_eff_rows > 0][f"mse_{n}"] - g[g.missed_eff_rows > 0][f"mse_{n}_clean_run"]).sum()
                                   / max((g[f"mse_{n}"] - g[f"mse_{n}_clean_run"]).sum(), 1e-12))})
    res["contribution"] = pd.DataFrame(ratio_rows)
    # Change 29 evidence for the same effect (read only)
    c29_rows = []
    for mode in ("fedavg", "fedprox_inv_loss"):
        for seed in ar.FL_SEEDS:
            f = ar.C29 / "sensor_fault_results" / "fl_impact" / "dropout_0__test__c1" / mode / f"seed{seed}" / "per_window.parquet"
            if not f.exists():
                continue
            c = pd.read_parquet(f)
            c = c[(c.client == 1) & (c.injected)]
            for r in c.itertuples():
                c29_rows.append({"mode": mode, "seed": seed, "fl_step": r.fl_step, "n_eff": r.n_eff, "consensus_tp": r.consensus_tp,
                                 "missed_eff_rows": int(r.n_eff - r.consensus_tp), "mse_rep_all": r.mse_rep_all})
    res["c29_windows"] = pd.DataFrame(c29_rows)
    if counterfactual and len(miss):
        res["counterfactual"] = _counterfactual_patch(c30, miss)
    if write:
        o = c30 / "sensor_attacks"
        wins.to_csv(o / "diag_fedprox_dropout_windows.csv", index=False)
        miss.to_csv(o / "diag_fedprox_dropout_missed_rows.csv", index=False)
        res["contribution"].to_csv(o / "diag_fedprox_dropout_contribution.csv", index=False)
        res["c29_windows"].to_csv(o / "diag_fedprox_dropout_c29_windows.csv", index=False)
        if "counterfactual" in res:
            res["counterfactual"].to_csv(o / "diag_fedprox_dropout_counterfactual.csv", index=False)
    return res


def _counterfactual_patch(c30: Path, miss: pd.DataFrame) -> pd.DataFrame:
    """Re-evaluate Net2/Net3 on the repaired window of a missed-row window with the missed rows set to the CLEAN value."""
    import tempfile

    import torch

    from agv_fl_security.detection import native_loader as nl
    ar = _paths()
    cs = clean_signals(c30)
    eff = ar.load_verified_overlay("dropout_0")["mask_effective"]
    ns = nl.load_native(c30_root=c30, threads=1, module_name="olena_nb_v2_cf")
    rows = []
    try:
        with tempfile.TemporaryDirectory() as td:
            for (mode, seed, step), g in miss.groupby(["mode", "seed", "fl_step"]):
                d = ar.job_dir("fl", "dropout_0", mode, seed, c30)
                cfg = nl.make_config(ns, c30, mode=mode, seed=int(seed), results_dir=Path(td) / "r", run_control_validation=False)
                ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)["states"]
                pw = pd.read_parquet(d / "per_window.parquet")
                pw = pw[(pw.fl_step == step) & (pw.client == 1)].iloc[0]
                si, lo = step - 1, (step - 1) * WIN
                w = np.load(d / "windows.npz")
                rep = w["repaired"][si, 0].copy()
                clean = cs[0][lo:lo + WIN]
                patched = rep.copy()
                idx = g.local_row.to_numpy()
                patched[idx] = clean[idx]
                ev = eff[lo:lo + WIN]
                event = rep.copy()                       # whole effective run (+-1 row of bridge) around each missed row
                for i in idx:
                    a = b = int(i)
                    while a > 0 and ev[a - 1]:
                        a -= 1
                    while b < WIN - 1 and ev[b + 1]:
                        b += 1
                    event[max(a - 1, 0):min(b + 2, WIN)] = clean[max(a - 1, 0):min(b + 2, WIN)]
                for net, col in (("net2", "hash_state_net2_rep"), ("net3", "hash_state_net3_srv")):
                    sd = ck[pw[col]]
                    for tag, win_in in (("as_run", rep), ("missed_rows_set_to_clean", patched),
                                        ("whole_missed_event_set_to_clean", event)):
                        _, _, stt = ns.lstm_window_predict_and_metrics(win_in, sd, cfg, eval_target=clean)
                        rows.append({"mode": mode, "seed": int(seed), "fl_step": int(step), "net": net, "input": tag,
                                     "n_patched_rows": int(len(idx)), "all_valid_mse_vs_clean": float(stt["all_valid_mse"])})
    finally:
        nl.unload(ns.__name__)
    return pd.DataFrame(rows)


# ================================================================================================ B5: G3 updates
UPD_GROUPS = {"benign_c1c2": [1, 2], "attacker_c3": [3], "c1": [1], "c2": [2]}
G3_SETS = {"ALL": list(OOS_STEPS), "EARLY": list(range(2, 9)), "MID": list(range(9, 17)), "LATE": list(range(17, 26))}
NET_EXCHANGES = {"local_only": ("net3",), "fedavg": ("net1", "net2", "net3"), "fedprox_inv_loss": ("net1", "net2", "net3")}
NET_DESC = {"net1": "Net1 (raw windows)", "net2": "Net2 (repaired windows)", "net3": "Net3 (server clipped FedAvg, repaired windows)"}
NET_FULL = {"net1": "net1_raw", "net2": "net2_rep", "net3": "net3_srv"}


def update_paired(c30: Path):
    """{(variant, attack, mode, seed): paired DataFrame} for all complete update-attack runs, plus status rows."""
    ar = _paths()
    cs = clean_signals(c30)
    clean_cache: Dict[Tuple[str, int], pd.DataFrame] = {}
    out, status_rows = {}, []
    for variant, kind, modes in (("native", "update", ar.MODES), ("server_clip_diagnostic", "diag", ("fedavg",))):
        for atk in ar.UPDATE_ATTACKS:
            for mode in modes:
                for seed in ar.FL_SEEDS:
                    d = ar.job_dir(kind, atk, mode, seed, c30)
                    s = read_status(d)
                    status_rows.append({"variant": variant, "attack": atk, "mode": mode, "seed": seed,
                                        "status": (s or {}).get("status", "NOT RUN"), "wall_seconds": (s or {}).get("wall_seconds"),
                                        "update_attack_calls": (s or {}).get("update_attack_calls"),
                                        "update_attack_calls_expected": (s or {}).get("update_attack_calls_expected"),
                                        "attacked_networks": ",".join((s or {}).get("update_attack_nets", [])),
                                        "exception": ((s or {}).get("exception") or {}).get("msg", "")})
                    if not is_complete(d):
                        continue
                    att = per_window_table(d, cs, None)
                    if (mode, seed) not in clean_cache:
                        clean_cache[(mode, seed)] = per_window_table(clean_run_dir(c30, mode, seed), cs, None)
                    p = pair_tables(att, clean_cache[(mode, seed)])
                    out[(variant, atk, mode, seed)] = p
    return out, pd.DataFrame(status_rows), cs


def build_update_attacks(c30: Optional[Path] = None, write: bool = True) -> Dict[str, pd.DataFrame]:
    ar = _paths()
    c30 = Path(c30 or ar.C30)
    out_dir = c30 / "update_attacks"
    paired, status, cs = update_paired(c30)
    checks: Dict[str, object] = {"n_complete_native": sum(1 for k in paired if k[0] == "native"),
                                 "n_complete_diag": sum(1 for k in paired if k[0] != "native")}
    cln_state: Dict[Tuple[str, int], Dict] = {}
    cln_fr: Dict[Tuple[str, int], pd.DataFrame] = {}
    for mode in ar.MODES:
        for seed in ar.FL_SEEDS:
            cln_fr[(mode, seed)] = pd.read_parquet(clean_run_dir(c30, mode, seed) / "fl_rounds.parquet")

    ratio_rows, per_round, sdist_rows, main_rows = [], [], [], []
    for variant in ("native", "server_clip_diagnostic"):
        kind = "update" if variant == "native" else "diag"
        for atk in ar.UPDATE_ATTACKS:
            for mode in (ar.MODES if variant == "native" else ("fedavg",)):
                applicable = NET_EXCHANGES[mode]
                for net in ("net1", "net2", "net3"):
                    base = {"variant": variant, "attack": atk, "mode": mode, "net": net, "network": NET_DESC[net]}
                    if net not in applicable:
                        main_rows.append(dict(base, seed="all", status="NOT_APPLICABLE",
                                              reason="no parameter exchange for this network in local_only (N/A, not 0)"))
                        continue
                    pbs = {sd: paired[(variant, atk, mode, sd)] for sd in ar.FL_SEEDS if (variant, atk, mode, sd) in paired}
                    if len(pbs) < len(ar.FL_SEEDS):
                        main_rows.append(dict(base, seed="all", status="NOT RUN", reason="missing runs"))
                        continue
                    cells = ratio_cells(pbs, UPD_GROUPS, {net: f"mse_{net}"}, G3_SETS)
                    for r in cells:
                        r.update(variant=variant, attack=atk, mode=mode, net=net)
                        ratio_rows.append(r)
                    idx = {(r["seed"], r["group"], r["set"]): r for r in cells}
                    for sd in list(map(str, ar.FL_SEEDS)) + ["pooled"]:
                        row = dict(base, seed=sd, status="COMPLETE", reason="")
                        b, a = idx[(sd, "benign_c1c2", "ALL")], idx[(sd, "attacker_c3", "ALL")]
                        row.update({"benign_mse_attacked": b["mse_att"], "benign_mse_clean_run": b["mse_clean"],
                                    "benign_damage_ratio": b["ratio"], "benign_ci_lo": b["ci_lo"], "benign_ci_hi": b["ci_hi"],
                                    "attacker_c3_damage_ratio": a["ratio"]})
                        for sname in ("EARLY", "MID", "LATE"):
                            row[f"benign_ratio_{sname.lower()}"] = idx[(sd, "benign_c1c2", sname)]["ratio"]
                        c1, c2 = idx[(sd, "c1", "ALL")]["ratio"], idx[(sd, "c2", "ALL")]["ratio"]
                        row["benign_ratio_mean_of_client_ratios"] = float(np.mean([c1, c2]))
                        row["client1_ratio"], row["client2_ratio"] = c1, c2
                        if sd != "pooled":
                            seed = int(sd)
                            d = ar.job_dir(kind, atk, mode, seed, c30)
                            ul = pd.read_parquet(d / "update_log.parquet")
                            u = ul[ul.net == NET_FULL[net]]
                            fr = pd.read_parquet(d / "fl_rounds.parquet")
                            w_att = fr[(fr.net == NET_FULL[net]) & (fr.client == 3)].agg_weight_norm
                            fc = cln_fr[(mode, seed)]
                            w_cln = fc[(fc.net == NET_FULL[net]) & (fc.client == 3)].agg_weight_norm
                            row.update({"attacker_weight_mean": float(w_att.mean()), "attacker_weight_min": float(w_att.min()),
                                        "attacker_weight_max": float(w_att.max()), "attacker_weight_clean_run_mean": float(w_cln.mean()),
                                        "attacker_self_loss_mean": float(fr[(fr.net == NET_FULL[net]) & (fr.client == 3)].train_loss.mean()),
                                        "median_norm_honest_own": float(u.norm_honest_own.median()),
                                        "median_norm_submitted": float(u.norm_submitted.median()),
                                        "median_norm_benign": float(u.norm_benign_median.median()),
                                        "norm_submitted_over_benign": float(u.norm_submitted.median() / u.norm_benign_median.median()),
                                        "mean_cos_submitted_vs_benign_mean": float(u.cos_submitted_vs_benign_mean.mean()),
                                        "n_attacked_rounds": int(len(u))})
                            if variant != "native":
                                row["server_clip_bound_fraction_attacker"] = float(u.clip_att_bound.mean())
                                row["server_clip_median_post_norm_attacker"] = float(u.clip_att_post_norm.median())
                                row["server_clip_bound_fraction_benign"] = float(
                                    np.mean([u.clip_ben1_bound.mean(), u.clip_ben2_bound.mean()]))
                            if mode not in cln_state or (mode, seed) not in cln_state:
                                cln_state[(mode, seed)] = load_after_states(clean_run_dir(c30, mode, seed), 1)
                            t = state_distance_table(d, cln_state[(mode, seed)], 1)
                            t = t[t.net == NET_FULL[net]]
                            row["state_l2_vs_clean_mean"] = float(t.state_l2_vs_clean.mean())
                            row["state_l2_vs_clean_last"] = float(t.state_l2_vs_clean.iloc[-1])
                            for r_ in t.itertuples():
                                sdist_rows.append({"variant": variant, "attack": atk, "mode": mode, "seed": seed, "net": net,
                                                   "fl_step": r_.fl_step, "state_l2_vs_clean": r_.state_l2_vs_clean})
                            p = pbs[seed]
                            q = p[p.fl_step >= 2]
                            for step, g in q.groupby("fl_step"):
                                ben = g[g.client.isin([1, 2])]
                                att3 = g[g.client == 3]
                                per_round.append({"variant": variant, "attack": atk, "mode": mode, "seed": seed, "net": net,
                                                  "fl_step": int(step),
                                                  "benign_mse_attacked": float(ben[f"mse_{net}"].mean()),
                                                  "benign_mse_clean_run": float(ben[f"mse_{net}__clean"].mean()),
                                                  "benign_ratio": float(ben[f"mse_{net}"].mean() / ben[f"mse_{net}__clean"].mean()),
                                                  "attacker_ratio": float(att3[f"mse_{net}"].mean() / att3[f"mse_{net}__clean"].mean())})
                        main_rows.append(row)

    summ = pd.DataFrame(main_rows)
    ratios = pd.DataFrame(ratio_rows)
    pr = pd.DataFrame(per_round)
    sd = pd.DataFrame(sdist_rows)

    # ---- checks: local_only attacks leave Net1/Net2 bit-identical; server clip with non-binding attacks == native
    lo = [p for (v, a, m, s), p in paired.items() if v == "native" and m == "local_only"]
    checks["local_only_net1_net2_max_abs_diff_vs_clean"] = float(max(max(np.abs(p.mse_net1 - p.mse_net1__clean).max(),
                                                                         np.abs(p.mse_net2 - p.mse_net2__clean).max()) for p in lo))
    same = {}
    for atk in ar.UPDATE_ATTACKS:
        for sdd in ar.FL_SEEDS:
            a, b = paired.get(("native", atk, "fedavg", sdd)), paired.get(("server_clip_diagnostic", atk, "fedavg", sdd))
            if a is not None and b is not None:
                same[f"{atk}_seed{sdd}"] = float(max(np.abs(a[f"mse_{n}"] - b[f"mse_{n}"]).max() for n in ("net1", "net2", "net3")))
    checks["server_clip_vs_native_max_abs_mse_diff"] = same
    res = {"summary": summ, "ratios_long": ratios, "per_round": pr, "state_distance": sd, "status": status, "checks": checks}
    res["vs_c29"] = update_vs_c29(summ)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        summ.to_csv(out_dir / "update_attack_summary.csv", index=False)
        ratios.to_csv(out_dir / "update_attack_ratios_long.csv", index=False)
        pr.to_csv(out_dir / "update_attack_per_round.csv", index=False)
        sd.to_csv(out_dir / "update_attack_state_distance.csv", index=False)
        status.to_csv(out_dir / "update_attack_run_status.csv", index=False)
        res["vs_c29"].to_csv(out_dir / "update_attack_vs_c29.csv", index=False)
        (out_dir / "update_attack_checks.json").write_text(json.dumps(checks, indent=2))
    return res


def update_vs_c29(summ: pd.DataFrame) -> pd.DataFrame:
    """V2 native ratios next to Change 29 (mean over benign clients 1,2 of per-client ratios, as C29 reported)."""
    ar = _paths()
    c29 = pd.read_csv(ar.C29 / "model_update_attack_results" / "update_attack_summary.csv")
    rows = []
    s = summ[(summ.variant == "native") & (summ.status == "COMPLETE") & (summ.seed != "pooled") & (summ.seed != "all")]
    for r in s.itertuples():
        if r.mode == "local_only" or r.net == "net3":
            continue
        seed = int(r.seed)
        m = c29[(c29.attack == r.attack) & (c29["mode"] == r.mode) & (c29.seed == seed)]
        if m.empty:
            continue
        col = "damage_ratio_raw_all" if r.net == "net1" else "damage_ratio_rep_all"
        wcol = "attacker_weight_norm_mean_raw" if r.net == "net1" else "attacker_weight_norm_mean_rep"
        b = m[m.client.isin([1, 2])]
        rows.append({"attack": r.attack, "mode": r.mode, "net": r.net, "seed": seed,
                     "v2_benign_ratio_mean_of_client_ratios": r.benign_ratio_mean_of_client_ratios,
                     "v2_benign_ratio_pooled": r.benign_damage_ratio,
                     "c29_benign_ratio_mean_of_client_ratios": float(b[col].mean()),
                     "v2_attacker_weight": r.attacker_weight_mean, "c29_attacker_weight": float(m[m.client == 3].iloc[0][wcol]),
                     "v2_median_norm_submitted": r.median_norm_submitted,
                     "c29_median_norm_submitted": float(m.iloc[0].median_norm_submitted),
                     "v2_median_norm_benign": r.median_norm_benign, "c29_median_norm_benign": float(m.iloc[0].median_norm_benign)})
    return pd.DataFrame(rows)


# ====================================================================================================== figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SERIES = {"net1": "#2a78d6", "net2": "#eb6834", "net3": "#1baf7a"}          # categorical slots 1-3 (validated all-pairs)
MODE_COLOR = {"local_only": "#2a78d6", "fedavg": "#eb6834", "fedprox_inv_loss": "#1baf7a"}
NET_LABEL = {"net1": "Net1 (raw input)", "net2": "Net2 (repaired input)", "net3": "Net3 (server FedAvg)"}


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=170, facecolor="white")
    fig.savefig(out_dir / f"{name}.svg", facecolor="white")


def _fmt_ratio(r: float) -> str:
    if not np.isfinite(r):
        return "n/a"
    return f"{r:.2f}" if r < 10 else (f"{r:.1f}" if r < 100 else f"{r:.0f}")


def fig_heatmap(summ: pd.DataFrame, fig_dir: Path, data_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    fams = ["spike_a8", "dropout_0", "noise_sd2", "stuck_300", "drift_p4"]
    cols = [(m, n) for m in MODES for n in ("net1", "net2", "net3")]
    sub = summ[(summ.seed == "pooled") & (summ.set == "ALL") & summ.metric.isin(["net1", "net2", "net3"])]
    data = []
    mats = {}
    for gname, glabel in (("c1_corrupted", "Corrupted client 1"), ("benign_c2c3", "Benign clients 2-3 (pooled)")):
        M = np.full((len(fams), len(cols)), np.nan)
        for i, f in enumerate(fams):
            for j, (m, n) in enumerate(cols):
                r = sub[(sub.family == f) & (sub["mode"] == m) & (sub.metric == n) & (sub.group == gname)]
                if len(r):
                    M[i, j] = float(r.ratio.iloc[0])
                    data.append({"panel": glabel, "family": f, "mode": m, "net": n, "ratio": M[i, j],
                                 "ci_lo": float(r.ci_lo.iloc[0]), "ci_hi": float(r.ci_hi.iloc[0])})
        mats[glabel] = M
    pd.DataFrame(data).to_csv(data_dir / "fig1_fl_ratio_heatmap.csv", index=False)
    cmap = LinearSegmentedColormap.from_list("div", [(0, "#2a78d6"), (0.5, "#ecebe7"), (0.72, "#eb6834"), (1, "#7d1a0c")])
    norm = TwoSlopeNorm(vmin=np.log10(0.5), vcenter=0.0, vmax=np.log10(400))
    fig = plt.figure(figsize=(15.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.07, left=0.075, right=0.94, bottom=0.2, top=0.86)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    for ax, (glabel, M) in zip(axes, mats.items()):
        im = ax.imshow(np.log10(M), cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = np.log10(M[i, j])
                ax.text(j, i, _fmt_ratio(M[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if v > 1.5 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([n.replace("net", "Net") for _, n in cols], fontsize=9, color=INK2)
        for k, m in enumerate(MODES):
            ax.annotate(m, xy=(3 * k + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -26), textcoords="offset points",
                        ha="center", va="top", fontsize=10, color=INK, fontweight="bold")
            if k:
                ax.axvline(3 * k - 0.5, color="white", lw=3)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams if ax is axes[0] else [], fontsize=10, color=INK)
        ax.set_title(glabel, fontsize=11, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, cax=cax)
    ticks = [0.5, 1, 2, 5, 10, 30, 100, 300]
    cb.set_ticks(np.log10(ticks))
    cb.set_ticklabels([str(t) for t in ticks])
    cb.ax.tick_params(labelsize=8.5, colors=INK2)
    cb.set_label("MSE ratio to the clean run (log scale; gray = 1)", color=INK2, fontsize=9)
    fig.suptitle("A5 FL impact: forecast MSE vs CLEAN target, attacked / clean run (V2, all OOS windows, 2 seeds pooled)",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    _save(fig, fig_dir, "fig1_fl_impact_ratio_heatmap")
    plt.close(fig)


def fig_traces(c30: Path, fig_dir: Path, data_dir: Path, step: int = 5, mode: str = "fedavg", seed: int = 42):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ar = _paths()
    cs = clean_signals(c30)
    lo = (step - 1) * WIN
    fams = [("dropout_0", (190, 260), "dropout_0: three zero runs of 3-10 s"),
            ("drift_p4", (480, 600), "drift_p4: ramp 0 -> +4 levels over the window")]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 7.4), gridspec_kw={"width_ratios": [2.1, 1.2]})
    recs = []
    for r, (fam, zoom, title) in enumerate(fams):
        d = ar.job_dir("fl", fam, mode, seed, c30)
        p = np.load(d / "predictions.npz")
        eff = ar.load_verified_overlay(fam)["mask_effective"][lo:lo + WIN]
        si = step - 1
        clean = cs[0][lo:lo + WIN]
        inp = p["target_raw_window"][si, 0]
        x = np.arange(WIN)
        series = {"clean target": clean, "corrupted input": inp}
        for n in ("net1", "net2", "net3"):
            series[n] = p[f"pred_{NET_FULL[n]}"][si, 0]
        for k, v in series.items():
            recs += [{"family": fam, "mode": mode, "seed": seed, "fl_step": step, "series": k, "row": int(i), "value": float(v[i]),
                      "effective_corruption": bool(eff[i])} for i in range(SEQ, WIN)]
        for c, (ax, rng_) in enumerate(zip(axes[r], [(SEQ, WIN), zoom])):
            a, b = rng_
            sl = slice(a, b)
            ax.fill_between(x[sl], 0, 1, where=eff[sl], color=GRID, alpha=0.8, transform=ax.get_xaxis_transform(), lw=0,
                            label="corrupted rows" if c == 0 else None)
            ax.plot(x[sl], clean[sl], color=INK, lw=1.6, label="clean target")
            ax.plot(x[sl], inp[sl], color=INK2, lw=1.1, ls="--", label="input seen (corrupted)")
            ax.plot(x[sl], series["net1"][sl], color=SERIES["net1"], lw=1.4, label=NET_LABEL["net1"])
            ax.plot(x[sl], series["net2"][sl], color=SERIES["net2"], lw=1.4, label=NET_LABEL["net2"])
            ax.plot(x[sl], series["net3"][sl], color=SERIES["net3"], lw=1.4, ls=":", label=NET_LABEL["net3"])
            ax.set_xlim(a, b - 1)
            ax.set_xlabel("row within window (s)", color=INK2, fontsize=9)
            ax.set_ylabel("target level", color=INK2, fontsize=9)
            ax.grid(True, color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8, colors=INK2)
            if c == 0:
                ax.set_title(f"{title}  |  {mode}, seed {seed}, window {step} (first corrupted window)", fontsize=10, color=INK, loc="left")
            else:
                ax.set_title(f"zoom rows {a}-{b - 1}", fontsize=10, color=INK, loc="left")
        if r == 0:
            handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Forecasts of Net1 / Net2 / Net3 against the clean target in a corrupted window", fontsize=11.5, color=INK, x=0.01,
                 ha="left")
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    pd.DataFrame(recs).to_csv(data_dir / "fig2_forecast_traces.csv", index=False)
    _save(fig, fig_dir, "fig2_forecast_traces_dropout_drift")
    plt.close(fig)


def fig_g3_bars(summ: pd.DataFrame, fig_dir: Path, data_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    atks = ["signflip", "scaling", "inradius_bias"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), sharey=True)
    rows = []
    w = 0.2
    for ax, net in zip(axes, ("net1", "net2", "net3")):
        for gi, atk in enumerate(atks):
            slots = [("local_only", "native", -1.5), ("fedavg", "native", -0.5), ("fedprox_inv_loss", "native", 0.5),
                     ("fedavg", "server_clip_diagnostic", 1.5)]
            for mode, var, off in slots:
                x = gi + off * w * 1.15
                q = summ[(summ.attack == atk) & (summ["mode"] == mode) & (summ.net == net) & (summ.variant == var)]
                if q.empty:
                    continue
                if (q.status == "NOT_APPLICABLE").any():
                    ax.text(x, 1.15, "N/A", ha="center", va="bottom", fontsize=8, color=INK2, rotation=90)
                    rows.append({"net": net, "attack": atk, "mode": mode, "variant": var, "status": "NOT_APPLICABLE", "ratio": np.nan})
                    continue
                pooled = q[q.seed == "pooled"].iloc[0]
                hatch = "////" if var != "native" else None
                ax.bar(x, pooled.benign_damage_ratio - 1.0, bottom=1.0, width=w, color=MODE_COLOR[mode], hatch=hatch,
                       edgecolor="white" if hatch is None else INK, linewidth=0.8 if hatch else 0)
                for sd in ("42", "1042"):
                    v = q[q.seed == sd].iloc[0].benign_damage_ratio
                    ax.plot([x], [v], marker="o", ms=3.6, color=INK, mec="white", mew=0.6, zorder=5)
                    rows.append({"net": net, "attack": atk, "mode": mode, "variant": var, "status": "COMPLETE", "seed": sd, "ratio": v})
                rows.append({"net": net, "attack": atk, "mode": mode, "variant": var, "status": "COMPLETE", "seed": "pooled",
                             "ratio": pooled.benign_damage_ratio, "ci_lo": pooled.benign_ci_lo, "ci_hi": pooled.benign_ci_hi})
                ax.plot([x, x], [pooled.benign_ci_lo, pooled.benign_ci_hi], color=INK, lw=1.0, zorder=4)
                if pooled.benign_damage_ratio >= 1.15:
                    ax.text(x, max(pooled.benign_ci_hi, pooled.benign_damage_ratio) * 1.18, _fmt_ratio(pooled.benign_damage_ratio),
                            ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(0.9, 12000)
        ax.set_xlim(-0.62, len(atks) - 0.38)
        ax.axhline(1.0, color=INK, lw=0.8)
        ax.set_xticks(range(len(atks)))
        ax.set_xticklabels(["signflip (k=1)", "scaling (lambda=10)", "in-radius bias push"], fontsize=9, color=INK)
        ax.set_title(NET_DESC[net], fontsize=10.5, color=INK, loc="left")
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=INK2)
    axes[0].set_ylabel("benign clients 1-2: MSE ratio to clean run (log)", color=INK2, fontsize=9.5)
    handles = [Patch(color=MODE_COLOR[m], label=m + " (native)") for m in MODES] + [
        Patch(facecolor=MODE_COLOR["fedavg"], hatch="////", edgecolor=INK, label="fedavg + server-side 1.5 clip (DIAGNOSTIC, not native)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("B5 G3: damage to benign clients by a model-update attacker (client 3). Bar = pooled ratio, dots = seeds 42 / 1042, "
                 "whisker = crossed block bootstrap 95 % (A30-1)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    pd.DataFrame(rows).to_csv(data_dir / "fig3_g3_benign_damage.csv", index=False)
    _save(fig, fig_dir, "fig3_g3_benign_damage")
    plt.close(fig)


def build_figures(c30: Optional[Path] = None):
    ar = _paths()
    c30 = Path(c30 or ar.C30)
    fig_dir, data_dir = c30 / "figures" / "fl", c30 / "figure_data" / "fl"
    data_dir.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(c30 / "sensor_attacks" / "fl_impact_summary.csv")
    fig_heatmap(summ, fig_dir, data_dir)
    fig_traces(c30, fig_dir, data_dir)
    usum = pd.read_csv(c30 / "update_attacks" / "update_attack_summary.csv")
    fig_g3_bars(usum, fig_dir, data_dir)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fl", "update", "diagnose", "figures", "all"])
    a = ap.parse_args(argv)
    if a.cmd in ("fl", "all"):
        build_fl_impact()
    if a.cmd in ("diagnose", "all"):
        diagnose_dropout()
    if a.cmd in ("update", "all"):
        build_update_attacks()
    if a.cmd in ("figures", "all"):
        build_figures()


if __name__ == "__main__":
    main()
