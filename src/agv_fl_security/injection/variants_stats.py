"""Change 29 statistics for the variant runs (protocol-corrected.md "Metrics and statistics").

Unit of inference: OOS window (24 per client) nested in seed (3).  95 % CI by hierarchical bootstrap
(resample seeds with replacement, then windows within every drawn seed; 2000 draws, rng 29029).  The same
rng seed is used for every call, so draws are identical for arrays of the same shape (paired comparisons).
No per-point tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.injection import variants as V

SEEDS = (42, 1042, 2042)
N_BOOT = 2000
RNG_SEED = 29029
CLIENTS = (1, 2, 3)


def hboot(D: np.ndarray, n_boot: int = N_BOOT, rng_seed: int = RNG_SEED) -> Tuple[float, float, float]:
    """Mean and 95 % percentile CI of D (seeds x windows) under a hierarchical bootstrap."""
    D = np.asarray(D, dtype=np.float64)
    S, Wn = D.shape
    rng = np.random.default_rng(rng_seed)
    si = rng.integers(0, S, size=(n_boot, S))
    wi = rng.integers(0, Wn, size=(n_boot, S, Wn))
    means = D[si[:, :, None], wi].mean(axis=(1, 2))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(D.mean()), float(lo), float(hi)


def load_all(run_root, variants: Optional[List[str]] = None) -> pd.DataFrame:
    frames = []
    for v in (variants or list(V.VARIANTS)):
        for m in V.variant_modes(v):
            for s in SEEDS:
                p = V.variant_dir(run_root, v, m, s) / "records.parquet"
                if p.exists():
                    frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


def run_status_table(run_root) -> pd.DataFrame:
    rows = []
    for v in V.VARIANTS:
        for m in V.variant_modes(v):
            for s in SEEDS:
                d = V.variant_dir(run_root, v, m, s)
                sp = d / "status.json"
                if sp.exists():
                    st = json.loads(sp.read_text())
                    rows.append(dict(variant=v, mode=m, seed=s, state=st.get("state"), runtime_s=st.get("runtime_s"),
                                     exception=(st.get("exception") or {}).get("msg"), path=str(d)))
                else:
                    rows.append(dict(variant=v, mode=m, seed=s, state="MISSING", runtime_s=np.nan, exception=None, path=str(d)))
    return pd.DataFrame(rows)


def _cube(df: pd.DataFrame, col: str, client: Optional[int]) -> np.ndarray:
    """(seeds x OOS windows) array of `col` for one client, or the mean over the 3 clients (client None)."""
    o = df[df["is_oos"]]
    if client is not None:
        o = o[o["client"] == client]
        g = o.pivot_table(index="seed", columns="fl_step", values=col, aggfunc="mean")
    else:
        g = o.pivot_table(index="seed", columns="fl_step", values=col, aggfunc="mean")  # mean over clients
    g = g.reindex(index=list(SEEDS))
    return g.to_numpy(dtype=np.float64)


def views_for(variant: str) -> List[Tuple[str, str, bool]]:
    """[(view_key, label, is_primary)] for the rep net: 'rep_rawin' / 'rep_repin'."""
    f = V.VARIANTS[variant]
    prim = "rep_repin" if f.eval_input == "native" else "rep_rawin"
    alt = "rep_rawin" if prim == "rep_repin" else "rep_repin"
    out = [(prim, variant, True)]
    # the alternative evaluation view of the SAME trained nets (evaluation-only difference)
    if variant == "C1":
        out.append((alt, "C1_nativeinput", False))
    elif variant in ("C1_fedprox_std",):
        out.append((alt, "C1_fedprox_std_nativeinput", False))
    else:
        out.append((alt, variant + "__alt_view", False))
    return out


def corrected_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in df["variant"].unique():
        dv = df[df["variant"] == variant]
        for mode in dv["mode"].unique():
            dm = dv[dv["mode"] == mode]
            for (view, label, prim) in views_for(variant):
                for rs in V.ROWSETS:
                    for client in list(CLIENTS) + [None]:
                        raw = _cube(dm, f"{rs}__raw__mse", client)
                        rep = _cube(dm, f"{rs}__{view}__mse", client)
                        raw_mae = _cube(dm, f"{rs}__raw__mae", client)
                        rep_mae = _cube(dm, f"{rs}__{view}__mae", client)
                        per = _cube(dm, f"{rs}__persist__mse", client)
                        med5 = _cube(dm, f"{rs}__med5__mse", client)
                        rf = _cube(dm, f"{rs}__rangef__mse", client)
                        per_mae = _cube(dm, f"{rs}__persist__mae", client)
                        d_mse = hboot(rep - raw)
                        d_mae = hboot(rep_mae - raw_mae)
                        raw_vs_p = hboot(raw - per)
                        rep_vs_p = hboot(rep - per)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            w_skill_rep = np.where(per > 0, 1.0 - rep / per, np.nan)
                            w_skill_raw = np.where(per > 0, 1.0 - raw / per, np.nan)
                        rows.append({
                            "variant": variant, "label": label, "is_primary_view": prim, "rep_view": view,
                            "mode": mode, "client": "ALL" if client is None else client, "rows": rs,
                            "n_seeds": raw.shape[0], "n_windows_per_seed": raw.shape[1],
                            "raw_mse": float(raw.mean()), "rep_mse": float(rep.mean()), "raw_mae": float(raw_mae.mean()),
                            "rep_mae": float(rep_mae.mean()), "persist_mse": float(per.mean()), "persist_mae": float(per_mae.mean()),
                            "med5_mse": float(med5.mean()), "rangef_mse": float(rf.mean()),
                            "diff_mse_rep_minus_raw": d_mse[0], "diff_mse_ci_lo": d_mse[1], "diff_mse_ci_hi": d_mse[2],
                            "diff_mae_rep_minus_raw": d_mae[0], "diff_mae_ci_lo": d_mae[1], "diff_mae_ci_hi": d_mae[2],
                            "raw_minus_persist_mse": raw_vs_p[0], "raw_minus_persist_lo": raw_vs_p[1], "raw_minus_persist_hi": raw_vs_p[2],
                            "rep_minus_persist_mse": rep_vs_p[0], "rep_minus_persist_lo": rep_vs_p[1], "rep_minus_persist_hi": rep_vs_p[2],
                            "skill_pooled_raw": float(1.0 - raw.mean() / per.mean()) if per.mean() > 0 else np.nan,
                            "skill_pooled_rep": float(1.0 - rep.mean() / per.mean()) if per.mean() > 0 else np.nan,
                            "skill_window_mean_raw": float(np.nanmean(w_skill_raw)) if np.isfinite(w_skill_raw).any() else np.nan,
                            "skill_window_mean_rep": float(np.nanmean(w_skill_rep)) if np.isfinite(w_skill_rep).any() else np.nan,
                            "n_windows_persist_mse_zero": int((per == 0).sum()),
                        })
    return pd.DataFrame(rows)


ONE_FACTOR = ("init_paired", "batches_paired", "init_batches_paired", "epochs_fixed", "repair_none", "repair_no_smoothing",
              "repair_causal", "eval_raw_input", "scaling_past")


def factor_effects(df: pd.DataFrame, baseline: str = "native") -> pd.DataFrame:
    """Each variant vs NATIVE on identical (seed, window, client) cells: change in rep MSE and in the rep-raw difference."""
    rows = []
    base = df[df["variant"] == baseline]
    for variant in [v for v in df["variant"].unique() if v != baseline]:
        dv = df[df["variant"] == variant]
        for mode in dv["mode"].unique():
            if mode not in base["mode"].unique():
                continue
            dm, bm = dv[dv["mode"] == mode], base[base["mode"] == mode]
            view = views_for(variant)[0][0]
            for rs in V.ROWSETS:
                for client in list(CLIENTS) + [None]:
                    r_v, r_b = _cube(dm, f"{rs}__{view}__mse", client), _cube(bm, f"{rs}__rep_repin__mse", client)
                    w_v, w_b = _cube(dm, f"{rs}__raw__mse", client), _cube(bm, f"{rs}__raw__mse", client)
                    d_rep = hboot(r_v - r_b)
                    d_raw = hboot(w_v - w_b)
                    d_diff = hboot((r_v - w_v) - (r_b - w_b))
                    rows.append({
                        "variant": variant, "kind": "one_factor" if variant in ONE_FACTOR else "composite_or_control",
                        "mode": mode, "client": "ALL" if client is None else client, "rows": rs, "rep_view": view,
                        "native_rep_mse": float(r_b.mean()), "variant_rep_mse": float(r_v.mean()),
                        "d_rep_mse": d_rep[0], "d_rep_mse_lo": d_rep[1], "d_rep_mse_hi": d_rep[2],
                        "native_raw_mse": float(w_b.mean()), "variant_raw_mse": float(w_v.mean()),
                        "d_raw_mse": d_raw[0], "d_raw_mse_lo": d_raw[1], "d_raw_mse_hi": d_raw[2],
                        "native_diff": float((r_b - w_b).mean()), "variant_diff": float((r_v - w_v).mean()),
                        "d_diff_rep_minus_raw": d_diff[0], "d_diff_lo": d_diff[1], "d_diff_hi": d_diff[2],
                    })
    return pd.DataFrame(rows)


def per_seed_diffs(df: pd.DataFrame, variant: str, mode: str, client, view: str, rows: str = "all") -> List[float]:
    """Mean over OOS windows of (rep - raw) MSE, one value per seed (shows how few independent seeds there are)."""
    dm = df[(df["variant"] == variant) & (df["mode"] == mode)]
    cl = None if str(client) == "ALL" else int(client)
    D = _cube(dm, f"{rows}__{view}__mse", cl) - _cube(dm, f"{rows}__raw__mse", cl)
    return [float(x) for x in D.mean(axis=1)]


def decision_rule(summary: pd.DataFrame, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Repair benefit 'survives' iff C1 CI excludes 0 in the benefit direction (rep < raw) AND the repair=none
    noise-floor control (C1_noise: C1 evaluation, native init/batches, repair none) CI includes 0.

    Also reports the degenerate paired control (C1_none: exactly 0 by construction) and the diagnostic repair_none
    (NATIVE conditions, clean-mask rows).  Primary metric: MSE on all_valid rows; MAE reported alongside.
    """
    rows = []
    s = summary
    for mode in ("local_only", "fedavg", "fedprox_inv_loss"):
        for client in list(CLIENTS) + ["ALL"]:
            def pick(label, rs="all", view_primary=True):
                x = s[(s["label"] == label) & (s["mode"] == mode) & (s["client"].astype(str) == str(client)) & (s["rows"] == rs)]
                return x.iloc[0] if len(x) else None
            c1, c1n, noise, none = pick("C1"), pick("C1_nativeinput"), pick("C1_noise"), pick("C1_none")
            dn = s[(s["label"] == "repair_none") & (s["mode"] == mode) & (s["client"].astype(str) == str(client)) & (s["rows"] == "clean")]
            dn = dn.iloc[0] if len(dn) else None
            c1_hi, c1_lo = c1["diff_mse_ci_hi"], c1["diff_mse_ci_lo"]
            benefit = bool(c1_hi < 0.0)
            harm = bool(c1_lo > 0.0)
            noise_incl0 = bool(noise["diff_mse_ci_lo"] <= 0.0 <= noise["diff_mse_ci_hi"])
            c1_mae_benefit = bool(c1["diff_mae_ci_hi"] < 0.0)
            seed_info = {}
            if df is not None:
                c1s = per_seed_diffs(df, "C1", mode, client, "rep_rawin")
                ns_ = per_seed_diffs(df, "C1_noise", mode, client, "rep_rawin")
                seed_info = {"C1_per_seed_diff": json.dumps([round(x, 5) for x in c1s]),
                             "C1_n_seeds_benefit": int(sum(x < 0 for x in c1s)),
                             "noise_per_seed_diff": json.dumps([round(x, 5) for x in ns_])}
            rows.append({
                **seed_info,
                "mode": mode, "client": client,
                "C1_diff_mse": c1["diff_mse_rep_minus_raw"], "C1_ci_lo": c1_lo, "C1_ci_hi": c1_hi,
                "C1_ci_excludes0_benefit": benefit, "C1_ci_excludes0_harm": harm,
                "C1_mae_diff": c1["diff_mae_rep_minus_raw"], "C1_mae_ci_lo": c1["diff_mae_ci_lo"], "C1_mae_ci_hi": c1["diff_mae_ci_hi"],
                "C1_mae_excludes0_benefit": c1_mae_benefit,
                "C1_nativeinput_diff_mse": c1n["diff_mse_rep_minus_raw"], "C1_nativeinput_ci_lo": c1n["diff_mse_ci_lo"],
                "C1_nativeinput_ci_hi": c1n["diff_mse_ci_hi"],
                "noise_control_diff_mse": noise["diff_mse_rep_minus_raw"], "noise_ci_lo": noise["diff_mse_ci_lo"], "noise_ci_hi": noise["diff_mse_ci_hi"],
                "noise_ci_includes0": noise_incl0,
                "paired_none_diff_mse": none["diff_mse_rep_minus_raw"], "paired_none_ci_lo": none["diff_mse_ci_lo"], "paired_none_ci_hi": none["diff_mse_ci_hi"],
                "diag_repair_none_clean_diff_mse": None if dn is None else dn["diff_mse_rep_minus_raw"],
                "diag_repair_none_clean_ci_lo": None if dn is None else dn["diff_mse_ci_lo"],
                "diag_repair_none_clean_ci_hi": None if dn is None else dn["diff_mse_ci_hi"],
                "repair_benefit_survives": bool(benefit and noise_incl0),
                "outcome": ("SURVIVES" if (benefit and noise_incl0) else
                            "HARM" if harm else
                            "BENEFIT_BUT_NOISE_CONTROL_EXCLUDES_0" if benefit else "NOT_DISTINGUISHABLE_FROM_0"),
            })
    return pd.DataFrame(rows)


def persistence_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    cols = ["label", "mode", "client", "rows", "raw_mse", "rep_mse", "persist_mse", "med5_mse", "rangef_mse",
            "raw_minus_persist_mse", "raw_minus_persist_lo", "raw_minus_persist_hi",
            "rep_minus_persist_mse", "rep_minus_persist_lo", "rep_minus_persist_hi", "skill_pooled_raw", "skill_pooled_rep",
            "n_windows_persist_mse_zero"]
    x = summary[summary["is_primary_view"] | (summary["label"] == "C1_nativeinput")][cols].copy()
    x["raw_beats_persistence_ci"] = x["raw_minus_persist_hi"] < 0
    x["rep_beats_persistence_ci"] = x["rep_minus_persist_hi"] < 0
    x["raw_worse_than_persistence_ci"] = x["raw_minus_persist_lo"] > 0
    x["rep_worse_than_persistence_ci"] = x["rep_minus_persist_lo"] > 0
    return x


def build_all(run_root, out_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    run_root = Path(run_root)
    out = Path(out_dir) if out_dir else run_root / "stats"
    out.mkdir(parents=True, exist_ok=True)
    df = load_all(run_root)
    df.to_parquet(out / "all_variant_records.parquet", index=False)
    summ = corrected_summary(df)
    summ.to_csv(out / "corrected_summary.csv", index=False)
    eff = factor_effects(df)
    eff.to_csv(out / "diagnostic_factor_effects.csv", index=False)
    dec = decision_rule(summ, df)
    dec.to_csv(out / "decision_rule.csv", index=False)
    per = persistence_comparison(summ)
    per.to_csv(out / "persistence_comparison.csv", index=False)
    st = run_status_table(run_root)
    st.to_csv(out / "run_status.csv", index=False)
    return {"summary": summ, "effects": eff, "decision": dec, "persistence": per, "status": st}


if __name__ == "__main__":
    from agv_fl_security.injection import native_loader as nl
    r = build_all(nl.DEFAULT_RUN_ROOT)
    print(r["status"]["state"].value_counts())
