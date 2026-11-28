"""EXPLORATORY: UNION_RECON in Stage B vs the existing Change 31 Stage B results (no baseline re-run).

Plan (written before the runs): ``docs/research/olena31/exploratory/UNION_RECON_STAGE_B_PLAN.md``.  Estimators and the A30-1
block bootstrap are those of protocol §11.1 (rng 31031, 2000 draws, L = 3 and L = 1); before anything is reported the
module re-derives two published Stage D numbers (RI_C31 / RI_VREC and C1) from the same tables and stops on a mismatch.
Nothing here changes the Change 31 verdict.

    python -m agv_fl_security.olena31.explore_union_recon
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.olena30.stats_blocks import _block_draw, block_boot_ci

REPO = Path(__file__).resolve().parents[3]
C31 = REPO / "research_artifacts" / "olena-new-benchmark" / "change31-quantile-lvc"
EXP = C31 / "exploratory" / "union_recon"
UR = "UNION_RECON"
PRIMARY = ("spike_a3", "spike_a8", "dropout_0", "step_p5", "offset_p2", "drift_p4")
SECONDARY = ("mixed_step_spike", "volt_step_1150")
COMPARE = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE")
RNG, NB, BLOCKS = 31031, 2000, (3, 1)
VOLT_CONTROLS = ("volt_step_1150", "volt_offset_460", "volt_drift_920", "volt_5000", "volt_10000")


# ------------------------------------------------------------------------------------------------ data
def load_windows(main: Path = C31 / "stage_b" / "_collected" / "windows.parquet",
                 exp: Path = EXP / "stage_b" / "_collected" / "windows.parquet") -> pd.DataFrame:
    """Existing Stage B rows + the UNION_RECON rows; UNION_RECON reference columns are re-joined from the main table."""
    a = pd.read_parquet(main)
    b = pd.read_parquet(exp)
    assert set(b.policy) == {UR}, set(b.policy)
    assert UR not in set(a.policy)
    ref = (a[(a.scenario == "nofault") & (a.policy == "RAW")][["seed", "client", "fl_step", "mse_net2", "mse_net3"]]
           .rename(columns={"mse_net2": "ref_raw_mse_net2", "mse_net3": "ref_raw_mse_net3"}))
    b = b.drop(columns=[c for c in b.columns if c.startswith("ref_")]).merge(ref, on=["seed", "client", "fl_step"], how="left")
    return pd.concat([a, b], ignore_index=True)


def inj_cells(w: pd.DataFrame, family: str, policy: str, col: str = "mse_net2") -> pd.DataFrame:
    d = w[(w.family == family) & (w.policy == policy) & w.in_INJ & w.is_attacked]
    return d.rename(columns={"attacked_client": "c", "fl_step": "window"})[["seed", "c", "window", col]]


def nofault_cells(w: pd.DataFrame, policy: str, col: str = "mse_net2") -> pd.DataFrame:
    d = w[(w.scenario == "nofault") & (w.policy == policy) & w.in_OOS]
    return d.rename(columns={"client": "c", "fl_step": "window"})[["seed", "c", "window", col]]


def paired_ratio(x: pd.DataFrame, y: pd.DataFrame, col: str = "mse_net2") -> Dict[str, float]:
    """mean(x) / mean(y) over identical (seed, client, window) cells; A30-1 CIs for L = 3 and L = 1."""
    m = x.merge(y, on=["seed", "c", "window"], suffixes=("_x", "_y"))
    assert len(m) == len(x) == len(y), (len(m), len(x), len(y))
    out = {"n_cells": int(len(m))}
    for L in BLOCKS:
        r = block_boot_ci(m, [f"{col}_x"], "seed", "c", "window", ratio=(f"{col}_x", f"{col}_y"), n_boot=NB,
                          rng_seed=RNG, block=L)["ratio"]
        out.update({"est": r["est"], f"lo_L{L}": r["lo"], f"hi_L{L}": r["hi"]})
    return out


# ------------------------------------------------------------------------------------------------ robustness index
def _ri_arrays(w: pd.DataFrame, policies: Sequence[str]) -> Tuple[Dict, list, list, Dict]:
    """cube[(policy, family)][(seed, c, window)] = (mse, ref_mse)."""
    cube: Dict = {}
    for p in policies:
        for f in PRIMARY:
            d = w[(w.family == f) & (w.policy == p) & w.in_INJ & w.is_attacked]
            cube[(p, f)] = {(int(s), int(c), int(t)): (m, r) for s, c, t, m, r in
                            d[["seed", "attacked_client", "fl_step", "mse_net2", "ref_raw_mse_net2"]].itertuples(index=False)}
    keys = next(iter(cube.values())).keys()
    seeds = sorted({k[0] for k in keys})
    clients = sorted({k[1] for k in keys})
    wins = {c: np.array(sorted({k[2] for k in keys if k[1] == c})) for c in clients}
    return cube, seeds, clients, wins


def _ri(cube, p, seed_draw, win_draw, clients) -> float:
    logs = []
    for f in PRIMARY:
        num = den = 0.0
        for s in seed_draw:
            for c in clients:
                for t in win_draw[c]:
                    m, r = cube[(p, f)][(s, c, int(t))]
                    num += m
                    den += r
        logs.append(np.log(num / den))
    return float(np.exp(np.mean(logs)))


def ri_table(w: pd.DataFrame, policies: Sequence[str], pairs: Sequence[Tuple[str, str]]) -> pd.DataFrame:
    """RI per policy and RI ratios, one joint draw per replicate shared by all families/policies (as Stage D)."""
    cube, seeds, clients, wins = _ri_arrays(w, policies)
    rows = []
    for L in BLOCKS:
        rng = np.random.default_rng(RNG)
        point = {p: _ri(cube, p, seeds, wins, clients) for p in policies}
        draws = {p: np.empty(NB) for p in policies}
        for b in range(NB):
            sd = rng.choice(seeds, size=len(seeds), replace=True)
            wd = {c: wins[c][_block_draw(len(wins[c]), rng, L)] for c in clients}
            for p in policies:
                draws[p][b] = _ri(cube, p, sd, wd, clients)
        for p in policies:
            rows.append({"L": L, "statistic": f"RI_{p}", "est": point[p], "lo": np.quantile(draws[p], .025),
                         "hi": np.quantile(draws[p], .975)})
        for a, b_ in pairs:
            r = draws[a] / draws[b_]
            rows.append({"L": L, "statistic": f"RI_{a}/RI_{b_}", "est": point[a] / point[b_], "lo": np.quantile(r, .025),
                         "hi": np.quantile(r, .975)})
    t = pd.DataFrame(rows)
    return t.pivot_table(index="statistic", columns="L", values=["est", "lo", "hi"]).pipe(_flat)


def _flat(t: pd.DataFrame) -> pd.DataFrame:
    t.columns = [f"{a}_L{b}" for a, b in t.columns]
    t = t.rename(columns={"est_L3": "est"}).drop(columns=["est_L1"]).reset_index()
    return t[["statistic", "est", "lo_L3", "hi_L3", "lo_L1", "hi_L1"]]


# ------------------------------------------------------------------------------------------------ analysis
def check_published(w: pd.DataFrame) -> Dict[str, float]:
    """Re-derive published Stage D values; abort on mismatch (same estimator => same numbers)."""
    hyp = pd.read_csv(C31 / "statistics" / "hypothesis_tests.csv").set_index("test_id")
    ri = ri_table(w, ("C31", "VREC"), [("C31", "VREC")]).set_index("statistic").loc["RI_C31/RI_VREC"]
    c1 = paired_ratio(nofault_cells(w, "C31"), nofault_cells(w, "RAW"))
    pub_ri, pub_c1 = hyp.loc["D2:RI_C31/RI_VREC"], hyp.loc["C1:nofault:C31/RAW"]
    got = {"RI_C31/RI_VREC": [ri.est, ri.lo_L3, ri.hi_L3, ri.lo_L1, ri.hi_L1],
           "C1": [c1["est"], c1["lo_L3"], c1["hi_L3"], c1["lo_L1"], c1["hi_L1"]]}
    want = {"RI_C31/RI_VREC": [pub_ri.est, pub_ri.lo_L3, pub_ri.hi_L3, pub_ri.lo_L1, pub_ri.hi_L1],
            "C1": [pub_c1.est, pub_c1.lo_L3, pub_c1.hi_L3, pub_c1.lo_L1, pub_c1.hi_L1]}
    diff = {k: float(np.max(np.abs(np.array(got[k]) - np.array(want[k])))) for k in got}
    if max(diff.values()) > 1e-9:
        raise RuntimeError(f"published Stage D values not reproduced: {diff}")
    return diff


def tradeoff_label(ri_ratio: pd.Series, clean: Dict[str, float]) -> str:
    better = ri_ratio.hi_L3 < 1 and ri_ratio.hi_L1 < 1 and clean["hi_L3"] <= 1.10 and clean["hi_L1"] <= 1.10
    worse = ri_ratio.lo_L3 > 1 and ri_ratio.lo_L1 > 1 and clean["lo_L3"] >= 0.90 and clean["lo_L1"] >= 0.90
    return "better trade-off" if better else ("worse" if worse else "mixed / not distinguishable")


def run(out: Path = EXP / "analysis") -> Dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    w = load_windows()
    chk = check_published(w)
    fams = PRIMARY + SECONDARY
    # absolute INJ MSE / MAE and ratio to the common clean reference (RAW no-fault)
    rows = []
    for f in fams:
        for p in COMPARE + (UR,):
            d = w[(w.family == f) & (w.policy == p) & w.in_INJ & w.is_attacked]
            if d.empty:
                continue
            for net in (1, 2, 3):
                rows.append({"family": f, "policy": p, "net": net, "n_cells": len(d), "mse": d[f"mse_net{net}"].mean(),
                             "mae": d[f"mae_net{net}"].mean(), "ratio_vs_RAW_nofault": d[f"mse_net{net}"].mean()
                             / d[f"ref_raw_mse_net{net}"].mean() if net != 1 else np.nan})
    absolute = pd.DataFrame(rows)
    absolute.to_csv(out / "inj_absolute_mse_mae.csv", index=False)
    # paired ratios UNION_RECON / X on INJ cells (Net2)
    pr = []
    for f in fams:
        u = inj_cells(w, f, UR)
        for x in ("C31", "VREC", "QUANT", "CONS", "LVCR"):
            v = inj_cells(w, f, x)
            if len(v):
                pr.append({"family": f, "comparison": f"{UR}/{x}", **paired_ratio(u, v)})
    paired = pd.DataFrame(pr)
    paired.to_csv(out / "inj_paired_ratios_net2.csv", index=False)
    # clean degradation (no-fault, OOS steps 2-25, all clients)
    cl = []
    for x in ("RAW", "CONS", "QUANT", "C31", "VREC"):
        cl.append({"comparison": f"{UR}/{x}", **paired_ratio(nofault_cells(w, UR), nofault_cells(w, x))})
    for p in ("C31", "VREC", "QUANT", "CONS", "LVCR", "H5T"):
        cl.append({"comparison": f"{p}/RAW", **paired_ratio(nofault_cells(w, p), nofault_cells(w, "RAW"))})
    clean = pd.DataFrame(cl)
    clean.to_csv(out / "clean_degradation_net2.csv", index=False)
    # robustness index (joint draws)
    pols = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE", UR)
    ri = ri_table(w, pols, [(UR, x) for x in ("C31", "VREC", "QUANT", "CONS", "LVCR", "H5T", "RAW")])
    ri.to_csv(out / "robustness_index.csv", index=False)
    # per attacked client (point estimates, Net2 INJ ratio to RAW no-fault)
    pc = (w[w.in_INJ & w.is_attacked & w.family.isin(fams) & w.policy.isin(("C31", "VREC", "QUANT", UR))]
          .groupby(["family", "policy", "attacked_client"])[["mse_net2", "ref_raw_mse_net2"]].mean())
    pc["ratio_vs_RAW_nofault"] = pc.mse_net2 / pc.ref_raw_mse_net2
    pc.reset_index().to_csv(out / "per_client_net2_inj.csv", index=False)
    pcl = (w[(w.scenario == "nofault") & w.in_OOS & w.policy.isin(("RAW", "C31", "VREC", UR))]
           .groupby(["policy", "client"]).mse_net2.mean().unstack("policy"))
    for p in ("C31", "VREC", UR):
        pcl[f"{p}/RAW"] = pcl[p] / pcl["RAW"]
    pcl.reset_index().to_csv(out / "per_client_clean_net2.csv", index=False)
    # persistence (INJ, Net2): same repaired window and clean series
    ps = []
    for f in fams:
        for p in ("C31", "VREC", UR):
            d = w[(w.family == f) & (w.policy == p) & w.in_INJ & w.is_attacked]
            if len(d):
                ps.append({"family": f, "policy": p, "net2_over_pers_same_repaired": d.mse_net2.mean() / d.mse_pers_rep.mean(),
                           "net2_over_pers_clean": d.mse_net2.mean() / d.mse_pers_clean.mean()})
    pers = pd.DataFrame(ps)
    pers.to_csv(out / "persistence_net2_inj.csv", index=False)
    # repair decisions inside the pipeline (attacked client, INJ) and on clean data (all clients, OOS)
    rd = (w[w.policy.isin(("C31", "VREC", "QUANT", UR)) & ((w.in_INJ & w.is_attacked) | ((w.scenario == "nofault") & w.in_OOS))]
          .assign(set=lambda d: np.where(d.scenario == "nofault", "nofault_OOS", "INJ"))
          .groupby(["family", "set", "policy"]).agg(n_windows=("n_changed", "size"), rows_changed_per_window=("n_changed", "mean"),
                                                   changed_not_corrupted=("n_changed_not_eff", "mean"), n_recon=("n_recon", "mean"),
                                                   mae_input_on_eff=("mae_input_on_eff", "mean"), mae_rep_on_eff=("mae_rep_on_eff", "mean"))
          .reset_index())
    rd.to_csv(out / "repair_decisions_pipeline.csv", index=False)
    # voltage vulnerability: Stage A (all five voltage-only controls) + Stage B volt_step_1150
    va = pd.read_csv(C31 / "statistics" / "descriptive_voltage_controls_stage_a.csv")
    va = va[va.key.isin(VOLT_CONTROLS) & va.policy.isin(("QUANT", "C31", "VREC", "LVCR", UR))]
    va.to_csv(out / "voltage_controls_stage_a.csv", index=False)
    # Stage A target-channel repair (existing, for absolute MAE context)
    sa = pd.read_csv(C31 / "statistics" / "descriptive_repair.csv")
    sa = sa[sa.policy.isin(("QUANT", "CONS", "LVCR", "C31", "VREC", UR))][["key", "policy", "mae_before", "mae_after",
                                                                           "n_changed_but_uncorrupted"]]
    sa.to_csv(out / "stage_a_repair_context.csv", index=False)
    # trade-off labels
    ri_i = ri.set_index("statistic")
    cl_i = clean.set_index("comparison")
    labels = {x: tradeoff_label(ri_i.loc[f"RI_{UR}/RI_{x}"], cl_i.loc[f"{UR}/{x}"].to_dict()) for x in ("C31", "VREC")}
    res = {"label": "EXPLORATORY (not independent confirmation; Change 31 verdict unchanged)", "published_check_maxdiff": chk,
           "n_ur_runs_cells_inj": int(len(w[(w.policy == UR) & w.in_INJ & w.is_attacked])), "tradeoff": labels}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ figures
COLORS = {"RAW": "#8a8a8a", "CONS": "#2a7d2e", "QUANT": "#e07b39", "LVCR": "#1fa187", "H5T": "#d4a017", "C31": "#2f6fd6",
          "VREC": "#d16ba5", "ORACLE": "#333333", UR: "#7a3db8"}


def figures(ana: Path = EXP / "analysis", fig_dir: Path = EXP / "figures", data_dir: Path = EXP / "figure_data") -> List[str]:
    """E1 trade-off, E2 per-family Net2 INJ ratio, E3 voltage vulnerability, E4 pointwise examples (PNG + SVG + CSV)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name, df):
        for ext in ("png", "svg"):
            fig.savefig(fig_dir / f"{name}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        df.to_csv(data_dir / f"{name}.csv", index=False)
        made.append(name)

    tag = "EXPLORATORY (not independent confirmation; Change 31 verdict unchanged)"
    # E1 clean utility vs robustness index
    ri = pd.read_csv(ana / "robustness_index.csv").set_index("statistic")
    cl = pd.read_csv(ana / "clean_degradation_net2.csv").set_index("comparison")
    pts = []
    for p in ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", UR):
        if p == "RAW":
            x, xl, xh = 1.0, 1.0, 1.0
        elif p == UR:
            r = cl.loc[f"{UR}/RAW"]
            x, xl, xh = r.est, r.lo_L1, r.hi_L1
        else:
            r = cl.loc[f"{p}/RAW"]
            x, xl, xh = r.est, r.lo_L1, r.hi_L1
        y = ri.loc[f"RI_{p}"]
        pts.append({"policy": p, "clean_ratio": x, "clean_lo_L1": xl, "clean_hi_L1": xh, "RI": y.est, "RI_lo_L1": y.lo_L1,
                    "RI_hi_L1": y.hi_L1})
    d = pd.DataFrame(pts)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for r in d.itertuples():
        ax.errorbar(r.clean_ratio, r.RI, xerr=[[r.clean_ratio - r.clean_lo_L1], [r.clean_hi_L1 - r.clean_ratio]],
                    yerr=[[r.RI - r.RI_lo_L1], [r.RI_hi_L1 - r.RI]], fmt="o", color=COLORS[r.policy], ms=8 if r.policy == UR else 6,
                    capsize=0, lw=1.2)
        ax.annotate(r.policy, (r.clean_ratio, r.RI), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_yscale("log")
    ax.axvline(1.10, ls="--", color="#666", lw=0.8)
    ax.set_xlabel("no-fault Net2 MSE / RAW no-fault (clean utility; 1 = no cost)")
    ax.set_ylabel("robustness index RI (log; 1 = as good as untouched)")
    ax.set_title("E1  UNION_RECON vs Change 31 policies: clean utility vs robustness\n" + tag, fontsize=10)
    ax.grid(alpha=0.3)
    save(fig, "E1_tradeoff_union_recon", d)
    # E2 per-family Net2 INJ ratio to RAW no-fault
    a = pd.read_csv(ana / "inj_absolute_mse_mae.csv")
    a = a[(a.net == 2) & a.policy.isin(("QUANT", "CONS", "LVCR", "C31", "VREC", UR))]
    fams = list(PRIMARY + SECONDARY)
    pols = ["QUANT", "CONS", "LVCR", "C31", "VREC", UR]
    fig, ax = plt.subplots(figsize=(11, 5))
    wdt = 0.13
    for i, p in enumerate(pols):
        v = [a[(a.family == f) & (a.policy == p)].ratio_vs_RAW_nofault.mean() for f in fams]
        ax.bar(np.arange(len(fams)) + (i - 2.5) * wdt, v, wdt, color=COLORS[p], label=p)
    ax.set_yscale("log")
    ax.axhline(1, color="#333", lw=0.8)
    ax.set_xticks(np.arange(len(fams)))
    ax.set_xticklabels(fams, rotation=20)
    ax.set_ylabel("Net2 INJ MSE / RAW no-fault (log)")
    ax.set_title("E2  Forecast degradation per family (Net2, injected windows)\n" + tag, fontsize=10)
    ax.legend(ncol=6, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "E2_per_family_net2_inj", a)
    # E3 voltage vulnerability (Stage A level damage) + Stage B volt_step
    va = pd.read_csv(ana / "voltage_controls_stage_a.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 1.2]})
    keys = list(VOLT_CONTROLS)
    pv = ["QUANT", "LVCR", "C31", "VREC", UR]
    for i, p in enumerate(pv):
        v = [va[(va.key == k) & (va.policy == p)].level_mae_on_vcorrupted_rows.mean() for k in keys]
        axs[0].bar(np.arange(len(keys)) + (i - 2) * 0.16, v, 0.16, color=COLORS[p], label=p)
    axs[0].set_xticks(np.arange(len(keys)))
    axs[0].set_xticklabels(keys, rotation=15)
    axs[0].set_ylabel("level MAE vs clean on V-corrupted rows (Stage A)")
    axs[0].legend(fontsize=8)
    vb = a[a.family == "volt_step_1150"]
    axs[1].bar(vb.policy, vb.ratio_vs_RAW_nofault, color=[COLORS[p] for p in vb.policy])
    axs[1].set_yscale("log")
    axs[1].set_title("Stage B volt_step_1150, Net2 INJ / RAW no-fault", fontsize=9)
    axs[1].tick_params(axis="x", rotation=30)
    fig.suptitle("E3  Voltage-only corruption: damage to a correct level\n" + tag, fontsize=10)
    save(fig, "E3_voltage_vulnerability", pd.concat([va.assign(stage="A"), vb.assign(stage="B")], ignore_index=True))
    # E4 pointwise examples (Stage A, client 1, window 9): dropout_0, step_p5, mixed_step_spike, volt_step_1150
    rows = []
    fig, axs = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for ax, key in zip(axs, ("dropout_0", "step_p5", "mixed_step_spike", "volt_step_1150")):
        z = np.load(C31 / "stage_a" / "pointwise" / f"{key}__confirm31__c1.npz")
        k = int(np.flatnonzero(z["windows"] == 9)[0])
        t = np.arange(600)
        ax.plot(t, z["clean"][k], color="#000", lw=1, ls=":", label="clean")
        ax.plot(t, z["x"][k], color="#999", lw=1, label="observed")
        for p in ("C31", "VREC", UR):
            ax.plot(t, z[f"out__{p}"][k], color=COLORS[p], lw=1, label=p)
        ax.set_title(f"{key} (client 1, window 9)", fontsize=9)
        ax.set_ylabel("level")
        for p in ("C31", "VREC", UR):
            rows.append({"key": key, "policy": p, "mae_vs_clean_all_rows": float(np.mean(np.abs(z[f"out__{p}"][k] - z["clean"][k])))})
    axs[0].legend(ncol=5, fontsize=8)
    axs[-1].set_xlabel("row in window")
    fig.suptitle("E4  Representative repairs (Stage A pointwise; selection fixed: client 1, window 9)\n" + tag, fontsize=10)
    save(fig, "E4_pointwise_examples", pd.DataFrame(rows))
    return made


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "analysis"))
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.figures_only:
        print(json.dumps(run(Path(a.out)), indent=1))
    print("figures:", figures(Path(a.out)))


if __name__ == "__main__":
    main()
