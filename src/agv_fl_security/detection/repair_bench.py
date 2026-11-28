"""Change 30 / A4: repair benchmark of the Final V2 ``repair_window_hybrid`` on the Change 29 synthetic overlays.

LABEL: RETRO-WINDOW (right anchors, whole-window cap ranking and boundary bridges use samples after the repaired segment).

Uses the per-window detector outputs saved by ``detect_bench`` (level/score/pre_pred of the Net1 PRE-UPDATE prediction for that
window), so no LSTM is recomputed.  Variants per corrupted window (all through the identical V2 repair code):
  no_repair          corrupted window unchanged
  native             Consensus mask (score > 0), severity = Consensus score, cap 20 %, lstm_pred_series = Net1 pre-update prediction
  oracle_capped      effective truth mask, severity |corrupted - clean|, native cap 20 %          (UPPER BOUND, uses truth)
  oracle_uncapped    effective truth mask, cap off (config copy max_repair_ratio=1.0)              (DIAGNOSTIC, uses truth)
  mask_<detector>    every V2 detector's flags (score > 0, severity = its score) through the same code
and, for every (client, window) of the CLEAN data (repair damage with no fault): native and every detector mask on the clean window.
Metrics are against the CLEAN window on rows >= lstm_seq_len (30), the C29 definition (``injection/screen.py::scenario_rows``).

Stages: python -m agv_fl_security.detection.repair_bench --stage scenarios|clean|assemble|compare [--threads 2] [--shard i/n]
"""
from __future__ import annotations

import sys

from agv_fl_security.detection import detect_bench as db  # noqa: E402  (sets thread env from argv before numpy/torch)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import synthetic as syn  # noqa: E402

C30, C29, DET = db.C30, db.C29, db.DET
REP = C30 / "repair"
WIN, NW = db.WIN, db.NW
slug = db.slug
CONS = "Local-Vol Corridor Consensus"


def _metrics(rep: np.ndarray, cor: np.ndarray, clean: np.ndarray, eff: np.ndarray, valid: np.ndarray,
             capped_mask: np.ndarray, n_masked: int) -> Dict[str, Any]:
    err = rep - clean
    e0 = cor - clean
    on = eff & valid
    off = (~eff) & valid
    changed = rep != cor
    return {
        "n_masked_after_cap": int(n_masked), "n_eff": int(eff.sum()),
        "n_on_corrupted": int(on.sum()), "sae_on_corrupted": float(np.abs(err[on]).sum()),
        "sse_on_corrupted": float((err[on] ** 2).sum()), "sae_before_on_corrupted": float(np.abs(e0[on]).sum()),
        "sse_before_on_corrupted": float((e0[on] ** 2).sum()),
        "n_on_untouched": int(off.sum()), "sae_on_untouched": float(np.abs(err[off]).sum()),
        "sse_on_untouched": float((err[off] ** 2).sum()),
        "n_changed": int(changed.sum()), "n_changed_on_corrupted": int((changed & eff).sum()),
        "n_changed_but_uncorrupted": int((changed & ~eff).sum()),          # false repair: changed rows that were clean
        "n_changed_outside_mask": int((changed & ~capped_mask).sum()),     # must be 0 in V2 (no neighbour smoothing)
        "n_damaging": int(((np.abs(err) > np.abs(e0)) & valid).sum()),
        "n_damaging_on_corrupted": int(((np.abs(err) > np.abs(e0)) & on).sum()),
        "n_jump_gt2_after": int((np.abs(np.diff(rep)) > 2).sum()), "n_jump_gt2_clean": int((np.abs(np.diff(clean)) > 2).sum()),
        "n_jump_gt2_corrupted": int((np.abs(np.diff(cor)) > 2).sum()),
    }


def _repair(eng: db.Engine30, win: np.ndarray, mask: np.ndarray, sev: Optional[np.ndarray], pre_pred: np.ndarray,
            cap: bool = True) -> Tuple[np.ndarray, int, np.ndarray]:
    cfg = eng.cfg if cap else eng.cfg_nocap
    capped = eng.ns._cap_repair_mask(np.asarray(mask, dtype=bool), sev, cfg.max_repair_ratio)
    rep, n = eng.ns.repair_window_hybrid(win, mask, cfg, lstm_pred_series=pre_pred, severity_scores=sev)
    return rep, n, capped


def variants_for_window(eng: db.Engine30, cor: np.ndarray, clean: np.ndarray, eff: np.ndarray, score: np.ndarray,
                        pre_pred: np.ndarray) -> Dict[str, Tuple[np.ndarray, int, np.ndarray]]:
    ms = eng.methods
    ci = ms.index(CONS)
    v: Dict[str, Tuple[np.ndarray, int, np.ndarray]] = {}
    v["no_repair"] = (cor.copy(), 0, np.zeros(WIN, dtype=bool))
    v["native"] = _repair(eng, cor, score[ci] > 0.0, score[ci], pre_pred)
    sev_or = np.abs(cor - clean)
    if eff.any():
        v["oracle_capped"] = _repair(eng, cor, eff.copy(), sev_or, pre_pred)
        v["oracle_uncapped"] = _repair(eng, cor, eff.copy(), sev_or, pre_pred, cap=False)
    else:
        v["oracle_capped"] = (cor.copy(), 0, np.zeros(WIN, dtype=bool))
        v["oracle_uncapped"] = (cor.copy(), 0, np.zeros(WIN, dtype=bool))
    for i, m in enumerate(ms):
        v["mask_" + slug(m)] = _repair(eng, cor, score[i] > 0.0, score[i], pre_pred)
    assert np.array_equal(v["native"][0], v["mask_" + slug(CONS)][0])      # native == Consensus mask by construction
    return v


def run_scenario(eng: db.Engine30, sid: str) -> List[Dict[str, Any]]:
    ov = syn.load_overlay(C29, sid)
    meta = ov["meta"]
    z = np.load(DET / "per_window" / f"{sid}.npz")
    rows = []
    valid = np.arange(WIN) >= eng.cfg.lstm_seq_len
    for k, w in enumerate(z["windows"]):
        w = int(w)
        lo = (w - 1) * WIN
        cor = eng.ns._sanitize_1d(ov["target"][lo:lo + WIN]).copy()
        clean = ov["clean_target"][lo:lo + WIN].astype(np.float64)
        eff = ov["mask_effective"][lo:lo + WIN]
        base = {"scenario_id": sid, "key": meta["key"], "family": meta["family"], "group": meta["group"],
                "channel": meta["channel"], "set": meta["set"], "client": meta["client"], "window": w}
        for vname, (rep, n, capped) in variants_for_window(eng, cor, clean, eff, z["score"][k], z["pre_pred"][k]).items():
            rows.append({**base, "variant": vname, **_metrics(rep, cor, clean, eff, valid, capped, n)})
    return rows


def stage_scenarios(eng: db.Engine30, shard: Optional[Tuple[int, int]]) -> None:
    ids = db.scenario_ids()
    if shard:
        i, n = shard
        ids = [s for k, s in enumerate(ids) if k % n == i]
    (REP / "_parts").mkdir(parents=True, exist_ok=True)
    for sid in ids:
        f = REP / "_parts" / f"{sid}.json"
        if f.exists():
            continue
        t0 = time.time()
        f.write_text(json.dumps(run_scenario(eng, sid)))
        print(f"[repair] {sid} {time.time() - t0:.1f}s", flush=True)


def stage_clean(eng: db.Engine30) -> None:
    """Repair damage with no fault: every V2 detector mask (and native) applied to each CLEAN window."""
    clean = db.load_clean_replay()
    valid = np.arange(WIN) >= eng.cfg.lstm_seq_len
    rows = []
    for c in range(3):
        for w in range(1, NW + 1):
            win = eng.ns._sanitize_1d(eng.raw[w - 1, c]).copy()
            eff = np.zeros(WIN, dtype=bool)
            for vname, (rep, n, capped) in variants_for_window(eng, win, win, eff, clean["score"][c, w - 1],
                                                              clean["pre_pred"][c, w - 1]).items():
                if vname in ("oracle_capped", "oracle_uncapped"):
                    continue
                rows.append({"client": c + 1, "window": w, "variant": vname,
                             **_metrics(rep, win, win, eff, valid, capped, n)})
    df = pd.DataFrame(rows)
    REP.mkdir(parents=True, exist_ok=True)
    df.to_csv(REP / "clean_twin_repair_perwindow.csv", index=False)
    g = df.groupby("variant", as_index=False).agg(
        windows=("window", "size"), n_changed_total=("n_changed", "sum"), n_masked_total=("n_masked_after_cap", "sum"),
        windows_with_any_change=("n_changed", lambda s: int((s > 0).sum())), sae=("sae_on_untouched", "sum"),
        sse=("sse_on_untouched", "sum"), n_rows=("n_on_untouched", "sum"), n_damaging=("n_damaging", "sum"),
        n_changed_outside_mask=("n_changed_outside_mask", "sum"), n_jump_gt2_after=("n_jump_gt2_after", "sum"),
        n_jump_gt2_clean=("n_jump_gt2_clean", "sum"))
    g["changed_rows_per_1000"] = 1000.0 * g.n_changed_total / (g.windows * WIN)
    g["mae_vs_clean"] = g.sae / g.n_rows
    g["rmse_vs_clean"] = np.sqrt(g.sse / g.n_rows)
    g["label"] = "RETRO-WINDOW"
    g.to_csv(REP / "clean_twin_repair_summary.csv", index=False)
    print(g[["variant", "windows", "n_changed_total", "changed_rows_per_1000", "mae_vs_clean", "rmse_vs_clean",
             "n_changed_outside_mask"]].to_string())


def load_rows() -> pd.DataFrame:
    rows = []
    missing = []
    for sid in db.scenario_ids():
        f = REP / "_parts" / f"{sid}.json"
        if not f.exists():
            missing.append(sid)
            continue
        rows += json.loads(f.read_text())
    if missing:
        print("NOT RUN:", len(missing))
    return pd.DataFrame(rows)


def pool(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    sc = ["n_on_corrupted", "sae_on_corrupted", "sse_on_corrupted", "sae_before_on_corrupted", "sse_before_on_corrupted",
          "n_on_untouched", "sae_on_untouched", "sse_on_untouched", "n_changed", "n_changed_on_corrupted",
          "n_changed_but_uncorrupted", "n_changed_outside_mask", "n_damaging", "n_damaging_on_corrupted", "n_masked_after_cap",
          "n_eff", "n_jump_gt2_after", "n_jump_gt2_clean", "n_jump_gt2_corrupted"]
    g = df.groupby(keys, as_index=False)[sc].sum()
    g["n_windows"] = df.groupby(keys).size().values
    nz = g.n_on_corrupted.replace(0, np.nan)
    g["rmse_on_corrupted"] = np.sqrt(g.sse_on_corrupted / nz)
    g["mae_on_corrupted"] = g.sae_on_corrupted / nz
    g["rmse_before_on_corrupted"] = np.sqrt(g.sse_before_on_corrupted / nz)
    g["mae_before_on_corrupted"] = g.sae_before_on_corrupted / nz
    nu = g.n_on_untouched.replace(0, np.nan)
    g["rmse_on_untouched"] = np.sqrt(g.sse_on_untouched / nu)
    g["mae_on_untouched"] = g.sae_on_untouched / nu
    g["changed_but_uncorrupted_per_window"] = g.n_changed_but_uncorrupted / g.n_windows
    g["changed_per_window"] = g.n_changed / g.n_windows
    g["label"] = "RETRO-WINDOW"
    return g


def stage_assemble() -> None:
    df = load_rows()
    for s in db.SETS:
        d = df[df.set == s]
        if d.empty:
            continue
        d.to_csv(REP / f"{s}_repair_perwindow.csv", index=False)
        t = d[d.channel == "target"]
        pool(t, ["key", "family", "group", "variant"]).to_csv(REP / f"{s}_repair_by_family.csv", index=False)
        pool(t, ["key", "family", "group", "variant", "client"]).to_csv(REP / f"{s}_repair_by_family_client.csv", index=False)
        pool(t, ["variant"]).to_csv(REP / f"{s}_repair_pooled_target_families.csv", index=False)
        v = d[d.channel == "voltage"]
        if len(v):
            pool(v, ["key", "variant"]).to_csv(REP / f"{s}_repair_voltage_only_controls.csv", index=False)
    chk = df.groupby("variant", as_index=False).agg(rows=("n_changed", "size"), changed_outside_mask=("n_changed_outside_mask", "sum"))
    chk.to_csv(REP / "repair_changed_outside_mask_check.csv", index=False)
    print(chk.to_string())


def stage_compare() -> None:
    """C29 vs V2 repair: C29 saved TEST rows (per window) vs the V2 rows, plus the neighbour-smoothing check."""
    c29 = pd.read_csv(C29 / "sensor_fault_results" / "test_repair_perwindow.csv")
    chk = []
    for v, g in c29.groupby("variant"):
        chk.append({"variant": v, "windows": len(g), "windows_with_changed_gt_masked": int((g.n_changed > g.n_masked).sum()),
                    "sum_changed": int(g.n_changed.sum()), "sum_masked": int(g.n_masked.sum()),
                    "sum_changed_minus_masked": int((g.n_changed - g.n_masked).sum())})
    pd.DataFrame(chk).to_csv(REP / "c29_changed_vs_masked_check.csv", index=False)
    v2 = pd.read_csv(REP / "test_repair_perwindow.csv")
    chk2 = []
    for v, g in v2.groupby("variant"):
        chk2.append({"variant": v, "windows": len(g), "windows_with_changed_gt_masked": int((g.n_changed > g.n_masked_after_cap).sum()),
                     "sum_changed": int(g.n_changed.sum()), "sum_masked": int(g.n_masked_after_cap.sum()),
                     "sum_changed_minus_masked": int((g.n_changed - g.n_masked_after_cap).sum()),
                     "changed_outside_mask": int(g.n_changed_outside_mask.sum())})
    pd.DataFrame(chk2).to_csv(REP / "v2_changed_vs_masked_check.csv", index=False)
    print("C29 test repair: changed > masked"); print(pd.DataFrame(chk).to_string())
    print("V2 test repair: changed > masked"); print(pd.DataFrame(chk2).to_string())
    # per-family pooled comparison (shared variant names): C29 -> V2
    vmap = {"native": "native", "no_repair": "no_repair", "oracle_capped": "oracle_capped", "oracle_uncapped": "oracle_uncapped"}
    for m in ["Median / MAD", "Quantile Thresholding", "AR", "Isolation Forest", "NMS", "Robust Dyn-Dur", CONS]:
        vmap["mask_" + slug(m)] = "mask_" + slug(m)
    c29t = c29[c29.channel == "target"].copy()
    c29t = c29t[c29t.variant.isin(vmap)]
    c29t["n_on_untouched"] = c29t.n_on_untouched
    sc = ["n_on_corrupted", "sse_on_corrupted", "n_on_untouched", "sse_on_untouched", "n_changed", "n_false_repair", "n_masked"]
    a = c29t.assign(mae_x_n=c29t.mae_on_corrupted * c29t.n_on_corrupted, mau_x_n=c29t.mae_on_untouched * c29t.n_on_untouched)
    ga = a.groupby(["key", "variant"], as_index=False)[sc + ["mae_x_n", "mau_x_n"]].sum()
    ga["rmse_corr_c29"] = np.sqrt(ga.sse_on_corrupted / ga.n_on_corrupted.replace(0, np.nan))
    ga["mae_corr_c29"] = ga.mae_x_n / ga.n_on_corrupted.replace(0, np.nan)
    ga["mae_untouched_c29"] = ga.mau_x_n / ga.n_on_untouched.replace(0, np.nan)
    ga["false_repair_per_window_c29"] = ga.n_false_repair / a.groupby(["key", "variant"]).size().values
    ga["changed_per_window_c29"] = ga.n_changed / a.groupby(["key", "variant"]).size().values
    ga = ga[["key", "variant", "rmse_corr_c29", "mae_corr_c29", "mae_untouched_c29", "false_repair_per_window_c29",
             "changed_per_window_c29"]]
    gb = pd.read_csv(REP / "test_repair_by_family.csv")[["key", "variant", "rmse_on_corrupted", "mae_on_corrupted",
                                                           "mae_on_untouched", "changed_but_uncorrupted_per_window",
                                                           "changed_per_window"]].rename(columns={
        "rmse_on_corrupted": "rmse_corr_v2", "mae_on_corrupted": "mae_corr_v2", "mae_on_untouched": "mae_untouched_v2",
        "changed_but_uncorrupted_per_window": "false_repair_per_window_v2", "changed_per_window": "changed_per_window_v2"})
    mg = ga.merge(gb, on=["key", "variant"], how="outer")
    mg["rmse_delta_v2_minus_c29"] = mg.rmse_corr_v2 - mg.rmse_corr_c29
    mg.to_csv(REP / "c29_vs_v2_repair_test.csv", index=False)
    # clean twin: C29 native_on_clean_twin vs V2 native on the clean twin
    ct = c29[c29.variant == "native_on_clean_twin"]
    ct.to_csv(REP / "c29_native_on_clean_twin_rows.csv", index=False)
    print(mg[mg.variant.isin(["native", "no_repair", "oracle_capped"])].round(3).to_string())


# ----------------------------------------------------------------------------------------------------- figures
FIG_DIR = C30 / "figures" / "repair"
FIG_DATA = C30 / "figure_data" / "repair"
EXAMPLES = [("spike_a8__test__c1", 5, "detected (isolated spikes)"), ("noise_sd2__test__c1", 5, "partly detected (noise block)"),
            ("step_p5__test__c1", 5, "not detected above natural alarms (level step)")]


def fig_repair_rmse() -> None:
    plt = db.mpl_style()
    from matplotlib.lines import Line2D
    v2 = pd.read_csv(REP / "test_repair_by_family.csv")
    cmp_ = pd.read_csv(REP / "c29_vs_v2_repair_test.csv")
    fams = db.TARGET_FAMILIES
    vs = [("no_repair", "no repair", "#898781", "o"), ("native", "V2 native (Consensus, cap 20%)", db.SERIES[0], "s"),
          ("oracle_capped", "oracle mask, cap 20% (upper bound)", db.SERIES[1], "^"),
          ("oracle_uncapped", "oracle mask, cap off (diagnostic)", db.SERIES[2], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    ax = axes[0]
    rows = []
    for yi, fam in enumerate(fams):
        for vk, vl, col, mk in vs:
            r = v2[(v2.key == fam) & (v2.variant == vk)]
            val = float(r.rmse_on_corrupted.iloc[0])
            ax.scatter([val], [yi], s=46, marker=mk, color=col, edgecolor=db.SURF, linewidth=1.0, zorder=3)
            rows.append({"panel": "rmse", "family": fam, "variant": vk, "rmse_on_corrupted": val})
        c = cmp_[(cmp_.key == fam) & (cmp_.variant == "native")]
        cv = float(c.rmse_corr_c29.iloc[0])
        ax.scatter([cv], [yi], s=50, marker="o", facecolor="none", edgecolor=db.INK, linewidth=1.1, zorder=4)
        rows.append({"panel": "rmse", "family": fam, "variant": "C29_native", "rmse_on_corrupted": cv})
    ax.set_xscale("log")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(fams)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE vs CLEAN window on corrupted rows (levels, log scale)")
    ax.set_title("Repair error on corrupted rows (TEST, pooled clients 1+3)", loc="left")
    ax.grid(True, axis="x", color=db.GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [Line2D([0], [0], marker=mk, color="w", markerfacecolor=col, markeredgecolor=db.SURF, markersize=8, label=vl)
               for _, vl, col, mk in vs]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=db.INK, markersize=8,
                          label="C29 native (13-detector Consensus; repair smoothed neighbours)"))
    legend_handles = handles
    ax = axes[1]
    for yi, fam in enumerate(fams):
        r = v2[(v2.key == fam) & (v2.variant == "native")]
        a = float(r.changed_but_uncorrupted_per_window.iloc[0])
        c = cmp_[(cmp_.key == fam) & (cmp_.variant == "native")]
        b = float(c.false_repair_per_window_c29.iloc[0])
        ax.scatter([a], [yi], s=46, marker="s", color=db.SERIES[0], edgecolor=db.SURF, linewidth=1.0, zorder=3)
        ax.scatter([b], [yi], s=50, marker="o", facecolor="none", edgecolor=db.INK, linewidth=1.1, zorder=4)
        rows += [{"panel": "false_repair", "family": fam, "variant": "native_V2", "changed_but_uncorrupted_per_window": a},
                 {"panel": "false_repair", "family": fam, "variant": "native_C29", "changed_but_uncorrupted_per_window": b}]
    ax.set_xlabel("rows changed by repair that were NOT corrupted, per window (of 600)")
    ax.set_title("Collateral change of untouched rows (native repair)", loc="left")
    ax.grid(True, axis="x", color=db.GRID, lw=0.6)
    ax.set_axisbelow(True)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Final V2 repair_window_hybrid on Change 29 synthetic faults - RETRO-WINDOW (right anchors, whole-window cap ranking); "
                 "oracle rows use the truth mask", x=0.01, ha="left", fontsize=10, color=db.INK2)
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    db.save_fig(fig, FIG_DIR, "repair_rmse_by_family_test")
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FIG_DATA / "repair_rmse_by_family_test.csv", index=False)
    plt.close(fig)


def fig_examples(eng: db.Engine30) -> None:
    plt = db.mpl_style()
    fig = plt.figure(figsize=(14, 11.5))
    outer = fig.add_gridspec(3, 1, hspace=0.42, bottom=0.07)
    data = []
    valid = np.arange(WIN) >= eng.cfg.lstm_seq_len
    ms = eng.methods
    for k, (sid, w, note) in enumerate(EXAMPLES):
        ov = syn.load_overlay(C29, sid)
        z = np.load(DET / "per_window" / f"{sid}.npz")
        wi = list(map(int, z["windows"])).index(w)
        lo = (w - 1) * WIN
        cor = eng.ns._sanitize_1d(ov["target"][lo:lo + WIN]).copy()
        clean = ov["clean_target"][lo:lo + WIN].astype(np.float64)
        eff = ov["mask_effective"][lo:lo + WIN]
        v = variants_for_window(eng, cor, clean, eff, z["score"][wi], z["pre_pred"][wi])
        rep = v["native"][0]
        gs = outer[k].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        x = np.arange(WIN)
        ax.plot(x, clean, color=db.MUTED, lw=1.0, label="clean (truth reference)", drawstyle="steps-post")
        ax.plot(x, cor, color=db.SERIES[0], lw=1.2, label="attacked / faulty input", drawstyle="steps-post")
        ax.plot(x, rep, color=db.SERIES[1], lw=1.2, ls="--", label="V2 native repair", drawstyle="steps-post")
        ev = syn.effective_events(eff, 2)
        for j, (s_, e_) in enumerate(ev):
            ax.axvspan(s_ - 0.5, e_ - 0.5, color="#e34948", alpha=0.10, lw=0, label="EFFECTIVE truth rows" if j == 0 else None)
        ax.scatter(x[eff], cor[eff], s=22, marker="x", color=db.SERIES[7], linewidth=1.0, zorder=4, label="truth marker (effective row)")
        ax.set_ylabel("level")
        ax.set_title(f"{sid.split('__')[0]} - client {ov['meta']['client']}, window {w}: {note}", loc="left", fontsize=10)
        if k == 0:
            leg_handles = ax.get_legend_handles_labels()
        ax.set_xticklabels([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax2 = fig.add_subplot(gs[1], sharex=ax)
        show = ["Quantile Thresholding", "Robust Dyn-Dur", "Local-Vol Corridor Consensus"]
        for r_, m in enumerate(show):
            f = z["score"][wi][ms.index(m)] > 0
            ax2.scatter(x[f], np.full(f.sum(), r_), s=9, marker="|", color=db.SERIES[ms.index(m)], linewidths=1.0)
            ax2.text(WIN + 4, r_, db.SHORT[m], va="center", fontsize=7.5, color=db.INK2)
            for i in np.flatnonzero(f):
                data.append({"scenario": sid, "window": w, "row": int(i), "detector": m, "flag": True})
        ax2.scatter(x[eff], np.full(eff.sum(), -1), s=9, marker="|", color=db.SERIES[7], linewidths=1.0)
        ax2.text(WIN + 4, -1, "truth", va="center", fontsize=7.5, color=db.INK2)
        ax2.set_yticks([])
        ax2.set_ylim(-1.7, 2.7)
        ax2.set_xlim(-5, WIN + 60)
        ax2.set_xlabel("row in window (RETRO-WINDOW: flags available at row 600)")
        for sp in ("top", "right", "left"):
            ax2.spines[sp].set_visible(False)
        for i in range(WIN):
            data.append({"scenario": sid, "window": w, "row": i, "clean": float(clean[i]), "attacked": float(cor[i]),
                         "repaired_native": float(rep[i]), "truth_effective": bool(eff[i])})
    fig.legend(*leg_handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Three example windows (first TEST window of client 1 for one family per outcome class; chosen by class, not by result per window)",
                 x=0.01, ha="left", fontsize=10, color=db.INK2, y=0.94)
    db.save_fig(fig, FIG_DIR, "example_windows_test")
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(FIG_DATA / "example_windows_test.csv", index=False)
    plt.close(fig)


def stage_figures(threads: int) -> None:
    fig_repair_rmse()
    fig_examples(db.Engine30(threads=threads))
    print("figures ->", FIG_DIR)


# ----------------------------------------------------------------------------------------------- report 08 / 09
MAIN_VARIANTS = [("no_repair", "none"), ("native", "V2 native"), ("oracle_capped", "oracle cap20"), ("oracle_uncapped", "oracle nocap")]
MASK_VARIANTS = ["mask_" + slug(m) for m in db.METHOD_ORDER]
TEST_PLACEMENTS = [(c, w) for c in (1, 3) for w in syn.TEST_WINDOWS]


def _mat(df: pd.DataFrame, col: str, variants: List[str], names: Dict[str, str], fmt: str, fam=db.TARGET_FAMILIES) -> str:
    P = df.pivot(index="key", columns="variant", values=col).reindex(index=fam, columns=variants)
    P.columns = [names.get(v, v) for v in P.columns]
    P.index.name = "family"
    return db.md_table(P, fmt)


def stage_report08() -> None:
    T = pd.read_csv(REP / "test_repair_by_family.csv")
    Dv = pd.read_csv(REP / "dev_repair_by_family.csv")
    pooled = pd.read_csv(REP / "test_repair_pooled_target_families.csv").set_index("variant")
    ct = pd.read_csv(REP / "clean_twin_repair_summary.csv").set_index("variant")
    ctw = pd.read_csv(REP / "clean_twin_repair_perwindow.csv")
    c29chk = pd.read_csv(REP / "c29_changed_vs_masked_check.csv").set_index("variant")
    v2chk = pd.read_csv(REP / "v2_changed_vs_masked_check.csv").set_index("variant")
    chk_all = pd.read_csv(REP / "repair_changed_outside_mask_check.csv")
    vc = pd.read_csv(REP / "test_repair_voltage_only_controls.csv")
    cmp_ = pd.read_csv(REP / "c29_vs_v2_repair_test.csv")
    c29ct = pd.read_csv(REP / "c29_native_on_clean_twin_rows.csv")
    names = {"no_repair": "none", "native": "V2 native", "oracle_capped": "oracle cap20", "oracle_uncapped": "oracle nocap"}
    names.update({"mask_" + slug(m): db.SHORT[m] for m in db.METHOD_ORDER})
    rows = [("none (corrupted input)", "no_repair"), ("V2 native (Consensus mask, cap 20%)", "native"), ("oracle mask, cap 20% [upper bound]", "oracle_capped"),
            ("oracle mask, cap off [DIAGNOSTIC]", "oracle_uncapped")]
    def prow(label, v):
        r = pooled.loc[v]
        return {"variant": label, "RMSE on corrupted rows": r.rmse_on_corrupted, "MAE on corrupted rows": r.mae_on_corrupted,
                "RMSE untouched rows": r.rmse_on_untouched, "MAE untouched rows": r.mae_on_untouched,
                "rows changed / window": r.changed_per_window, "changed but NOT corrupted / window": r.changed_but_uncorrupted_per_window}
    ptab = pd.DataFrame([prow(l, v) for l, v in rows] + [prow(f"mask: {db.SHORT[m]}", "mask_" + slug(m)) for m in db.METHOD_ORDER if m != CONS]).set_index("variant")
    ctab = pd.DataFrame({
        "windows": ct.windows, "windows with any change": ct.windows_with_any_change, "rows changed per 1000": ct.changed_rows_per_1000,
        "MAE vs clean (rows>=30)": ct.mae_vs_clean, "RMSE vs clean": ct.rmse_vs_clean, "changed outside mask": ct.n_changed_outside_mask}).reindex(
        ["no_repair", "native"] + [v for v in MASK_VARIANTS if v != "mask_local_vol_corridor_consensus"])
    ctab.index = [names.get(i, i) for i in ctab.index]
    ctab.index.name = "variant (clean windows, no fault)"
    # same 10 TEST placements as the C29 clean-twin rows
    sel = ctw[[(r.client, r.window) in TEST_PLACEMENTS for r in ctw.itertuples()]]
    g10 = sel.groupby("variant").agg(n=("window", "size"), changed=("n_changed", "sum"), sae=("sae_on_untouched", "sum"), rows=("n_on_untouched", "sum"))
    g10["changed_per_window"] = g10.changed / g10.n
    g10["mae"] = g10.sae / g10.rows
    c29_ct_changed_pw = float(c29ct.groupby(["client", "window"]).n_changed.first().mean())
    c29_ct_masked_pw = float(c29ct.groupby(["client", "window"]).n_masked.first().mean())
    c29_ct_mae = float(c29ct.groupby(["client", "window"]).mae_on_untouched.first().mean())
    chk_tab = pd.DataFrame({
        "C29 windows (TEST)": c29chk.windows, "C29 windows changed > masked": c29chk.windows_with_changed_gt_masked, "C29 sum(changed - masked)": c29chk.sum_changed_minus_masked,
        "V2 windows changed > masked": v2chk.windows_with_changed_gt_masked, "V2 sum(changed - masked)": v2chk.sum_changed_minus_masked,
        "V2 rows changed outside capped mask (DEV+TEST, 288 windows)": chk_all.set_index("variant").changed_outside_mask}).reindex(
        [v for v in c29chk.index if v in v2chk.index])
    chk_tab.index.name = "variant"
    vct = vc[vc.variant.isin(["native", "mask_quantile_thresholding", "mask_robust_dyn_dur", "mask_nms"])].copy()
    vct["variant"] = vct.variant.map(names)
    vct = vct.set_index(["key", "variant"])[["n_windows", "n_changed", "n_changed_but_uncorrupted", "mae_on_untouched"]]
    cl_native = ctw[ctw.variant == "native"]
    tw_native = sel[sel.variant == "native"]
    L: List[str] = []
    A = L.append
    A("# 08 - Final V2 repair comparison on the Change 29 synthetic faults (DRAFT for review)\n")
    A("Run `c30-r1-20261124`, A4 (repair). **Label: RETRO-WINDOW** (right anchors, whole-window cap ranking and boundary bridges use samples after the repaired segment; same detector inputs as report 07).\n")
    A("Code: `src/agv_fl_security/detection/repair_bench.py` (V2 `repair_window_hybrid` called as the native loop does: mask = Consensus `score > 0`, severity = Consensus score, `lstm_pred_series` = Net1 pre-update prediction of that window, cap 20%). "
      "Data: `repair/` (per-window rows `{dev,test}_repair_perwindow.csv`, pooled `*_repair_by_family*.csv`, `clean_twin_repair_*.csv`, C29 comparison `c29_vs_v2_repair_test.csv`). Figures: `figures/repair/`.\n")
    A("## 0. Variants and metric definitions\n")
    A("Every variant runs through the identical V2 repair code on the same corrupted window: `none`; `V2 native`; `oracle cap20` (effective truth mask, severity |corrupted - clean|, native cap 20%) = UPPER BOUND using truth; "
      "`oracle nocap` (same, config copy `max_repair_ratio=1.0`) = DIAGNOSTIC; and every V2 detector's flags (`score > 0`, severity = its score) as the mask. "
      "Metrics are against the CLEAN window on rows >= 30 (C29 definition, `injection/screen.py::scenario_rows`): RMSE/MAE on corrupted (EFFECTIVE) rows; RMSE/MAE on untouched rows; "
      "`changed but NOT corrupted` = rows the repair changed that were clean (false repair, over all 600 rows). Pooled RMSE = sqrt(sum of squared errors / rows). TEST = 10 placements per family; DEV = 8.\n")
    A("## 1. Check: V2 repair no longer smooths unflagged neighbours\n")
    A("V2 `_apply_boundary_smoothing` modifies only masked samples (C29's 3-point smoothing of unflagged neighbours was removed). Verified on data: for **every** variant and window (12 variants x 288 DEV+TEST windows) the number of rows changed outside the post-cap mask is "
      f"**{int(chk_all.changed_outside_mask.sum())}**; unit test `test_v2_repair_changes_only_capped_mask_rows` checks the same on random inputs. In C29 `native` changed more rows than were masked in "
      f"{int(c29chk.loc['native', 'windows_changed_gt_masked'] if 'windows_changed_gt_masked' in c29chk.columns else c29chk.loc['native', 'windows_with_changed_gt_masked'])}/{int(c29chk.loc['native', 'windows'])} TEST windows "
      f"(+{int(c29chk.loc['native', 'sum_changed_minus_masked'])} rows).\n")
    A(db.md_table(chk_tab, "{:.0f}") + "\n")
    A("(`changed < masked` in V2 happens when the bridge value equals the original value on a flat staircase.)\n")
    A("## 2. TEST: error on corrupted rows (RMSE vs the clean window, levels; pooled clients 1+3)\n")
    A(_mat(T, "rmse_on_corrupted", [v for v, _ in MAIN_VARIANTS], names, "{:.2f}") + "\n")
    A("MAE on corrupted rows:\n")
    A(_mat(T, "mae_on_corrupted", [v for v, _ in MAIN_VARIANTS], names, "{:.2f}") + "\n")
    A("Reading: where the V2 Consensus mask hits the corrupted rows (spikes) native repair is as good as the oracle; it cannot fix long events: with the 20% cap even the oracle mask leaves step/offset/replay/drift nearly unrepaired "
      f"(step RMSE {T[(T.key=='step_p5')&(T.variant=='oracle_capped')].rmse_on_corrupted.iloc[0]:.2f} with cap vs {T[(T.key=='step_p5')&(T.variant=='oracle_uncapped')].rmse_on_corrupted.iloc[0]:.2f} without), "
      "and for stuck/missing the repaired value (anchors around the held segment) recovers little of the true staircase (RMSE 1.0-1.2 before; 0.8-1.1 even with the oracle mask). "
      f"Dropout: the V2 Consensus mask misses part of the zeroed rows (point recall 0.97), the few remaining zeros dominate the RMSE ({T[(T.key=='dropout_0')&(T.variant=='native')].rmse_on_corrupted.iloc[0]:.2f} native vs {T[(T.key=='dropout_0')&(T.variant=='oracle_capped')].rmse_on_corrupted.iloc[0]:.2f} oracle vs {T[(T.key=='dropout_0')&(T.variant=='no_repair')].rmse_on_corrupted.iloc[0]:.2f} none).\n")
    A("Pooled over the 14 target families (10 placements each; dominated by dropout and spike families - read per family):\n")
    A(db.md_table(ptab, "{:.3f}") + "\n")
    A("## 3. TEST: damage to untouched rows and false repair\n")
    A("MAE on untouched rows (rows >= 30, not corrupted):\n")
    A(_mat(T, "mae_on_untouched", [v for v, _ in MAIN_VARIANTS], names, "{:.3f}") + "\n")
    A("Rows changed by the repair that were NOT corrupted, per window (of 600):\n")
    A(_mat(T, "changed_but_uncorrupted_per_window", [v for v, _ in MAIN_VARIANTS], names, "{:.1f}") + "\n")
    A("The oracle masks never touch untouched rows (0). The native repair changes 1-84 clean rows per window depending on how many natural alarms the Consensus mask contains (stuck/missing windows contain the most natural alarms because the hold removes the staircase: 47-84).\n")
    A("## 4. TEST: every V2 detector mask through the identical repair code\n")
    A("RMSE on corrupted rows:\n")
    A(_mat(T, "rmse_on_corrupted", ["no_repair"] + MASK_VARIANTS, names, "{:.2f}") + "\n")
    A("MAE on untouched rows:\n")
    A(_mat(T, "mae_on_untouched", MASK_VARIANTS, names, "{:.3f}") + "\n")
    A("Changed-but-not-corrupted rows per window:\n")
    A(_mat(T, "changed_but_uncorrupted_per_window", MASK_VARIANTS, names, "{:.1f}") + "\n")
    A("`Consensus` equals `V2 native` by construction (asserted in code). Detectors with high natural flag rates (Median/MAD, AR, TDV) repair many clean rows; fixed-rate Quantile and low-rate NMS/Dyn-Dur change fewest. "
      "Dropout: the Quantile and Median/MAD masks cover all zeroed rows (RMSE 2.87 / 2.90) while NMS, Dyn-Dur and TDV leave most of them unrepaired (their coverage in report 07: 0.15 / 0.49 / 0.36). "
      "Spikes: every mask gets 0.25-0.32 except Median/MAD on spike_a3 (1.14, coverage 0.87).\n")
    A("## 5. Repair damage with no fault (clean twins)\n")
    A("The same masks applied to the CLEAN window (any change is false repair): all 75 clean windows (3 clients x 25), RETRO-WINDOW:\n")
    A(db.md_table(ctab, "{:.3f}") + "\n")
    A(f"On the same 10 TEST placements that C29 used for its `native_on_clean_twin` rows: V2 native changes {float(g10.loc['native', 'changed_per_window']):.1f} rows/window (MAE vs clean {float(g10.loc['native', 'mae']):.3f}) "
      f"versus C29 native {c29_ct_changed_pw:.1f} rows/window (MAE {c29_ct_mae:.3f}; masked {c29_ct_masked_pw:.1f} rows/window, so at least {c29_ct_changed_pw - c29_ct_masked_pw:.0f} changed rows per window were neighbour smoothing outside the mask).\n")
    A("## 6. Voltage-only controls (target untouched; TEST, 10 windows per family)\n")
    A("Native repair of the CLEAN target when the voltage column carries +-5 V / +-10 V spikes. Rows changed equal the clean-twin value of the same windows because only the Consensus regime gate reads the voltage:\n")
    A(db.md_table(vct, "{:.3f}") + "\n")
    A("## 7. DEV (8 placements): RMSE on corrupted rows\n")
    A(_mat(Dv, "rmse_on_corrupted", [v for v, _ in MAIN_VARIANTS], names, "{:.2f}") + "\n")
    A("## 8. C29 vs V2 repair (details in report 09)\n")
    cm = cmp_[cmp_.variant == "native"].set_index("key").reindex(db.TARGET_FAMILIES)
    A(f"* Native repair RMSE on corrupted rows, C29 -> V2, is better for spike_a3 ({cm.loc['spike_a3', 'rmse_corr_c29']:.2f} -> {cm.loc['spike_a3', 'rmse_corr_v2']:.2f}); equal within 0.05 for most long-event families; "
      f"worse for dropout_0 ({cm.loc['dropout_0', 'rmse_corr_c29']:.2f} -> {cm.loc['dropout_0', 'rmse_corr_v2']:.2f}), noise_sd1 ({cm.loc['noise_sd1', 'rmse_corr_c29']:.2f} -> {cm.loc['noise_sd1', 'rmse_corr_v2']:.2f}), noise_sd2 ({cm.loc['noise_sd2', 'rmse_corr_c29']:.2f} -> {cm.loc['noise_sd2', 'rmse_corr_v2']:.2f}) where the V2 Consensus mask has lower recall.")
    A(f"* Collateral change of untouched rows (native, per window): C29 {cm.rmse_corr_c29.index.size and float(cm.false_repair_per_window_c29.mean()):.1f} -> V2 {float(cm.false_repair_per_window_v2.mean()):.1f} on average over the 14 families.")
    A("* The two repair operators differ (neighbour smoothing removed, cap/taper settings in the V2 config), and the masks differ (Consensus changed): the comparison is of whole pipelines, not of the repair function alone.\n")
    A("## 9. Limitations\n")
    A("* RETRO-WINDOW; truth-based oracle rows are upper bounds, not methods. 10 TEST placements per family, 1 AGV, replay with clean-history checkpoints (as report 07).")
    A("* RMSE is measured against the clean synthetic window; real faults have no clean reference. RMSE on corrupted rows of a family where the repair is a no-op equals the corruption size (e.g. 8.00 for spike_a8).")
    A("* This stage measures repair quality only; the effect on the forecaster (Net2/Net3, A5) is a separate stage.")
    out = C30 / "reports" / "08_REPAIR_COMPARISON_V2.md"
    out.write_text("\n".join(L))
    print("wrote", out, len("\n".join(L)))


def stage_report09() -> None:
    ovn = pd.read_csv(DET / "old_vs_new_test.csv")
    ovd = pd.read_csv(DET / "old_vs_new_dev.csv")
    cmp_ = pd.read_csv(REP / "c29_vs_v2_repair_test.csv")
    kn29 = pd.read_csv(C29 / "sensor_fault_results" / "knee_control.csv")
    kn30 = pd.read_csv(DET / "knee_control_v2.csv")
    nat30 = pd.read_csv(DET / "natural_fp_v2.csv")
    wc = [f"w{i}" for i in range(1, 26)]
    kn29["nat_per_1000"] = kn29[wc].mean(axis=1) * 1000
    nat29 = kn29.groupby("method").nat_per_1000.mean()
    nat30p = nat30[(nat30.scope == "all_w1_25") & (nat30.client == 0)].set_index("method").flags_per_1000_rows
    reg = db.registry().set_index("method")
    SHORTC = db.SHORT
    def fam_table(method: str) -> pd.DataFrame:
        g = ovn[ovn.method == method].set_index("key").reindex(db.TARGET_FAMILIES)
        t = pd.DataFrame({
            "event-lift C29 -> V2": [f"{a:+.2f} -> {b:+.2f}" for a, b in zip(g.event_lift_c29, g.event_lift_v2)],
            "point-F1": [f"{a:.2f} -> {b:.2f}" for a, b in zip(g.point_f1_c29, g.point_f1_v2)],
            "coverage (point recall)": [f"{a:.2f} -> {b:.2f}" for a, b in zip(g.point_recall_c29, g.point_recall_v2)],
            "FPR unchanged rows": [f"{a:.2f} -> {b:.2f}" for a, b in zip(g.fpr_untouched_c29, g.fpr_untouched_v2)],
            "event-F1": [f"{a:.2f} -> {b:.2f}" for a, b in zip(g.event_f1_c29, g.event_f1_v2)]}, index=db.TARGET_FAMILIES)
        t.index.name = "family"
        return t
    def means(method: str, o: pd.DataFrame = ovn) -> Dict[str, Tuple[float, float]]:
        g = o[(o.method == method) & o.key.isin(db.TARGET_FAMILIES)]
        return {c: (float(g[c + "_c29"].mean()), float(g[c + "_v2"].mean())) for c in ["fpr_untouched", "point_f1", "event_lift", "point_recall"]}
    cons, dyn, nms = means(CONS), means("Robust Dyn-Dur"), means("NMS")
    best_rows = []
    for k in db.TARGET_FAMILIES:
        g = ovn[ovn.key == k].dropna(subset=["event_lift_c29"])
        a = g.sort_values(["event_lift_c29", "point_f1_c29"], ascending=[False, False]).iloc[0]
        b = g.sort_values("point_f1_c29", ascending=False).iloc[0]
        g2 = g.dropna(subset=["event_lift_v2"])
        a2 = g2.sort_values(["event_lift_v2", "point_f1_v2"], ascending=[False, False]).iloc[0]
        b2 = g2.sort_values("point_f1_v2", ascending=False).iloc[0]
        best_rows.append({"family": k,
                          "best event-lift C29 (13)": f"{a.method} {a.event_lift_c29:+.2f} (FPR {a.fpr_untouched_c29:.2f}) [{a.label}]",
                          "best event-lift V2 (8)": f"{SHORTC[a2.method]} {a2.event_lift_v2:+.2f} (FPR {a2.fpr_untouched_v2:.2f}) [{a2.label}]",
                          "best point-F1 C29": f"{b.method} {b.point_f1_c29:.2f} (FPR {b.fpr_untouched_c29:.2f}) [{b.label}]",
                          "best point-F1 V2": f"{SHORTC[b2.method]} {b2.point_f1_v2:.2f} (FPR {b2.fpr_untouched_v2:.2f}) [{b2.label}]"})
    rep_rows = []
    for k in db.TARGET_FAMILIES:
        r = {"family": k}
        for v, nm in [("no_repair", "none"), ("native", "native"), ("oracle_capped", "oracle cap20")]:
            x = cmp_[(cmp_.key == k) & (cmp_.variant == v)].iloc[0]
            r[f"RMSE {nm} C29 -> V2"] = f"{x.rmse_corr_c29:.2f} -> {x.rmse_corr_v2:.2f}"
        x = cmp_[(cmp_.key == k) & (cmp_.variant == "native")].iloc[0]
        r["native false-repair rows/window"] = f"{x.false_repair_per_window_c29:.1f} -> {x.false_repair_per_window_v2:.1f}"
        r["native MAE untouched"] = f"{x.mae_untouched_c29:.3f} -> {x.mae_untouched_v2:.3f}"
        rep_rows.append(r)
    nt = pd.DataFrame({"flags per 1000 natural rows C29": [nat29.get(m, np.nan) if m in nat29.index else np.nan for m in db.METHOD_ORDER],
                       "V2": [nat30p[m] for m in db.METHOD_ORDER]}, index=[SHORTC[m] for m in db.METHOD_ORDER])
    nt["label"] = [reg.loc[m, "implementation_label"] for m in db.METHOD_ORDER]
    nt.index.name = "method"
    kk = pd.DataFrame({"knee ratio C29 (client 2)": [float(kn29[(kn29.client == 2) & (kn29.method == m)].ratio_w21_25_over_w2_20.iloc[0]) for m in db.METHOD_ORDER],
                       "V2": [float(kn30[(kn30.client == 2) & (kn30.method == m)].ratio_w21_25_over_w2_20.iloc[0]) for m in db.METHOD_ORDER]},
                      index=[SHORTC[m] for m in db.METHOD_ORDER])
    kk["label"] = [reg.loc[m, "implementation_label"] for m in db.METHOD_ORDER]
    kk.index.name = "method"
    removed = db.registry()
    removed = removed[(removed.enabled_c29) & (~removed.enabled_v2)].method.tolist()
    rem_tab = ovn[ovn.method.isin(removed) & ovn.key.isin(db.TARGET_FAMILIES)].pivot(index="key", columns="method", values="event_lift_c29").reindex(db.TARGET_FAMILIES)
    rem_f = ovn[ovn.method.isin(removed) & ovn.key.isin(db.TARGET_FAMILIES)].pivot(index="key", columns="method", values="fpr_untouched_c29").reindex(db.TARGET_FAMILIES)
    rem_tab.index.name = "family"
    sens = pd.read_csv(DET / "sensitivity_ranges_test.csv")
    ksens = pd.read_csv(DET / "sensitivity_knee_ranges.csv", index_col=0)
    ksens.index = [{v: k for k, v in db.SHORT.items()}[i] for i in ksens.index]
    fams = db.TARGET_FAMILIES
    lift_rows = []
    lists: Dict[str, List[str]] = {}
    for ver, nm in [("c29", "C29 (13)"), ("v2", "V2 (8)")]:
        ev = ovn[ovn.key.isin(fams)].dropna(subset=["event_lift_" + ver]).groupby("key")["event_lift_" + ver].max()
        pr = ovn[ovn.key.isin(fams)].dropna(subset=["point_recall_lift_" + ver]).groupby("key")["point_recall_lift_" + ver].max()
        lists[nm + " event"] = [k for k in fams if ev[k] <= 0.07]
        lists[nm + " point"] = [k for k in fams if pr[k] <= 0.07]
    for k in fams:
        r = {"family": k}
        for ver in ("c29", "v2"):
            g = ovn[ovn.key == k].dropna(subset=["event_lift_" + ver])
            a = g.loc[g["event_lift_" + ver].idxmax()]
            b = g.loc[g["point_recall_lift_" + ver].idxmax()]
            nmf = (lambda m: m) if ver == "c29" else (lambda m: SHORTC[m])
            r[f"max event-lift {ver.upper()} (method, FPR)"] = f"{a['event_lift_' + ver]:+.2f} ({nmf(a.method)}, {a['fpr_untouched_' + ver]:.2f}) [{a.label}]"
            r[f"max point-recall-lift {ver.upper()} (method, FPR)"] = f"{b['point_recall_lift_' + ver]:+.3f} ({nmf(b.method)}, {b['fpr_untouched_' + ver]:.2f}) [{b.label}]"
        lift_rows.append(r)
    ctw = pd.read_csv(REP / "clean_twin_repair_perwindow.csv")
    sel = ctw[(ctw.variant == "native") & np.array([(c, w) in TEST_PLACEMENTS for c, w in zip(ctw.client, ctw.window)])]
    c29ct = pd.read_csv(REP / "c29_native_on_clean_twin_rows.csv").groupby(["client", "window"]).first()
    ct_v2, ct_c29 = float(sel.n_changed.mean()), float(c29ct.n_changed.mean())
    mae_v2, mae_c29 = float(sel.sae_on_untouched.sum() / sel.n_on_untouched.sum()), float(c29ct.mae_on_untouched.mean())
    L: List[str] = []
    A = L.append
    A("# 09 - Change 29 vs Change 30 (Olena old notebook vs Final V2) - detection and repair (DRAFT for review)\n")
    A("Run `c30-r1-20261124`, A4. Sources: reports 07 and 08, `detection/old_vs_new_{dev,test}.csv`, `repair/c29_vs_v2_repair_test.csv`; C29 numbers are read from the saved Change 29 CSVs (read-only). "
      "**Label: RETRO-WINDOW for every V2 number and for the C29 detection numbers.** C29 = 13 detectors, V2 = 8 methods, same overlays (sha-verified), same truth, same metric code, same LSTM-source choice (local_only seed 42), different notebook code.\n")
    A("## 0. What is comparable\n")
    A("| item | label | comparable? |\n|---|---|---|")
    for m in ["Median / MAD", "AR", "Quantile Thresholding", "Adaptive Trend-Deriv-Var", "Isolation Forest"]:
        A(f"| {SHORTC[m]} detection (all metrics) | UNCHANGED | **yes, bit-identical** (report 07 section 8.1; all deltas 0) |")
    A("| NMS | MODIFIED | no: peak source 0.25*(MAD+AR+Huber+Conformal) -> 0.5*(MAD+AR); different algorithm under the same name |")
    A("| Robust Dyn-Dur | MODIFIED | no: per-window adaptive parameters replaced by fixed parameters; LSTM input scale rule changed |")
    A("| Local-Vol Corridor Consensus | MODIFIED | no: vote set 12 -> 7, regime-gate strength .35 -> .25 and gate constants, LSTM input changed |")
    A("| Huber, Static Conformal, Robbins-Monro, ACI, Diff Corridor | REMOVED | not applicable to V2 (no V2 number exists; C29 numbers are shown only as history) |")
    A("| repair | whole pipeline | partly: operator changed (no neighbour smoothing, taper/cap config) AND the Consensus mask changed; compare as pipelines |")
    A("| clean-window MSE / R2 of the notebook | - | no: the V2 clean mask now also contains Median/MAD and a different Consensus (registry note) - not used here |\n")
    A("## 1. Best method per family: C29 vs V2 (TEST, pooled clients 1+3)\n")
    A(db.md_table(pd.DataFrame(best_rows).set_index("family")) + "\n")
    A("Best by event-lift (ties: point-F1) and by point-F1; brackets give the registry label of the winner. Families where the winner changes between C29 and V2 are exactly the families where the C29 winner was REMOVED (step, offset, drift, osc by point-F1) or MODIFIED (noise by point-F1: Consensus).\n")
    A("What the REMOVED detectors had on the quiet G2 families (C29 TEST event-lift; FPR in the second table):\n")
    A(db.md_table(rem_tab[[c for c in rem_tab.columns]], "{:+.2f}") + "\n")
    rem_f.index.name = "family (FPR)"
    A(db.md_table(rem_f, "{:.2f}") + "\n")
    A("Only Huber Regression had a clear event-lift on drift/offset/replay/step/osc (+0.40 to +0.50, FPR 0.07-0.13, point-recall-lift <= 0.09); Robbins-Monro's +0.50 on step comes with FPR 0.90; Static Conformal / ACI / Diff Corridor reached high point-F1 only with FPR 0.2-0.4. "
      "V2 has no counterpart: on these families the best V2 method is Quantile (+0.20 offset, +0.80 osc) or at the 0.07 bar (report 07 section 4).\n")
    A("Largest lifts reached by ANY method of each notebook (the 'no method detects' criterion, lift <= 0.07), with the method and its FPR:\n")
    A(db.md_table(pd.DataFrame(lift_rows).set_index("family")) + "\n")
    A(f"* Event-recall lift <= 0.07 for every method: C29 {', '.join(lists['C29 (13) event'])}; V2 {', '.join(lists['V2 (8) event'])}.\n"
      f"* Point-recall lift <= 0.07 for every method: C29 {', '.join(lists['C29 (13) point'])}; V2 {', '.join(lists['V2 (8) point'])}.\n"
      "* Hence the set of undetected families by point-recall lift is unchanged; by event lift V2 adds drift_p4 (Huber's +0.40 is gone). V2 loses coverage gains on the quiet-to-moderate families: osc point-recall lift 0.50 -> 0.09, noise 0.67/0.71 -> 0.26/0.28 "
      "(the C29 maxima are ACI at FPR 0.25-0.29), event lift on offset/replay 0.50 -> 0.20/0.10.\n")
    A("## 2. Consensus (MODIFIED): C29 -> V2 per family (TEST)\n")
    A(db.md_table(fam_table(CONS)) + "\n")
    A(f"Mean over the 14 target families: FPR on unchanged rows {cons['fpr_untouched'][0]:.3f} -> {cons['fpr_untouched'][1]:.3f}; point recall {cons['point_recall'][0]:.3f} -> {cons['point_recall'][1]:.3f}; point-F1 {cons['point_f1'][0]:.3f} -> {cons['point_f1'][1]:.3f}; "
      f"event-lift {cons['event_lift'][0]:+.3f} -> {cons['event_lift'][1]:+.3f}. **Improved**: false alarms (lower FPR in every family; natural flags {nat29[CONS]:.0f} -> {nat30p[CONS]:.0f} per 1000 rows) and point-F1 on dropout (0.32 -> 0.60), spike_a8 (0.12 -> 0.28) and spike_a3 (0.13 -> 0.22), "
      "event-F1 on noise (0.58/0.44 -> 0.88/0.98). **Regressed**: coverage on noise blocks (point recall 0.77/0.78 -> 0.35/0.37, point-F1 0.70/0.76 -> 0.51/0.54), point-F1 on drift/offset/replay/step/osc (0.22-0.27 -> 0.13-0.18), "
      "and event-lift on stuck/missing stays strongly negative (-0.60 to -0.89 in both). On quiet G2 families the event-lift is 0.00 in both.\n")
    A("## 3. Robust Dyn-Dur (MODIFIED): C29 -> V2 per family (TEST)\n")
    A(db.md_table(fam_table("Robust Dyn-Dur")) + "\n")
    A(f"Mean over the 14 families: FPR {dyn['fpr_untouched'][0]:.3f} -> {dyn['fpr_untouched'][1]:.3f}; point recall {dyn['point_recall'][0]:.3f} -> {dyn['point_recall'][1]:.3f}; point-F1 {dyn['point_f1'][0]:.3f} -> {dyn['point_f1'][1]:.3f}; "
      f"event-lift {dyn['event_lift'][0]:+.3f} -> {dyn['event_lift'][1]:+.3f}. **Improved**: FPR (natural flags {nat29['Robust Dyn-Dur']:.0f} -> {nat30p['Robust Dyn-Dur']:.0f} per 1000) and spike point-F1 (0.38/0.37 -> 0.50/0.50). The event-lift changes (noise_sd2 0.32 -> 0.45; stuck_60 -0.43 -> -0.24; missing_30 -0.33 -> -0.13, i.e. 0.13-0.20) are as large as the LSTM-source sensitivity of Dyn-Dur's event-lift (up to 0.20, section 8) and are NOT claimed. "
      "**Regressed**: point-F1 on the long G2 forms (drift 0.11 -> 0.06, offset 0.11 -> 0.06, osc 0.19 -> 0.13), consistent with the fixed thresholds (lvl/slope/var 1.5/1.4/1.5, level boost 2.4) replacing the per-window adaptive ones (a code-level reading, not an ablation).\n")
    A("## 4. NMS (MODIFIED): C29 -> V2 per family (TEST)\n")
    A(db.md_table(fam_table("NMS")) + "\n")
    A(f"Mean over the 14 families: FPR {nms['fpr_untouched'][0]:.3f} -> {nms['fpr_untouched'][1]:.3f}; point recall {nms['point_recall'][0]:.3f} -> {nms['point_recall'][1]:.3f}; point-F1 {nms['point_f1'][0]:.3f} -> {nms['point_f1'][1]:.3f}; "
      f"event-lift {nms['event_lift'][0]:+.3f} -> {nms['event_lift'][1]:+.3f}. Close to C29 in behaviour (same fixed-rate 7%-quantile + radius-10 NMS; the peak source lost the Huber/Conformal terms): FPR and point-F1 within 0.03 except spike_a8 (point-F1 0.49 -> 0.56); event-lift within 0.06 except step_p5 (0.00 -> -0.10); event-F1 within 0.07 except dropout_0 (0.34 -> 0.48).\n")
    A("## 5. Natural false positives and the client-2 knee: C29 -> V2\n")
    A("Flagged rows per 1000 rows on the CLEAN data (all 25 windows x 3 clients):\n")
    A(db.md_table(nt, "{:.1f}") + "\n")
    A("Knee ratio (client 2, flag rate of windows 21-25 over windows 2-20, C29 definition):\n")
    A(db.md_table(kk, "{:.2f}") + "\n")
    A("UNCHANGED methods are identical, as they must be. The Consensus keeps a ratio ~1.0 (0.98 vs 1.18) and has 36% fewer natural flags; Dyn-Dur 1.70 -> 1.02; Quantile keeps its 3.4x increase at the knee (fixed-rate quantiles of a collapsing level).\n")
    A("## 6. Repair: C29 -> V2 per family (TEST; whole-pipeline comparison)\n")
    A(db.md_table(pd.DataFrame(rep_rows).set_index("family")) + "\n")
    A("C29 repair also smoothed unflagged neighbours (changed > masked in 160/160 windows, report 08 section 1); V2 changes only masked rows (0 outside the mask in 3456 variant-windows). Consequences: false-repair rows per window fall from 11-123 to 1-84 and the MAE on untouched rows by "
      "about half (mean 0.091 -> 0.050); RMSE on corrupted rows is unchanged for the long events (cap-limited in both) and for stuck/missing; it **improves** for spike_a3, **regresses** for noise_sd1/sd2 (0.64/0.85 -> 0.92/1.28) and strongly for dropout_0 (2.73 -> 15.96) where the V2 Consensus mask leaves a few zeroed rows unrepaired. "
      "The oracle (truth-mask) repair is slightly worse in V2 on dropout/noise (2.27 -> 2.87, 0.39 -> 0.42), consistent with the removed neighbour smoothing (not isolated by an ablation).\n")
    A("## 7. Summary: what improved, what regressed, what is not comparable\n")
    A("**Improved (V2 vs C29, TEST)**\n")
    A(f"* Fewer false alarms of the combined detectors: Consensus mean FPR on unchanged rows {cons['fpr_untouched'][0]:.3f} -> {cons['fpr_untouched'][1]:.3f}, natural flags {nat29[CONS]:.0f} -> {nat30p[CONS]:.0f} per 1000; Dyn-Dur {nat29['Robust Dyn-Dur']:.1f} -> {nat30p['Robust Dyn-Dur']:.1f} per 1000.")
    A("* Spike point-F1 of Consensus/Dyn-Dur/NMS up (0.12-0.49 -> 0.22-0.56); dropout point-F1 of Consensus 0.32 -> 0.60.")
    A(f"* Repair no longer rewrites unflagged neighbours; native repair of CLEAN windows (same 10 TEST placements as C29's clean-twin rows) changes {ct_c29:.0f} -> {ct_v2:.0f} rows per window (MAE vs clean {mae_c29:.3f} -> {mae_v2:.3f}).")
    A(f"* Dyn-Dur on the client-2 knee: ratio 1.70 -> 1.02 (primary LSTM source; across the 9 V2 LSTM sources {float(ksens.loc['Robust Dyn-Dur', 'ratio_min']):.2f}-{float(ksens.loc['Robust Dyn-Dur', 'ratio_max']):.2f}).\n")
    A("**Regressed**\n")
    A("* Five C29 detectors removed; the only one with a real event-lift on the quiet G2 forms (Huber) has no V2 replacement.")
    A("* Consensus coverage of noise blocks (point recall 0.77 -> 0.35) and the repair that depends on it (noise RMSE +0.28 to +0.43; dropout 2.73 -> 15.96).")
    A("* Dyn-Dur recall on drift/offset/osc (adaptive -> fixed parameters).")
    A("* No V2 method separates stuck/missing/drift/offset/replay/step from natural alarms: by point-recall lift the undetected set is the same as in C29; by event-lift V2 adds drift_p4 (and offset/replay/step/osc/noise lose most of their best-case lift, section 1).\n")
    A("**Not comparable**\n")
    A("* MODIFIED methods under one name (never pair them without the label); REMOVED methods; the notebook's own clean MSE/R2 (the V2 clean mask now also contains Median/MAD and a different Consensus). The lift definition (value minus clean-twin value) is identical in both.")
    A("* C29 replayed all 25 windows sequentially with carried RM/ACI/calibration state; V2 has no carried state (dead), so V2 windows are independent. Same LSTM-source choice, but different network inputs (V2 scale rule), so the LSTM-dependent methods compare pipelines, not detectors.\n")
    A("## 8. Robustness of the V2 numbers to the LSTM source\n")
    rs = sens.groupby("method").agg(ev=("ev_range", "max"), pf=("pf_range", "max"))
    A(f"Over the 9 native V2 runs the largest per-family range of the TEST event-lift is {rs.loc['Robust Dyn-Dur', 'ev']:.2f} (Dyn-Dur), {rs.loc['Isolation Forest', 'ev']:.2f} (IsoForest, seed only), {rs.loc[CONS, 'ev']:.2f} (Consensus); of the point-F1 "
      f"{rs.loc['Robust Dyn-Dur', 'pf']:.3f} / {rs.loc['Isolation Forest', 'pf']:.3f} / {rs.loc[CONS, 'pf']:.3f}. The point-F1 changes discussed above (Consensus up to 0.28, Dyn-Dur on spikes 0.12, FPR 0.134 -> 0.082 for Consensus) exceed this range; event-lift differences of 0.2 or less for Dyn-Dur/IsoForest do not, and are not claimed.\n")
    out = C30 / "reports" / "09_CHANGE29_VS_CHANGE30.md"
    out.write_text("\n".join(L))
    print("wrote", out, len("\n".join(L)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["scenarios", "clean", "assemble", "compare", "figures", "report08", "report09"])
    ap.add_argument("--threads", type=int, default=db._THREADS)
    ap.add_argument("--shard", default=None)
    a = ap.parse_args(argv)
    shard = None
    if a.shard:
        i, n = a.shard.split("/")
        shard = (int(i), int(n))
    REP.mkdir(parents=True, exist_ok=True)
    if a.stage == "scenarios":
        stage_scenarios(db.Engine30(threads=a.threads), shard)
    elif a.stage == "clean":
        stage_clean(db.Engine30(threads=a.threads))
    elif a.stage == "assemble":
        stage_assemble()
    elif a.stage == "compare":
        stage_compare()
    elif a.stage == "figures":
        stage_figures(a.threads)
    elif a.stage == "report08":
        stage_report08()
    elif a.stage == "report09":
        stage_report09()


if __name__ == "__main__":
    main()
