"""Change 30 / Gate A fix R1: exact measurement of the repair look-ahead exposure of Net2 / Net3 inputs.

``repair_window_hybrid`` (V2 l.1349-1416) builds every repaired sample from right-hand context:

* single-sample segment (seg_len == 1): ``0.5 * (v_l + v_r)``; ``v_r`` = median of the first ``repair_anchor_radius`` (=2) clean
  samples at indices >= end + 1 (the adjacent sample ``end`` is skipped, l.1263-1280);
* short / long segment: linear bridge between ``v_l`` and ``v_r`` (long gaps additionally blend 0.25 x the Net1 pre-update
  prediction, window-scale dependent, not counted here);
* ``_apply_boundary_smoothing`` with ``repair_edge_taper_len = 1`` and seg_len >= 2 REPLACES the first and the last sample of the
  segment by a bridge between ``out[start - 1]`` and ``out[end]`` (so those two samples depend on index ``end`` only, not on the
  anchors).

A forecast row ``t`` (30..599) is **future-exposed** if any repaired sample j of its 30-lag input [t-30, t-1] depends on an index
>= t; it is **target-exposed** if the target index t itself is among the indices used.  ``upper bound`` = the broader definition
of the Gate A reviewer (every sample of a segment depends on max(last anchor, end)).

Effects are measured with the SAME saved Net2 / Net3 weights on repaired versus raw input (``pred_net2_on_raw`` of the native run;
Net3 on raw input from ``forecasting/causal/causal_predictions_*.npz::retro_rawin``).  Nothing is retrained.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import stats_blocks as sb

RADIUS = 2          # cfg.repair_anchor_radius
CAUSAL_DIR = fa.FC_DIR / "causal"


def segment_dependence(mask: np.ndarray, finite: np.ndarray, radius: int = RADIUS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per sample: (dep_exact, dep_upper, uses_target_idx_lo/hi encoded later).

    Returns ``dep_exact[j]`` = largest window index the repaired value of sample j depends on (-1 = no right-hand dependence or
    j not repaired), ``dep_upper[j]`` = reviewer's upper bound (all samples of the segment: max(last anchor, end)), and
    ``used[j]`` = bitmask-free list encoded as an (n, 3) int array of the right-hand indices used (-1 padded).
    """
    n = len(mask)
    dep_ex = np.full(n, -1, dtype=int)
    dep_up = np.full(n, -1, dtype=int)
    used = np.full((n, 3), -1, dtype=int)
    clean = (~mask) & finite
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        s = i
        while i < n and mask[i]:
            i += 1
        e = i
        seg = e - s
        anchors: List[int] = []
        cur = e + 1
        while cur < n and len(anchors) < max(1, radius):
            if clean[cur]:
                anchors.append(cur)
            cur += 1
        a_last = anchors[-1] if anchors else -1
        taper = seg >= 2 and e < n
        up = max(a_last, e if taper else -1)
        dep_up[s:e] = up
        for j in range(s, e):
            edge = seg >= 2 and (j == s or j == e - 1)
            if edge:
                if e < n:
                    dep_ex[j] = e
                    used[j, 0] = e
            else:
                if anchors:
                    dep_ex[j] = a_last
                    used[j, : len(anchors)] = anchors
    return dep_ex, dep_up, used


def row_exposure(raw: np.ndarray, rep: np.ndarray, mask: np.ndarray, lag: int = fa.SEQ) -> Dict[str, np.ndarray]:
    """Boolean arrays over the evaluated rows 30..599 (length 570)."""
    n = len(raw)
    finite = np.isfinite(raw)
    dep_ex, dep_up, used = segment_dependence(mask, finite)
    changed = mask & (rep != raw)
    rows = np.arange(lag, n)
    fut_ex = np.zeros(len(rows), dtype=bool)
    fut_up = np.zeros(len(rows), dtype=bool)
    fut_ch = np.zeros(len(rows), dtype=bool)
    tgt = np.zeros(len(rows), dtype=bool)
    idx_mask = np.flatnonzero(mask)
    for k, t in enumerate(rows):
        js = idx_mask[(idx_mask >= t - lag) & (idx_mask <= t - 1)]
        if len(js) == 0:
            continue
        fut_ex[k] = bool((dep_ex[js] >= t).any())
        fut_up[k] = bool((dep_up[js] >= t).any())
        fut_ch[k] = bool(((dep_ex[js] >= t) & changed[js]).any())
        tgt[k] = bool((used[js] == t).any())
    return {"future_exact": fut_ex, "future_upper": fut_up, "future_exact_changed": fut_ch, "target": tgt}


def _se(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (p - y) ** 2


def build(modes=fa.MODES, seeds=fa.SEEDS) -> Dict[str, pd.DataFrame]:
    exp_rows, eff_acc, win_rows = [], [], []
    for mode in modes:
        for seed in seeds:
            run = fa.load_v2_run(mode, seed)
            rawin = np.load(CAUSAL_DIR / f"causal_predictions_{mode}_seed{seed}.npz")["retro_rawin"]   # (3 nets, 25, 3, 570)
            for step in fa.OOS_STEPS:
                for client in fa.CLIENTS:
                    k, c = step - 1, client - 1
                    y = run.z["target_raw_window"][k, c]
                    raw, rep, mask = run.w["raw"][k, c], run.w["repaired"][k, c], run.w["repair_mask_after_cap"][k, c]
                    ex = row_exposure(raw, rep, mask)
                    sets = fa.row_sets(run.w["clean_mask"][k, c], run.w["transition_mask"][k, c], run.w["voltage"][k, c])
                    rows = fa.ALL_ROWS
                    clean_flag = np.zeros(len(rows), dtype=bool)
                    clean_flag[sets["clean"] - fa.SEQ] = True
                    change = (y[rows] != y[rows - 1])
                    yt = y[rows]
                    preds = {"net1_raw": run.z["pred_net1_raw"][k, c][rows],
                             "net2_rep": run.z["pred_net2_rep"][k, c][rows],
                             "net2_rawin": run.z["pred_net2_on_raw"][k, c][rows],
                             "net3_rep": run.z["pred_net3_srv"][k, c][rows],
                             "net3_rawin": rawin[2, k, c],
                             "persist": fa.persistence_pred(y)[rows]}
                    se = {n: _se(p, yt) for n, p in preds.items()}
                    exp_rows.append(dict(mode=mode, seed=seed, client=client, step=step, n_rows=len(rows), n_clean=int(clean_flag.sum()),
                                         n_exposed=int(ex["future_exact"].sum()), n_exposed_upper=int(ex["future_upper"].sum()),
                                         n_exposed_changed=int(ex["future_exact_changed"].sum()), n_target_exposed=int(ex["target"].sum()),
                                         n_exposed_clean=int((ex["future_exact"] & clean_flag).sum()),
                                         n_exposed_upper_clean=int((ex["future_upper"] & clean_flag).sum()),
                                         n_target_exposed_clean=int((ex["target"] & clean_flag).sum()),
                                         n_exposed_change=int((ex["future_exact"] & change).sum()), n_exposed_nochange=int((ex["future_exact"] & ~change).sum()),
                                         n_change=int(change.sum()), n_repaired=int(mask.sum())))
                    # per-window pooled difference (repaired - raw input) for Net2 / Net3
                    win_rows.append(dict(mode=mode, seed=seed, client=client, window=step,
                                         d_net2=float(se["net2_rep"].mean() - se["net2_rawin"].mean()),
                                         d_net3=float(se["net3_rep"].mean() - se["net3_rawin"].mean())))
                    for ex_name, ex_mask in (("exposed", ex["future_exact"]), ("not_exposed", ~ex["future_exact"])):
                        for ch_name, ch_mask in (("level_change", change), ("no_change", ~change)):
                            m = ex_mask & ch_mask
                            if m.any():
                                eff_acc.append(dict(mode=mode, seed=seed, client=client, step=step, exposure=ex_name, rows=ch_name, n=int(m.sum()),
                                                    **{f"sse_{n}": float(s[m].sum()) for n, s in se.items()}))
    exp = pd.DataFrame(exp_rows)
    eff = pd.DataFrame(eff_acc)
    # aggregate: per mode (pooled over seeds / clients / windows): mean SE over rows of the stratum
    g = eff.groupby(["mode", "exposure", "rows"])
    out = g[["n"] + [c for c in eff.columns if c.startswith("sse_")]].sum().reset_index()
    for c in [c for c in out.columns if c.startswith("sse_")]:
        out["mse_" + c[4:]] = out[c] / out["n"]
    out = out.drop(columns=[c for c in out.columns if c.startswith("sse_")])
    win = pd.DataFrame(win_rows)
    # CI of the pooled all-valid difference (repaired - raw input) with the amended bootstrap
    ci_rows = []
    for mode in modes:
        w = win[win["mode"] == mode]
        for net in ("net2", "net3"):
            r = sb.block_boot_ci(w.rename(columns={f"d_{net}": "D"})[["seed", "client", "window", "D"]], ["D"])["D"]
            ci_rows.append(dict(mode=mode, net=net, diff_rep_minus_rawin=r["est"], lo=r["lo"], hi=r["hi"]))
    return {"exposure_windows": exp, "effect": out, "pooled_diff": pd.DataFrame(ci_rows), "window_diff": win}


def summarise_exposure(exp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, g in exp.groupby("mode"):
        per_seed = g.groupby("seed")[["n_rows", "n_clean", "n_exposed", "n_exposed_upper", "n_exposed_changed", "n_target_exposed",
                                      "n_exposed_clean", "n_exposed_upper_clean", "n_target_exposed_clean", "n_exposed_change",
                                      "n_exposed_nochange", "n_change"]].sum()
        tot = per_seed.sum()
        f = lambda a, b: float(tot[a] / tot[b])
        ps = lambda a, b: (float((per_seed[a] / per_seed[b]).min()), float((per_seed[a] / per_seed[b]).max()))
        rows.append(dict(mode=mode, n_rows=int(tot.n_rows), n_clean_rows=int(tot.n_clean),
                         frac_all_exposed=f("n_exposed", "n_rows"), frac_all_exposed_seed_min=ps("n_exposed", "n_rows")[0], frac_all_exposed_seed_max=ps("n_exposed", "n_rows")[1],
                         frac_all_exposed_upper=f("n_exposed_upper", "n_rows"), frac_all_exposed_changed=f("n_exposed_changed", "n_rows"),
                         frac_all_target_exposed=f("n_target_exposed", "n_rows"),
                         frac_clean_exposed=f("n_exposed_clean", "n_clean"), frac_clean_exposed_upper=f("n_exposed_upper_clean", "n_clean"),
                         frac_clean_target_exposed=f("n_target_exposed_clean", "n_clean"),
                         frac_all_exposed_levelchange_rows=f("n_exposed_change", "n_rows"), frac_all_exposed_nochange_rows=f("n_exposed_nochange", "n_rows"),
                         frac_level_change_rows=f("n_change", "n_rows")))
    return pd.DataFrame(rows)


def run(write: bool = True) -> Dict[str, pd.DataFrame]:
    res = build()
    res["exposure_summary"] = summarise_exposure(res["exposure_windows"])
    if write:
        d = fa.STAT_DIR
        res["exposure_windows"].to_csv(d / "repair_lookahead_exposure_windows.csv", index=False)
        res["exposure_summary"].to_csv(d / "repair_lookahead_exposure_summary.csv", index=False, float_format="%.10g")
        res["effect"].to_csv(d / "repair_lookahead_effect_by_stratum.csv", index=False, float_format="%.10g")
        res["pooled_diff"].to_csv(d / "repair_lookahead_pooled_diff.csv", index=False, float_format="%.10g")
    return res


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 250)
    print(r["exposure_summary"].T)
    print(r["effect"].round(4).to_string())
    print(r["pooled_diff"])
