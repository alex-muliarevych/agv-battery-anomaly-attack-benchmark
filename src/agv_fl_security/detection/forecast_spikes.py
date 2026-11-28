"""Change 30 / A2: fate of the Change 29 historical spikes in Final V2, and a fresh search for new spikes.

Classification rules were frozen in ``forecasting/spike_predeclare.md`` before any number of this module was computed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import causal_eval as ce
from agv_fl_security.detection import native_loader as nl

# (case id, mode, seed, client, spike step, step where the C29 scale collapse started)
CASES = [
    ("A", "local_only", 42, 2, 17, 15),
    ("B", "local_only", 2042, 2, 25, 16),
    ("C", "local_only", 1042, 3, 6, 5),
    ("D", "local_only", 42, 3, 6, 5),
    ("E", "local_only", 2042, 3, 9, 8),
]
# predeclared thresholds
SCALE_MIN_LEVEL = 0.1
SCALE_MIN_RATIO = 0.01
LOSS_EXPLOSION = 10.0
MATCH_RATIO = 1.5
SPIKE_RATIO = 3.0
DENSE_SHARE = 0.5
DENSE_TOL = 1e-3
NEW_SPIKE_RATIO = 3.0
NEW_SPIKE_ABS_EXCESS = 0.05


# ---------------------------------------------------------------------------------------------- scale helpers
def robust_stats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    iqr = float(np.percentile(x, 75.0) - np.percentile(x, 25.0)) / 1.349
    sd = float(np.std(x))
    return dict(median=med, mad=mad, iqr1349=iqr, std=sd, std025=0.25 * sd,
                share_at_median=float(np.mean(np.abs(x - med) < 1e-9)),
                share_within_1e3=float(np.mean(np.abs(x - med) < DENSE_TOL)),
                n_unique=int(len(np.unique(x))))


def branch_old(st: Dict[str, float]) -> str:
    return "mad" if st["mad"] > 1e-5 else ("std" if st["std"] > 1e-5 else "one")


def branch_new(st: Dict[str, float]) -> str:
    cand = {"mad": st["mad"], "iqr": st["iqr1349"], "std025": st["std025"]}
    best = max(cand.values())
    if best > 1e-3:
        return max(cand, key=cand.get)
    return "std" if st["std"] > 1e-3 else "one"


class Scalers:
    """Old (C29) and new (V2) notebook scaling functions, called through their loaded namespaces."""

    def __init__(self):
        from agv_fl_security.injection import native_loader as nl29
        self.ns29 = nl29.load_native(threads=3)
        self.ns30 = nl.load_native(threads=3)
        self.cfg30 = nl.make_config(self.ns30, mode="local_only", seed=42)

    def old(self, x) -> Tuple[float, float]:
        _, med, sc = self.ns29._robust_fit_transform(np.asarray(x, dtype=np.float64))
        return float(med), float(sc)

    def new(self, x) -> Tuple[float, float]:
        _, med, sc = self.ns30._robust_fit_transform(np.asarray(x, dtype=np.float64),
                                                     std_ratio_floor=self.cfg30.robust_scale_std_ratio,
                                                     min_floor=self.cfg30.robust_scale_min_floor)
        return float(med), float(sc)


def max_norm_input(x: np.ndarray, med: float, sc: float) -> float:
    return float(np.max(np.abs((np.asarray(x, dtype=np.float64) - med) / sc)))


# ---------------------------------------------------------------------------------------------- per-window records
def _fl_cols(fr: pd.DataFrame, net_name: str, step: int, client: int) -> Dict[str, float]:
    r = fr[(fr["net"] == net_name) & (fr["fl_step"] == step) & (fr["client"] == client)]
    if len(r) == 0:
        return {}
    r = r.iloc[0]
    out = dict(train_loss=float(r["train_loss"]), pre_clamp_norm=float(r["pre_clamp_norm"]),
               post_clamp_norm=float(r["post_clamp_norm"]), agg_weight_norm=float(r["agg_weight_norm"]),
               epochs_true=int(r["epochs_true"]) if "epochs_true" in r else int(r["epochs_run_true"]))
    return out


def window_record(version: str, run: fa.V2Run, step: int, client: int, sc: Scalers, prev_raw: Optional[np.ndarray]) -> Dict:
    """One row of the case history: scales (own and cross), losses, norms, forecast metrics of window ``step``."""
    k, c = step - 1, client - 1
    raw = run.w["raw"][k, c]
    rep = run.w["repaired"][k, c]
    st_raw, st_rep = robust_stats(raw), robust_stats(rep)
    own = sc.new if version == "V2" else sc.old
    other = sc.old if version == "V2" else sc.new
    med_r, scl_r = own(raw)
    med_p, scl_p = own(rep)
    o_med_p, o_scl_p = other(rep)
    row = dict(version=version, mode=run.mode, seed=run.seed, client=client, step=step,
               raw_median=st_raw["median"], raw_mad=st_raw["mad"], raw_iqr=st_raw["iqr1349"], raw_std=st_raw["std"],
               raw_share_at_median=st_raw["share_at_median"], raw_scale=scl_r,
               rep_median=st_rep["median"], rep_mad=st_rep["mad"], rep_iqr=st_rep["iqr1349"], rep_std=st_rep["std"],
               rep_share_at_median=st_rep["share_at_median"], rep_share_within_1e3=st_rep["share_within_1e3"],
               rep_scale=scl_p,
               rep_scale_other_fn=o_scl_p,                      # function-level counterfactual: the OTHER notebook's rule on this repaired window
               raw_branch=(branch_new if version == "V2" else branch_old)(st_raw),
               rep_branch=(branch_new if version == "V2" else branch_old)(st_rep),
               rep_branch_other_fn=(branch_old if version == "V2" else branch_new)(st_rep),
               max_norm_input_rep=max_norm_input(rep, med_p, scl_p), max_norm_input_raw=max_norm_input(raw, med_r, scl_r),
               n_changed=int((rep != raw).sum()))
    fr = run.fr
    n1, n2 = ("net1_raw", "net2_rep") if version == "V2" else ("raw", "rep")
    for tag, nn in (("net1", n1), ("net2", n2)) + ((("net3", "net3_srv"),) if version == "V2" else ()):
        for kk, vv in _fl_cols(fr, nn, step, client).items():
            row[f"{tag}_{kk}"] = vv
    # forecast metrics of window `step` (pre-update weights, native)
    y = raw
    if version == "V2":
        clean = run.w["clean_mask"][k, c]
        sets = fa.row_sets(clean, run.w["transition_mask"][k, c], run.w["voltage"][k, c])
        preds = {"net1": run.z["pred_net1_raw"][k, c], "net2": run.z["pred_net2_rep"][k, c], "net3": run.z["pred_net3_srv"][k, c]}
    else:
        z = dict(np.load(fa.C29_NATIVE / run.mode / f"seed{run.seed}" / "predictions.npz"))
        sets = fa.row_sets(z["clean_mask"][k, c], np.zeros(fa.WLEN, dtype=bool), run.w["voltage"][k, c])
        preds = {"net1": z["pred_raw"][k, c], "net2": z["pred_rep"][k, c]}
    pers = fa.persistence_pred(y)
    row["pers_all_mse"] = fa._mse(pers[fa.ALL_ROWS] - y[fa.ALL_ROWS])
    row["pers_clean_mse"] = fa._mse(pers[sets["clean"]] - y[sets["clean"]])
    row["target_var_all"] = float(np.var(y[fa.ALL_ROWS]))
    row["n_clean"] = int(len(sets["clean"]))
    for n, p in preds.items():
        row[f"{n}_clean_mse"] = fa._mse(p[sets["clean"]] - y[sets["clean"]])
        row[f"{n}_all_mse"] = fa._mse(p[fa.ALL_ROWS] - y[fa.ALL_ROWS])
        row[f"{n}_bias_clean"] = float(np.mean(p[sets["clean"]] - y[sets["clean"]]))
        row[f"{n}_bias_all"] = float(np.mean(p[fa.ALL_ROWS] - y[fa.ALL_ROWS]))
    return row


def case_history(sc: Scalers, cases=CASES, modes_extra: Sequence[str] = ("fedavg", "fedprox_inv_loss")) -> pd.DataFrame:
    """History of every step 1..25 for the case client: C29 and V2, case mode plus the two exchange modes (supplementary)."""
    rows: List[Dict] = []
    cache: Dict[Tuple, Tuple[fa.V2Run, fa.V2Run]] = {}
    for cid, mode, seed, client, k, k0 in cases:
        for m in (mode,) + tuple(modes_extra):
            key = (m, seed)
            if key not in cache:
                cache[key] = (fa.load_c29_run(m, seed), fa.load_v2_run(m, seed))
            r29, r30 = cache[key]
            for version, run in (("C29", r29), ("V2", r30)):
                for s in range(1, fa.NSTEPS + 1):
                    rec = window_record(version, run, s, client, sc, None)
                    rec.update(case=cid, case_mode=mode, case_step=k, case_k0=k0, is_case_mode=(m == mode))
                    rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- classification
def classify_case(hist: pd.DataFrame, cid: str, mode: str, seed: int, client: int, k: int, k0: int,
                  v2_median_oos_net2_all: float) -> Dict:
    v2 = hist[(hist.case == cid) & (hist.version == "V2") & (hist["mode"] == mode)].set_index("step")
    L = list(range(k0, k))
    ws = L + [k]
    P_steps = [s for s in L if v2.loc[s, "rep_share_within_1e3"] > DENSE_SHARE]
    P = len(P_steps) > 0
    nc_fail = [s for s in ws if not (v2.loc[s, "rep_scale"] >= SCALE_MIN_LEVEL and v2.loc[s, "rep_scale"] >= SCALE_MIN_RATIO * v2.loc[s, "raw_scale"])]
    nl_fail = [s for s in L if not (v2.loc[s, "net2_train_loss"] < LOSS_EXPLOSION)]
    NC, NL = len(nc_fail) == 0, len(nl_fail) == 0
    net2_all = float(v2.loc[k, "net2_all_mse"])
    pers_all = float(v2.loc[k, "pers_all_mse"])
    MM = net2_all <= MATCH_RATIO * pers_all
    SP = net2_all > SPIKE_RATIO * v2_median_oos_net2_all
    if not P:
        label = "NOT COMPARABLE"
    elif NC and NL and MM:
        label = "RESOLVED"
    elif (not NC or not NL) and SP:
        label = "STILL PRESENT"
    else:
        label = "PARTIALLY RESOLVED"
    note = ""
    if P and SP and NC and NL:
        note = "different mechanism (spike without old mechanism)"
    return dict(case=cid, mode=mode, seed=seed, client=client, step=k, k0=k0, label=label, P=P, P_steps=str(P_steps),
                NC=NC, NC_fail_steps=str(nc_fail), NL=NL, NL_fail_steps=str(nl_fail), MM=MM, SP=SP,
                v2_net2_all_mse=net2_all, v2_pers_all_mse=pers_all, v2_net2_over_pers=net2_all / pers_all if pers_all > 0 else float("nan"),
                v2_client_median_oos_net2_all_mse=v2_median_oos_net2_all,
                v2_net2_over_client_median=net2_all / v2_median_oos_net2_all if v2_median_oos_net2_all > 0 else float("nan"),
                note=note)


def classify_all(hist: pd.DataFrame, long: pd.DataFrame, cases=CASES) -> pd.DataFrame:
    out = []
    for cid, mode, seed, client, k, k0 in cases:
        d = long[(long["mode"] == mode) & (long.seed == seed) & (long.client == client) & (long.predictor == "net2") & (long.step >= 2)]
        med = float(d["mse_all"].median())
        out.append(classify_case(hist, cid, mode, seed, client, k, k0, med))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- new-spike search
def flag_spikes(long: pd.DataFrame) -> pd.DataFrame:
    """Criteria (i) and (ii) over all runs x clients x OOS windows x networks (predeclared)."""
    d = long[long.step >= 2].copy()
    pers = d[d.predictor == "persist"].set_index(["mode", "seed", "client", "step"])["mse_all"].rename("pers_all")
    nets = d[d.predictor.isin(fa.NETS)].copy()
    nets = nets.join(pers, on=["mode", "seed", "client", "step"])
    med = nets.groupby(["mode", "seed", "client", "predictor"])["mse_all"].transform("median")
    nets["median_oos_all"] = med
    nets["ratio_to_median"] = nets["mse_all"] / nets["median_oos_all"]
    nets["excess_vs_pers"] = nets["mse_all"] - nets["pers_all"]
    nets["crit_i"] = nets["mse_all"] > NEW_SPIKE_RATIO * nets["median_oos_all"]
    nets["crit_ii"] = nets["excess_vs_pers"] > NEW_SPIKE_ABS_EXCESS
    return nets[nets.crit_i | nets.crit_ii].reset_index(drop=True), nets.reset_index(drop=True)



# ---------------------------------------------------------------------------------------------- flagged-window analysis
GAP_ROW_CLIENT2 = 14984          # stream row of client 2 whose predecessor is 213.67 s earlier (window 25, t = 584)
GAP_WINDOW_HALF = 5              # SSE share is measured on rows [gap-5, gap+5]


def _mse_rows(y, p, rows):
    return float(np.mean((p[rows] - y[rows]) ** 2))


def analyse_flagged(flagged: pd.DataFrame, long: pd.DataFrame, win: pd.DataFrame, out_dir, ts_by_client=None) -> pd.DataFrame:
    """For each flagged (run, client, step, net): diagnostics, counterfactual re-predictions, hypothesis flags, per-case npz."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ns = nl.load_native(threads=3)
    cfg = nl.make_config(ns, mode="local_only", seed=42)
    model = ce.build_model(ns, cfg)
    rows: List[Dict] = []
    for (mode, seed), grp in flagged.groupby(["mode", "seed"]):
        run = fa.load_v2_run(mode, seed)
        states = fa.load_states(mode, seed)
        wmeta = win[(win["mode"] == mode) & (win.seed == seed)].set_index(["client", "step"])
        for _, f in grp.iterrows():
            c, k, net = int(f["client"]), int(f["step"]), f["predictor"]
            kk, cc = k - 1, c - 1
            y = run.z["target_raw_window"][kk, cc]
            raw = run.w["raw"][kk, cc]
            rep = run.w["repaired"][kk, cc]
            inp = raw if net == "net1" else rep
            prev_raw = run.w["raw"][kk - 1, cc] if k > 1 else raw
            sd_pre, h_pre = ce.pre_update_state(run, states, net, k, c)
            sd_prev, h_prev = ce.pre_update_state(run, states, net, k - 1, c)
            sd_next, h_next = ce.post_update_state(run, states, net, k, c)
            native = run.z[fa.NET_KEYS[net][0]][kk, cc]
            re_native = ce.retro_predict(ns, cfg, model, sd_pre, inp)
            assert np.array_equal(re_native, native[fa.ALL_ROWS]), "re-prediction does not reproduce the saved native prediction"
            cf = {"native": native[fa.ALL_ROWS]}
            cf["rawwin_scale"] = ce.retro_predict(ns, cfg, model, sd_pre, inp, scale_ref=raw)
            cf["prevwin_scale"] = ce.retro_predict(ns, cfg, model, sd_pre, inp, scale_ref=prev_raw)
            cf["prev_ckpt"] = ce.retro_predict(ns, cfg, model, sd_prev, inp)
            cf["next_ckpt"] = ce.retro_predict(ns, cfg, model, sd_next, inp)
            cf["raw_input"] = ce.retro_predict(ns, cfg, model, sd_pre, raw)
            stream = run.z["target_raw_window"][:, cc, :].reshape(-1)
            g_idx = np.arange(kk * fa.WLEN + fa.SEQ, (kk + 1) * fa.WLEN)
            cf["causal_trailing_rawin"] = ce.causal_predict(ns, cfg, model, sd_pre, stream, g_idx)
            yy = y[fa.ALL_ROWS]
            pers = fa.persistence_pred(y)[fa.ALL_ROWS]
            cf_mse = {name: float(np.mean((p - yy) ** 2)) for name, p in cf.items()}
            cf_bias = {name: float(np.mean(p - yy)) for name, p in cf.items()}
            e = cf["native"] - yy
            se = e ** 2
            m = wmeta.loc[(c, k)]
            # regime diagnostics
            volt = run.w["voltage"][kk, cc]
            floor_rows = (y[fa.ALL_ROWS] <= y.min() + 1e-9)
            t_rows = np.arange(fa.SEQ, fa.WLEN)
            g_rows = kk * fa.WLEN + t_rows
            gap_mask = (g_rows >= GAP_ROW_CLIENT2 - GAP_WINDOW_HALF) & (g_rows <= GAP_ROW_CLIENT2 + GAP_WINDOW_HALF) if c == 2 else np.zeros(len(t_rows), bool)
            ref_mask = (g_rows >= GAP_ROW_CLIENT2 - GAP_WINDOW_HALF - 11) & (g_rows < GAP_ROW_CLIENT2 - GAP_WINDOW_HALF) if c == 2 else np.zeros(len(t_rows), bool)
            train_hist = {}
            for s in range(max(1, k - 3), k):
                train_hist[s] = float(run.pw[(run.pw.fl_step == s) & (run.pw.client == c)][fa.NET_LOSS_COL[net]].iloc[0])
            prev_range = [float(run.w["raw"][s, cc].max() - run.w["raw"][s, cc].min()) for s in range(0, kk)]
            prev_scale = [float(run.pw[(run.pw.fl_step == s + 1) & (run.pw.client == c)]["ev_net1_raw__scale_used"].iloc[0]) for s in range(0, kk)]
            rec = dict(mode=mode, seed=seed, client=c, step=k, net=net, crit_i=bool(f["crit_i"]), crit_ii=bool(f["crit_ii"]),
                       mse_all=float(f["mse_all"]), pers_all=float(f["pers_all"]), median_oos_all=float(f["median_oos_all"]),
                       ratio_to_median=float(f["ratio_to_median"]), excess_vs_pers=float(f["excess_vs_pers"]),
                       win_start=int(m["win_start"]), stream_row_lo=int(kk * fa.WLEN), stream_row_hi=int((kk + 1) * fa.WLEN),
                       ts_start=str(ts_by_client[c][kk * fa.WLEN]) if ts_by_client else "", ts_end=str(ts_by_client[c][(kk + 1) * fa.WLEN - 1]) if ts_by_client else "",
                       max_dt_in_window_s=float(np.max(np.diff(ts_by_client[c][kk * fa.WLEN:(kk + 1) * fa.WLEN].values).astype("timedelta64[ms]").astype(np.float64)) / 1000.0) if ts_by_client else float("nan"),
                       target_min=float(y.min()), target_max=float(y.max()), target_range=float(y.max() - y.min()),
                       prev_windows_max_range=float(max(prev_range)) if prev_range else float("nan"),
                       raw_scale=float(m["raw_scale"]), rep_scale=float(m["rep_scale"]),
                       prev_windows_max_raw_scale=float(max(prev_scale)) if prev_scale else float("nan"),
                       min_voltage=float(volt.min()), frac_rows_voltage_below_38000=float(np.mean(volt < fa.KNEE_MV)),
                       train_loss_hist=str(train_hist), max_train_loss_prev3=float(max(train_hist.values())) if train_hist else float("nan"),
                       bias_all=float(e.mean()), bias_sq_share=float(e.mean() ** 2 / se.mean()),
                       top10_sse_share=float(np.sort(se)[::-1][:10].sum() / se.sum()),
                       sse_share_target_at_floor=float(se[floor_rows].sum() / se.sum()), n_rows_at_floor=int(floor_rows.sum()),
                       sse_share_gap_rows=float(se[gap_mask].sum() / se.sum()) if gap_mask.any() else float("nan"),
                       gap_rows_mse_over_prev11_rows_mse=float(se[gap_mask].mean() / max(se[ref_mask].mean(), 1e-12)) if gap_mask.any() else float("nan"),
                       window_has_gap=bool(gap_mask.any()),
                       trans_share_of_sse=float(se[np.isin(t_rows, np.where(run.w["transition_mask"][kk, cc])[0])].sum() / se.sum()),
                       pers_over_client_median_pers=float(f["pers_all"] / long[(long["mode"] == mode) & (long.seed == seed) & (long.client == c) &
                                                                           (long.predictor == "persist") & (long.step >= 2)]["mse_all"].median()),
                       hash_state_used=h_pre)
            for name in cf:
                rec[f"cf_mse_{name}"] = cf_mse[name]
                rec[f"cf_bias_{name}"] = cf_bias[name]
            # hypothesis flags (explicit rules; thresholds written here, not tuned)
            rec["H_old_scale_collapse"] = bool(rec["rep_scale"] < 0.1 or rec["rep_scale"] < 0.01 * rec["raw_scale"])
            rec["H_loss_explosion_prev3"] = bool(rec["max_train_loss_prev3"] >= LOSS_EXPLOSION)
            rec["H_damaged_weights_cf"] = bool(cf_mse["prev_ckpt"] < 0.5 * cf_mse["native"])
            rec["H_natural_knee_regime"] = bool(c == 2 and rec["frac_rows_voltage_below_38000"] >= 0.5 and rec["pers_over_client_median_pers"] > 1.5)
            rec["H_ood_range_scale"] = bool(rec["target_range"] > rec["prev_windows_max_range"] and rec["raw_scale"] > rec["prev_windows_max_raw_scale"])
            rec["H_const_bias"] = bool(rec["bias_sq_share"] >= 0.5)
            rec["H_tail_rows"] = bool(rec["top10_sse_share"] >= 0.5)
            rec["H_timestamp_gap"] = bool(rec["window_has_gap"] and rec["gap_rows_mse_over_prev11_rows_mse"] > 2.0)
            rec["CF_scale_reduces_mse_30pct"] = bool(min(cf_mse["prevwin_scale"], cf_mse["rawwin_scale"]) < 0.7 * cf_mse["native"])
            rec["CF_next_ckpt_reduces_mse_30pct"] = bool(cf_mse["next_ckpt"] < 0.7 * cf_mse["native"])
            rec["CF_causal_reduces_mse_30pct"] = bool(cf_mse["causal_trailing_rawin"] < 0.7 * cf_mse["native"])
            if rec["H_old_scale_collapse"]:
                prim = "old mechanism: repaired-window scale collapse"
            elif rec["H_loss_explosion_prev3"] and rec["H_damaged_weights_cf"]:
                prim = "damaged weights after training-loss explosion"
            elif rec["H_natural_knee_regime"]:
                prim = "natural regime: client-2 end-of-discharge knee/floor (persistence also elevated)"
            else:
                prim = "unexplained"
            rec["primary_hypothesis"] = prim
            rows.append(rec)
            np.savez_compressed(out_dir / f"{mode}_s{seed}_c{c}_k{k}_{net}.npz", y=y, raw=raw, repaired=rep, voltage=volt,
                                rows=fa.ALL_ROWS, pers=pers, **{f"pred_{n}": p for n, p in cf.items()},
                                transition_mask=run.w["transition_mask"][kk, cc], clean_mask=run.w["clean_mask"][kk, cc],
                                stream_row_lo=kk * fa.WLEN)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- scale exposure scan
def scale_scan(sc: Scalers) -> pd.DataFrame:
    """Both notebook scaling rules on every stored repaired window of C29 (675) and of V2 (675).

    ``collapse`` uses the C29 criterion (repaired scale < 1 % of the raw scale, raw scale clipped at 1e-3).
    """
    rows = []
    for ver in ("C29", "V2"):
        for mode in fa.MODES:
            for seed in fa.SEEDS:
                run = fa.load_c29_run(mode, seed) if ver == "C29" else fa.load_v2_run(mode, seed)
                for s in range(1, fa.NSTEPS + 1):
                    for c in fa.CLIENTS:
                        raw, rep = run.w["raw"][s - 1, c - 1], run.w["repaired"][s - 1, c - 1]
                        rows.append(dict(version=ver, mode=mode, seed=seed, step=s, client=c,
                                         raw_scale_old=sc.old(raw)[1], rep_scale_old=sc.old(rep)[1],
                                         raw_scale_new=sc.new(raw)[1], rep_scale_new=sc.new(rep)[1],
                                         rep_share_within_1e3=float(np.mean(np.abs(rep - np.median(rep)) < DENSE_TOL))))
    d = pd.DataFrame(rows)
    d["collapse_old_fn"] = d["rep_scale_old"] < 0.01 * d["raw_scale_old"].clip(lower=1e-3)
    d["collapse_new_fn"] = d["rep_scale_new"] < 0.01 * d["raw_scale_new"].clip(lower=1e-3)
    d["scale_below_0.1_old_fn"] = d["rep_scale_old"] < SCALE_MIN_LEVEL
    d["scale_below_0.1_new_fn"] = d["rep_scale_new"] < SCALE_MIN_LEVEL
    return d
