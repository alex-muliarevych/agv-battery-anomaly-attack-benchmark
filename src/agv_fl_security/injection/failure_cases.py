"""Change 29: deterministic replay of the rep-net spikes (client 2 / client 3, local_only) from native checkpoints.

Replays use only stored native artefacts (checkpoints.pt, predictions.npz, repairs/fl_rounds) and the notebook's own
functions.  Counterfactual retraining replays start from the stored checkpoint of the rep net, retrain it on the stored
repaired windows with the notebook's own ``federated_lstm_step`` (seed_offset 5000) and are verified by state hash.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.injection import instrument as ins
from agv_fl_security.injection import native_loader as nl
from agv_fl_security.injection import variants as V

# (case id, mode, seed, client, spike step, step where the preceding scale collapse started)
CASES = [
    ("A", "local_only", 42, 2, 17, 15),
    ("B", "local_only", 2042, 2, 25, 16),
    ("C", "local_only", 1042, 3, 6, 5),
    ("D", "local_only", 42, 3, 6, 5),
    ("E", "local_only", 2042, 3, 9, 8),
]
SEQ = 30


def load_states(run_root, mode, seed):
    import torch
    d = nl.results_dir_for(run_root, mode, seed)
    ck = torch.load(d / "checkpoints.pt", map_location="cpu")
    return ck["states"], pd.read_parquet(d / "checkpoint_index.parquet")


def state_for(states, idx, client, step, net, W=600):
    ws = (step - 1) * W
    h = idx[(idx.client == client) & (idx.win_start == ws) & (idx.net == net)].iloc[0]["hash"]
    return states[h], h


def window_scales(ns, run_root, mode, seed) -> pd.DataFrame:
    """Per (step, client): robust scale of the raw and of the repaired window (the scaling used in training/eval)."""
    d = nl.results_dir_for(run_root, mode, seed)
    p = np.load(d / "predictions.npz")
    rows = []
    for s in range(1, 26):
        for c in (1, 2, 3):
            w, r = p["win"][s - 1, c - 1], p["rep_win"][s - 1, c - 1]
            _, mw, sw = ns._robust_fit_transform(w)
            _, mr, sr = ns._robust_fit_transform(r)
            mad_r = 1.4826 * float(np.median(np.abs(r - np.median(r))))
            rows.append(dict(mode=mode, seed=seed, fl_step=s, client=c, raw_scale=sw, rep_scale=sr, rep_mad=mad_r,
                             rep_share_at_median=float(np.mean(np.abs(r - np.median(r)) < 1e-9)),
                             rep_share_within_1e3=float(np.mean(np.abs(r - np.median(r)) < 1e-3)),
                             raw_share_at_median=float(np.mean(w == np.median(w)))))
    return pd.DataFrame(rows)


def scan_collapse(ns, run_root) -> pd.DataFrame:
    """All native runs: repaired-window scale collapse (rep scale < 1 % of raw scale) with training loss/weights."""
    out = []
    for mode in V.MODES:
        for seed in (42, 1042, 2042):
            d = nl.results_dir_for(run_root, mode, seed)
            sc = window_scales(ns, run_root, mode, seed)
            fr = pd.read_parquet(d / "fl_rounds.parquet")
            pw = pd.read_parquet(d / "per_window.parquet")
            fr_rep = fr[fr["net"] == "rep"][["fl_step", "client", "train_loss", "agg_weight_norm", "pre_clamp_norm",
                                            "post_clamp_norm", "update_l2_vs_global_start", "epochs_run_true"]]
            fr_rep = fr_rep.rename(columns={"train_loss": "rep_train_loss", "agg_weight_norm": "rep_agg_weight",
                                            "pre_clamp_norm": "rep_pre_clamp", "post_clamp_norm": "rep_post_clamp",
                                            "update_l2_vs_global_start": "rep_update_l2", "epochs_run_true": "rep_epochs"})
            fr_raw = fr[fr["net"] == "raw"][["fl_step", "client", "train_loss"]].rename(columns={"train_loss": "raw_train_loss"})
            x = sc.merge(fr_rep, on=["fl_step", "client"]).merge(fr_raw, on=["fl_step", "client"])
            x = x.merge(pw[["fl_step", "client", "raw_net_mse", "rep_net_mse", "repaired_points", "n_changed_not_flagged"]],
                        on=["fl_step", "client"])
            out.append(x)
    df = pd.concat(out, ignore_index=True).sort_values(["mode", "seed", "client", "fl_step"])
    df["collapse"] = df["rep_scale"] < 0.01 * df["raw_scale"].clip(lower=1e-3)
    g = df.groupby(["mode", "seed", "client"])
    df["next_rep_net_mse"] = g["rep_net_mse"].shift(-1)
    df["next_raw_net_mse"] = g["raw_net_mse"].shift(-1)
    df["next_collapse"] = g["collapse"].shift(-1)
    return df


# ------------------------------------------------------------------------------- embedded notebook log parsing
_LINE = re.compile(r"\[(?P<mode>local_only|fedavg|fedprox_inv_loss) \|.*?Крок #(?P<step>\d+) \((?P<ph>[^)]*)\)\] -> (?P<body>.*)")
_CL = re.compile(r"C(?P<c>\d) \(rep=(?P<rep>\d+), ep=(?P<e1>\d+)/(?P<e2>\d+)\): 1-ша\[з аном\., clean_pts=(?P<p1>\d+)\]: "
                 r"MSE=(?P<m1>[0-9.]+), MAE=(?P<a1>[0-9.]+), R²=(?P<r1>[-0-9.na]+) \| 2-га\[відновл\., clean_pts=(?P<p2>\d+)\]: "
                 r"MSE=(?P<m2>[0-9.]+), MAE=(?P<a2>[0-9.]+), R²=(?P<r2>[-0-9.na]+)")


def parse_embedded(path) -> pd.DataFrame:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = _LINE.search(line)
        if not m:
            continue
        for cm in _CL.finditer(m.group("body")):
            rows.append(dict(mode=m.group("mode"), fl_step=int(m.group("step")), client=int(cm.group("c")),
                             emb_repaired_points=int(cm.group("rep")), emb_epochs_raw=int(cm.group("e1")), emb_epochs_rep=int(cm.group("e2")),
                             emb_raw_pts=int(cm.group("p1")), emb_raw_mse=float(cm.group("m1")), emb_rep_pts=int(cm.group("p2")),
                             emb_rep_mse=float(cm.group("m2"))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ replay
def _eval(ns, cfg, model, inp, sd, target, clean_mask, scale_ref=None):
    """(pred, clean-mask MSE, all-valid MSE) for `sd` on `inp` against the RAW `target` (window scaling by default)."""
    pred = V.predict_full(ns, cfg, inp, sd, scale_ref, model)
    idx_all = np.arange(SEQ, len(target))
    idx_cl = np.where(clean_mask & (np.arange(len(target)) >= SEQ))[0]
    if len(idx_cl) == 0:
        idx_cl = idx_all
    return pred, float(np.mean((target[idx_cl] - pred[idx_cl]) ** 2)), float(np.mean((target[idx_all] - pred[idx_all]) ** 2))


def retrain_replay(ns, cfg, run_root, mode, seed, client, k0, spike, windows_from: str = "rep", guard: bool = False,
                   states=None, idx=None, p=None):
    """Retrain the rep net of all 3 clients from the stored checkpoint at step k0 to step `spike` (exclusive).

    windows_from: 'rep' = stored repaired windows (native training data) | 'raw' = raw windows (counterfactual).
    guard: use the guarded robust scaling during this retraining.  Returns the state dict of `client` at step `spike`.
    """
    import torch
    states = states if states is not None else load_states(run_root, mode, seed)[0]
    if idx is None:
        _, idx = load_states(run_root, mode, seed)
    if p is None:
        p = np.load(nl.results_dir_for(run_root, mode, seed) / "predictions.npz")
    model = ns._build_forecast_model(cfg)
    local = [ns._clone_state_dict_cpu(state_for(states, idx, c, k0, "rep")[0]) for c in (1, 2, 3)]
    orig_fit = ns._robust_fit_transform
    if guard:
        ns._robust_fit_transform = V.guarded_robust_fit_transform
    losses = []
    try:
        for s in range(k0, spike):
            key = "rep_win" if windows_from == "rep" else "win"
            wins = [p[key][s - 1, c] for c in range(3)]
            epochs = cfg.warmup_epochs if s == 1 else cfg.oos_epochs
            _, l, ep, _ = ns.federated_lstm_step(global_sd=local[0], client_windows=wins, mode="local_only", cfg=cfg,
                                                 epochs_to_run=epochs, seed_offset=5000, reusable_model=model, local_models_sd=local)
            losses.append((s, [float(x) for x in l], [int(x) for x in ep]))
    finally:
        ns._robust_fit_transform = orig_fit
    return local[client - 1], losses


def replay_case(ns, run_root, case, variants_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    cid, mode, seed, c, step, k0 = case
    cfg = nl.make_config(ns, run_root, mode=mode, seed=seed, results_dir=Path(run_root) / "raw_replication/corrected/_cfg_results")
    d = nl.results_dir_for(run_root, mode, seed)
    states, idx = load_states(run_root, mode, seed)
    p = np.load(d / "predictions.npz")
    s0, c0 = step - 1, c - 1
    win, rep, clean = p["win"][s0, c0], p["rep_win"][s0, c0], p["clean_mask"][s0, c0]
    src, capped = p["src_mask"][s0, c0], p["capped_mask"][s0, c0]
    sd_raw, h_raw = state_for(states, idx, c, step, "raw")
    sd_rep, h_rep = state_for(states, idx, c, step, "rep")
    model = ns._build_forecast_model(cfg)
    pw = pd.read_parquet(d / "per_window.parquet")
    row = pw[(pw.fl_step == step) & (pw.client == c)].iloc[0]
    res: Dict[str, Any] = {"case": cid, "mode": mode, "seed": seed, "client": c, "step": step, "win_start": (step - 1) * 600,
                           "stored_raw_mse": float(row.raw_net_mse), "stored_rep_mse": float(row.rep_net_mse)}
    # (a)-(c): replays with the native checkpoints
    pr_rr, res["replay_raw_on_raw_clean"], res["replay_raw_on_raw_all"] = _eval(ns, cfg, model, win, sd_raw, win, clean)
    pr_pp, res["replay_rep_on_rep_clean"], res["replay_rep_on_rep_all"] = _eval(ns, cfg, model, rep, sd_rep, win, clean)
    pr_pw, res["replay_rep_on_raw_clean"], res["replay_rep_on_raw_all"] = _eval(ns, cfg, model, win, sd_rep, win, clean)
    pr_wp, res["replay_raw_on_rep_clean"], res["replay_raw_on_rep_all"] = _eval(ns, cfg, model, rep, sd_raw, win, clean)
    res["replay_reproduces_stored_rep"] = bool(res["replay_rep_on_rep_clean"] == res["stored_rep_mse"])
    res["replay_reproduces_stored_raw"] = bool(res["replay_raw_on_raw_clean"] == res["stored_raw_mse"])
    # (a2) rep net on the repaired window but with the raw window's scaling (tests the evaluation-scale effect)
    _, res["replay_rep_on_rep_rawscale_clean"], _ = _eval(ns, cfg, model, rep, sd_rep, win, clean, scale_ref=win)
    # persistence on the same rows
    pers = np.r_[win[:1], win[:-1]]
    idx_cl = np.where(clean & (np.arange(600) >= SEQ))[0]
    idx_all = np.arange(SEQ, 600)
    res["persistence_clean"] = float(np.mean((win[idx_cl] - pers[idx_cl]) ** 2))
    res["persistence_all"] = float(np.mean((win[idx_all] - pers[idx_all]) ** 2))
    # (e) error structure of the rep net on the clean rows
    e = pr_pp - win
    ec = e[idx_cl]
    res["n_clean_rows"] = int(len(idx_cl))
    res["clean_err_mean"] = float(ec.mean())
    res["clean_err_std"] = float(ec.std())
    res["clean_offset_share_of_mse"] = float(ec.mean() ** 2 / np.mean(ec ** 2))
    _, _, sc_rep = ns._robust_fit_transform(rep)
    _, _, sc_raw = ns._robust_fit_transform(win)
    head = (pr_pp - np.r_[rep[:1], rep[:-1]])[SEQ:] / sc_rep
    res["head_out_scaled_mean"] = float(head.mean())
    res["head_out_scaled_std"] = float(head.std())
    res["scale_eval_window_raw"] = float(sc_raw)
    res["scale_eval_window_rep"] = float(sc_rep)
    sq = (e ** 2)
    top = idx_cl[np.argsort(-sq[idx_cl])[:10]]
    res["top10_sq_err_share_of_clean_sse"] = float(sq[top].sum() / sq[idx_cl].sum())
    changed = rep != win
    # does the 30-row input window of target row t contain changed / flagged points?
    ch_cum = np.r_[0, np.cumsum(changed)]
    fl_cum = np.r_[0, np.cumsum(capped)]
    contains_changed = np.array([ch_cum[t] - ch_cum[t - SEQ] > 0 for t in range(SEQ, 600)])
    contains_flag = np.array([fl_cum[t] - fl_cum[t - SEQ] > 0 for t in range(SEQ, 600)])
    ec_all = np.zeros(600)
    ec_all[SEQ:] = 1
    sel = np.zeros(600, dtype=bool)
    sel[idx_cl] = True
    cc = np.zeros(600, dtype=bool)
    cc[SEQ:] = contains_changed
    cf = np.zeros(600, dtype=bool)
    cf[SEQ:] = contains_flag
    res["clean_rows_with_changed_in_input"] = int((sel & cc).sum())
    res["clean_rows_with_flag_in_input"] = int((sel & cf).sum())
    res["sse_share_rows_changed_in_input"] = float(sq[sel & cc].sum() / sq[sel].sum())
    res["mse_clean_rows_changed_in_input"] = float(sq[sel & cc].mean()) if (sel & cc).any() else float("nan")
    res["mse_clean_rows_unchanged_in_input"] = float(sq[sel & ~cc].mean()) if (sel & ~cc).any() else float("nan")
    res["n_flagged_capped"] = int(capped.sum())
    res["n_changed"] = int(changed.sum())
    res["n_changed_not_flagged"] = int((changed & ~capped).sum())
    # weights of the rep net at the evaluated step
    res["rep_head_weight_norm"] = float(sd_rep["head.1.weight"].norm())
    res["rep_head_bias"] = float(sd_rep["head.1.bias"].item())
    res["raw_head_weight_norm"] = float(sd_raw["head.1.weight"].norm())
    res["raw_head_bias"] = float(sd_raw["head.1.bias"].item())
    # counterfactual retraining (verified by state hash against the stored checkpoint at the spike step)
    sd_nat, losses_nat = retrain_replay(ns, cfg, run_root, mode, seed, c, k0, step, "rep", False, states, idx, p)
    res["retrain_native_hash_equals_stored"] = bool(ins.sd_hash(sd_nat) == h_rep)
    sd_g, losses_g = retrain_replay(ns, cfg, run_root, mode, seed, c, k0, step, "rep", True, states, idx, p)
    sd_r, losses_r = retrain_replay(ns, cfg, run_root, mode, seed, c, k0, step, "raw", False, states, idx, p)
    for nm, sd in (("retrain_native", sd_nat), ("retrain_guard", sd_g), ("retrain_rawwindows", sd_r)):
        _, res[f"{nm}_on_rep_clean"], res[f"{nm}_on_rep_all"] = _eval(ns, cfg, model, rep, sd, win, clean)
        _, res[f"{nm}_on_raw_clean"], res[f"{nm}_on_raw_all"] = _eval(ns, cfg, model, win, sd, win, clean)
    res["retrain_k0"] = k0
    res["retrain_losses_native"] = str([(s, [f"{x:.3g}" for x in l]) for s, l, _ in losses_nat])
    res["retrain_losses_guard"] = str([(s, [f"{x:.3g}" for x in l]) for s, l, _ in losses_g])
    arrays = {"win": win, "rep_win": rep, "clean_mask": clean, "src_mask": src, "capped_mask": capped,
              "pred_raw_on_raw": pr_rr, "pred_rep_on_rep": pr_pp, "pred_rep_on_raw": pr_pw, "pred_raw_on_rep": pr_wp,
              "pers": pers}
    return {"summary": res, "arrays": arrays}


def history_table(ns, run_root, case, scan: pd.DataFrame) -> pd.DataFrame:
    """Per-step history of the client's rep net: scales, train loss, update norms, head weights, per mode."""
    cid, mode0, seed, c, step, k0 = case
    rows = []
    for mode in V.MODES:
        states, idx = load_states(run_root, mode, seed)
        d = nl.results_dir_for(run_root, mode, seed)
        p = np.load(d / "predictions.npz")
        cfg = nl.make_config(ns, run_root, mode=mode, seed=seed, results_dir=Path(run_root) / "raw_replication/corrected/_cfg_results")
        model = ns._build_forecast_model(cfg)
        x = scan[(scan["mode"] == mode) & (scan.seed == seed) & (scan.client == c)]
        for s in range(1, 26):
            r = x[x.fl_step == s].iloc[0].to_dict()
            for net in ("raw", "rep"):
                sd, _ = state_for(states, idx, c, s, net)
                inp = p["win"][s - 1, c - 1] if net == "raw" else p["rep_win"][s - 1, c - 1]
                pred = V.predict_full(ns, cfg, inp, sd, None, model)
                _, _, sc = ns._robust_fit_transform(inp)
                head = (pred - np.r_[inp[:1], inp[:-1]])[SEQ:] / sc
                r[f"{net}_head_w_norm"] = float(sd["head.1.weight"].norm())
                r[f"{net}_head_out_mean"] = float(head.mean())
                r[f"{net}_head_out_std"] = float(head.std())
            r["case"] = cid
            rows.append(r)
    return pd.DataFrame(rows)


def main(run_root=None):
    import json
    run_root = Path(run_root or nl.DEFAULT_RUN_ROOT)
    out = run_root / "failure_cases" / "client2"
    fig = run_root / "figure_data" / "client2"
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    ns = nl.load_native(run_root=run_root, threads=3)
    scan = scan_collapse(ns, run_root)
    scan.to_csv(out / "collapse_scan_all_native_runs.csv", index=False)
    emb = parse_embedded(run_root / "native_notebook_snapshot" / "cell0_outputs.txt")
    emb.to_csv(out / "embedded_notebook_log_parsed.csv", index=False)
    ours = scan[scan.seed == 42][["mode", "fl_step", "client", "repaired_points", "raw_net_mse", "rep_net_mse", "rep_scale", "raw_scale", "collapse"]]
    cmp = emb.merge(ours, on=["mode", "fl_step", "client"], how="left")
    cmp["repaired_points_diff_ours_minus_emb"] = cmp["repaired_points"] - cmp["emb_repaired_points"]
    cmp["emb_signature_collapse"] = cmp["emb_rep_mse"] < 1e-4
    cmp.to_csv(out / "embedded_vs_ours_seed42.csv", index=False)
    summaries = []
    for case in CASES:
        r = replay_case(ns, run_root, case)
        summaries.append(r["summary"])
        np.savez_compressed(fig / f"case{case[0]}_arrays.npz", **r["arrays"])
        h = history_table(ns, run_root, case, scan)
        h.to_parquet(fig / f"case{case[0]}_history.parquet", index=False)
        h.to_csv(out / f"case{case[0]}_history_all_modes.csv", index=False)
        print("case", case[0], "done", flush=True)
    pd.DataFrame(summaries).to_csv(out / "replay_summary.csv", index=False)
    (out / "replay_summary.json").write_text(json.dumps(summaries, indent=2, default=str))
    return summaries


if __name__ == "__main__":
    main()
