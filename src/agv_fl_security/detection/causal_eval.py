"""Change 30 / A3: point-causal re-evaluation of the saved pre-update checkpoints of the Final V2 native runs.

Native evaluation = RETRO-WINDOW: the input window of the forecast at t is scaled with the median / robust scale of the WHOLE
600-sample window (which contains y[t] and every later sample), and Net2/Net3 are fed the repaired window (right-anchor repair).

CAUSAL-POINT variant implemented here (same saved weights, nothing retrained):
  for the forecast at global row g (stream index of the 15000 evaluated rows of one client)
    window of statistics = RAW samples stream[max(0, g-600) : g]   (at most the trailing 600 samples, ending at g-1)
    (med, scale)         = V2 ``_robust_fit_transform`` (called through the loaded notebook namespace, cfg floors)
    input                = (stream[g-30 : g] - med) / scale        (RAW samples only)
    prediction           = Forecast(input)[last step] * scale + med
Net2 / Net3 receive RAW input in this variant (no causal repair exists), which is labelled everywhere.  Nothing at index >= g enters
the prediction at g (unit-tested in ``tests/test_olena30_forecast.py``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import native_loader as nl

SEQ = 30
TRAIL = 600


def build_model(ns, cfg):
    """One reusable notebook ``Forecast`` model (weights are loaded per call)."""
    return ns._build_forecast_model(cfg)


def trailing_stats(ns, cfg, stream: np.ndarray, g: int, trail: int = TRAIL) -> Tuple[float, float]:
    """(median, robust scale) of the RAW samples stream[max(0, g-trail):g] using the notebook scaling rule."""
    lo = max(0, g - trail)
    seg = np.asarray(stream[lo:g], dtype=np.float64)
    if len(seg) < SEQ:
        raise ValueError(f"need >= {SEQ} samples before row {g}, got {len(seg)}")
    _, med, sc = ns._robust_fit_transform(seg, std_ratio_floor=cfg.robust_scale_std_ratio, min_floor=cfg.robust_scale_min_floor)
    return float(med), float(sc)


def trailing_stats_table(ns, cfg, stream: np.ndarray, g_idx: Sequence[int], trail: int = TRAIL) -> Tuple[np.ndarray, np.ndarray]:
    meds = np.empty(len(g_idx), dtype=np.float64)
    scs = np.empty(len(g_idx), dtype=np.float64)
    for i, g in enumerate(g_idx):
        meds[i], scs[i] = trailing_stats(ns, cfg, stream, int(g), trail)
    return meds, scs


def _forward(ns, cfg, model, sd, x_scaled: np.ndarray) -> np.ndarray:
    """x_scaled (n, 30) float64 -> scaled forecast (n,) using the notebook's batching / float32 cast."""
    import torch
    model.load_state_dict(sd)
    model.eval()
    xt = torch.tensor(np.asarray(x_scaled, dtype=np.float64), dtype=torch.float32).unsqueeze(-1)
    bs = max(1, int(cfg.batch_eval))
    out = []
    with torch.no_grad():
        for b in range(0, len(xt), bs):
            with ns._amp_context(cfg):
                out.append(model(xt[b:b + bs].to(ns.DEVICE)).float().cpu().numpy().ravel())
    return ns._sanitize_1d(np.concatenate(out)) if out else np.zeros(0)


def causal_predict(ns, cfg, model, sd, stream: np.ndarray, g_idx: Sequence[int],
                   meds: Optional[np.ndarray] = None, scs: Optional[np.ndarray] = None) -> np.ndarray:
    """CAUSAL-POINT prediction of stream[g] for every g in g_idx from samples < g only."""
    g_idx = [int(g) for g in g_idx]
    if meds is None or scs is None:
        meds, scs = trailing_stats_table(ns, cfg, stream, g_idx)
    X = np.stack([(np.asarray(stream[g - SEQ:g], dtype=np.float64) - m) / s for g, m, s in zip(g_idx, meds, scs)])
    return _forward(ns, cfg, model, sd, X) * scs + meds


def retro_predict(ns, cfg, model, sd, win_input: np.ndarray, scale_ref: Optional[np.ndarray] = None) -> np.ndarray:
    """RETRO-WINDOW prediction of rows 30..599 of one window (same arithmetic as ``lstm_window_predict_and_metrics``).

    ``scale_ref`` (default: the input window itself) is the array whose median / scale normalise the input AND
    de-normalise the output - used for the scale counterfactuals.  Returns the 570 predictions for rows 30..599.
    """
    arr = np.asarray(win_input, dtype=np.float64)
    ref = arr if scale_ref is None else np.asarray(scale_ref, dtype=np.float64)
    _, med, sc = ns._robust_fit_transform(ref, std_ratio_floor=cfg.robust_scale_std_ratio, min_floor=cfg.robust_scale_min_floor)
    scaled = (arr - med) / sc
    x_win, _ = ns._build_seq_tensors(scaled, seq_len=SEQ)
    import torch
    model.load_state_dict(sd)
    model.eval()
    bs = max(1, int(cfg.batch_eval))
    out = []
    with torch.no_grad():
        for b in range(0, len(x_win), bs):
            with ns._amp_context(cfg):
                out.append(model(x_win[b:b + bs].to(ns.DEVICE)).float().cpu().numpy().ravel())
    return ns._sanitize_1d(np.concatenate(out)) * sc + med


def pre_update_state(run, states: Dict, net: str, step: int, client: int):
    """The saved state the native run used to evaluate (net, step, client): hash recorded in per_window."""
    col = {"net1": "hash_state_net1_raw", "net2": "hash_state_net2_rep", "net3": "hash_state_net3_srv"}[net]
    row = run.pw[(run.pw.fl_step == step) & (run.pw.client == client)].iloc[0]
    return states[row[col]], row[col]


def post_update_state(run, states: Dict, net: str, step: int, client: int):
    """State after the update of ``step`` = the pre-update state of step+1 (``final_after_last_update`` for the last step)."""
    if step < 25:
        return pre_update_state(run, states, net, step + 1, client)
    key = {"net1": "net1_raw", "net2": "net2_rep", "net3": "net3_srv"}[net]
    ci = run.ci
    sub = ci[(ci.net == key) & (ci.kind == "final_after_last_update") & (ci.client == client)]
    if len(sub) == 0:
        sub = ci[(ci.net == key) & (ci.kind == "global_after") & (ci.fl_step == step)]
    h = sub.iloc[0]["hash"]
    return states[h], h


# ------------------------------------------------------------------------------------------------ run-level evaluation
CAUSAL_DIR = fa.FC_DIR / "causal"


def client_trailing_stats(ns, cfg, stream: np.ndarray, cache: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(med, scale) of the trailing 600 RAW samples for every forecast row g = 600..len-1 (rows < 600 belong to the warm-up window)."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return z["med"], z["scale"]
    g_idx = np.arange(fa.WLEN, len(stream))
    med, sc = trailing_stats_table(ns, cfg, stream, g_idx)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, med=med, scale=sc, g=g_idx)
    return med, sc


def evaluate_run(ns, cfg, model, mode: str, seed: int, stats_by_client: Dict[int, Tuple[np.ndarray, np.ndarray]],
                 out_dir: Path = CAUSAL_DIR) -> pd.DataFrame:
    """RETRO-native, RETRO with RAW input, and CAUSAL-POINT (raw input, trailing scale) for Net1/Net2/Net3 of one run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"causal_predictions_{mode}_seed{seed}.npz"
    run = fa.load_v2_run(mode, seed)
    states = fa.load_states(mode, seed)
    rows: List[Dict] = []
    rawin = np.full((3, fa.NSTEPS, 3, fa.WLEN - fa.SEQ), np.nan)
    caus = np.full((3, fa.NSTEPS, 3, fa.WLEN - fa.SEQ), np.nan)
    for client in fa.CLIENTS:
        cc = client - 1
        stream = run.z["target_raw_window"][:, cc, :].reshape(-1)
        med_all, sc_all = stats_by_client[client]
        for step in fa.OOS_STEPS:
            kk = step - 1
            y = run.z["target_raw_window"][kk, cc]
            sets = fa.row_sets(run.w["clean_mask"][kk, cc], run.w["transition_mask"][kk, cc], run.w["voltage"][kk, cc])
            g_idx = np.arange(kk * fa.WLEN + fa.SEQ, (kk + 1) * fa.WLEN)
            lo = kk * fa.WLEN + fa.SEQ - fa.WLEN
            meds, scs = med_all[lo:lo + len(g_idx)], sc_all[lo:lo + len(g_idx)]
            for ni, net in enumerate(fa.NETS):
                sd, _ = pre_update_state(run, states, net, step, client)
                native = run.z[fa.NET_KEYS[net][0]][kk, cc]
                variants = {"retro_native": native}
                p_raw = np.full(fa.WLEN, np.nan)
                p_raw[fa.SEQ:] = retro_predict(ns, cfg, model, sd, run.w["raw"][kk, cc])
                variants["retro_rawin"] = p_raw
                p_c = np.full(fa.WLEN, np.nan)
                p_c[fa.SEQ:] = causal_predict(ns, cfg, model, sd, stream, g_idx, meds, scs)
                variants["causal"] = p_c
                rawin[ni, kk, cc] = p_raw[fa.SEQ:]
                caus[ni, kk, cc] = p_c[fa.SEQ:]
                for vname, p in variants.items():
                    m = fa.pred_metrics(y, np.nan_to_num(p, nan=0.0) if np.isnan(p[:fa.SEQ]).any() else p, sets)
                    rows.append(dict(mode=mode, seed=seed, client=client, step=step, net=net, variant=vname, **m))
    np.savez_compressed(npz_path, nets=np.array(fa.NETS), retro_rawin=rawin, causal=caus)
    return pd.DataFrame(rows)


def causal_to_long(cells: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Reshape to the ``long`` layout (predictor = '<net>_<variant>') so the common paired bootstrap can be reused; adds persistence."""
    d = cells.copy()
    d["predictor"] = d["net"] + "_" + d["variant"].str.replace("retro_native", "retro").str.replace("retro_rawin", "rawin")
    d = d.drop(columns=["net", "variant"])
    pers = long[(long.predictor == "persist") & (long.step >= 2)]
    return pd.concat([d, pers], ignore_index=True)


def retro_vs_causal_table(cl: pd.DataFrame, metrics: Sequence[str] = ("mse_all", "mse_plateau", "mse_trans", "bias_all")) -> pd.DataFrame:
    """Per scope and net: mean MSE of each variant with CI, paired difference to persistence, and CAUSAL minus RETRO."""
    rows = []
    for mode, c in fa.SCOPES:
        cl_c = fa._scope_clients(c)
        for metric in metrics:
            for net in fa.NETS:
                for var in ("retro", "rawin", "causal"):
                    r = fa.paired_vs_reference(cl, f"{net}_{var}", "persist", metric, mode, cl_c)
                    rows.append(dict(mode=mode, client=str(c), net=net, variant=var, metric=metric, contrast="vs_persist", **r))
                for var, ref in (("causal", "retro"), ("causal", "rawin"), ("rawin", "retro")):
                    r = fa.paired_vs_reference(cl, f"{net}_{var}", f"{net}_{ref}", metric, mode, cl_c)
                    rows.append(dict(mode=mode, client=str(c), net=net, variant=var, metric=metric, contrast=f"vs_{ref}", **r))
    return pd.DataFrame(rows)


def decompose_run(ns, cfg, model, mode: str, seed: int, stats_by_client: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Exploratory: which half of the CAUSAL change hurts?  RAW input, saved pre-update weights, four reference choices:
    (win, win)=RETRO-rawin, (win med, trail scale), (trail med, win scale), (trail, trail)=CAUSAL."""
    run = fa.load_v2_run(mode, seed)
    states = fa.load_states(mode, seed)
    rows = []
    for client in fa.CLIENTS:
        cc = client - 1
        stream = run.z["target_raw_window"][:, cc, :].reshape(-1)
        med_all, sc_all = stats_by_client[client]
        for step in fa.OOS_STEPS:
            kk = step - 1
            y = run.z["target_raw_window"][kk, cc]
            raw = run.w["raw"][kk, cc]
            _, wmed, wsc = ns._robust_fit_transform(raw, std_ratio_floor=cfg.robust_scale_std_ratio, min_floor=cfg.robust_scale_min_floor)
            g_idx = np.arange(kk * fa.WLEN + fa.SEQ, (kk + 1) * fa.WLEN)
            lo = kk * fa.WLEN + fa.SEQ - fa.WLEN
            tm, ts = med_all[lo:lo + len(g_idx)], sc_all[lo:lo + len(g_idx)]
            wm, ws = np.full(len(g_idx), wmed), np.full(len(g_idx), wsc)
            for net in fa.NETS:
                sd, _ = pre_update_state(run, states, net, step, client)
                for name, (m_, s_) in {"win_win": (wm, ws), "winmed_trailscale": (wm, ts), "trailmed_winscale": (tm, ws), "trail_trail": (tm, ts)}.items():
                    p = causal_predict(ns, cfg, model, sd, stream, g_idx, m_, s_)
                    e = p - y[fa.ALL_ROWS]
                    rows.append(dict(mode=mode, seed=seed, client=client, step=step, net=net, reference=name,
                                     mse_all=float(np.mean(e * e)), bias_all=float(np.mean(e)),
                                     mean_trail_scale_over_win_scale=float(np.mean(ts) / wsc)))
    return pd.DataFrame(rows)
