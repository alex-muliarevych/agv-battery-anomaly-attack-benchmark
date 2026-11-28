"""Model-exchange audit for the instrumented V2 runs (Change 30, deliverable 6).

For every run / step / network (Net1 raw, Net2 repaired, Net3 server FedAvg) this verifies, from the
recorded hashes, norms and the post-clamp client states stored in ``checkpoints.pt``:

 (a) exchange nets: every client LOADED exactly the current global state (hash equality, from the inputs AND from
     the clamp base actually used); local_only Net1/Net2: every client loaded its OWN previous local state.
 (b) the aggregated global equals the float64 recomputation sum(w_k * state_k) / (sum(w) + 1e-12) from the
     recorded post-clamp client states (max abs diff) (+ the aggregator received exactly the post-clamp states).
 (c) the next step's loaded state equals this step's aggregated output (exchange) / own post-clamp state (local).
 (d) no client's post-training state is reused for another client (distinct hashes; not equal to any loaded state).
 (e) update L2 norm pre/post clamp; how often the clamp binds.
 (f) TRUE epochs run (torch.randperm counts) vs REPORTED epochs (returned list; epoch-sync clips it).
 (g) Net3 equivalence: ns.federated_lstm_step(mode="fedavg", seed_offset=9000) from the recorded Net3 state before
     the step on the step's repaired windows vs the recorded canonical_server_fedavg_step output.
 Also: are Net3's inputs (repaired windows) / metrics / states different across the three outer modes?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from agv_fl_security.detection import native_loader as nl

NETS = ("net1_raw", "net2_rep", "net3_srv")
AUDIT_VERSION = 1


def _load_run(run_dir: Path):
    fl = pd.read_parquet(run_dir / "fl_rounds.parquet")
    ck = torch.load(run_dir / "checkpoints.pt", weights_only=True)
    return fl, ck["states"], pd.DataFrame(ck["index"])


def _max_abs_diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    return max(float((a[k].double() - b[k].double()).abs().max().item()) for k in a)


def _bitwise_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def f64_weighted_average(items: List[Tuple[Dict[str, torch.Tensor], float]], eps: float = 1e-12) -> Dict[str, torch.Tensor]:
    """float64 recomputation of the notebook's _state_dict_weighted_avg: sum(w*state)/(sum(w)+eps)."""
    tot = sum(w for _, w in items) + eps
    return {k: sum(float(w) * sd[k].double() for sd, w in items) / tot for k in items[0][0]}


def audit_run(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    st = json.loads((run_dir / "status.json").read_text())
    mode, seed = st["mode"], int(st["seed"])
    fl, states, _ = _load_run(run_dir)
    steps = sorted(fl.fl_step.unique())
    srows, crows = [], []
    clamp_eps = 1e-12
    for net in NETS:
        exchange = bool(fl[fl.net == net].exchange.iloc[0])
        prev_clamp: Optional[List[str]] = None
        prev_after: Optional[str] = None
        prev_local_after: Optional[List[str]] = None
        for s in steps:
            d = fl[(fl.net == net) & (fl.fl_step == s)].sort_values("client")
            ncl = len(d)
            loaded_exp = d.loaded_hash_expected.tolist()
            loaded_clamp = d.loaded_hash_clamp_base.tolist()
            post_train = d.post_train_hash.tolist()
            post_clamp = d.post_clamp_hash.tolist()
            g_before = d.global_hash_before.iloc[0]
            g_after = d.global_hash_after.iloc[0]
            row = {"mode": mode, "seed": seed, "fl_step": int(s), "net": net, "exchange": exchange, "n_clients": ncl,
                   "epochs_to_run": int(d.epochs_to_run.iloc[0])}
            # (a) loaded state
            row["a_loaded_input_equals_clamp_base"] = bool(loaded_exp == loaded_clamp)
            if exchange:
                row["a_loaded_equals_expected"] = bool(all(h == g_before for h in loaded_exp) and all(h == g_before for h in loaded_clamp))
            else:
                if prev_local_after is None:
                    own_prev = all(h == loaded_exp[0] for h in loaded_exp)  # step 1: shared initial state
                else:
                    own_prev = bool(loaded_exp == prev_local_after)
                row["a_loaded_equals_expected"] = bool(own_prev and loaded_exp == loaded_clamp)
            # (b) aggregation recomputation
            row["b_agg_inputs_equal_postclamp"] = bool(d.agg_in_hash.tolist() == post_clamp) if exchange else float("nan")
            if exchange:
                items = [(states[h], float(w)) for h, w in zip(post_clamp, d.agg_weight_raw)]
                ref = f64_weighted_average(items)
                out = states[g_after]
                row["b_agg_max_abs_diff_f64"] = _max_abs_diff(out, ref)
                ref_exact = f64_weighted_average(items, eps=0.0)
                row["b_agg_max_abs_diff_f64_exact_norm"] = _max_abs_diff(out, ref_exact)
                row["b_weights_norm_sum"] = float(d.agg_weight_norm.sum())
                row["b_global_changed"] = bool(g_after != g_before)
            else:
                row["b_agg_max_abs_diff_f64"] = float("nan")
                row["b_agg_max_abs_diff_f64_exact_norm"] = float("nan")
                row["b_weights_norm_sum"] = float("nan")
                row["b_global_changed"] = bool(g_after != g_before)  # local_only: global must stay untouched
            # (c) continuity with the previous step
            if prev_after is not None or prev_local_after is not None:
                if exchange:
                    row["c_loaded_equals_prev_output"] = bool(all(h == prev_after for h in loaded_exp))
                else:
                    row["c_loaded_equals_prev_output"] = bool(loaded_exp == prev_local_after)
            else:
                row["c_loaded_equals_prev_output"] = float("nan")  # step 1: initial state
            # (d) no reuse of client states
            row["d_n_unique_post_train"] = len(set(post_train))
            row["d_n_unique_post_clamp"] = len(set(post_clamp))
            row["d_no_state_reuse"] = bool(len(set(post_clamp)) == ncl and len(set(post_train)) == ncl
                                           and not (set(post_clamp) & set(loaded_exp))
                                           and (not exchange or g_after not in set(post_clamp)))
            # (e) norms
            pre = d.pre_clamp_norm.to_numpy(dtype=float)
            post = d.post_clamp_norm.to_numpy(dtype=float)
            maxn = d.clamp_max_norm.to_numpy(dtype=float)
            row.update({"e_pre_norm_min": float(pre.min()), "e_pre_norm_mean": float(pre.mean()), "e_pre_norm_max": float(pre.max()),
                        "e_post_norm_max": float(post.max()), "e_clamp_max_norm": float(maxn[0]),
                        "e_n_clamped": int(d.clamp_applied.astype(bool).sum()),
                        "e_post_le_max_norm": bool((post <= maxn + 1e-5).all())})
            # (f) epochs
            et, er = d.epochs_true.to_numpy(), d.epochs_reported.to_numpy()
            row.update({"f_true_epochs": ";".join(map(str, et)), "f_reported_epochs": ";".join(map(str, er)),
                        "f_n_clients_true_ne_reported": int((et != er).sum()), "f_sum_true": int(et.sum()),
                        "f_sum_reported": int(er.sum()), "weights_raw": ";".join(f"{w:.6g}" for w in d.agg_weight_raw),
                        "train_losses": ";".join(f"{x:.6g}" for x in d.train_loss),
                        "torch_seeds": ";".join(map(str, d.torch_seed_set))})
            srows.append(row)
            for r in d.itertuples():
                crows.append({"mode": mode, "seed": seed, "fl_step": int(s), "net": net, "client": int(r.client),
                              "loaded_hash": r.loaded_hash_expected[:12], "loaded_hash_clamp_base": r.loaded_hash_clamp_base[:12],
                              "post_train_hash": r.post_train_hash[:12], "post_clamp_hash": r.post_clamp_hash[:12],
                              "pre_clamp_norm": r.pre_clamp_norm, "post_clamp_norm": r.post_clamp_norm,
                              "clamp_applied": bool(r.clamp_applied), "epochs_true": int(r.epochs_true),
                              "epochs_reported": int(r.epochs_reported), "train_loss": r.train_loss,
                              "torch_seed_set": int(r.torch_seed_set), "agg_weight_raw": r.agg_weight_raw,
                              "agg_weight_norm": r.agg_weight_norm})
            prev_after = g_after if exchange else None
            prev_local_after = None if exchange else post_clamp
    return pd.DataFrame(srows), pd.DataFrame(crows)


def net3_equivalence(run_dir: Path, c30_root: Path, steps: Optional[List[int]] = None,
                     cfg_overrides: Optional[dict] = None) -> pd.DataFrame:
    """(g) federated_lstm_step(mode='fedavg', seed_offset=9000) vs the recorded canonical Net3 step."""
    st = json.loads((run_dir / "status.json").read_text())
    mode, seed = st["mode"], int(st["seed"])
    fl, states, idx = _load_run(run_dir)
    win = np.load(run_dir / "windows.npz")
    rep = win["repaired"]  # [step, client, point]
    ns = nl.load_native(c30_root, threads=st.get("torch_threads", 3), module_name=f"olena_nb_v2_eq_{mode}_{seed}")
    cfg = nl.make_config(ns, c30_root, mode=mode, seed=seed, results_dir=run_dir / "_equiv_tmp", **(cfg_overrides or {}))
    n_steps = rep.shape[0]
    steps = list(range(1, n_steps + 1)) if steps is None else [s for s in steps if 1 <= s <= n_steps]
    n3 = fl[fl.net == "net3_srv"]
    out_rows = []
    try:
        for s in steps:
            d = n3[n3.fl_step == s].sort_values("client")
            before = d.global_hash_before.iloc[0]
            after = d.global_hash_after.iloc[0]
            rep_wins = [rep[s - 1, c].astype(np.float64) for c in range(rep.shape[1])]
            ep = cfg.warmup_epochs if s == 1 else cfg.oos_epochs
            prepared = ns._prepare_cached_windows(rep_wins, cfg)
            model = ns._build_forecast_model(cfg)
            new_sd, losses, eps_rep, exch = ns.federated_lstm_step(
                global_sd={k: v.clone() for k, v in states[before].items()}, client_windows=rep_wins, mode="fedavg",
                cfg=cfg, epochs_to_run=ep, seed_offset=9000, reusable_model=model, prepared_tensors=prepared)
            rec = states[after]
            out_rows.append({
                "mode": mode, "seed": seed, "fl_step": s, "epochs_to_run": ep,
                "state_bitwise_equal": _bitwise_equal(new_sd, rec), "state_max_abs_diff": _max_abs_diff(new_sd, rec),
                "losses_equal": bool(np.array_equal(np.asarray(losses), d.train_loss.to_numpy())),
                "max_abs_loss_diff": float(np.max(np.abs(np.asarray(losses) - d.train_loss.to_numpy()))),
                "epochs_fed_reported": ";".join(map(str, eps_rep)),
                "epochs_canonical_reported": ";".join(map(str, d.epochs_reported)),
                "epochs_canonical_true": ";".join(map(str, d.epochs_true)),
                "epochs_equal_reported": bool(list(eps_rep) == d.epochs_reported.tolist()),
                "exchanged_flag": bool(exch),
            })
    finally:
        nl.unload(ns.__name__)
        tmp = run_dir / "_equiv_tmp"
        if tmp.exists():
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(out_rows)


def net3_cross_mode(c30_root: Path, seeds=nl.SEEDS, modes=nl.MODES) -> pd.DataFrame:
    """Are Net3 inputs (repaired windows) / Net3 metrics / Net3 states different across the outer modes?"""
    rows = []
    for seed in seeds:
        runs = {}
        for m in modes:
            rd = nl.results_dir_for(c30_root, m, seed)
            if (rd / "status.json").exists() and json.loads((rd / "status.json").read_text()).get("status") == "COMPLETE":
                runs[m] = rd
        for i, ma in enumerate(runs):
            for mb in list(runs)[i + 1:]:
                wa, wb = np.load(runs[ma] / "windows.npz"), np.load(runs[mb] / "windows.npz")
                pa, pb = pd.read_parquet(runs[ma] / "per_window.parquet"), pd.read_parquet(runs[mb] / "per_window.parquet")
                fa, fb = pd.read_parquet(runs[ma] / "fl_rounds.parquet"), pd.read_parquet(runs[mb] / "fl_rounds.parquet")
                ga = fa[(fa.net == "net3_srv") & (fa.client == 1)].set_index("fl_step").global_hash_after
                gb = fb[(fb.net == "net3_srv") & (fb.client == 1)].set_index("fl_step").global_hash_after
                ra, rb = wa["repaired"], wb["repaired"]
                n_s = min(ra.shape[0], rb.shape[0])
                diff_pts = (ra[:n_s] != rb[:n_s]).sum(axis=2)  # [step, client]
                m = pa.merge(pb, on=["fl_step", "client"], suffixes=("_a", "_b"))
                dm = (m["fedavg_net3_mse_a"] - m["fedavg_net3_mse_b"]).abs()
                oos = m[m["is_prequential_oos_a"]]
                first_diff_step = next((s + 1 for s in range(n_s) if diff_pts[s].sum() > 0), None)
                rows.append({
                    "seed": seed, "mode_a": ma, "mode_b": mb, "n_client_steps": int(diff_pts.size),
                    "n_client_steps_rep_windows_differ": int((diff_pts > 0).sum()),
                    "total_points_differ": int(diff_pts.sum()), "total_points": int(ra[:n_s].size),
                    "first_step_with_differing_rep_windows": first_diff_step,
                    "n_steps_net3_state_equal": int(sum(ga.get(s) == gb.get(s) for s in range(1, n_s + 1))),
                    "n_steps": n_s,
                    "net3_mse_max_abs_diff": float(dm.max()), "net3_mse_mean_abs_diff": float(dm.mean()),
                    "net3_mse_n_records_differ": int((dm > 0).sum()),
                    "net3_oos_mean_mse_a": float(oos["fedavg_net3_mse_a"].mean()),
                    "net3_oos_mean_mse_b": float(oos["fedavg_net3_mse_b"].mean()),
                    "net3_all_valid_mean_a": float(oos["fedavg_net3_all_valid_mse_a"].mean()),
                    "net3_all_valid_mean_b": float(oos["fedavg_net3_all_valid_mse_b"].mean()),
                })
    return pd.DataFrame(rows)


def summarize(steps_df: pd.DataFrame, equiv_df: pd.DataFrame, cross_df: pd.DataFrame) -> dict:
    out: dict = {"audit_version": AUDIT_VERSION, "per_mode_net": {}}
    for (mode, net), g in steps_df.groupby(["mode", "net"]):
        ex = bool(g.exchange.iloc[0])
        cs = g["c_loaded_equals_prev_output"].dropna()
        cl = g[["e_n_clamped", "n_clients"]]
        out["per_mode_net"][f"{mode}/{net}"] = {
            "n_runs": int(g[["seed"]].nunique().iloc[0]), "n_run_steps": int(len(g)), "exchange": ex,
            "a_loaded_ok": f"{int(g.a_loaded_equals_expected.sum())}/{len(g)}",
            "a_input_equals_clamp_base": f"{int(g.a_loaded_input_equals_clamp_base.sum())}/{len(g)}",
            "b_max_abs_diff_f64": None if not ex else float(g.b_agg_max_abs_diff_f64.max()),
            "b_max_abs_diff_f64_exact_norm": None if not ex else float(g.b_agg_max_abs_diff_f64_exact_norm.max()),
            "b_agg_inputs_ok": None if not ex else f"{int(g.b_agg_inputs_equal_postclamp.astype(bool).sum())}/{len(g)}",
            "b_global_changed_steps": f"{int(g.b_global_changed.sum())}/{len(g)}",
            "c_continuity_ok": f"{int(cs.astype(bool).sum())}/{len(cs)}",
            "d_no_reuse_ok": f"{int(g.d_no_state_reuse.sum())}/{len(g)}",
            "e_clamp_max_norm": float(g.e_clamp_max_norm.iloc[0]),
            "e_clamp_binding_client_steps": f"{int(cl.e_n_clamped.sum())}/{int(cl.n_clients.sum())}",
            "e_clamp_binding_frac": float(cl.e_n_clamped.sum() / cl.n_clients.sum()),
            "e_pre_norm_mean": float(g.e_pre_norm_mean.mean()), "e_pre_norm_max": float(g.e_pre_norm_max.max()),
            "e_post_norm_max": float(g.e_post_norm_max.max()), "e_post_le_max_norm_all": bool(g.e_post_le_max_norm.all()),
            "f_client_steps_true_ne_reported": f"{int(g.f_n_clients_true_ne_reported.sum())}/{int(g.n_clients.sum())}",
            "f_mean_true_epochs": float(g.f_sum_true.sum() / g.n_clients.sum()),
            "f_mean_reported_epochs": float(g.f_sum_reported.sum() / g.n_clients.sum()),
        }
    if len(equiv_df):
        out["net3_equivalence"] = {
            "n_run_steps_tested": int(len(equiv_df)), "n_bitwise_equal": int(equiv_df.state_bitwise_equal.sum()),
            "max_state_abs_diff": float(equiv_df.state_max_abs_diff.max()),
            "n_losses_equal": int(equiv_df.losses_equal.sum()), "n_reported_epochs_equal": int(equiv_df.epochs_equal_reported.sum()),
            "runs": sorted(set(zip(equiv_df["mode"], equiv_df["seed"]))) and
                    [f"{m}/seed{s}" for m, s in sorted(set(zip(equiv_df['mode'], equiv_df['seed'])))],
        }
    if len(cross_df):
        out["net3_cross_mode"] = cross_df.to_dict("records")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(nl.DEFAULT_C30_ROOT))
    ap.add_argument("--only", nargs="*", default=None, help="restrict to mode:seed pairs, e.g. fedavg:42")
    ap.add_argument("--equiv-steps", default="3", help="'all', or N = first N steps (every run); fedavg:42 always uses all "
                    "steps when --equiv-fedavg42-all is given")
    ap.add_argument("--equiv-fedavg42-all", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    c30 = Path(a.run_root)
    out_dir = Path(a.out_dir) if a.out_dir else c30 / "native_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    want = None if a.only is None else {tuple(x.split(":")) for x in a.only}
    srows, crows, eq = [], [], []
    for mode in nl.MODES:
        for seed in nl.SEEDS:
            if want is not None and (mode, str(seed)) not in want:
                continue
            rd = nl.results_dir_for(c30, mode, seed)
            if not (rd / "status.json").exists() or json.loads((rd / "status.json").read_text()).get("status") != "COMPLETE":
                print(f"[audit] skip {mode} seed{seed}: not COMPLETE")
                continue
            s_df, c_df = audit_run(rd)
            srows.append(s_df)
            crows.append(c_df)
            if a.equiv_steps == "all" or (a.equiv_fedavg42_all and mode == "fedavg" and seed == 42):
                steps = None
            else:
                steps = list(range(1, int(a.equiv_steps) + 1))
            eq.append(net3_equivalence(rd, c30, steps))
            print(f"[audit] {mode} seed{seed}: {len(s_df)} step-net rows; equiv steps {len(eq[-1])}")
    steps_df = pd.concat(srows, ignore_index=True)
    steps_df.to_csv(out_dir / "model_exchange_audit.csv", index=False)
    pd.concat(crows, ignore_index=True).to_csv(out_dir / "model_exchange_audit_clients.csv", index=False)
    equiv_df = pd.concat(eq, ignore_index=True) if eq else pd.DataFrame()
    equiv_df.to_csv(out_dir / "net3_equivalence.csv", index=False)
    cross_df = net3_cross_mode(c30)
    cross_df.to_csv(out_dir / "net3_cross_mode.csv", index=False)
    summ = summarize(steps_df, equiv_df, cross_df)
    (out_dir / "exchange_audit_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "net3_cross_mode"}, indent=2, default=str))


if __name__ == "__main__":
    main()
