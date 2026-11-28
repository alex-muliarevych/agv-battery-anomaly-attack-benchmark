"""Post-run validation of one instrumented run: finiteness, schemas, checkpoint reload (bit-exact re-prediction).

    python -m agv_fl_security.detection.smoke_checks --mode fedavg --seed 42 [--write]
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

from agv_fl_security.detection import native_loader as nl

NET_EVAL = {"net1_raw": ("raw", 0), "net2_rep": ("rep", 1), "net3_srv": ("rep", 2)}


def record_keys_from_source(c30_root: Path) -> list:
    """Keys of the per-window record dict appended in run_streaming_fl_and_detection (parsed with ast)."""
    tree = ast.parse(nl.cell_path(c30_root).read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "run_streaming_fl_and_detection":
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append"
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "lstm_metrics_records"):
                    return [k.value for k in node.args[0].keys]
    raise RuntimeError("record dict not found")


def run_checks(run_dir: Path, c30_root: Path = nl.DEFAULT_C30_ROOT, n_reload: int = 6) -> Dict[str, Any]:
    st = json.loads((run_dir / "status.json").read_text())
    mode, seed = st["mode"], int(st["seed"])
    res: Dict[str, Any] = {"mode": mode, "seed": seed, "status": st["status"]}

    pw = pd.read_parquet(run_dir / "per_window.parquet")
    keys = record_keys_from_source(c30_root)
    res["record_keys_in_source"] = len(keys)
    res["per_window_has_all_record_keys"] = set(keys) <= set(pw.columns)
    res["per_window_n_columns"] = int(pw.shape[1])
    res["per_window_n_rows"] = int(pw.shape[0])
    num = pw.select_dtypes(include=[np.number, "bool"]).astype(float)
    trans_cols = [c for c in num.columns if "transition" in c]
    non_trans = num.drop(columns=trans_cols)
    res["nonfinite_cells_non_transition"] = int((~np.isfinite(non_trans.to_numpy())).sum())
    res["nan_cells_transition_cols"] = int(np.isnan(num[trans_cols].to_numpy()).sum())
    res["inf_cells_transition_cols"] = int(np.isinf(num[trans_cols].to_numpy()).sum())

    pred = np.load(run_dir / "predictions.npz")
    win = np.load(run_dir / "windows.npz")
    res["predictions_keys"] = sorted(pred.files)
    res["predictions_all_finite"] = bool(all(np.isfinite(pred[k]).all() for k in pred.files))
    res["windows_keys"] = sorted(win.files)
    res["windows_all_finite"] = bool(all(np.isfinite(win[k].astype(float)).all() for k in win.files))
    res["predictions_shape"] = list(pred["pred_net1_raw"].shape)
    fl = pd.read_parquet(run_dir / "fl_rounds.parquet")
    fin = fl.drop(columns=[c for c in fl.columns if c.startswith("agg_") and not bool(fl.exchange.any())])
    num_fl = fin.select_dtypes(include=[np.number]).copy()
    if not fl.exchange.all():  # local_only Net1/Net2 have no aggregation weights / norms are fine
        num_fl = num_fl.drop(columns=[c for c in num_fl.columns if c.startswith("agg_")])
    res["fl_rounds_nonfinite_cells"] = int((~np.isfinite(num_fl.to_numpy())).sum())
    res["fl_rounds_n_rows"] = int(len(fl))

    ck = torch.load(run_dir / "checkpoints.pt", weights_only=True)
    states = ck["states"]
    idx = pd.DataFrame(ck["index"])
    res["checkpoint_n_states"] = len(states)
    res["checkpoint_states_all_finite"] = bool(all(torch.isfinite(v).all().item() for sd in states.values() for v in sd.values()))

    # ---- reload each saved state into the notebook's Forecast model and re-predict bit-exactly
    ns = nl.load_native(c30_root, threads=st.get("torch_threads", 3), module_name=f"olena_nb_v2_smoke_{mode}_{seed}")
    try:
        cfg = nl.make_config(ns, c30_root, mode=mode, seed=seed, results_dir=run_dir / "_smoke_tmp")
        model = ns._build_forecast_model(cfg)
        n_steps = pred["pred_net1_raw"].shape[0]
        exchange = mode != "local_only"
        rng = np.random.default_rng(0)  # test sampling only; independent of the notebook
        picks = sorted({(int(s), int(c)) for s, c in zip(rng.integers(1, n_steps + 1, n_reload), rng.integers(1, 4, n_reload))}
                       | {(1, 1), (n_steps, 3)})
        reload_rows = []
        for s, c in picks:
            for net, (which, ev_i) in NET_EVAL.items():
                # state evaluated at step s = state BEFORE the step-s update
                if net == "net3_srv" or exchange:
                    kind, step_q = ("global_before", 1) if s == 1 else ("global_after", s - 1)
                    sel = idx[(idx.kind == kind) & (idx.net == net) & (idx.fl_step == step_q)]
                else:
                    kind, step_q = ("local_before", 1) if s == 1 else ("local_after", s - 1)
                    sel = idx[(idx.kind == kind) & (idx.net == net) & (idx.fl_step == step_q) & (idx.client == c)]
                h = sel.hash.iloc[0]
                sd = {k: v.clone() for k, v in states[h].items()}
                inp = (win["raw"] if which == "raw" else win["repaired"])[s - 1, c - 1].astype(np.float64)
                tgt = win["raw"][s - 1, c - 1].astype(np.float64)
                errs, p, stats = ns.lstm_window_predict_and_metrics(
                    inp, sd, cfg, eval_target=tgt, clean_eval_mask=win["clean_mask"][s - 1, c - 1],
                    transition_mask=win["transition_mask"][s - 1, c - 1] if ev_i < 3 else None, reusable_model=model)
                rec_p = pred[f"pred_{net}"][s - 1, c - 1]
                rec_e = pred[f"abs_err_{net}"][s - 1, c - 1]
                reload_rows.append({"step": s, "client": c, "net": net, "pred_bitwise_equal": bool(np.array_equal(p, rec_p)),
                                    "err_bitwise_equal": bool(np.array_equal(errs, rec_e)),
                                    "max_abs_pred_diff": float(np.max(np.abs(p - rec_p)))})
        rd = pd.DataFrame(reload_rows)
        res["reload_checks"] = int(len(rd))
        res["reload_pred_bitwise_equal"] = int(rd.pred_bitwise_equal.sum())
        res["reload_err_bitwise_equal"] = int(rd.err_bitwise_equal.sum())
        res["reload_max_abs_pred_diff"] = float(rd.max_abs_pred_diff.max())
        res["reload_nets"] = sorted(rd.net.unique())
    finally:
        nl.unload(ns.__name__)
        import shutil
        shutil.rmtree(run_dir / "_smoke_tmp", ignore_errors=True)
    res["ALL_OK"] = bool(
        res["per_window_has_all_record_keys"] and res["nonfinite_cells_non_transition"] == 0 and res["predictions_all_finite"]
        and res["windows_all_finite"] and res["fl_rounds_nonfinite_cells"] == 0 and res["checkpoint_states_all_finite"]
        and res["reload_pred_bitwise_equal"] == res["reload_checks"] and res["reload_err_bitwise_equal"] == res["reload_checks"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default=str(nl.DEFAULT_C30_ROOT))
    ap.add_argument("--write", action="store_true", help="write smoke_checks.json into the run dir")
    a = ap.parse_args(argv)
    c30 = Path(a.run_root)
    rd = nl.results_dir_for(c30, a.mode, a.seed)
    res = run_checks(rd, c30)
    if a.write:
        (rd / "smoke_checks.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
