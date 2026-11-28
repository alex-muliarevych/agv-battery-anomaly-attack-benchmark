"""Change 30 / Gate A fix R7: fedprox_inv_loss x dropout_0, window 5 - counterfactual 'the detector had flagged row 368'.

The native loop (V2 l.2612-2674) calls  ``repair_window_hybrid(wins[c], consensus_score > 0, cfg, lstm_pred_series=pre_pred_c,
severity_scores=consensus_score)``.  Here the same call is repeated on the saved window of the attacked run with row ``local_row`` ADDED
to the Consensus mask (severity of the added row = the smallest positive severity of the window, irrelevant because the 20 % cap does
not bind: 97 of 600 samples).  The stored pre-update Net2 / Net3 states of that window then predict on the new repaired window; the
window MSE is against the CLEAN target on rows 30..599.  A sanity gate asserts that the unmodified call reproduces the stored repaired
window bit-for-bit.  Nothing is retrained.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from agv_fl_security.detection import fl_impact_stats as fis
from agv_fl_security.detection import native_loader as nl


def run(rows=(("fedprox_inv_loss", 42, 5, 368), ("fedprox_inv_loss", 1042, 5, 368)), c30: Path | None = None, write: bool = True) -> pd.DataFrame:
    import torch
    ar = fis._paths()
    c30 = Path(c30 or ar.C30)
    cs = fis.clean_signals(c30)
    ns = nl.load_native(c30_root=c30, threads=1, module_name="olena_nb_v2_rr")
    out: List[dict] = []
    try:
        with tempfile.TemporaryDirectory() as td:
            for mode, seed, step, row in rows:
                d = ar.job_dir("fl", "dropout_0", mode, seed, c30)
                cfg = nl.make_config(ns, c30, mode=mode, seed=int(seed), results_dir=Path(td) / "r", run_control_validation=False)
                si, lo = step - 1, (step - 1) * fis.WIN
                w = np.load(d / "windows.npz")
                z = np.load(d / "predictions.npz")
                score = np.load(d / "per_method" / fis.CONS_FILE)["score"][si, 0]
                win = w["raw"][si, 0]
                pre_pred = z["pre_pred_net1_raw"][si, 0]
                mask = score > 0.0
                rep0, n0 = ns.repair_window_hybrid(win, mask, cfg, lstm_pred_series=pre_pred, severity_scores=score)
                if not np.array_equal(rep0, w["repaired"][si, 0]):
                    raise AssertionError(f"re-repair does not reproduce the stored repaired window: {mode} seed {seed} step {step}")
                mask2 = mask.copy()
                mask2[row] = True
                sev2 = score.copy()
                sev2[row] = float(score[mask].min())
                rep1, n1 = ns.repair_window_hybrid(win, mask2, cfg, lstm_pred_series=pre_pred, severity_scores=sev2)
                clean = cs[0][lo:lo + fis.WIN]
                ck = torch.load(d / "checkpoints.pt", map_location="cpu", weights_only=False)["states"]
                pw = pd.read_parquet(d / "per_window.parquet")
                pw = pw[(pw.fl_step == step) & (pw.client == 1)].iloc[0]
                rec = {"mode": mode, "seed": int(seed), "fl_step": step, "added_row": row, "n_mask_native": int(n0), "n_mask_with_row": int(n1),
                       "repaired_row_values_native": ",".join(f"{v:.2f}" for v in rep0[row - 1:row + 3]),
                       "repaired_row_values_with_row": ",".join(f"{v:.2f}" for v in rep1[row - 1:row + 3]),
                       "n_samples_changed_by_the_added_flag": int((rep0 != rep1).sum())}
                for net, col in (("net2", "hash_state_net2_rep"), ("net3", "hash_state_net3_srv")):
                    sd = ck[pw[col]]
                    for tag, win_in in (("native_as_run", rep0), ("native_repair_with_row_flagged", rep1)):
                        _, _, stt = ns.lstm_window_predict_and_metrics(win_in, sd, cfg, eval_target=clean)
                        rec[f"{net}_{tag}_mse_vs_clean"] = float(stt["all_valid_mse"])
                out.append(rec)
    finally:
        nl.unload(ns.__name__)
    df = pd.DataFrame(out)
    # comparison: fedavg window-5 Net2 / Net3 window MSE (same seed) and the clean-run value of the fedprox run
    wins = pd.read_csv(c30 / "sensor_attacks" / "diag_fedprox_dropout_windows.csv")
    cmp_rows = []
    for r in df.itertuples():
        fa_ = wins[(wins["mode"] == "fedavg") & (wins.seed == r.seed) & (wins.fl_step == r.fl_step)].iloc[0]
        fp = wins[(wins["mode"] == "fedprox_inv_loss") & (wins.seed == r.seed) & (wins.fl_step == r.fl_step)].iloc[0]
        cmp_rows.append({"fedavg_net2_mse_window5": float(fa_.mse_net2), "fedavg_net3_mse_window5": float(fa_.mse_net3),
                         "fedprox_clean_run_net2_mse_window5": float(fp.mse_net2_clean_run), "fedprox_clean_run_net3_mse_window5": float(fp.mse_net3_clean_run)})
    df = pd.concat([df, pd.DataFrame(cmp_rows)], axis=1)
    if write:
        df.to_csv(c30 / "sensor_attacks" / "diag_fedprox_dropout_rerepair.csv", index=False, float_format="%.10g")
    return df


def sse_decomposition(c30: Path | None = None, write: bool = True) -> pd.DataFrame:
    """Gate A fix R6: split of the native-repair SSE on the corrupted rows of the TEST dropout_0 placements (report 08 section 2).

    missed rows (effective rows >= 30 the Consensus did not flag, so they keep their corrupted value 0: error = clean^2, exact) versus
    the remainder (flagged rows whose bridge starts from an adjacent missed zero, and residual error of correctly flagged windows).
    """
    from agv_fl_security.injection import synthetic as syn
    ar = fis._paths()
    c30 = Path(c30 or ar.C30)
    c29 = ar.C29
    rp = pd.read_csv(c30 / "repair" / "test_repair_perwindow.csv")
    rp = rp[(rp.key == "dropout_0") & (rp.variant == "native")]
    rows = []
    for sid in ("dropout_0__test__c1", "dropout_0__test__c3"):
        ov = syn.load_overlay(c29, sid)
        z = np.load(c30 / "detection" / "per_window" / f"{sid}.npz")
        wins = [int(w) for w in z["windows"]]
        ci = [str(m) for m in z["methods"]].index("Local-Vol Corridor Consensus")
        for k, w in enumerate(wins):
            r = rp[(rp.scenario_id == sid) & (rp.window == w)].iloc[0]
            lo = (w - 1) * fis.WIN
            eff = np.asarray(ov["mask_effective"][lo:lo + fis.WIN], dtype=bool).copy()
            eff[:fis.SEQ] = False
            miss = eff & ~(z["score"][k, ci] > 0)
            e2 = float(((ov["target"][lo:lo + fis.WIN] - ov["clean_target"][lo:lo + fis.WIN]) ** 2)[miss].sum())
            rows.append({"scenario_id": sid, "window": w, "n_eff_ge30": int(eff.sum()), "missed_rows": int(miss.sum()), "missed_sse_exact": e2,
                         "sse_on_corrupted_native": float(r.sse_on_corrupted), "sse_on_untouched_native": float(r.sse_on_untouched)})
    df = pd.DataFrame(rows)
    df["window_has_miss"] = df.missed_rows > 0
    if write:
        df.to_csv(c30 / "repair" / "dropout_native_sse_decomposition.csv", index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(run().T)
    d = sse_decomposition()
    tot = d.sse_on_corrupted_native.sum()
    print(d)
    print("missed rows share", d.missed_sse_exact.sum() / tot, "| flagged rows of windows with a miss", (d[d.window_has_miss].sse_on_corrupted_native.sum() - d.missed_sse_exact.sum()) / tot,
          "| windows without a miss", d[~d.window_has_miss].sse_on_corrupted_native.sum() / tot)
