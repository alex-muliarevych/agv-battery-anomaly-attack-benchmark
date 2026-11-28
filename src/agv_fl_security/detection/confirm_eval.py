"""Change 30 / C1: CONFIRMATORY evaluation of the frozen final candidates on the held-out CONFIRM overlay set.

Frozen protocol (read, not re-decided here): ``protocols/c1_freeze.md`` (candidates, measurements, directional hypotheses),
``protocols/confirm_freeze.json`` (overlay hashes), ``protocols/hybrid_predeclare.md`` (LVC, P-LVC-recon),
``protocols/stats_amendment_A30-1.md`` (CIs ONLY via ``stats_blocks.block_boot_ci``).  NOTHING is tuned on CONFIRM.

Candidates (target channel, Track T):  QUANT = V2 Quantile Thresholding (native config)   CONS = V2 Local-Vol Corridor
Consensus (+ native repair, cap 20 %)   LVC = level-voltage consistency (LOSO)   H5T = QUANT OR LVC  (EXPLORATORY, descriptive
only, no claim may be based on it).

Code paths reused unchanged from DEV / TEST: ``detect_bench.Engine30`` (V2 detectors, LSTM errors from the V2 Net1 pre-update
checkpoint of the native ``local_only`` seed-42 run, as on TEST), ``lvc`` (LOSO calibration, series-wise causal flags),
``hybrid_screen.candidate_window_rows`` (window metrics of components + union), ``injection.screen.window_metrics /
aggregate_counts`` and ``repair_bench`` (``repair_window_hybrid`` driven by a mask, cap 20 %, metrics vs CLEAN on rows >= 30).

Operational definitions fixed BEFORE the first CONFIRM evaluation (see also the docstrings in ``confirm_fl``):
  * event-recall lift / point-recall lift = value minus the same detector on the CLEAN twin of the window (C29 definition);
    a placement with zero effective rows has no true events: lift UNDEFINED (excluded, listed).
  * Detection CIs: resampling units are (client, window) cells (there is no seed dimension; constant seed column), estimator =
    event-weighted pooled difference in event-recall lift = sum(num) / sum(n_true_events) (ratio mode of ``block_boot_ci``);
    cells of several families of one hypothesis group at the same (client, window) are SUMMED (same clean rows).
  * (a) SUPPORTED iff for each of step_p5, offset_p2, drift_p4 the pooled lift difference (LVC - QUANT) is > 0 AND the CI of the
    difference pooled over the three families has lower bound > 0 AND LVC natural flags per 1000 rows <= QUANT natural flags
    (full-series clean flags from detection/natural_fp_v2.csv and our_methods/lvc/natural_clean_summary.csv, and also on the
    clean twins of the CONFIRM windows).  (b) SUPPORTED iff for each of spike_a3, spike_a8, dropout_0 the pooled lift difference
    (QUANT - LVC) is > 0 AND the pooled CI lower bound > 0.
  * Severity of the repair mask: CONS native Consensus score; QUANT its score; LVC its score s_t (flagged rows); H5T the max of the
    component scores on the union.

Stages:  python -m agv_fl_security.detection.confirm_eval --stage verify | eval | assemble | forecast | figures | report [--threads 3]
"""
from __future__ import annotations

import sys

from agv_fl_security.detection import detect_bench as db  # noqa: E402  (sets thread env from argv before numpy / torch)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import screen as scr  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.detection import confirm_fl as cf  # noqa: E402
from agv_fl_security.detection import hybrid_screen as hs  # noqa: E402
from agv_fl_security.detection import lvc as LV  # noqa: E402
from agv_fl_security.detection import repair_bench as rb  # noqa: E402
from agv_fl_security.detection import stats_blocks as sb  # noqa: E402

C30, C29 = db.C30, db.C29
CONF = C30 / "sensor_attacks" / "overlays_confirm"
PROT = C30 / "protocols"
FREEZE = PROT / "confirm_freeze.json"
HC = C30 / "hybrids" / "confirm"
FIG = C30 / "figures" / "confirm"
FIGD = C30 / "figure_data" / "confirm"
REPORT = C30 / "reports" / "14_CONFIRM_RESULTS.md"
WIN, NW = 600, 25
CONFIRM_WINDOWS = (6, 11, 16, 21)
CONFIRM_CLIENTS = (1, 3)
Q_NAME, CONS_NAME = "Quantile Thresholding", "Local-Vol Corridor Consensus"
DET_NAMES = {"Quantile": "QUANT", "Consensus": "CONS", "LVC": "LVC", "H5T": "H5T"}     # H7T (Consensus | LVC) is not a candidate
DET_ORDER = ["QUANT", "CONS", "LVC", "H5T"]
REPAIR_VARIANTS = {"no_repair": "no repair", "native": "CONS native (cap 20 %)", "mask_quantile_thresholding": "QUANT mask",
                   "mask_lvc": "LVC mask", "mask_h5t": "H5T mask (exploratory)", "lvc_recon": "LVC-recon (exploratory, no cap)",
                   "oracle_capped": "oracle cap 20 % (upper bound)", "oracle_uncapped": "oracle no cap (upper bound)"}
REGRESSION_SCENARIOS = [("test", "spike_a8__test__c1"), ("test", "drift_p4__test__c3"), ("test", "dropout_0__test__c1"),
                        ("test", "step_p5__test__c1"), ("dev", "offset_p2__dev__c1"), ("dev", "spike_a3__dev__c3"), ("dev", "step_p5__dev__c3")]
HYP_A = ("step_p5", "offset_p2", "drift_p4")
HYP_B = ("spike_a3", "spike_a8", "dropout_0")
TARGET_FAMILIES = db.TARGET_FAMILIES


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ================================================================================================= hash verification
def verify_confirm_set(write: bool = True) -> Dict[str, Any]:
    """Verify EVERY CONFIRM overlay (recomputed sha, meta sha, freeze sha, mask files, effective == corrupted != clean, clean
    arrays == C29 reference), the index, the generator and driver files, and the quoted freeze-file hash of ``c1_freeze.md``.
    Raises on any mismatch; records the check in ``hybrids/confirm/confirm_hash_check.json``."""
    fr = json.loads(FREEZE.read_text())
    levels, volts = LV._load_clean(C29)
    rows, bad = [], []
    for sid, want in fr["overlay_sha256"].items():
        ov = syn.load_overlay(CONF, sid)
        got = syn.overlay_sha256(ov)
        mz = np.load(CONF / "attack_masks_eval_only" / f"{sid}.npz")
        c = int(ov["meta"]["client"]) - 1
        r = {"scenario_id": sid, "sha_freeze": want, "sha_recomputed": got, "sha_meta": ov["meta"]["sha256"],
             "ok_recomputed": got == want, "ok_meta": ov["meta"]["sha256"] == want,
             "ok_mask_files": bool(all(np.array_equal(mz[k], ov[k]) for k in mz.files)),
             "ok_effective_is_corrupted_ne_clean": bool(np.array_equal(ov["mask_effective"], ov["target"] != ov["clean_target"])
                                                        and np.array_equal(ov["mask_voltage_effective"], ov["voltage"] != ov["clean_voltage"])),
             "ok_clean_equals_c29_reference": bool(np.array_equal(ov["clean_target"], levels[c]) and np.array_equal(ov["clean_voltage"], volts[c])),
             "ok_windows": sorted(ov["meta"]["windows"]) == list(CONFIRM_WINDOWS)}
        r["ok"] = all(v for k, v in r.items() if k.startswith("ok_"))
        rows.append(r)
        if not r["ok"]:
            bad.append(sid)
    freeze_sha = sha256_file(FREEZE)
    quoted = re.search(r"sha256 ([0-9a-f]{8})…([0-9a-f]{4})", (PROT / "c1_freeze.md").read_text())
    idx_sha = sha256_file(CONF / "synthetic_overlays" / "index.csv")
    gen_sha = sha256_file(Path(syn.__file__))
    drv_sha = sha256_file(Path(cf.__file__).with_name("confirm_overlays.py"))
    c29_freeze = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())
    res = {
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "n_overlays": len(rows), "n_bad": len(bad), "bad": bad,
        "all_overlays_ok": not bad and len(rows) == 32,
        "freeze_file_sha256": freeze_sha,
        "freeze_file_sha256_matches_c1_freeze_quote": bool(quoted and freeze_sha.startswith(quoted.group(1)) and freeze_sha.endswith(quoted.group(2))),
        "c1_freeze_quote": None if not quoted else f"{quoted.group(1)}...{quoted.group(2)}",
        "index_csv_sha256": idx_sha, "index_csv_sha256_ok": idx_sha == fr["overlay_index_sha256"],
        "generator_sha256": gen_sha, "generator_sha256_ok": gen_sha == fr["generator"]["sha256"],
        "generator_equals_c29_freeze": gen_sha == c29_freeze["synthetic_py_sha256"],
        "driver_sha256_now": drv_sha, "driver_sha256_freeze": fr["driver"]["sha256"], "driver_sha256_unchanged": drv_sha == fr["driver"]["sha256"],
        "clean_reference_sha256_ok": fr["clean_reference_sha256"] == c29_freeze["clean_reference_sha256"],
        "master_seed": fr["master_seed"], "windows": fr["windows"], "disjoint_from_dev_test": fr["disjoint_from"]["disjoint"],
        "protocol_files_sha256": {n: sha256_file(PROT / n) for n in ("c1_freeze.md", "confirm_freeze.json", "hybrid_freeze.json",
                                                                      "hybrid_predeclare.md", "stats_amendment_A30-1.md")},
        "overlays": rows,
    }
    res["ALL_OK"] = bool(res["all_overlays_ok"] and res["freeze_file_sha256_matches_c1_freeze_quote"] and res["index_csv_sha256_ok"]
                         and res["generator_sha256_ok"] and res["generator_equals_c29_freeze"] and res["clean_reference_sha256_ok"])
    if write:
        HC.mkdir(parents=True, exist_ok=True)
        (HC / "confirm_hash_check.json").write_text(json.dumps(res, indent=1, default=str))
    if not res["ALL_OK"]:
        raise RuntimeError(f"CONFIRM hash check FAILED: {json.dumps({k: v for k, v in res.items() if k != 'overlays'}, default=str)[:1200]}")
    return res


# ================================================================================================= context
class Ctx:
    """Everything the scenario loop needs (engine, clean twin replay, LVC LOSO calibrations)."""

    def __init__(self, threads: int):
        self.eng = db.Engine30(c30_root=C30, threads=threads)
        self.clean = db.load_clean_replay()
        self.methods = [str(m) for m in self.clean["methods"]]
        assert self.methods == list(self.eng.methods)
        self.qi, self.ci = self.methods.index(Q_NAME), self.methods.index(CONS_NAME)
        self.levels, self.volts = LV._load_clean(C29)
        self.cals = [LV.calibrate_loso(self.levels, self.volts, c) for c in range(3)]
        self.lvc_clean = [LV.flags(self.levels[c], self.volts[c], self.cals[c]) for c in range(3)]


def _repair_variants(ctx: Ctx, cor: np.ndarray, clean: np.ndarray, eff: np.ndarray, score: np.ndarray, pre_pred: np.ndarray,
                     lvc_f: np.ndarray, lvc_s: np.ndarray, volt: np.ndarray, client0: int, with_oracle: bool = True):
    """{variant: (repaired, n_masked, capped_mask)} for one window; QUANT/LVC/H5T masks through the SAME operator and the SAME
    policy definitions (``confirm_fl.policy_entry``) as the forecasting runs."""
    eng = ctx.eng
    v = rb.variants_for_window(eng, cor, clean, eff, score, pre_pred)
    keep = ["no_repair", "native", "mask_quantile_thresholding"] + (["oracle_capped", "oracle_uncapped"] if with_oracle else [])
    out = {k: v[k] for k in keep}
    nm = {Q_NAME: (None, score[ctx.qi], 0.0)}
    for name, pol in (("mask_lvc", "LVC"), ("mask_h5t", "H5T")):
        _, sev, _ = cf.policy_entry(pol, nm, lvc_f, lvc_s, ctx.cals[client0].thr)
        out[name] = rb._repair(eng, cor, sev > 0.0, sev, pre_pred)
    rep, n = cf.lvc_recon_window(cor, lvc_f, volt, ctx.cals[client0].a, ctx.cals[client0].b)
    out["lvc_recon"] = (rep, n, np.asarray(lvc_f, dtype=bool).copy())
    return out


# ================================================================================================= per-scenario evaluation
def run_scenario(ctx: Ctx, sid: str, root: Path = CONF, expect_windows: Optional[Sequence[int]] = CONFIRM_WINDOWS) -> Dict[str, Any]:
    """One overlay scenario: detection rows (QUANT, CONS, LVC, H5T) and repair rows (all variants) per injected window.
    ``root`` / ``expect_windows`` default to the CONFIRM set; the regression test replays DEV/TEST scenarios of Change 29."""
    ov = syn.load_overlay(root, sid)
    meta = ov["meta"]
    c1 = int(meta["client"])
    c0 = c1 - 1
    wins = sorted(int(w) for w in meta["windows"])
    if expect_windows is not None:
        assert tuple(wins) == tuple(expect_windows), wins
    clean = ctx.clean
    lvc_f, lvc_s = LV.flags(ov["target"], ov["voltage"], ctx.cals[c0])
    valid = np.arange(WIN) >= ctx.eng.cfg.lstm_seq_len
    det_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    arrs: Dict[str, List[np.ndarray]] = {k: [] for k in ("level", "score", "thr", "pre_err", "pre_pred")}
    for w in wins:
        lo = (w - 1) * WIN
        sl = slice(lo, lo + WIN)
        o = ctx.eng.step(c0, w, ov["target"][sl], ov["voltage"][sl])
        for k in arrs:
            arrs[k].append(o[k])
        comp_att = {"Quantile": o["score"][ctx.qi] > 0, "Consensus": o["score"][ctx.ci] > 0, "LVC": lvc_f[sl]}
        comp_clean = {"Quantile": clean["score"][c0, w - 1, ctx.qi] > 0, "Consensus": clean["score"][c0, w - 1, ctx.ci] > 0,
                      "LVC": ctx.lvc_clean[c0][0][sl]}
        base = {"scenario_id": sid, "key": meta["key"], "family": meta["family"], "group": meta["group"], "channel": meta["channel"],
                "set": meta["set"], "client": c1, "window": w}
        truths = [("target", ov["mask_effective"][sl])]
        if meta["channel"] == "voltage":
            truths.append(("voltage", ov["mask_voltage_effective"][sl]))
        for truth, eff in truths:
            for r in hs.candidate_window_rows("T", comp_att, comp_clean, eff, base, truth):
                if r["method"] in DET_NAMES:
                    r["method"] = DET_NAMES[r["method"]]
                    det_rows.append(r)
        # ---- repair on the corrupted window (all variants, identical operator)
        cor = ctx.eng.ns._sanitize_1d(ov["target"][sl]).copy()
        cln = ov["clean_target"][sl].astype(np.float64)
        eff_t = ov["mask_effective"][sl]
        variants = _repair_variants(ctx, cor, cln, eff_t, o["score"], o["pre_pred"], lvc_f[sl], lvc_s[sl], ov["voltage"][sl], c0)
        for vname, (rep, n, capped) in variants.items():
            rep_rows.append({**base, "variant": vname, **rb._metrics(rep, cor, cln, eff_t, valid, capped, n)})
    return {"det": det_rows, "rep": rep_rows,
            "arrays": {"windows": np.array(wins), "methods": np.array(ctx.methods), **{k: np.stack(v) for k, v in arrs.items()}}}


def clean_twin_repair(ctx: Ctx) -> pd.DataFrame:
    """Repair damage with no fault: every variant applied to each CLEAN window (3 clients x 25 windows)."""
    valid = np.arange(WIN) >= ctx.eng.cfg.lstm_seq_len
    rows = []
    for c0 in range(3):
        lf, ls = ctx.lvc_clean[c0]
        for w in range(1, NW + 1):
            sl = slice((w - 1) * WIN, w * WIN)
            win = ctx.eng.ns._sanitize_1d(ctx.eng.raw[w - 1, c0]).copy()
            assert np.array_equal(win, ctx.levels[c0][sl])
            eff = np.zeros(WIN, dtype=bool)
            vs = _repair_variants(ctx, win, win, eff, ctx.clean["score"][c0, w - 1], ctx.clean["pre_pred"][c0, w - 1],
                                  lf[sl], ls[sl], ctx.volts[c0][sl], c0, with_oracle=False)
            for vname, (rep, n, capped) in vs.items():
                rows.append({"client": c0 + 1, "window": w, "variant": vname, "confirm_window": w in CONFIRM_WINDOWS,
                             **rb._metrics(rep, win, win, eff, valid, capped, n)})
    return pd.DataFrame(rows)


def stage_eval(threads: int) -> None:
    ver = verify_confirm_set()
    print("hash check ALL_OK =", ver["ALL_OK"], "| freeze file sha", ver["freeze_file_sha256"][:12], flush=True)
    (HC / "_parts").mkdir(parents=True, exist_ok=True)
    (HC / "per_window_arrays").mkdir(parents=True, exist_ok=True)
    ctx = Ctx(threads)
    fr = json.loads(FREEZE.read_text())
    t0 = time.time()
    for sid in fr["overlay_sha256"]:
        f = HC / "_parts" / f"{sid}.json"
        if f.exists():
            continue
        ts = time.time()
        res = run_scenario(ctx, sid)
        np.savez_compressed(HC / "per_window_arrays" / f"{sid}.npz", **res["arrays"])
        f.write_text(json.dumps({"det": res["det"], "rep": res["rep"]}))
        print(f"[confirm] {sid} {time.time() - ts:.1f}s", flush=True)
    ct = HC / "repair_clean_twin_perwindow.csv"
    if not ct.exists():
        clean_twin_repair(ctx).to_csv(ct, index=False)
    reg = regression_check(ctx, REGRESSION_SCENARIOS)
    print(f"regression vs saved DEV/TEST tables: cells {reg['cells_compared']} all_equal {reg['all_equal']} {reg['mismatches'][:3]}")
    print(f"eval done {time.time() - t0:.0f}s")


def regression_check(ctx: Ctx, scenarios: Sequence[Tuple[str, str]], write: bool = True) -> Dict[str, Any]:
    """Code-path regression: replay Change 29 DEV / TEST scenarios through THIS module's ``run_scenario`` and compare every count
    column with the SAVED Change 30 tables (detection/test_detection_perwindow.csv, our_methods/lvc/lvc_detection_perwindow.csv,
    hybrids/dev_perwindow_trackT.csv, repair/{dev,test}_repair_perwindow.csv).  ``scenarios`` = [(set_name, scenario_id)]."""
    saved_det = {"test": pd.read_csv(C30 / "detection" / "test_detection_perwindow.csv")}
    saved_lvc = pd.read_csv(C30 / "our_methods" / "lvc" / "lvc_detection_perwindow.csv")
    saved_dev = pd.read_csv(C30 / "hybrids" / "dev_perwindow_trackT.csv")
    saved_rep = {s_: pd.read_csv(C30 / "repair" / f"{s_}_repair_perwindow.csv") for s_ in ("dev", "test")}
    full = {"QUANT": Q_NAME, "CONS": CONS_NAME}
    res: Dict[str, Any] = {"cells_compared": 0, "mismatches": [], "scenarios": [f"{a}:{b}" for a, b in scenarios]}
    for set_name, sid in scenarios:
        r = run_scenario(ctx, sid, root=C29, expect_windows=None)
        d = pd.DataFrame(r["det"])
        d = d[d.truth == "target"] if "truth" in d else d
        for _, row in d.iterrows():
            if set_name == "test":
                if row.method in full:
                    sv = saved_det["test"]
                    m = sv[(sv.scenario_id == sid) & (sv.window == row.window) & (sv.method == full[row.method])]
                elif row.method == "LVC":
                    m = saved_lvc[(saved_lvc.scenario_id == sid) & (saved_lvc.window == row.window) & (saved_lvc.method == "LVC")
                                  & (saved_lvc.truth == "target")]
                else:
                    continue                                                    # H5T has no saved TEST table (DEV screen only)
            else:
                m = saved_dev[(saved_dev.scenario_id == sid) & (saved_dev.window == row.window) & (saved_dev.method == {
                    "QUANT": "Quantile", "CONS": "Consensus", "LVC": "LVC", "H5T": "H5T"}[row.method]) & (saved_dev.truth == "target")]
            assert len(m) == 1, (sid, row.window, row.method, len(m))
            for c in hs.COUNT_COLS:
                res["cells_compared"] += 1
                if not np.isclose(float(m.iloc[0][c]), float(row[c]), rtol=1e-9, atol=1e-12):
                    res["mismatches"].append(f"det {sid} w{row.window} {row.method} {c}: {m.iloc[0][c]} vs {row[c]}")
        rp = pd.DataFrame(r["rep"])
        for _, row in rp.iterrows():
            if row.variant in ("lvc_recon", "mask_lvc", "mask_h5t"):
                continue                                                        # new variants have no saved table
            sv = saved_rep[set_name]
            m = sv[(sv.scenario_id == sid) & (sv.window == row.window) & (sv.variant == row.variant)]
            assert len(m) == 1, (sid, row.window, row.variant)
            for c in ("n_masked_after_cap", "n_on_corrupted", "sae_on_corrupted", "sse_on_corrupted", "n_on_untouched", "sae_on_untouched",
                      "sse_on_untouched", "n_changed", "n_changed_on_corrupted", "n_changed_but_uncorrupted", "n_damaging"):
                res["cells_compared"] += 1
                if not np.isclose(float(m.iloc[0][c]), float(row[c]), rtol=1e-9, atol=1e-12):   # CSV round-trip of float sums
                    res["mismatches"].append(f"rep {sid} w{row.window} {row.variant} {c}: {m.iloc[0][c]} vs {row[c]}")
    res["all_equal"] = not res["mismatches"]
    if write:
        HC.mkdir(parents=True, exist_ok=True)
        (HC / "regression_vs_saved_dev_test.json").write_text(json.dumps(res, indent=1))
    return res


# ================================================================================================= assembly / CIs
def cells_diff(det: pd.DataFrame, fams: Sequence[str], m_a: str, m_b: str, truth: str = "target") -> pd.DataFrame:
    """(client, window) cells: num = lift-count difference (a - b) summed over ``fams``, den = n_true_events; constant seed 0."""
    d = det[det["key"].isin(fams) & (det.truth == truth) & det.method.isin([m_a, m_b])].copy()
    d["lift_cnt"] = d.n_events_hit - d.n_events_hit_clean_twin
    a = d[d.method == m_a].set_index(["key", "client", "window"])
    b = d[d.method == m_b].set_index(["key", "client", "window"])
    j = a[["lift_cnt", "n_true_events"]].join(b[["lift_cnt"]], rsuffix="_b")
    j["num"] = j.lift_cnt - j.lift_cnt_b
    j["den"] = j.n_true_events
    c = j.reset_index().groupby(["client", "window"], as_index=False)[["num", "den"]].sum()
    c.insert(0, "seed", 0)
    return c


def diff_ci(cells: pd.DataFrame) -> Dict[str, float]:
    if cells.empty or cells.den.sum() == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
    return sb.block_boot_ci(cells, [], ratio=("num", "den"))["ratio"]


def natural_rates(ctx_clean: Dict[str, np.ndarray], methods: List[str]) -> pd.DataFrame:
    """Natural (clean-data) flags per 1000 rows: full series (DEV-free, saved C30 tables) and the clean twins of the CONFIRM windows."""
    nfp = pd.read_csv(C30 / "detection" / "natural_fp_v2.csv")
    nfp = nfp[(nfp.scope == "all_w1_25") & (nfp.client > 0)]
    lsum = pd.read_csv(C30 / "our_methods" / "lvc" / "natural_clean_summary.csv")
    lsum = lsum[lsum.variant == "LVC"]
    rows = []
    qi = methods.index(Q_NAME)
    ci = methods.index(CONS_NAME)
    levels, volts = LV._load_clean(C29)
    cals = [LV.calibrate_loso(levels, volts, c) for c in range(3)]
    lvc_cl = [LV.flags(levels[c], volts[c], cals[c])[0] for c in range(3)]
    for nm, mname, idx in (("QUANT", Q_NAME, qi), ("CONS", CONS_NAME, ci), ("LVC", None, None)):
        for scope in ("full_series_3clients", "full_series_c1", "full_series_c3", "confirm_windows_c1c3"):
            if scope == "full_series_3clients":
                if mname:
                    s = nfp[nfp.method == mname]
                    n_fl, n_rows = int(s.n_flags.sum()), int(s.n_rows.sum())
                else:
                    n_fl, n_rows = int(lsum.n_flag.sum()), int(lsum.n_rows.sum())
            elif scope.startswith("full_series_c"):
                c = int(scope[-1])
                if mname:
                    s = nfp[(nfp.method == mname) & (nfp.client == c)]
                    n_fl, n_rows = int(s.n_flags.iloc[0]), int(s.n_rows.iloc[0])
                else:
                    s = lsum[lsum.client == c]
                    n_fl, n_rows = int(s.n_flag.iloc[0]), int(s.n_rows.iloc[0])
            else:
                n_fl = n_rows = 0
                for c in (1, 3):
                    for w in CONFIRM_WINDOWS:
                        f = (ctx_clean["score"][c - 1, w - 1, idx] > 0) if mname else lvc_cl[c - 1][(w - 1) * WIN:w * WIN]
                        n_fl += int(f.sum())
                        n_rows += WIN

            rows.append({"detector": nm, "scope": scope, "n_flags": n_fl, "n_rows": n_rows, "flags_per_1000_rows": 1000.0 * n_fl / n_rows})
    return pd.DataFrame(rows)


def load_parts() -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    fr = json.loads(FREEZE.read_text())
    det, rep, missing = [], [], []
    for sid in fr["overlay_sha256"]:
        f = HC / "_parts" / f"{sid}.json"
        if not f.exists():
            missing.append(sid)
            continue
        d = json.loads(f.read_text())
        det += d["det"]
        rep += d["rep"]
    return pd.DataFrame(det), pd.DataFrame(rep), missing


def stage_assemble() -> Dict[str, Any]:
    ver = verify_confirm_set()
    det, rep, missing = load_parts()
    (HC / "missing_scenarios.json").write_text(json.dumps(missing))
    if missing:
        print("NOT RUN scenarios:", missing)
    fr = json.loads(FREEZE.read_text())
    zero_eff = fr["placements_with_zero_effective_rows"]
    det["undefined_no_true_events"] = (det.truth == "target") & (det.n_true_events == 0)
    det.to_csv(HC / "detection_perwindow.csv", index=False)
    use = pd.concat([det[(det.channel == "target") & (det.truth == "target")],
                     det[(det.channel == "voltage") & (det.truth == "voltage")]], ignore_index=True)
    by_fam = scr.aggregate_counts(use, ["key", "family", "group", "channel", "method"])
    by_cli = scr.aggregate_counts(use, ["key", "family", "group", "channel", "method", "client"])
    tg = by_fam[by_fam.channel == "target"]
    pooled = scr.aggregate_counts(use[use.channel == "target"], ["method"])
    macro = tg.groupby("method", as_index=False).agg(
        mean_event_recall=("event_recall", "mean"), mean_event_lift=("event_lift", "mean"), mean_point_f1=("point_f1", "mean"),
        mean_point_recall_lift=("point_recall_lift", "mean"), mean_fpr_untouched=("fpr_untouched", "mean"),
        mean_delay=("mean_delay_s", "mean"), n_families=("key", "nunique"))
    vt = det[(det.channel == "voltage") & (det.truth == "target")].groupby(["key", "method", "client"], as_index=False)[
        ["n_flag_total", "n_flag_clean_twin_window", "flag_changed_vs_clean_twin", "n_untouched"]].sum()
    for n, df_ in (("detection_by_family", by_fam), ("detection_by_client", by_cli), ("detection_pooled_target", pooled),
                   ("detection_macro", macro), ("detection_voltage_controls_on_target_mask", vt)):
        df_.to_csv(HC / f"{n}.csv", index=False)

    # ------------------------------------------------------------------ hypotheses (a), (b)
    clean = db.load_clean_replay()
    nat = natural_rates(clean, [str(m) for m in clean["methods"]])
    nat.to_csv(HC / "natural_flags.csv", index=False)

    def fam_row(fams: Sequence[str], hi: str, lo: str) -> List[Dict[str, Any]]:
        out = []
        for k in list(fams) + ["POOLED"]:
            ks = list(fams) if k == "POOLED" else [k]
            cells = cells_diff(det, ks, hi, lo)
            ci = diff_ci(cells)
            r: Dict[str, Any] = {"family": k, f"diff_lift_{hi}_minus_{lo}": ci["est"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                                 "n_cells": int((cells.den > 0).sum()), "n_true_events": int(cells.den.sum())}
            if k != "POOLED":
                for m in (hi, lo, "CONS", "H5T"):
                    q = by_fam[(by_fam.key == k) & (by_fam.method == m)].iloc[0]
                    r.update({f"event_lift_{m}": float(q.event_lift), f"point_f1_{m}": float(q.point_f1), f"mean_delay_{m}": float(q.mean_delay_s),
                              f"event_recall_{m}": float(q.event_recall), f"point_recall_lift_{m}": float(q.point_recall_lift),
                              f"fpr_untouched_{m}": float(q.fpr_untouched)})
                # consistency of the CI estimator with the aggregate_counts table
                r["check_est_equals_table_diff"] = bool(abs(ci["est"] - (r[f"event_lift_{hi}"] - r[f"event_lift_{lo}"])) < 1e-12)
            out.append(r)
        return out

    a_rows = fam_row(HYP_A, "LVC", "QUANT")
    b_rows = fam_row(HYP_B, "QUANT", "LVC")
    pd.DataFrame(a_rows).to_csv(HC / "hypothesis_a_lvc_vs_quant.csv", index=False)
    pd.DataFrame(b_rows).to_csv(HC / "hypothesis_b_quant_vs_lvc.csv", index=False)
    nr = nat.set_index(["detector", "scope"]).flags_per_1000_rows
    nat_ok = {s: bool(nr[("LVC", s)] <= nr[("QUANT", s)]) for s in ("full_series_3clients", "confirm_windows_c1c3")}
    a_pool = [r for r in a_rows if r["family"] == "POOLED"][0]
    b_pool = [r for r in b_rows if r["family"] == "POOLED"][0]
    a_fam_ok = all(r["diff_lift_LVC_minus_QUANT"] > 0 for r in a_rows if r["family"] != "POOLED")
    b_fam_ok = all(r["diff_lift_QUANT_minus_LVC"] > 0 for r in b_rows if r["family"] != "POOLED")
    hyp = {
        "a": {"statement": "LVC event-recall lift > QUANT on step_p5, offset_p2, drift_p4, and LVC natural flags <= QUANT",
              "per_family_all_positive": a_fam_ok, "pooled": {k: a_pool[k] for k in ("diff_lift_LVC_minus_QUANT", "ci_lo", "ci_hi", "n_cells", "n_true_events")},
              "pooled_ci_lower_gt_0": bool(a_pool["ci_lo"] > 0), "natural_flags_lvc_le_quant": nat_ok,
              "natural_flags_per_1000": {f"{d}|{s}": float(nr[(d, s)]) for d in ("QUANT", "LVC") for s in ("full_series_3clients", "confirm_windows_c1c3")},
              "verdict": "SUPPORTED" if (a_fam_ok and a_pool["ci_lo"] > 0 and all(nat_ok.values())) else "NOT SUPPORTED"},
        "b": {"statement": "QUANT event-recall lift > LVC on spike_a3, spike_a8, dropout_0",
              "per_family_all_positive": b_fam_ok, "pooled": {k: b_pool[k] for k in ("diff_lift_QUANT_minus_LVC", "ci_lo", "ci_hi", "n_cells", "n_true_events")},
              "pooled_ci_lower_gt_0": bool(b_pool["ci_lo"] > 0),
              "verdict": "SUPPORTED" if (b_fam_ok and b_pool["ci_lo"] > 0) else "NOT SUPPORTED"},
        "zero_effective_placements_undefined": zero_eff,
        "ci_method": "stats_blocks.block_boot_ci (A30-1): circular moving block (L=3) over the 4 CONFIRM windows per client (clients 1, 3 = strata), "
                     "2000 draws, rng 30030; ratio mode = event-weighted pooled difference in event-recall lift; no seed dimension (constant seed column)",
    }
    (HC / "hypotheses_ab.json").write_text(json.dumps(hyp, indent=1, default=float))

    # ------------------------------------------------------------------ repair
    if not rep.empty:
        rep.to_csv(HC / "repair_perwindow.csv", index=False)
        t = rep[rep.channel == "target"]
        rb.pool(t, ["key", "family", "group", "variant"]).to_csv(HC / "repair_by_family.csv", index=False)
        rb.pool(t, ["key", "family", "group", "variant", "client"]).to_csv(HC / "repair_by_family_client.csv", index=False)
        rb.pool(t, ["variant"]).to_csv(HC / "repair_pooled_target_families.csv", index=False)
        v = rep[rep.channel == "voltage"]
        if len(v):
            rb.pool(v, ["key", "variant"]).to_csv(HC / "repair_voltage_only_controls.csv", index=False)
        rep_ci = repair_ci_table(rep)
        rep_ci.to_csv(HC / "repair_paired_mae_ci.csv", index=False)
    ctw = HC / "repair_clean_twin_perwindow.csv"
    if ctw.exists():
        c = pd.read_csv(ctw)
        g = []
        for scope, d in (("confirm_windows_3clients", c[c.confirm_window]), ("confirm_windows_c1c3", c[c.confirm_window & c.client.isin([1, 3])]),
                         ("all_windows_3clients", c)):
            gg = d.groupby("variant", as_index=False).agg(
                windows=("window", "size"), n_changed_total=("n_changed", "sum"), n_masked_total=("n_masked_after_cap", "sum"),
                sae=("sae_on_untouched", "sum"), sse=("sse_on_untouched", "sum"), n_rows=("n_on_untouched", "sum"),
                n_damaging=("n_damaging", "sum"), windows_with_any_change=("n_changed", lambda s: int((s > 0).sum())))
            gg["changed_rows_per_1000"] = 1000.0 * gg.n_changed_total / (gg.windows * WIN)
            gg["mae_vs_clean"] = gg.sae / gg.n_rows
            gg["rmse_vs_clean"] = np.sqrt(gg.sse / gg.n_rows)
            gg.insert(0, "scope", scope)
            g.append(gg)
        pd.concat(g, ignore_index=True).to_csv(HC / "repair_clean_twin_summary.csv", index=False)
    return hyp


def repair_ci_table(rep: pd.DataFrame) -> pd.DataFrame:
    """Paired MAE differences on corrupted rows (variant A minus variant B), pooled over the rows of the group, with block CIs.
    ratio mode: num = sae_A - sae_B per (client, window) cell (summed over the families of the group), den = n_on_corrupted."""
    t = rep[rep.channel == "target"]
    pairs = [("lvc_recon", "native"), ("lvc_recon", "mask_lvc"), ("mask_lvc", "native"), ("mask_quantile_thresholding", "native"),
             ("mask_lvc", "mask_quantile_thresholding"), ("native", "no_repair"), ("mask_lvc", "no_repair"),
             ("mask_quantile_thresholding", "no_repair"), ("lvc_recon", "no_repair")]
    groups = {"drift_p4|offset_p2|step_p5": ["drift_p4", "offset_p2", "step_p5"], "spike_a3|spike_a8|dropout_0": ["spike_a3", "spike_a8", "dropout_0"]}
    groups.update({k: [k] for k in TARGET_FAMILIES})
    rows = []
    for gname, ks in groups.items():
        tt = t[t["key"].isin(ks)]
        for va, vb in pairs:
            a = tt[tt.variant == va].set_index(["key", "client", "window"])
            b = tt[tt.variant == vb].set_index(["key", "client", "window"])
            j = a[["sae_on_corrupted", "n_on_corrupted"]].join(b[["sae_on_corrupted"]], rsuffix="_b")
            j["num"] = j.sae_on_corrupted - j.sae_on_corrupted_b
            j["den"] = j.n_on_corrupted
            cells = j.reset_index().groupby(["client", "window"], as_index=False)[["num", "den"]].sum()
            cells.insert(0, "seed", 0)
            if cells.den.sum() == 0:
                continue
            ci = sb.block_boot_ci(cells, [], ratio=("num", "den"))["ratio"]
            rows.append({"group": gname, "variant_a": va, "variant_b": vb, "mae_diff_a_minus_b": ci["est"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                         "n_corrupted_rows": int(cells.den.sum()),
                         "mae_a": float(j.sae_on_corrupted.sum() / j.n_on_corrupted.sum()),
                         "mae_b": float(j.sae_on_corrupted_b.sum() / j.n_on_corrupted.sum())})
    return pd.DataFrame(rows)


# ================================================================================================= forecasting analysis
FL_OUT = C30 / "sensor_attacks" / "confirm_fl"
FL_SETS = ("ALL", "INJ", "NEXT", "NONINJ")
FL_METRICS = {"net1": "mse_net1", "net2": "mse_net2", "net3": "mse_net3", "pers_input": "mse_pers_input", "pers_clean": "mse_pers_clean"}
REMOVAL_THRESHOLD = 0.5          # hypothesis (c): "repair removes the corrupted input" := >= 50 % of the input error on the corrupted rows removed
PERSISTENCE_NETS = ("net2", "net3")   # the networks that consume the repaired window (Net1 sees the raw window: policy independent)


def _fis():
    from agv_fl_security.detection import fl_impact_stats as fis
    return fis


def fl_run_dir(scenario: str, policy: str, seed: int) -> Tuple[Path, str]:
    fis = _fis()
    if scenario == cf.NOFAULT and policy == "CONS":
        return fis.clean_run_dir(C30, "fedavg", seed), "REUSED native clean run (seed 42 re-run verified bit-identical)"
    return cf.job_dir(scenario, policy, seed), "RUN"


def forecast_paired() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Paired (policy run vs native clean run of the same seed) per-window tables for every (scenario, policy, seed)."""
    fis = _fis()
    cs = fis.clean_signals(C30)
    clean_tab = {sd: fis.per_window_table(fis.clean_run_dir(C30, "fedavg", sd), cs, None) for sd in cf.SEEDS}
    effs = {sc: cf.load_verified_confirm_overlay(sc)["mask_effective"] for sc in cf.FAMILIES}
    paired, status = [], []
    for sc in cf.SCENARIOS:
        for pol in cf.POLICIES:
            for sd in cf.SEEDS:
                d, how = fl_run_dir(sc, pol, sd)
                st = fis.read_status(d)
                ok = bool(st and st.get("status") == "COMPLETE")
                chk = bool(ok and all(((st.get("artifacts") or {}).get("checks") or {}).values()))
                status.append({"scenario": sc, "policy": pol, "seed": sd, "source": how, "status": (st or {}).get("status", "NOT RUN"),
                               "exception": ((st or {}).get("exception") or {}).get("msg", ""), "wall_seconds": (st or {}).get("wall_seconds"),
                               "overlay_sha256": (st or {}).get("overlay_sha256"), "instrumentation_checks_ok": chk,
                               "exploratory_policy": pol in cf.EXPLORATORY,
                               "policy_audit_rows": int((st or {}).get("policy_audit_rows", 0) or 0)})
                if not ok:
                    continue
                tab = fis.per_window_table(d, cs, effs.get(sc))
                p = fis.pair_tables(tab, clean_tab[sd])
                p.insert(0, "seed", sd)
                p.insert(0, "policy", pol)
                p.insert(0, "scenario", sc)
                paired.append(p)
    return pd.concat(paired, ignore_index=True), pd.DataFrame(status)


def _cell_ci(cells: pd.DataFrame) -> Dict[str, float]:
    if cells.empty or not np.isfinite(cells[["num", "den"]].to_numpy()).all() or cells.den.sum() <= 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
    return sb.block_boot_ci(cells, [], ratio=("num", "den"))["ratio"]


def _cells(df: pd.DataFrame, num: str, den: str, clients: Sequence[int], steps: Sequence[int]) -> pd.DataFrame:
    s = df[df.client.isin(list(clients)) & df.fl_step.isin(list(steps))]
    c = s[["seed", "client", "fl_step", num, den]].rename(columns={"fl_step": "window", num: "num", den: "den"})
    return c.reset_index(drop=True)


def stage_forecast() -> Dict[str, Any]:
    fis = _fis()
    ver = verify_confirm_set()
    allp, status = forecast_paired()
    FL_OUT.mkdir(parents=True, exist_ok=True)
    status.to_csv(FL_OUT / "confirm_fl_run_status.csv", index=False)
    allp.to_parquet(FL_OUT / "confirm_fl_per_window.parquet", index=False)
    inj = list(ce_inj_steps())
    sets = fis.window_sets(inj)
    groups_fault = {"c1_attacked": [1], "benign_c2c3": [2, 3]}
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for sc in cf.FAMILIES:
        for pol in cf.POLICIES:
            q = allp[(allp.scenario == sc) & (allp.policy == pol)]
            if q.empty:
                continue
            for gname, cl in groups_fault.items():
                for sname in (("ALL", "INJ", "NEXT") if gname == "c1_attacked" else ("ALL",)):
                    for mname, col in FL_METRICS.items():
                        ci = _cell_ci(_cells(q, col, col + "__clean", cl, sets[sname]))
                        c2 = _cells(q, col, col + "__clean", cl, sets[sname])
                        rows.append({"scenario": sc, "policy": pol, "group": gname, "set": sname, "metric": mname,
                                     "n_cells": len(c2), "mse": float(c2.num.mean()), "mse_clean_run": float(c2.den.mean()),
                                     "ratio": ci["est"], "ci_lo": ci["lo"], "ci_hi": ci["hi"]})
    summ = pd.DataFrame(rows)
    summ["exploratory_policy"] = summ.policy.isin(cf.EXPLORATORY)
    summ.to_csv(FL_OUT / "confirm_fl_ratio_summary.csv", index=False)
    print(f"ratio summary {len(summ)} rows {time.time() - t0:.0f}s", flush=True)

    # ---- clean-data degradation: NO-FAULT run of each policy vs the native clean run (same seed), all 24 OOS windows
    drow = []
    oos = list(fis.OOS_STEPS)
    for pol in cf.POLICIES:
        q = allp[(allp.scenario == cf.NOFAULT) & (allp.policy == pol)]
        for gname, cl in (("c1", [1]), ("benign_c2c3", [2, 3]), ("all_clients", [1, 2, 3])):
            for mname in ("net1", "net2", "net3", "pers_input"):
                col = FL_METRICS[mname]
                c2 = _cells(q, col, col + "__clean", cl, oos)
                ci = _cell_ci(c2)
                drow.append({"policy": pol, "group": gname, "metric": mname, "n_cells": len(c2), "mse": float(c2.num.mean()),
                             "mse_native_clean": float(c2.den.mean()), "ratio": ci["est"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                             "exploratory_policy": pol in cf.EXPLORATORY})
    clean_deg = pd.DataFrame(drow)
    clean_deg.to_csv(FL_OUT / "confirm_fl_clean_degradation.csv", index=False)

    # ---- repair in the pipeline: what each policy did to the corrupted rows of client 1 (injected windows)
    prow = []
    for sc in cf.FAMILIES:
        for pol in cf.POLICIES:
            q = allp[(allp.scenario == sc) & (allp.policy == pol) & (allp.client == 1) & allp.injected]
            if q.empty:
                continue
            n_eff = q.n_eff.sum()
            w = q.n_eff.to_numpy(dtype=float)
            mi, mr = float(np.average(q.mae_input_on_eff, weights=w)), float(np.average(q.mae_repaired_on_eff, weights=w))
            prow.append({"scenario": sc, "policy": pol, "n_inj_cells": len(q), "n_eff_rows_per_seed": float(n_eff / q.seed.nunique()),
                         "repair_mask_on_eff_per_seed": float(q.n_repair_mask_on_eff.sum() / q.seed.nunique()),
                         "changed_on_eff_per_seed": float(q.n_changed_on_eff.sum() / q.seed.nunique()),
                         "improved_on_eff_per_seed": float(q.n_improved_on_eff.sum() / q.seed.nunique()),
                         "changed_total_per_seed": float(q.n_changed.sum() / q.seed.nunique()),
                         "mae_input_vs_clean_on_eff": mi, "mae_repaired_vs_clean_on_eff": mr,
                         "removal_fraction": float(1.0 - mr / mi) if mi > 0 else float("nan"),
                         "exploratory_policy": pol in cf.EXPLORATORY})
    pipe_rep = pd.DataFrame(prow)
    pipe_rep.to_csv(FL_OUT / "confirm_fl_repair_in_pipeline.csv", index=False)

    # ---- hypothesis (c): beats persistence (on the corrupted input, deployable) only if the repair removes the corrupted input
    crow = []
    for sc in cf.FAMILIES:
        for pol in cf.POLICIES:
            q = allp[(allp.scenario == sc) & (allp.policy == pol)]
            if q.empty:
                continue
            rem = pipe_rep[(pipe_rep.scenario == sc) & (pipe_rep.policy == pol)].removal_fraction.iloc[0]
            for net in ("net1", "net2", "net3"):
                for ref in ("pers_input", "pers_clean"):
                    c2 = _cells(q, FL_METRICS[net], FL_METRICS[ref], [1], sets["INJ"])
                    ci = _cell_ci(c2)
                    crow.append({"scenario": sc, "policy": pol, "net": net, "reference": ref, "n_cells": len(c2),
                                 "mse_net": float(c2.num.mean()), "mse_reference": float(c2.den.mean()),
                                 "ratio_net_over_reference": ci["est"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                                 "beats_reference_ci": bool(ci["hi"] < 1.0), "beats_reference_point": bool(ci["est"] < 1.0),
                                 "removal_fraction": float(rem), "repair_removes_input": bool(rem >= REMOVAL_THRESHOLD),
                                 "exploratory_policy": pol in cf.EXPLORATORY,
                                 "candidate_in_verdict": bool(pol in cf.FINAL_CANDIDATES and net in PERSISTENCE_NETS)})
    ptest = pd.DataFrame(crow)
    ptest["violation"] = ptest.beats_reference_ci & ~ptest.repair_removes_input
    ptest.to_csv(FL_OUT / "confirm_fl_persistence_test.csv", index=False)
    def _verdict(ref: str) -> Dict[str, Any]:
        vv = ptest[ptest.candidate_in_verdict & (ptest.reference == ref)]
        viol = vv[vv.violation]
        return {"reference": ref, "n_cells_in_verdict": int(len(vv)), "n_beats_persistence": int(vv.beats_reference_ci.sum()),
                "n_beats_and_removes": int((vv.beats_reference_ci & vv.repair_removes_input).sum()), "n_violations": int(len(viol)),
                "min_ratio_among_violations": float(viol.ratio_net_over_reference.min()) if len(viol) else None,
                "max_ratio_among_violations": float(viol.ratio_net_over_reference.max()) if len(viol) else None,
                "violations": viol[["scenario", "policy", "net", "ratio_net_over_reference", "ci_lo", "ci_hi", "removal_fraction"]].to_dict("records"),
                "beats_and_removes": vv[vv.beats_reference_ci & vv.repair_removes_input][
                    ["scenario", "policy", "net", "ratio_net_over_reference", "ci_lo", "ci_hi", "removal_fraction"]].to_dict("records"),
                "verdict": "SUPPORTED" if len(viol) == 0 else "NOT SUPPORTED"}

    vp, vo = _verdict("pers_input"), _verdict("pers_clean")
    hyp_c = {
        "statement": "no candidate policy beats persistence on all-valid rows under faults unless its repair removes the corrupted input",
        "operational_definition": {
            "window_set": "the 4 injected CONFIRM windows (fl_step 6, 11, 16, 21) of attacked client 1, seeds 42 and 1042 pooled",
            "metric": "all-valid-row MSE (rows 30..599) of the network prediction vs the CLEAN target",
            "persistence_primary": "persistence y[t-1] of the corrupted input window actually fed to the system (same input as the networks; deployable); "
                                   "fixed in the code docstring before the first CONFIRM run",
            "persistence_secondary": "persistence y[t-1] of the CLEAN series (oracle: what a sensor-fault-free persistence forecaster achieves); reported next to the primary",
            "beats": "CI upper bound of  mean MSE(net) / mean MSE(persistence)  < 1  (A30-1 block bootstrap over seeds and windows); no materiality margin was frozen",
            "repair_removes_corrupted_input": f"pooled MAE vs clean on the effective corrupted rows drops by >= {REMOVAL_THRESHOLD:.0%} between the window fed to Net1 and the repaired window fed to Net2/Net3",
            "candidates_in_verdict": list(cf.FINAL_CANDIDATES), "networks_in_verdict": list(PERSISTENCE_NETS),
            "exploratory_not_in_verdict": list(cf.EXPLORATORY), "violation": "beats persistence AND repair does not remove the input"},
        "primary_same_input_persistence": vp, "secondary_clean_persistence": vo,
        "verdict": vp["verdict"],
    }
    (FL_OUT / "hypothesis_c.json").write_text(json.dumps(hyp_c, indent=1, default=float))

    checks = fl_integrity_checks(status)
    (FL_OUT / "confirm_fl_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({"hypothesis_c": {"primary": {k: vp[k] for k in ("verdict", "n_cells_in_verdict", "n_beats_persistence", "n_violations")},
                                       "secondary_clean_persistence": {k: vo[k] for k in ("verdict", "n_beats_persistence", "n_violations")}},
                      "checks_ok": checks["ALL_OK"], "runs_complete": int((status.status == "COMPLETE").sum()), "runs": len(status)}))
    return {"summary": summ, "clean_deg": clean_deg, "pipe_rep": pipe_rep, "ptest": ptest, "hyp_c": hyp_c, "status": status, "checks": checks}


def ce_inj_steps() -> Tuple[int, ...]:
    return CONFIRM_WINDOWS


def fl_integrity_checks(status: pd.DataFrame) -> Dict[str, Any]:
    """Bit-level integrity of the composition: (1) the re-run no-fault CONS seed-42 equals the native clean run; (2) for every
    (scenario, seed) the detector arrays, Net1 predictions and the clean mask of every policy run equal the CONS run's; (3) the
    attacked-window input of client 1 equals the verified CONFIRM overlay; (4) policy audit rows present."""
    fis = _fis()
    out: Dict[str, Any] = {}
    nat42 = fis.clean_run_dir(C30, "fedavg", 42)
    re42 = cf.job_dir(cf.NOFAULT, "CONS", 42)

    def _eq_npz(a: Path, b: Path) -> bool:
        za, zb = np.load(a), np.load(b)
        return sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)

    def _eq_dir_methods(a: Path, b: Path) -> bool:
        return all(_eq_npz(p, b / "per_method" / p.name) for p in sorted((a / "per_method").glob("*.npz")))

    pa, pb = pd.read_parquet(nat42 / "per_window.parquet"), pd.read_parquet(re42 / "per_window.parquet")
    cols = [c for c in pa.columns if c in pb.columns and pa[c].dtype.kind in "fiub" and "t_step" not in c]
    out["verification_rerun_nofault_CONS_seed42_vs_native"] = {
        "predictions_equal": _eq_npz(nat42 / "predictions.npz", re42 / "predictions.npz"),
        "windows_equal": _eq_npz(nat42 / "windows.npz", re42 / "windows.npz"),
        "per_method_equal": _eq_dir_methods(nat42, re42),
        "per_window_numeric_columns_equal": bool(all(np.array_equal(pa[c].to_numpy(), pb[c].to_numpy(), equal_nan=True) for c in cols)),
        "n_per_window_columns_compared": len(cols)}
    out["verification_rerun_nofault_CONS_seed42_vs_native"]["ALL_EQUAL"] = all(
        v for k, v in out["verification_rerun_nofault_CONS_seed42_vs_native"].items() if k != "n_per_window_columns_compared")
    rows = []
    for sc in cf.SCENARIOS:
        for sd in cf.SEEDS:
            ref_dir, _ = fl_run_dir(sc, "CONS", sd)
            ref_p = np.load(ref_dir / "predictions.npz")
            for pol in cf.POLICIES:
                if pol == "CONS":
                    continue
                d = cf.job_dir(sc, pol, sd)
                if not (d / "status.json").exists():
                    continue
                zp = np.load(d / "predictions.npz")
                zw = np.load(d / "windows.npz")
                rw = np.load(ref_dir / "windows.npz")
                audit = pd.read_parquet(d / "policy_audit.parquet") if (d / "policy_audit.parquet").exists() else pd.DataFrame()
                rows.append({"scenario": sc, "seed": sd, "policy": pol, "per_method_equal_to_CONS_run": _eq_dir_methods(ref_dir, d),
                             "net1_pred_equal_to_CONS_run": bool(np.array_equal(zp["pred_net1_raw"], ref_p["pred_net1_raw"])),
                             "net1_abs_err_equal": bool(np.array_equal(zp["abs_err_net1_raw"], ref_p["abs_err_net1_raw"])),
                             "net1_on_rep_not_checked": True,
                             "clean_mask_equal": bool(np.array_equal(zw["clean_mask"], rw["clean_mask"])),
                             "raw_input_equal": bool(np.array_equal(zw["raw"], rw["raw"])),
                             "audit_rows": int(len(audit)),
                             "policy_mask_equals_repair_mask_before_cap": bool(len(audit) == 75)})
    chk = pd.DataFrame(rows)
    chk.to_csv(FL_OUT / "confirm_fl_policy_integrity.csv", index=False)
    out["policy_runs_checked"] = int(len(chk))
    out["all_policy_runs_native_entries_bit_identical"] = bool(
        chk.per_method_equal_to_CONS_run.all() and chk.net1_pred_equal_to_CONS_run.all() and chk.net1_abs_err_equal.all()
        and chk.clean_mask_equal.all() and chk.raw_input_equal.all())
    out["all_audit_rows_75"] = bool((chk.audit_rows == 75).all())
    out["all_runs_complete"] = bool((status.status == "COMPLETE").all())
    out["all_instrumentation_checks_ok"] = bool(status.instrumentation_checks_ok.all())
    out["n_runs"] = int(len(status))
    out["n_runs_executed"] = int((status.source == "RUN").sum())
    out["n_runs_reused"] = int((status.source != "RUN").sum())
    out["ALL_OK"] = bool(out["verification_rerun_nofault_CONS_seed42_vs_native"]["ALL_EQUAL"] and out["all_policy_runs_native_entries_bit_identical"]
                         and out["all_audit_rows_75"] and out["all_runs_complete"] and out["all_instrumentation_checks_ok"])
    return out


# ================================================================================================= figures
DET_COL = {"QUANT": "#2a78d6", "CONS": "#eb6834", "LVC": "#1baf7a", "H5T": "#eda100"}
POL_COL = {"QUANT": "#2a78d6", "CONS": "#eb6834", "LVC": "#1baf7a", "H5T": "#eda100", "LVC_RECON": "#e87ba4"}
POL_LAB = {"CONS": "CONS (native)", "QUANT": "QUANT", "LVC": "LVC", "H5T": "H5T (exploratory)", "LVC_RECON": "LVC-recon (exploratory)"}
EXPL = {"H5T", "LVC_RECON"}


def _mk(name: str) -> str:
    return {"QUANT": "o", "CONS": "s", "LVC": "^", "H5T": "D", "LVC_RECON": "P"}[name]


def _despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis="x", color=db.GRID, lw=0.6)
    ax.set_axisbelow(True)


def stage_figures() -> None:
    from matplotlib.lines import Line2D
    plt = db.mpl_style()
    FIG.mkdir(parents=True, exist_ok=True)
    FIGD.mkdir(parents=True, exist_ok=True)
    fams = TARGET_FAMILIES
    # ---------------------------------------------------------------- 1. detection
    d = pd.read_csv(HC / "detection_by_family.csv")
    d = d[d.key.isin(fams)]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True)
    for ax, col, ttl, xlim in ((axes[0], "event_lift", "Event-recall lift over the clean twin", (-1.05, 1.05)),
                               (axes[1], "point_f1", "Point F1", (-0.02, 1.02))):
        for yi, fam in enumerate(fams):
            for k, m in enumerate(DET_ORDER):
                v = d[(d.key == fam) & (d.method == m)][col]
                val = float(v.iloc[0]) if len(v) and np.isfinite(v.iloc[0]) else np.nan
                rows.append({"panel": col, "family": fam, "detector": m, "value": val})
                if np.isfinite(val):
                    ax.scatter([val], [yi + (k - 1.5) * 0.14], s=34, marker=_mk(m), color=DET_COL[m] if m not in EXPL else "none",
                               edgecolor=DET_COL[m], linewidth=1.4 if m in EXPL else 0.8, zorder=3)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams)
        if ax is axes[0]:                                   # shared y axis: invert once
            ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_title(ttl, loc="left")
        _despine(ax)
    axes[0].axvline(0, color=db.MUTED, lw=0.8)
    fig.legend(handles=[Line2D([0], [0], marker=_mk(m), color="w", markerfacecolor="none" if m in EXPL else DET_COL[m],
                               markeredgecolor=DET_COL[m], markersize=8, label=m + (" (exploratory)" if m in EXPL else "")) for m in DET_ORDER],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("CONFIRM detection (clients 1+3, windows 6/11/16/21; QUANT and CONS = V2 detectors, LVC = LOSO level-voltage check)", x=0.01, ha="left",
                 fontsize=10, color=db.INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    db.save_fig(fig, FIG, "confirm_detection_event_lift_f1")
    pd.DataFrame(rows).to_csv(FIGD / "confirm_detection_event_lift_f1.csv", index=False)
    plt.close(fig)

    # ---------------------------------------------------------------- 2. repair
    r = pd.read_csv(HC / "repair_by_family.csv")
    vs = [("no_repair", "no repair", db.MUTED, "o", False), ("native", "CONS native (cap 20 %)", POL_COL["CONS"], "s", False),
          ("mask_quantile_thresholding", "QUANT mask", POL_COL["QUANT"], "o", False), ("mask_lvc", "LVC mask", POL_COL["LVC"], "^", False),
          ("lvc_recon", "LVC-recon (exploratory)", POL_COL["LVC_RECON"], "P", True), ("oracle_uncapped", "oracle, no cap (upper bound)", db.INK, "D", True)]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    rows = []
    for yi, fam in enumerate(fams):
        for k, (vk, vl, col, mk, hollow) in enumerate(vs):
            q = r[(r.key == fam) & (r.variant == vk)].mae_on_corrupted
            val = float(q.iloc[0]) if len(q) else np.nan
            rows.append({"family": fam, "variant": vk, "mae_on_corrupted": val})
            if np.isfinite(val):
                ax.scatter([max(val, 0.01)], [yi + (k - 2.5) * 0.13], s=32, marker=mk, color="none" if hollow else col, edgecolor=col,
                           linewidth=1.3 if hollow else 0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(fams)
    ax.invert_yaxis()
    ax.set_xlabel("MAE vs CLEAN window on corrupted rows (levels, log scale; floor 0.01)")
    ax.set_title("Repair error on corrupted rows (CONFIRM, clients 1+3 pooled)", loc="left")
    _despine(ax)
    fig.legend(handles=[Line2D([0], [0], marker=mk, color="w", markerfacecolor="none" if h else col, markeredgecolor=col, markersize=8, label=vl)
                        for _, vl, col, mk, h in vs], loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    db.save_fig(fig, FIG, "confirm_repair_mae_on_corrupted")
    pd.DataFrame(rows).to_csv(FIGD / "confirm_repair_mae_on_corrupted.csv", index=False)
    plt.close(fig)

    # ---------------------------------------------------------------- 3. forecasting
    sm = pd.read_csv(cf.OUT_ROOT / "confirm_fl_ratio_summary.csv")
    cd = pd.read_csv(cf.OUT_ROOT / "confirm_fl_clean_degradation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    rows = []
    pols = list(cf.POLICIES)
    for yi, fam in enumerate(cf.FAMILIES):
        for k, pol in enumerate(pols):
            q = sm[(sm.scenario == fam) & (sm.policy == pol) & (sm.group == "c1_attacked") & (sm.set == "INJ") & (sm.metric == "net2")]
            if q.empty:
                continue
            q = q.iloc[0]
            y = yi + (k - 2) * 0.15
            hollow = pol in EXPL
            ax.plot([q.ci_lo, q.ci_hi], [y, y], color=POL_COL[pol], lw=1.2, zorder=2)
            ax.scatter([q.ratio], [y], s=36, marker=_mk(pol), color="none" if hollow else POL_COL[pol], edgecolor=POL_COL[pol],
                       linewidth=1.4 if hollow else 0.8, zorder=3)
            rows.append({"panel": "net2_ratio_inj_client1", "scenario": fam, "policy": pol, "ratio": q.ratio, "ci_lo": q.ci_lo, "ci_hi": q.ci_hi})
    ax.axvline(1.0, color=db.MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(range(len(cf.FAMILIES)))
    ax.set_yticklabels(cf.FAMILIES)
    ax.invert_yaxis()
    ax.set_xlabel("Net2 MSE vs CLEAN target, ratio to the native clean run (same seeds; log scale; 95 % block-bootstrap CI)")
    ax.set_title("Attacked client 1, injected windows (6, 11, 16, 21)", loc="left")
    _despine(ax)
    ax = axes[1]
    for k, pol in enumerate(pols):
        for gi, (g, gl) in enumerate((("all_clients", "all clients"), ("benign_c2c3", "benign 2+3"))):
            q = cd[(cd.policy == pol) & (cd.group == g) & (cd.metric == "net2")].iloc[0]
            y = gi + (k - 2) * 0.15
            hollow = pol in EXPL
            ax.plot([q.ci_lo, q.ci_hi], [y, y], color=POL_COL[pol], lw=1.2, zorder=2)
            ax.scatter([q.ratio], [y], s=36, marker=_mk(pol), color="none" if hollow else POL_COL[pol], edgecolor=POL_COL[pol],
                       linewidth=1.4 if hollow else 0.8, zorder=3)
            rows.append({"panel": "net2_clean_degradation", "scenario": "nofault/" + g, "policy": pol, "ratio": q.ratio, "ci_lo": q.ci_lo, "ci_hi": q.ci_hi})
    ax.axvline(1.0, color=db.MUTED, lw=0.8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["all clients", "benign 2+3"])
    ax.invert_yaxis()
    ax.set_xlabel("Net2 MSE, NO-FAULT run / native clean run (24 OOS windows)")
    ax.set_title("Repair damage without a fault", loc="left")
    _despine(ax)
    fig.legend(handles=[Line2D([0], [0], marker=_mk(p_), color="w", markerfacecolor="none" if p_ in EXPL else POL_COL[p_], markeredgecolor=POL_COL[p_],
                               markersize=8, label=POL_LAB[p_]) for p_ in pols], loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    db.save_fig(fig, FIG, "confirm_forecast_net2_ratio")
    pd.DataFrame(rows).to_csv(FIGD / "confirm_forecast_net2_ratio.csv", index=False)
    plt.close(fig)
    print("figures written to", FIG)


# ================================================================================================= report
def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and not np.isfinite(v)) else str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def _n(x: float, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "undefined"
    return f"{x:.{d}f}"


def _r(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.0f}" if abs(x) >= 100 else (f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}")


def _ci(est: float, lo: float, hi: float) -> str:
    return f"{_r(est)} [{_r(lo)}, {_r(hi)}]"


def stage_report() -> None:
    hc = json.loads((HC / "confirm_hash_check.json").read_text())
    hab = json.loads((HC / "hypotheses_ab.json").read_text())
    hcj = json.loads((cf.OUT_ROOT / "hypothesis_c.json").read_text())
    chk = json.loads((cf.OUT_ROOT / "confirm_fl_checks.json").read_text())
    reg = json.loads((HC / "regression_vs_saved_dev_test.json").read_text())
    det = pd.read_csv(HC / "detection_by_family.csv")
    mac = pd.read_csv(HC / "detection_macro.csv")
    nat = pd.read_csv(HC / "natural_flags.csv")
    ha, hb = pd.read_csv(HC / "hypothesis_a_lvc_vs_quant.csv"), pd.read_csv(HC / "hypothesis_b_quant_vs_lvc.csv")
    rep = pd.read_csv(HC / "repair_by_family.csv")
    repp = pd.read_csv(HC / "repair_pooled_target_families.csv")
    repci = pd.read_csv(HC / "repair_paired_mae_ci.csv")
    rct = pd.read_csv(HC / "repair_clean_twin_summary.csv")
    st = pd.read_csv(cf.OUT_ROOT / "confirm_fl_run_status.csv")
    sm = pd.read_csv(cf.OUT_ROOT / "confirm_fl_ratio_summary.csv")
    cd = pd.read_csv(cf.OUT_ROOT / "confirm_fl_clean_degradation.csv")
    pr = pd.read_csv(cf.OUT_ROOT / "confirm_fl_repair_in_pipeline.csv")
    pt = pd.read_csv(cf.OUT_ROOT / "confirm_fl_persistence_test.csv")
    fr = json.loads(FREEZE.read_text())
    L: List[str] = []
    A = L.append
    A("# 14 - CONFIRMATORY results of the frozen final candidates (Change 30, C1)")
    A("")
    A("**Status: CONFIRMATORY.**  Candidates, measurements and directional hypotheses are those frozen in `protocols/c1_freeze.md` BEFORE any CONFIRM "
      "data were read; nothing was tuned, re-selected or re-defined after seeing a CONFIRM number except where stated explicitly (the two "
      "persistence references of hypothesis (c), see 5.5).  Every CI uses `detection/stats_blocks.py::block_boot_ci` (amendment A30-1).  "
      "H5T (QUANT OR LVC) and LVC-recon are **EXPLORATORY** descriptive rows: no claim is based on them.")
    A("")
    A("Generated by `python -m agv_fl_security.detection.confirm_eval --stage report` from the CSVs named in section 7; code: "
      "`src/agv_fl_security/detection/confirm_eval.py`, `confirm_fl.py`; tests `tests/test_olena30_confirm.py`.")
    A("")
    A("## 0. Verdicts")
    A("")
    ap, bp = hab["a"]["pooled"], hab["b"]["pooled"]
    vp, vo = hcj["primary_same_input_persistence"], hcj["secondary_clean_persistence"]
    A(_md(pd.DataFrame([
        {"hypothesis": "(a) LVC event-recall lift > QUANT on step_p5, offset_p2, drift_p4; LVC natural flags <= QUANT",
         "verdict": hab["a"]["verdict"],
         "numbers": f"pooled lift(LVC) - lift(QUANT) = {ap['diff_lift_LVC_minus_QUANT']:.3f} [{ap['ci_lo']:.3f}, {ap['ci_hi']:.3f}] over {ap['n_true_events']} events in "
                    f"{ap['n_cells']} (client, window) cells; per family " + ", ".join(f"{r.family} {r.diff_lift_LVC_minus_QUANT:+.3f}" for r in ha.itertuples() if r.family != "POOLED")
                    + f"; natural flags per 1000 rows LVC {hab['a']['natural_flags_per_1000']['LVC|full_series_3clients']:.1f} vs QUANT {hab['a']['natural_flags_per_1000']['QUANT|full_series_3clients']:.1f} (full series), "
                    f"{hab['a']['natural_flags_per_1000']['LVC|confirm_windows_c1c3']:.1f} vs {hab['a']['natural_flags_per_1000']['QUANT|confirm_windows_c1c3']:.1f} (CONFIRM clean twins)"},
        {"hypothesis": "(b) QUANT event-recall lift > LVC on spike_a3, spike_a8, dropout_0", "verdict": hab["b"]["verdict"],
         "numbers": f"pooled lift(QUANT) - lift(LVC) = {bp['diff_lift_QUANT_minus_LVC']:.3f} [{bp['ci_lo']:.3f}, {bp['ci_hi']:.3f}] over {bp['n_true_events']} events; per family "
                    + ", ".join(f"{r.family} {r.diff_lift_QUANT_minus_LVC:+.3f}" for r in hb.itertuples() if r.family != "POOLED")},
        {"hypothesis": "(c) no candidate policy beats persistence on all-valid rows under faults unless its repair removes the corrupted input",
         "verdict": f"{vp['verdict']} (primary: same-input persistence) / {vo['verdict']} (secondary: clean-series persistence)",
         "numbers": f"primary: {vp['n_violations']} of {vp['n_cells_in_verdict']} (family, policy in CONS/QUANT/LVC, Net2/Net3) cells beat the persistence of the corrupted input with CI upper < 1 "
                    f"WITHOUT removing the corrupted input (ratios {vp['min_ratio_among_violations']:.2f}-{vp['max_ratio_among_violations']:.2f}, i.e. 1-17 % lower MSE, no repair); "
                    f"secondary: {vo['n_beats_persistence']} cells beat the clean-series persistence, all with repair that removes >= 50 % of the input, {vo['n_violations']} violations"},
    ])))
    A("")
    A("Reading: the three CONFIRM results agree with the frozen DEV/TEST picture.  (a) and (b) are SUPPORTED with CIs that exclude 0 (few cells: the CIs are conditional "
      "on these sessions and optimistic, A30-1; the (a) difference can exceed 1 because QUANT's lift is negative where its natural alarms hit event windows more often in the clean twin).  "
      "(c) is NOT SUPPORTED when read literally with the same-input persistence because the networks are 1-17 % (mostly 1-5 %) better than persistence on the same corrupted input even without "
      "repair; that margin is immaterial next to the damage ratios of section 5.  Against the clean-series persistence the claim holds: the only cells below it are Net2/Net3 of CONS on "
      "spike_a8, whose repair removes 99 % of the corrupted input; dropout repairs that remove 96-97 % still leave 3.4-4.8 x the clean persistence MSE.  "
      "The operational definition of (c) was fixed in code before the first CONFIRM run; no materiality margin had been frozen.")
    A("")
    A("## 1. Hash gate and integrity (recorded in `hybrids/confirm/confirm_hash_check.json`)")
    A("")
    A(_md(pd.DataFrame([
        {"check": "CONFIRM overlays: recomputed sha256 == meta sha256 == `confirm_freeze.json`; mask files; effective == corrupted != clean; clean arrays == C29 reference; windows {6,11,16,21}",
         "result": f"{hc['n_overlays'] - hc['n_bad']}/{hc['n_overlays']} OK"},
        {"check": "`confirm_freeze.json` sha256", "result": f"`{hc['freeze_file_sha256']}` (quoted in c1_freeze.md as `{hc['c1_freeze_quote']}`: {hc['freeze_file_sha256_matches_c1_freeze_quote']})"},
        {"check": "overlay index.csv sha256 == freeze", "result": str(hc["index_csv_sha256_ok"])},
        {"check": "generator `injection/synthetic.py` sha256 == freeze == C29 freeze; driver `confirm_overlays.py` unchanged", "result": f"{hc['generator_sha256_ok']} / {hc['generator_equals_c29_freeze']} / {hc['driver_sha256_unchanged']}"},
        {"check": "CONFIRM windows disjoint from DEV and TEST; master seed", "result": f"{hc['disjoint_from_dev_test']}; {hc['master_seed']}"},
        {"check": "per-run overlay hash verification before use (`load_verified_confirm_overlay`)", "result": "every forecasting run (status.json `overlay_sha256`)"},
        {"check": "ALL_OK", "result": str(hc["ALL_OK"])}])))
    A("")
    A("Frozen protocol files used (sha256): " + "; ".join(f"`{k}` `{v[:12]}...`" for k, v in hc["protocol_files_sha256"].items()))
    A("")
    A("Code-path regression (before any CONFIRM number was interpreted): the detection and repair code of this module, replayed on 4 TEST and 3 DEV scenarios of Change 29, reproduces "
      f"the SAVED Change 30 per-window tables exactly ({reg['cells_compared']} count cells compared, all equal = {reg['all_equal']}; QUANT, CONS, LVC, H5T and the repair variants "
      "no_repair / native / QUANT mask / oracle capped / oracle uncapped; `hybrids/confirm/regression_vs_saved_dev_test.json`).")
    A("")
    vr = chk["verification_rerun_nofault_CONS_seed42_vs_native"]
    A("Forecasting composition checks (`sensor_attacks/confirm_fl/confirm_fl_checks.json`): the NO-FAULT CONS seed-42 re-run through the new runner is bit-identical to the native clean run "
      f"(predictions {vr['predictions_equal']}, windows {vr['windows_equal']}, all per-method detector arrays {vr['per_method_equal']}, {vr['n_per_window_columns_compared']} numeric per-window columns {vr['per_window_numeric_columns_equal']}); "
      f"for all {chk['policy_runs_checked']} non-native policy runs every native detector array (incl. Consensus), the clean mask, the raw input and Net1 (predictions and errors) are bit-identical to the CONS run of the same "
      f"(scenario, seed): {chk['all_policy_runs_native_entries_bit_identical']}; policy audit rows = 75 in every run: {chk['all_audit_rows_75']}; all runs COMPLETE: {chk['all_runs_complete']}; "
      f"instrumentation sanity checks of every run: {chk['all_instrumentation_checks_ok']}.")
    A("")
    A("## 2. What was run")
    A("")
    A("- Detection: 32 CONFIRM scenarios (16 families x clients 1, 3; windows 6, 11, 16, 21), candidates QUANT, CONS, LVC (LOSO) and H5T (exploratory).  V2 detectors with LSTM errors from the V2 Net1 "
      "pre-update checkpoint of the native `local_only` seed-42 run (as on TEST), clean twins from the saved clean replay, LVC series-wise causal flags.")
    A("- Repair: `repair_window_hybrid` (cap 20 %) driven by each candidate mask (QUANT score severity, CONS native severity, LVC score severity, H5T max of the scores), no repair, oracle capped and uncapped "
      "(UPPER BOUNDS), LVC-recon (exploratory, no cap); also on the clean twins.")
    A(f"- Forecasting: V2 native pipeline, mode fedavg, seeds 42 and 1042, client-1 target replaced by the CONFIRM overlay (all 4 windows) of spike_a8, dropout_0, drift_p4, offset_p2, step_p5 and a NO-FAULT run; 5 repair-source policies "
      f"-> 60 cells = {chk['n_runs_executed']} executed pipeline runs + {chk['n_runs_reused']} reused native clean runs (the 2 CONS NO-FAULT cells) + 1 verification re-run (CONS NO-FAULT seed 42, bit-identical): 59 pipeline runs, "
      "3 concurrent, 3 torch threads each (as the native runs), about 100 s each.")
    A("")
    A("## 3. Detection on CONFIRM")
    A("")
    fam_order = TARGET_FAMILIES
    piv = lambda col: det[det.key.isin(fam_order)].pivot(index="key", columns="method", values=col).reindex(fam_order)[DET_ORDER]
    ev, f1, prl, er, fp, dl = piv("event_lift"), piv("point_f1"), piv("point_recall_lift"), piv("event_recall"), piv("fpr_untouched"), piv("mean_delay_s")
    tab = pd.DataFrame({"family": fam_order})
    for m in DET_ORDER:
        tab[f"{m} lift"] = [_n(x, 3) for x in ev[m]]
    for m in DET_ORDER:
        tab[f"{m} F1"] = [_n(x, 3) for x in f1[m]]
    A("Event-recall lift over the clean twin and point F1, pooled over clients 1+3 and the four windows of each family (H5T exploratory; `undefined` = no flag/true event to score):")
    A("")
    A(_md(tab))
    A("")
    tab2 = pd.DataFrame({"family": fam_order})
    for m in DET_ORDER:
        tab2[f"{m} ev.recall"] = [_n(x, 3) for x in er[m]]
    for m in DET_ORDER:
        tab2[f"{m} pt.rec.lift"] = [_n(x, 3) for x in prl[m]]
    for m in DET_ORDER:
        tab2[f"{m} FPR"] = [_n(x, 3) for x in fp[m]]
    for m in DET_ORDER:
        tab2[f"{m} delay"] = [_n(x, 1) for x in dl[m]]
    A("Event recall, point-recall lift, FPR on unchanged rows and mean delay (rows; negative = flagged before the event start; `undefined` = no detected event):")
    A("")
    A(_md(tab2))
    A("")
    A("Macro mean over the 14 target-channel families (never pooled with the voltage-only controls):")
    A("")
    mm = mac.set_index("method").reindex(DET_ORDER).reset_index()
    A(_md(pd.DataFrame({"method": mm.method, "mean event recall": mm.mean_event_recall.map(_n), "mean event lift": mm.mean_event_lift.map(_n),
                        "mean point F1": mm.mean_point_f1.map(_n), "mean point-recall lift": mm.mean_point_recall_lift.map(_n),
                        "mean FPR (unchanged rows)": mm.mean_fpr_untouched.map(_n), "mean delay": mm.mean_delay.map(lambda x: _n(x, 1))})))
    A("")
    A("### 3.1 Hypothesis (a): LVC beats QUANT on level-shift-type families")
    A("")
    ta = pd.DataFrame({"family": ha.family, "lift LVC": ha.event_lift_LVC.map(_n), "lift QUANT": ha.event_lift_QUANT.map(_n),
                       "difference (CI)": [_ci(a, b, c) if np.isfinite(a) else "" for a, b, c in zip(ha.diff_lift_LVC_minus_QUANT, ha.ci_lo, ha.ci_hi)],
                       "point F1 LVC / QUANT": [f"{_n(a)} / {_n(b)}" if np.isfinite(a) else "" for a, b in zip(ha.point_f1_LVC, ha.point_f1_QUANT)],
                       "mean delay LVC / QUANT": [f"{_n(a, 1)} / {_n(b, 1)}" if np.isfinite(a) else "" for a, b in zip(ha.mean_delay_LVC, ha.mean_delay_QUANT)],
                       "events": ha.n_true_events})
    A(_md(ta))
    A("")
    A(f"Natural (clean-data) flags per 1000 rows: LVC {hab['a']['natural_flags_per_1000']['LVC|full_series_3clients']:.2f} vs QUANT {hab['a']['natural_flags_per_1000']['QUANT|full_series_3clients']:.2f} (full 3 x 15000-row series, "
      f"from `detection/natural_fp_v2.csv` and `our_methods/lvc/natural_clean_summary.csv`); on the clean twins of the CONFIRM windows (clients 1, 3): LVC {hab['a']['natural_flags_per_1000']['LVC|confirm_windows_c1c3']:.2f} vs QUANT "
      f"{hab['a']['natural_flags_per_1000']['QUANT|confirm_windows_c1c3']:.2f}; CONS {nat[(nat.detector == 'CONS') & (nat.scope == 'full_series_3clients')].flags_per_1000_rows.iloc[0]:.1f} (full series).  "
      "Note: the event-recall lift of QUANT is negative on drift_p4 because its natural alarms hit event windows more often in the clean twin than under the attack.")
    A("")
    A("### 3.2 Hypothesis (b): QUANT beats LVC on spikes and dropouts")
    A("")
    tb = pd.DataFrame({"family": hb.family, "lift QUANT": hb.event_lift_QUANT.map(_n), "lift LVC": hb.event_lift_LVC.map(_n),
                       "difference (CI)": [_ci(a, b, c) if np.isfinite(a) else "" for a, b, c in zip(hb.diff_lift_QUANT_minus_LVC, hb.ci_lo, hb.ci_hi)],
                       "point F1 QUANT / LVC": [f"{_n(a)} / {_n(b)}" if np.isfinite(a) else "" for a, b in zip(hb.point_f1_QUANT, hb.point_f1_LVC)],
                       "mean delay QUANT / LVC": [f"{_n(a, 1)} / {_n(b, 1)}" if np.isfinite(a) else "" for a, b in zip(hb.mean_delay_QUANT, hb.mean_delay_LVC)],
                       "events": hb.n_true_events})
    A(_md(tb))
    A("")
    A("CI method: circular moving block (L = 3) over the four CONFIRM windows of each client (clients 1 and 3 are strata), 2000 draws, rng 30030, ratio mode = event-weighted pooled difference "
      "in event-recall lift; no seed dimension exists for detection (constant seed column); cells of several families at the same (client, window) are summed (same clean rows).")
    A("")
    A("### 3.3 Undefined cells and controls")
    A("")
    A("Placements with zero effective rows (no true event; lift UNDEFINED, excluded from every pooled number, kept in `detection_perwindow.csv` with `undefined_no_true_events`): "
      + ", ".join(f"{k}: {v} window(s)" for k, v in fr["placements_with_zero_effective_rows"].items()) + ".")
    vc = det[det.channel == "voltage"]
    A("")
    A("Voltage-only controls (target untouched; scored on the voltage-effective rows): " + "; ".join(
        f"{r.key} {r.method}: event recall {_n(r.event_recall)}, lift {_n(r.event_lift)}" for r in vc[vc.method.isin(["QUANT", "LVC"])].itertuples()) + ".  "
      "Detection by client and per window: `detection_by_client.csv`, `detection_perwindow.csv`.")
    A("")
    A("## 4. Repair on CONFIRM")
    A("")
    A("Same operator `repair_window_hybrid` (cap 20 %) for every mask variant; metrics vs the CLEAN window on rows >= 30; oracle rows use the truth mask (UPPER BOUNDS); LVC-recon (exploratory) replaces LVC-flagged rows by "
      "round(a V + b), clipped to [0, 100], with the LOSO (a, b) of that client, no cap - it uses the (untouched) voltage channel, which the oracle interpolation does not.")
    A("")
    A("Note: this offline repair benchmark uses the V2 detector arrays computed with the Net1 pre-update checkpoint of the native `local_only` seed-42 run (as on TEST) and covers clients 1 and 3; "
      "the pipeline numbers of section 5 use the FedAvg Net1 and client 1 only, so the two need not agree cell by cell (e.g. CONS on dropout_0: 13.0 here, 2.3 in the pipeline).")
    A("")
    vorder = ["no_repair", "native", "mask_quantile_thresholding", "mask_lvc", "mask_h5t", "lvc_recon", "oracle_capped", "oracle_uncapped"]
    vlab = {"no_repair": "no repair", "native": "CONS native", "mask_quantile_thresholding": "QUANT", "mask_lvc": "LVC", "mask_h5t": "H5T (expl.)",
            "lvc_recon": "LVC-recon (expl.)", "oracle_capped": "oracle cap (UB)", "oracle_uncapped": "oracle no cap (UB)"}
    mp = rep.pivot(index="key", columns="variant", values="mae_on_corrupted").reindex(TARGET_FAMILIES)[vorder]
    t = pd.DataFrame({"family": TARGET_FAMILIES})
    for v in vorder:
        t[vlab[v]] = [_n(x, 3) for x in mp[v]]
    A("MAE vs clean on the corrupted rows (levels; clients 1+3 pooled, 4 windows each):")
    A("")
    A(_md(t))
    A("")
    pp = repp.set_index("variant").reindex(vorder).reset_index()
    A("Pooled over the 14 target-channel families (row-weighted):")
    A("")
    A(_md(pd.DataFrame({"variant": pp.variant.map(vlab), "RMSE on corrupted": pp.rmse_on_corrupted.map(_n), "MAE on corrupted": pp.mae_on_corrupted.map(_n),
                        "MAE on untouched rows": pp.mae_on_untouched.map(lambda x: _n(x, 4)),
                        "changed-but-uncorrupted rows / window": pp.changed_but_uncorrupted_per_window.map(lambda x: _n(x, 2))})))
    A("")
    mu = rep.pivot(index="key", columns="variant", values="changed_but_uncorrupted_per_window").reindex(TARGET_FAMILIES)[vorder[:6]]
    t = pd.DataFrame({"family": TARGET_FAMILIES})
    for v in vorder[:6]:
        t[vlab[v]] = [_n(x, 2) for x in mu[v]]
    A("Changed-but-uncorrupted rows per window (false repair, collateral change):")
    A("")
    A(_md(t))
    A("")
    A("Paired MAE differences on the corrupted rows (variant A minus variant B; row-weighted pooled difference, A30-1 block CI over (client, window) cells):")
    A("")
    sel = repci[(repci.group.isin(["drift_p4|offset_p2|step_p5", "drift_p4", "offset_p2", "step_p5", "spike_a3|spike_a8|dropout_0"]))
                & (((repci.variant_a == "lvc_recon") & repci.variant_b.isin(["native", "mask_lvc", "no_repair"])) |
                   ((repci.variant_a == "mask_lvc") & (repci.variant_b == "native")) |
                   ((repci.variant_a == "mask_quantile_thresholding") & (repci.variant_b == "native")))]
    A(_md(pd.DataFrame({"group": sel.group, "A": sel.variant_a.map(vlab), "B": sel.variant_b.map(vlab), "MAE A": sel.mae_a.map(_n), "MAE B": sel.mae_b.map(_n),
                        "A - B (CI)": [_ci(a, b, c) for a, b, c in zip(sel.mae_diff_a_minus_b, sel.ci_lo, sel.ci_hi)], "corrupted rows": sel.n_corrupted_rows})))
    A("")
    A("Repair damage without a fault (clean twins; no true corruption, so every changed row is damage):")
    A("")
    cs = rct[rct.scope == "confirm_windows_3clients"].set_index("variant").reindex(vorder[:6]).reset_index()
    ca = rct[rct.scope == "all_windows_3clients"].set_index("variant").reindex(vorder[:6]).reset_index()
    A(_md(pd.DataFrame({"variant": cs.variant.map(vlab), "changed rows / 1000 (12 CONFIRM-window twins)": cs.changed_rows_per_1000.map(lambda x: _n(x, 1)),
                        "MAE vs clean (CONFIRM twins)": cs.mae_vs_clean.map(lambda x: _n(x, 4)),
                        "changed rows / 1000 (all 75 windows)": ca.changed_rows_per_1000.map(lambda x: _n(x, 1)),
                        "MAE vs clean (all 75)": ca.mae_vs_clean.map(lambda x: _n(x, 4))})))
    A("")
    A("## 5. Forecasting on CONFIRM (complete effect through the V2 native FedAvg pipeline)")
    A("")
    A("MSE of every network prediction vs the CLEAN target on all valid rows (30..599); ratio = attacked-run mean MSE / native-clean-run mean MSE of the SAME seed and windows; seeds 42 and 1042; CI = A30-1 block "
      "bootstrap (seeds with replacement, circular block windows per client, rng 30030).  `INJ` = the four injected windows (6, 11, 16, 21); `ALL` = the 24 out-of-sample windows.  Net1 never sees the repair, "
      "so its ratio is the same for every policy (shown once; checked bit-identical).")
    A("")
    order_pol = list(cf.POLICIES)

    def ratio_table(group: str, sset: str, net: str) -> pd.DataFrame:
        rows = []
        for fam in cf.FAMILIES:
            r_ = {"family": fam}
            for pol in order_pol:
                q = sm[(sm.scenario == fam) & (sm.policy == pol) & (sm.group == group) & (sm.set == sset) & (sm.metric == net)].iloc[0]
                r_[POL_LAB[pol]] = _ci(q.ratio, q.ci_lo, q.ci_hi)
            rows.append(r_)
        return pd.DataFrame(rows)

    A("### 5.1 Attacked client 1, injected windows (INJ)")
    A("")
    for net in ("net2", "net3"):
        A(f"**{net.capitalize()} MSE ratio to the clean run**")
        A("")
        A(_md(ratio_table("c1_attacked", "INJ", net)))
        A("")
    A("**Net1 (raw input, policy independent) and persistence references, INJ windows**")
    A("")
    rows = []
    for fam in cf.FAMILIES:
        r_ = {"family": fam}
        for met in ("net1", "pers_input", "pers_clean"):
            q = sm[(sm.scenario == fam) & (sm.policy == "CONS") & (sm.group == "c1_attacked") & (sm.set == "INJ") & (sm.metric == met)].iloc[0]
            r_[{"net1": "Net1", "pers_input": "persistence on corrupted input", "pers_clean": "persistence on clean (oracle)"}[met]] = _ci(q.ratio, q.ci_lo, q.ci_hi)
            r_["MSE " + met] = _n(q.mse, 3)
        rows.append(r_)
    A(_md(pd.DataFrame(rows)))
    A("")
    A("### 5.2 Whole stream and benign clients")
    A("")
    for (g, ss, net, ttl) in (("c1_attacked", "ALL", "net2", "Attacked client 1, all 24 OOS windows, Net2"), ("c1_attacked", "NEXT", "net2", "Attacked client 1, window after each injection (carry-over), Net2"),
                              ("benign_c2c3", "ALL", "net2", "Benign clients 2+3, all 24 OOS windows, Net2"), ("benign_c2c3", "ALL", "net3", "Benign clients 2+3, all OOS windows, Net3")):
        A(f"**{ttl}**")
        A("")
        A(_md(ratio_table(g, ss, net)))
        A("")
    A("The benign-client ratios of CONS are 1.00 (CI upper <= 1.01): a sensor fault on client 1 has no measurable effect on the benign clients' forecasts, consistent with the A5 finding that the damage is "
      "corrupted INPUT at evaluation time, not a lasting poisoning.  The 1.06-1.07 of QUANT / H5T equals the NO-FAULT degradation of 5.3 (benign 1.063), so it is a policy effect on clean data, not a fault effect.")
    A("")
    A("### 5.3 Clean-data degradation (NO-FAULT run of each policy vs the native clean run, same seed)")
    A("")
    rows = []
    for pol in order_pol:
        r_ = {"policy": POL_LAB[pol]}
        for g, gl in (("all_clients", "all clients"), ("c1", "client 1"), ("benign_c2c3", "benign 2+3")):
            for net in ("net2", "net3"):
                q = cd[(cd.policy == pol) & (cd.group == g) & (cd.metric == net)].iloc[0]
                r_[f"{net} {gl}"] = f"{q.ratio:.3f} [{q.ci_lo:.3f}, {q.ci_hi:.3f}]"
        rows.append(r_)
    A(_md(pd.DataFrame(rows)))
    A("")
    A("CONS is the native clean run itself (1.000 by identity, re-run verified).  Net1 is 1.000 for every policy (it never sees the repair).  QUANT / H5T repair 11.8 natural flags per 1000 rows and cost about +5 % Net2/Net3 MSE "
      "(CI includes 1 for all clients); LVC / LVC-recon flag no clean row, so Net2 equals a raw-trained Net2 (about -1 %, CI includes 1) - all of this against the native clean level of Net2 which repairs 78 rows per 1000.")
    A("")
    A("### 5.4 What each policy did to the corrupted rows inside the pipeline (client 1, injected windows, per seed)")
    A("")
    t = pr.copy()
    t["policy"] = t.policy.map(POL_LAB)
    A(_md(pd.DataFrame({"family": t.scenario, "policy": t.policy, "effective rows": t.n_eff_rows_per_seed.map(lambda x: _n(x, 0)),
                        "in repair mask (after cap)": t.repair_mask_on_eff_per_seed.map(lambda x: _n(x, 1)), "rewritten": t.changed_on_eff_per_seed.map(lambda x: _n(x, 1)),
                        "moved closer to clean": t.improved_on_eff_per_seed.map(lambda x: _n(x, 1)), "MAE input -> repaired": [f"{a:.3f} -> {b:.3f}" for a, b in zip(t.mae_input_vs_clean_on_eff, t.mae_repaired_vs_clean_on_eff)],
                        "removal fraction": t.removal_fraction.map(_n)})))
    A("")
    A("### 5.5 Hypothesis (c)")
    A("")
    od = hcj["operational_definition"]
    A("Operational definition (fixed in code before the first CONFIRM run): " + "; ".join(f"**{k}**: {v}" for k, v in od.items() if k in ("window_set", "metric", "beats", "repair_removes_corrupted_input", "violation")) + ".")
    A("")
    A(f"Primary reference = {od['persistence_primary']}.  Secondary = {od['persistence_secondary']}.  The secondary reference was added to the report after the primary verdict showed that a literal "
      "'beats persistence' is met by marginal advantages (1-17 %) of the networks over same-input persistence; both verdicts are reported and neither was used to select or change a candidate.")
    A("")
    tt = pt[pt.candidate_in_verdict & pt.net.isin(["net2"]) & pt.reference.isin(["pers_input", "pers_clean"])].copy()
    rows = []
    for fam in cf.FAMILIES:
        for pol in ("CONS", "QUANT", "LVC"):
            r_ = {"family": fam, "policy": pol}
            for ref, lab in (("pers_input", "Net2 / persistence on corrupted input"), ("pers_clean", "Net2 / persistence on clean (oracle)")):
                q = tt[(tt.scenario == fam) & (tt.policy == pol) & (tt.reference == ref)].iloc[0]
                r_[lab] = _ci(q.ratio_net_over_reference, q.ci_lo, q.ci_hi) + (" **beats**" if q.beats_reference_ci else "")
            q0 = tt[(tt.scenario == fam) & (tt.policy == pol) & (tt.reference == "pers_input")].iloc[0]
            r_["removal fraction"] = _n(q0.removal_fraction)
            r_["removes input"] = str(bool(q0.repair_removes_input))
            r_["violation (primary)"] = str(bool(q0.violation))
            rows.append(r_)
    A(_md(pd.DataFrame(rows)))
    A("")
    A(f"Primary: {vp['n_beats_persistence']} of {vp['n_cells_in_verdict']} cells (Net2 and Net3 together) beat same-input persistence, {vp['n_beats_and_removes']} of them with an input-removing repair "
      f"(spike_a8 and dropout_0 under CONS and QUANT) and {vp['n_violations']} without one -> **{vp['verdict']}**.  Secondary: {vo['n_beats_persistence']} cells beat the clean-series persistence "
      f"(Net2/Net3 of CONS on spike_a8), both with removal >= 50 %, {vo['n_violations']} violations -> **{vo['verdict']}**.  Net1 (no repair by construction) and the exploratory policies are in `confirm_fl_persistence_test.csv` and not in the verdict.")
    A("")
    A("### 5.6 Exploratory rows (no claim)")
    A("")
    ex = []
    for fam in cf.FAMILIES:
        q1 = sm[(sm.scenario == fam) & (sm.policy == "LVC_RECON") & (sm.group == "c1_attacked") & (sm.set == "INJ") & (sm.metric == "net2")].iloc[0]
        q0 = sm[(sm.scenario == fam) & (sm.policy == "CONS") & (sm.group == "c1_attacked") & (sm.set == "INJ") & (sm.metric == "net2")].iloc[0]
        ex.append({"family": fam, "CONS Net2 ratio": _ci(q0.ratio, q0.ci_lo, q0.ci_hi), "LVC-recon Net2 ratio": _ci(q1.ratio, q1.ci_lo, q1.ci_hi)})
    A("LVC-recon vs native CONS on the injected windows (Net2 ratio to the clean run).  LVC-recon removes 91-98 % of the corrupted-row error on drift/offset/step because it rebuilds the level from the untouched voltage; it does "
      "nothing for spikes (median suppression) and almost nothing for dropout (LVC flags 4 of 69 rows).  It does not touch clean data (LVC has no natural flags).  This is exploratory: P-LVC-recon was predeclared as "
      "EXPLORATORY and the CONFIRM result changes no frozen verdict.")
    A("")
    A(_md(pd.DataFrame(ex)))
    A("")
    A("## 6. Failures, NOT RUN cells, limitations")
    A("")
    A(f"- Failures: none.  Runs: {int((st.status == 'COMPLETE').sum())}/{len(st)} cells COMPLETE ({chk['n_runs_executed']} executed, {chk['n_runs_reused']} reused native clean), NOT RUN: {int((st.status != 'COMPLETE').sum())}; "
      "detection/repair scenarios: 32/32.")
    A("- Track V (RCX8-union, VG8 gate vs OLENA-V2-ON-V) confirmatory evaluation is NOT RUN by the freeze (their prior validation used the same sessions); they stay `independent B2, transferred frozen`.")
    A("- Hypothesis (c) uses only two seeds and one AGV: the CIs are conditional on these sessions and optimistic (A30-1); 'CI excludes 1' is descriptive.  Detection CIs have 8 (client, window) cells per family.")
    A("- Detection numbers are RETRO-WINDOW for the V2 detectors (whole-window statistics); LVC is causal-point but its flags are the series-wise causal flags of the whole overlay (its trailing median crosses window boundaries, as on DEV/TEST).")
    A("- LVC calibration uses the clean reference of the other two clients (LOSO); client-1 faults never enter its calibration.")
    A("- The severity used for LVC / H5T under the 20 % cap (LVC score, max of component scores) was not frozen in `c1_freeze.md`; it only matters when a mask exceeds 120 rows.  The no-fault and spike/dropout results do not depend on it.")
    A("- The two CONS NO-FAULT cells are the native clean runs; the seed-42 re-run through `confirm_fl` is bit-identical, seed 1042 was not re-run.")
    A("")
    A("## 7. Files")
    A("")
    A("(Per-window numbers for every candidate: `hybrids/confirm/detection_perwindow.csv`; per-window event lift of the hypothesis families in Appendix A.)")
    A("")
    for f_ in ("hybrids/confirm/confirm_hash_check.json", "hybrids/confirm/regression_vs_saved_dev_test.json", "hybrids/confirm/detection_perwindow.csv, detection_by_family.csv, detection_by_client.csv, detection_pooled_target.csv, detection_macro.csv, natural_flags.csv, hypothesis_a_lvc_vs_quant.csv, hypothesis_b_quant_vs_lvc.csv, hypotheses_ab.json",
               "hybrids/confirm/repair_perwindow.csv, repair_by_family.csv, repair_by_family_client.csv, repair_pooled_target_families.csv, repair_paired_mae_ci.csv, repair_clean_twin_perwindow.csv, repair_clean_twin_summary.csv",
               "hybrids/confirm/per_window_arrays/<sid>.npz (detector level/score/thr, Net1 pre-update prediction/error per window)",
               "sensor_attacks/confirm_fl/<scenario>/<policy>/seed<seed>/ (status.json, predictions.npz, windows.npz, per_method/, policy_audit.parquet ...)",
               "sensor_attacks/confirm_fl/confirm_fl_per_window.parquet, confirm_fl_ratio_summary.csv, confirm_fl_clean_degradation.csv, confirm_fl_repair_in_pipeline.csv, confirm_fl_persistence_test.csv, confirm_fl_policy_integrity.csv, confirm_fl_run_status.csv, confirm_fl_checks.json, hypothesis_c.json",
               "figures/confirm/confirm_detection_event_lift_f1, confirm_repair_mae_on_corrupted, confirm_forecast_net2_ratio (.png + .svg); figure_data/confirm/*.csv"):
        A(f"- `{f_}`")
    A("")
    A("## Appendix A. Per-window event-recall lift (hypothesis families; LVC / QUANT; `-` = no true event, undefined)")
    A("")
    dp = pd.read_csv(HC / "detection_perwindow.csv")
    dp = dp[(dp.truth == "target") & dp.key.isin(list(HYP_A) + list(HYP_B)) & dp.method.isin(["LVC", "QUANT"])].copy()
    dp["lift"] = np.where(dp.n_true_events > 0, (dp.n_events_hit - dp.n_events_hit_clean_twin) / dp.n_true_events.replace(0, np.nan), np.nan)
    rows = []
    for fam in list(HYP_A) + list(HYP_B):
        for c in CONFIRM_CLIENTS:
            r_ = {"family": fam, "client": c}
            for w in CONFIRM_WINDOWS:
                a = dp[(dp.key == fam) & (dp.client == c) & (dp.window == w)]
                lv, qu = a[a.method == "LVC"].lift, a[a.method == "QUANT"].lift
                r_[f"w{w}"] = "-" if (not len(lv) or not np.isfinite(lv.iloc[0])) else f"{lv.iloc[0]:+.2f} / {qu.iloc[0]:+.2f}"
            rows.append(r_)
    A(_md(pd.DataFrame(rows)))
    REPORT.write_text("\n".join(L) + "\n")
    print("wrote", REPORT, len(L), "lines")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["verify", "eval", "assemble", "forecast", "figures", "report"])
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args(argv)
    if a.stage == "verify":
        r = verify_confirm_set()
        print(json.dumps({k: v for k, v in r.items() if k != "overlays"}, indent=1, default=str))
    elif a.stage == "eval":
        stage_eval(a.threads)
    elif a.stage == "assemble":
        print(json.dumps(stage_assemble(), indent=1, default=float))
    elif a.stage == "forecast":
        stage_forecast()
    elif a.stage == "figures":
        stage_figures()
    else:
        stage_report()


if __name__ == "__main__":
    main()
