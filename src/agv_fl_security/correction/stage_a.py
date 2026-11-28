"""Change 31 / Stage A: OFFLINE repair-only evaluator (deterministic, no seed dimension).

Protocol: ``docs/CHANGE31_PROTOCOL.md`` §3-§6.  ONE implementation of every policy:
``correction.routing.apply_policy`` with the notebook's own ``repair_window_hybrid`` (hash-verified V2 namespace of ``Engine30``).

Per overlay scenario and injected (client, window):
  * detector arrays on the (possibly corrupted) window exactly as Change 30 ``confirm_eval.run_scenario`` computes them:
    ``Engine30.step`` = notebook ``lstm_window_predict_and_metrics`` with the Net1 PRE-UPDATE checkpoint of the native
    ``local_only`` seed-42 run -> ``detect_enabled_methods`` (Quantile score, Consensus score, ``pre_pred``);
    LVC flags / scores series-wise (``detection.lvc.flags``) with the LOSO calibration of the C29 clean reference;
  * every policy of ``routing.POLICIES_B + routing.POLICIES_A_EXTRA`` through ``routing.apply_policy``;
  * repair metrics (``repair_bench._metrics``: SAE/SSE vs CLEAN before/after on EFFECTIVE rows >= lstm_seq_len, untouched rows,
    changed-but-uncorrupted rows ...) + per-cell sums for later ratio bootstraps + routing audit counts + reconstruction delay;
  * detection metrics (``injection.screen.window_metrics``) of the flag sets QUANT, CONS, LVC and union(QUANT, LVC).
Voltage-only controls (channel == voltage): the repair "evaluation rows" E are the V-CORRUPTED rows (voltage EFFECTIVE mask); the
target is untouched there, so the clean level is the reference and ``sae_all_after`` is the damage over every valid row.
For target-channel families E = the target EFFECTIVE mask.

Plus the full clean series (3 clients x 25 windows, no injection): per policy rows changed per 1000, MAE vs clean, guard activations,
and the client-2 knee (windows 21-25).

    python -m agv_fl_security.correction.stage_a --set dev|c30confirm|confirm31 [--stage all|scenarios|clean|assemble]
        [--threads 3] [--only SUBSTR ...] [--force]

Resumable: ``<out>/_parts/<scenario>.json`` is reused only if its recorded overlay sha256, policy list, Stage A version AND code
fingerprint (``freeze_guard``: sha256 over the protocol section 11.4 file list) match.  Every overlay is hash-verified (against its
freeze file) before use.  ``--set confirm31`` additionally runs ``freeze_guard.verify`` (protocol section 11.4): any code / protocol
change after the CONFIRM31 freeze refuses to run.
"""
from __future__ import annotations

from agv_fl_security.detection import detect_bench as db  # noqa: E402  (sets the thread env from --threads before numpy / torch)

import argparse  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import screen as scr  # noqa: E402
from agv_fl_security.injection import synthetic as syn  # noqa: E402
from agv_fl_security.detection import hybrid_screen as hs  # noqa: E402
from agv_fl_security.detection import lvc as LV  # noqa: E402
from agv_fl_security.detection import repair_bench as rb  # noqa: E402
from agv_fl_security.correction import freeze_guard as fg  # noqa: E402
from agv_fl_security.correction import overlays31 as ov31  # noqa: E402
from agv_fl_security.correction import routing  # noqa: E402

C30, C29, C31 = db.C30, db.C29, ov31.C31
WIN, NW = syn.WINDOW, syn.N_WINDOWS
Q_NAME, CONS_NAME = "Quantile Thresholding", "Local-Vol Corridor Consensus"
POLICIES: Tuple[str, ...] = tuple(routing.POLICIES_B) + tuple(routing.POLICIES_A_EXTRA)
FLAGSETS = ("QUANT", "CONS", "LVC", "UNION_QL")
STAGE_A_VERSION = 2                  # 2: parts record the code fingerprint; the clean series adds n_c31_added_to_quant / n_lvc_not_in_quant
RECON_TOL = 0.5                      # reconstruction delay: first event row with |repaired - clean| <= 0.5
KNEE_CLIENT0, KNEE_WINDOWS = 1, (21, 22, 23, 24, 25)
OUT_DIRS = {"dev": C31 / "dev_check" / "stage_a_dev", "c30confirm": C31 / "dev_check" / "stage_a_c30confirm",
            "confirm31": C31 / "stage_a"}


def sha256_file(p: Path) -> str:
    return ov31.sha256_file(p)


@functools.lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """sha256 over the frozen-code file list (``freeze_guard.CODE_FILES``); stored in every Stage A part and checked on resume."""
    return fg.current_fingerprint()


# ================================================================================================= overlay registries
def registry(set_name: str) -> List[Tuple[Path, Dict[str, str]]]:
    """[(overlay root, {scenario_id: expected sha256})] for a named overlay set; the expected hashes come from the freeze files."""
    if set_name == "dev":
        c29_all = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())["overlay_sha256"]
        dev = {k: v for k, v in c29_all.items() if "__dev__" in k}
        extra = json.loads((ov31.DEV_EXTRA / "dev_extra_sha256.json").read_text())["overlay_sha256"]
        return [(C29, dev), (ov31.DEV_EXTRA, extra)]
    if set_name == "c30confirm":
        root = C30 / "sensor_attacks" / "overlays_confirm"
        return [(root, json.loads((C30 / "protocols" / "confirm_freeze.json").read_text())["overlay_sha256"])]
    if set_name == "confirm31":
        if not ov31.FREEZE.exists():
            raise FileNotFoundError(f"{ov31.FREEZE} not found: CONFIRM31 is not frozen yet (Stage A on CONFIRM31 is not allowed)")
        fg.verify(ov31.FREEZE)                                          # code / protocol hashes (protocol section 11.4); raises on mismatch
        ov31.verify_confirm31(out=ov31.CONFIRM31, freeze_path=ov31.FREEZE, strict=True)   # full hash gate before any evaluation
        return [(ov31.CONFIRM31, json.loads(ov31.FREEZE.read_text())["overlay_sha256"])]
    raise ValueError(set_name)


def load_verified(root: Path, sid: str, want: str) -> Dict[str, Any]:
    ov = syn.load_overlay(root, sid)
    got = syn.overlay_sha256(ov)
    if got != want or ov["meta"]["sha256"] != want:
        raise RuntimeError(f"overlay {sid} sha256 mismatch: recomputed {got}, meta {ov['meta']['sha256']}, expected {want}")
    if not (np.array_equal(ov["mask_effective"], ov["target"] != ov["clean_target"])
            and np.array_equal(ov["mask_voltage_effective"], ov["voltage"] != ov["clean_voltage"])):
        raise RuntimeError(f"overlay {sid}: effective masks are not corrupted != clean")
    return ov


# ================================================================================================= context
class Ctx:
    """Engine (verbatim V2 namespace + Net1 checkpoints), clean twin replay and the frozen LVC LOSO calibrations."""

    def __init__(self, threads: int = 3):
        self.eng = db.Engine30(c30_root=C30, threads=threads)
        self.ns, self.cfg = self.eng.ns, self.eng.cfg
        self.clean = db.load_clean_replay()
        self.methods = [str(m) for m in self.clean["methods"]]
        assert self.methods == list(self.eng.methods)
        self.qi, self.ci = self.methods.index(Q_NAME), self.methods.index(CONS_NAME)
        self.levels, self.volts = LV._load_clean(C29)
        self.cals = [LV.calibrate_loso(self.levels, self.volts, c) for c in range(3)]
        self.lvc_clean = [LV.flags(self.levels[c], self.volts[c], self.cals[c]) for c in range(3)]
        self.valid = np.arange(WIN) >= self.cfg.lstm_seq_len


def recon_delay(out: np.ndarray, clean: np.ndarray, eff: np.ndarray, tol: float = RECON_TOL) -> Dict[str, float]:
    """Per event of the EFFECTIVE mask (``syn.effective_events``, merge gap 2): first row r in [s, e) with |out_r - clean_r| <= tol;
    delay = r - s.  Events never recovered are counted separately."""
    ev = syn.effective_events(eff, 2)
    d: List[int] = []
    for (s, e) in ev:
        ok = np.flatnonzero(np.abs(np.asarray(out)[s:e] - np.asarray(clean)[s:e]) <= tol)
        if len(ok):
            d.append(int(ok[0]))
    return {"n_events_E": len(ev), "n_events_recovered": len(d), "n_events_never": len(ev) - len(d),
            "recon_delay_sum": float(np.sum(d)) if d else 0.0}


def run_policies(ctx: Ctx, x: np.ndarray, v: np.ndarray, q: np.ndarray, cs: np.ndarray, lf: np.ndarray, ls: np.ndarray,
                 cal: LV.LVCCal, pred: np.ndarray, truth: np.ndarray,
                 policies: Sequence[str] = POLICIES, oracle_sev: Optional[np.ndarray] = None) -> Dict[str, Tuple[np.ndarray, Dict[str, Any]]]:
    out = {}
    for p in policies:
        out[p] = routing.apply_policy(p, x, v, cfg=ctx.cfg, repair_fn=ctx.ns.repair_window_hybrid, q_score=q, cons_score=cs,
                                      lvc_flag=lf, lvc_score=ls, a=cal.a, b=cal.b, truth_mask=truth, lstm_pred_series=pred,
                                      oracle_severity=oracle_sev)
    return out


def _policy_row(policy: str, rep: np.ndarray, info: Dict[str, Any], x: np.ndarray, cln: np.ndarray, E: np.ndarray, eff_t: np.ndarray,
                valid: np.ndarray, v: np.ndarray, cal: LV.LVCCal, MQ: np.ndarray, ML: np.ndarray, channel: str = "target") -> Dict[str, Any]:
    n_masked = int(info["n_recon"] + info["n_native_repaired"])
    m = rb._metrics(rep, x, cln, E, valid, np.ones(len(x), dtype=bool), n_masked)
    m.pop("n_changed_outside_mask")                                  # needs the per-policy capped mask: not meaningful here
    P = routing.v_plausible(v, cal.a, cal.b)
    ov_rows = MQ & ML & P
    rec_vals = routing.recon_values(v, cal.a, cal.b)
    changed = rep != x
    err_all, e0_all = rep - cln, x - cln
    row = dict(m)
    row.update({
        "n_masked_after_cap": n_masked,
        "n_valid": int(valid.sum()), "sae_all_before": float(np.abs(e0_all[valid]).sum()), "sae_all_after": float(np.abs(err_all[valid]).sum()),
        "sse_all_after": float((err_all[valid] ** 2).sum()),
        "n_changed_target_rows": int(changed.sum()),                 # every changed row is target damage for the voltage controls
        "n_changed_but_untouched_target": int((changed & ~eff_t).sum()),
        "n_overlap_QL": int((MQ & ML).sum()), "n_overlap_QLP": int(ov_rows.sum()),
        "n_overlap_changed": int((ov_rows & changed).sum()), "n_overlap_out_eq_recon": int((ov_rows & (rep == rec_vals)).sum()),
        "n_q_flag": info["n_q_flag"], "n_cons_flag": info["n_cons_flag"], "n_lvc_flag": info["n_lvc_flag"],
        "n_lvc_implausible_v": info["n_lvc_implausible_v"], "n_recon": info["n_recon"], "n_native_mask": info["n_native_mask"],
        "n_native_repaired": info["n_native_repaired"], "n_rows_changed_info": info["n_changed"],
    })
    if channel == "voltage":      # the level target is clean before and after the (spurious) voltage event: a delay is meaningless
        row.update({"n_events_E": len(syn.effective_events(E, 2)), "n_events_recovered": 0, "n_events_never": 0, "recon_delay_sum": float("nan")})
    else:
        row.update(recon_delay(rep, cln, E))
    return row


def _det_rows(ctx: Ctx, c0: int, w: int, sl: slice, flags_att: Dict[str, np.ndarray], eff_t: np.ndarray, eff_v: np.ndarray,
              channel: str, base: Dict[str, Any]) -> List[Dict[str, Any]]:
    clean_f = {"QUANT": ctx.clean["score"][c0, w - 1, ctx.qi] > 0, "CONS": ctx.clean["score"][c0, w - 1, ctx.ci] > 0,
               "LVC": ctx.lvc_clean[c0][0][sl]}
    clean_f["UNION_QL"] = hs.union_flags([clean_f["QUANT"], clean_f["LVC"]])
    rows = []
    truths = [("target", eff_t)] + ([("voltage", eff_v)] if channel == "voltage" else [])
    for truth, eff in truths:
        for name in FLAGSETS:
            f = flags_att[name]
            r = scr.window_metrics(f, eff, f.astype(float), clean_f[name])
            r.update(base)
            r.update(method=name, truth=truth, n_flag_clean_twin_window=int(clean_f[name].sum()),
                     flag_changed_vs_clean_twin=int((f != clean_f[name]).sum()))
            rows.append(r)
    return rows


# ================================================================================================= per-scenario evaluation
def run_scenario(ctx: Ctx, sid: str, ov: Dict[str, Any], policies: Sequence[str] = POLICIES) -> Dict[str, Any]:
    meta = ov["meta"]
    c1 = int(meta["client"])
    c0 = c1 - 1
    wins = sorted(int(w) for w in meta["windows"])
    cal = ctx.cals[c0]
    lvc_f, lvc_s = LV.flags(ov["target"], ov["voltage"], cal)
    channel = meta["channel"]
    rep_rows: List[Dict[str, Any]] = []
    det_rows: List[Dict[str, Any]] = []
    arrs: Dict[str, List[np.ndarray]] = {}

    def put(k: str, a: np.ndarray) -> None:
        arrs.setdefault(k, []).append(np.asarray(a))

    for w in wins:
        lo = (w - 1) * WIN
        sl = slice(lo, lo + WIN)
        o = ctx.eng.step(c0, w, ov["target"][sl], ov["voltage"][sl])
        x = ctx.ns._sanitize_1d(ov["target"][sl]).copy()
        v = ctx.ns._sanitize_1d(ov["voltage"][sl]).copy()
        cln = ov["clean_target"][sl].astype(np.float64)
        eff_t, eff_v = ov["mask_effective"][sl], ov["mask_voltage_effective"][sl]
        E = eff_v if channel == "voltage" else eff_t
        q, cs = o["score"][ctx.qi], o["score"][ctx.ci]
        lf, ls = lvc_f[sl], lvc_s[sl]
        MQ, ML = q > 0.0, np.asarray(lf, dtype=bool)
        base = {"scenario_id": sid, "key": meta["key"], "family": meta["family"], "group": meta["group"], "channel": channel,
                "set": meta["set"], "client": c1, "window": w}
        flags_att = {"QUANT": MQ, "CONS": cs > 0.0, "LVC": ML, "UNION_QL": MQ | ML}
        det_rows += _det_rows(ctx, c0, w, sl, flags_att, eff_t, eff_v, channel, base)
        res = run_policies(ctx, x, v, q, cs, lf, ls, cal, o["pre_pred"], eff_t, policies,
                           oracle_sev=np.abs(np.asarray(x, dtype=np.float64) - np.asarray(cln, dtype=np.float64)))
        for p, (rep, info) in res.items():
            row = {**base, "policy": p, "n_eff_target": int(eff_t.sum()), "n_eff_voltage": int(eff_v.sum())}
            row.update(_policy_row(p, rep, info, x, cln, E, eff_t, ctx.valid, v, cal, MQ, ML, channel))
            rep_rows.append(row)
            put("out__" + p, rep)
        for k, a in (("x", x), ("clean", cln), ("volt", v), ("volt_clean", ov["clean_voltage"][sl]), ("eff_t", eff_t),
                     ("eff_v", eff_v), ("q_score", q), ("cons_score", cs), ("lvc_score", ls), ("lvc_flag", ML), ("pre_pred", o["pre_pred"])):
            put(k, a)
    arrays = {"windows": np.array(wins), "policies": np.array(list(policies)), **{k: np.stack(v) for k, v in arrs.items()}}
    return {"rep": rep_rows, "det": det_rows, "arrays": arrays}


def _part_ok(f: Path, sha: str, policies: Sequence[str], code: Optional[str] = None) -> bool:
    """A stored part is reused only for the same overlay hash, Stage A version, policy list AND code fingerprint."""
    if not f.exists():
        return False
    try:
        d = json.loads(f.read_text())
    except json.JSONDecodeError:
        return False
    return (d.get("overlay_sha256") == sha and d.get("version") == STAGE_A_VERSION and d.get("policies") == list(policies)
            and d.get("code_sha256") == (code_fingerprint() if code is None else code))


def stage_scenarios(ctx: Ctx, set_name: str, out_dir: Path, only: Optional[Sequence[str]] = None, force: bool = False,
                    policies: Sequence[str] = POLICIES) -> Dict[str, Any]:
    parts = out_dir / "_parts"
    npz = out_dir / "pointwise"
    parts.mkdir(parents=True, exist_ok=True)
    npz.mkdir(parents=True, exist_ok=True)
    n_run = n_skip = 0
    t0 = time.time()
    for root, expected in registry(set_name):
        for sid, want in expected.items():
            if only and not any(s in sid for s in only):
                continue
            ov = load_verified(root, sid, want)                        # hash gate on EVERY overlay before use (also when skipping)
            f = parts / f"{sid}.json"
            if not force and _part_ok(f, want, policies) and (npz / f"{sid}.npz").exists():
                n_skip += 1
                continue
            ts = time.time()
            res = run_scenario(ctx, sid, ov, policies)
            np.savez_compressed(npz / f"{sid}.npz", **res["arrays"])
            f.write_text(json.dumps({"scenario_id": sid, "overlay_sha256": want, "version": STAGE_A_VERSION, "policies": list(policies),
                                     "code_sha256": code_fingerprint(), "root": str(root), "rep": res["rep"], "det": res["det"]}))
            n_run += 1
            print(f"[stage_a:{set_name}] {sid} {time.time() - ts:.1f}s", flush=True)
    return {"n_run": n_run, "n_skipped": n_skip, "seconds": time.time() - t0}


# ================================================================================================= clean series
def clean_series_rows(ctx: Ctx, policies: Sequence[str] = POLICIES) -> pd.DataFrame:
    """Every policy on every CLEAN window (3 clients x 25 windows): the natural behaviour (no fault, no oracle information)."""
    rows = []
    zero = np.zeros(WIN, dtype=bool)
    for c0 in range(3):
        cal = ctx.cals[c0]
        lf_all, ls_all = ctx.lvc_clean[c0]
        for w in range(1, NW + 1):
            sl = slice((w - 1) * WIN, w * WIN)
            x = ctx.ns._sanitize_1d(ctx.eng.raw[w - 1, c0]).copy()
            v = ctx.ns._sanitize_1d(ctx.eng.volt[w - 1, c0]).copy()
            assert np.array_equal(x, ctx.levels[c0][sl]) and np.array_equal(v, ctx.volts[c0][sl])
            q, cs = ctx.clean["score"][c0, w - 1, ctx.qi], ctx.clean["score"][c0, w - 1, ctx.ci]
            res = run_policies(ctx, x, v, q, cs, lf_all[sl], ls_all[sl], cal, ctx.clean["pre_pred"][c0, w - 1], zero, policies)
            MQ_c, ML_c = np.asarray(q) > 0.0, np.asarray(lf_all[sl], dtype=bool)
            added_q = int((ML_c & routing.v_plausible(v, cal.a, cal.b) & ~MQ_c).sum())   # |M_R minus M_Q|: natural flags C31 adds to QUANT
            for p, (rep, info) in res.items():
                ch = rep != x
                rows.append({"client": c0 + 1, "window": w, "policy": p, "n_rows": WIN, "n_changed": int(ch.sum()),
                             "sae_vs_clean": float(np.abs(rep - x).sum()), "n_damaging": int(ch.sum()),
                             "n_recon": info["n_recon"], "n_native_repaired": info["n_native_repaired"],
                             "n_q_flag": info["n_q_flag"], "n_cons_flag": info["n_cons_flag"], "n_lvc_flag": info["n_lvc_flag"],
                             "n_overlap_q_lvc": info["n_overlap_q_lvc"], "n_lvc_implausible_v": info["n_lvc_implausible_v"],
                             "n_c31_added_to_quant": added_q, "n_lvc_not_in_quant": int((ML_c & ~MQ_c).sum()),
                             "knee_window": bool(c0 == KNEE_CLIENT0 and w in KNEE_WINDOWS)})
    return pd.DataFrame(rows)


def clean_series_summary(df: pd.DataFrame) -> pd.DataFrame:
    scopes = {"all_3x25": df, "c1": df[df.client == 1], "c2": df[df.client == 2], "c3": df[df.client == 3],
              "c2_knee_w21_25": df[df.knee_window], "c2_non_knee_w1_20": df[(df.client == 2) & ~df.knee_window]}
    out = []
    for sc, d in scopes.items():
        g = d.groupby("policy", sort=False).agg(n_windows=("window", "size"), n_rows=("n_rows", "sum"), n_changed=("n_changed", "sum"),
                                                sae=("sae_vs_clean", "sum"), n_recon=("n_recon", "sum"),
                                                n_native_repaired=("n_native_repaired", "sum"), n_q_flag=("n_q_flag", "sum"),
                                                n_cons_flag=("n_cons_flag", "sum"), n_lvc_flag=("n_lvc_flag", "sum"),
                                                n_overlap_q_lvc=("n_overlap_q_lvc", "sum"),
                                                guard_activations_rows=("n_lvc_implausible_v", "sum"),
                                                n_c31_added_to_quant=("n_c31_added_to_quant", "sum"),
                                                n_lvc_not_in_quant=("n_lvc_not_in_quant", "sum")).reset_index()
        g["rows_changed_per_1000"] = 1000.0 * g.n_changed / g.n_rows
        g["mae_vs_clean_all_rows"] = g.sae / g.n_rows
        g.insert(0, "scope", sc)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def stage_clean(ctx: Ctx, out_dir: Path) -> pd.DataFrame:
    t0 = time.time()
    df = clean_series_rows(ctx)
    df.to_csv(out_dir / "clean_series_perwindow.csv", index=False)
    clean_series_summary(df).to_csv(out_dir / "clean_series_summary.csv", index=False)
    print(f"[stage_a] clean series done {time.time() - t0:.1f}s", flush=True)
    return df


# ================================================================================================= assembly
def load_parts(out_dir: Path, set_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    rep, det, missing = [], [], []
    for root, expected in registry(set_name):
        for sid, want in expected.items():
            f = out_dir / "_parts" / f"{sid}.json"
            if not _part_ok(f, want, POLICIES):
                missing.append(sid)
                continue
            d = json.loads(f.read_text())
            rep += d["rep"]
            det += d["det"]
    return pd.DataFrame(rep), pd.DataFrame(det), missing


def stage_assemble(out_dir: Path, set_name: str) -> Dict[str, Any]:
    rep, det, missing = load_parts(out_dir, set_name)
    rep.to_csv(out_dir / "repair_perwindow.csv", index=False)
    det.to_csv(out_dir / "detection_perwindow.csv", index=False)
    (out_dir / "missing_scenarios.json").write_text(json.dumps(missing))
    return {"n_repair_rows": len(rep), "n_detection_rows": len(det), "missing": missing}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Change 31 Stage A (offline repair-only evaluator)")
    ap.add_argument("--set", required=True, choices=sorted(OUT_DIRS))
    ap.add_argument("--stage", default="all", choices=["all", "scenarios", "clean", "assemble"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="scenario id substrings")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None, help="override the output directory")
    a = ap.parse_args(argv)
    if a.set == "confirm31":
        try:
            fg.verify(ov31.FREEZE)                                # refuse before anything is loaded or written
        except (fg.FreezeMismatch, FileNotFoundError) as e:
            raise SystemExit(f"[stage_a] REFUSED: {e}")
    out_dir = Path(a.out) if a.out else OUT_DIRS[a.set]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status: Dict[str, Any] = {"set": a.set, "version": STAGE_A_VERSION, "policies": list(POLICIES), "out_dir": str(out_dir)}
    if a.stage in ("all", "scenarios", "clean"):
        ctx = Ctx(a.threads)
        if a.stage in ("all", "scenarios"):
            status["scenarios"] = stage_scenarios(ctx, a.set, out_dir, a.only, a.force)
        if a.stage in ("all", "clean"):
            stage_clean(ctx, out_dir)
    if a.stage in ("all", "assemble", "scenarios"):
        status["assemble"] = stage_assemble(out_dir, a.set)
    status["seconds"] = time.time() - t0
    (out_dir / f"status_{a.stage}.json").write_text(json.dumps(status, indent=1, default=str))
    print(json.dumps(status, indent=1, default=str))


if __name__ == "__main__":
    main()
