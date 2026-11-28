"""Protocol B (federated, same 60 s task): Centralised / Local-only / FedAvg / FedProx x RAW / CLEANED(FO, FT) on chronological per-session splits.

Clients = the three sessions of ONE AGV. Test portions never enter any fit (scalers, gates, Olena on training segments, checkpoint selection).
Attacks hit only the client's TEST segment (labelled wrapper). Offline Olena at inference is run on the attacked test segment alone.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..article_a.archive import atomic_write_json, atomic_write_table
from ..forecast13 import quality as Q
from ..forecast13.task import load_sessions, split_rows
from ..rcr22 import arms as A22
from . import core as C
from . import lstm as L
from . import protocol as P


def setup():
    S = load_sessions()
    sp = {k: split_rows(s, P.B_FRACTIONS) for k, s in S.items()}
    return S, sp


def clean_segment(v, lo, hi, tail_start=None):
    """Olena on rows lo..hi alone (pre-tail span of the segment); returns the full-length array with the segment replaced."""
    tail_rel = None if tail_start is None or tail_start > hi else max(tail_start - lo, 0)
    rec, an = C.olena_rec(v[lo:hi + 1], tail_rel)
    out = v.copy()
    out[lo:hi + 1] = rec
    return out, an


def train_view(S, sp, variant):
    """Per client sessions whose V is replaced by the segment-wise Olena reconstruction of train and val (test untouched). raw -> originals."""
    if variant == "raw":
        return dict(S)
    contam = None
    if ":" in variant:                                              # extension X: CRAW:<scenario> / CCLEAN:<scenario> (accidental corruption of TRAIN+VAL records, seed 25201)
        variant, contam = variant.split(":")
    out = {}
    for k, s in S.items():
        v = s.v.copy()
        for seg in ("train", "val"):
            lo, hi = sp[k][seg]
            if contam:
                v[lo:hi + 1] = C.attack_in_segment(s, lo, hi, contam, 25201)[1][lo:hi + 1]
            if variant in ("FO", "FT", "CCLEAN"):
                v, _ = clean_segment(v, lo, hi, s.tail_start)
        out[k] = dataclasses.replace(s, v=v)
    return out


def b_data(S, sp, variant, family):
    """clients[c] = dict(Ztr, ytr, Zva, yva, + raw dV for validation skill); pooled scaler from TRAIN windows only."""
    view = train_view(S, sp, variant)
    parts = {}
    for k, s in S.items():
        sv = view[k]
        for seg in ("train", "val"):
            w = C.thin(C.tail_free(s, sp[k][seg]), P.TRAIN_STRIDE)
            lab_from_view = variant == "FT" or variant[0] == "C"
            y = C.ref_windows_with_labels(sv, w) if lab_from_view else w.y
            vlab = sv.v[w.rows] if lab_from_view else s.v[w.rows]
            parts[(k, seg)] = dict(X=C.make_seq(sv.t, sv.v, sv.i, sv.spd, w.rows), lvl=C.level(sv.v, w.rows), y=y, vlab=vlab)
    tr = [parts[(k, "train")] for k in S]
    sc = L.Scaler().fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["lvl"] for d in tr]))
    clients = {}
    for k in S:
        d = {}
        for seg, key in (("train", "tr"), ("val", "va")):
            p = parts[(k, seg)]
            d["Z" + key] = sc.apply(p["X"], p["lvl"], family)
            d["y" + key] = L.target(family, p["y"], p["vlab"], sc)
            d["dv" + key] = p["y"]
        clients[k] = d
    return sc, clients


def pooled(clients, key):
    return np.concatenate([clients[c][key] for c in sorted(clients)])


def train_one(method, variant, family, seed, S, sp, outdir: Path, log=print):
    """Returns {client_or_'ALL': (net, scaler)} and writes histories/round logs/checkpoints. Resumable via saved weights."""
    tag = f"B__{method}__{variant}__{family}__{seed}"
    sc, cl = b_data(S, sp, variant, family)
    (outdir / "models").mkdir(parents=True, exist_ok=True)
    (outdir / "fl_rounds").mkdir(parents=True, exist_ok=True)
    (outdir / "training").mkdir(parents=True, exist_ok=True)
    nets = {}
    t0 = time.time()
    if method == "Central":
        net, rec = L.fit_early_stop(family, pooled(cl, "Ztr"), pooled(cl, "ytr"), pooled(cl, "Zva"), pooled(cl, "yva"), seed, sc.v_sd)
        nets["ALL"] = net
        recs = {"ALL": rec}
    elif method == "Local":
        recs = {}
        for c in sorted(cl):
            net, rec = L.fit_early_stop(family, cl[c]["Ztr"], cl[c]["ytr"], cl[c]["Zva"], cl[c]["yva"], seed, sc.v_sd)
            nets[c], recs[c] = net, rec
    else:
        fl_log = []
        def ckpt(r, gm, lg):
            torch.save(gm.state_dict(), outdir / "fl_rounds" / f"{tag}__round{r:02d}.pt")
        net, info = L.fed_train(family, cl, seed, method, fl_log, ckpt, sc.v_sd)
        nets["ALL"] = net
        recs = {"ALL": dict(info, rounds=fl_log)}
        atomic_write_json(outdir / "fl_rounds" / f"{tag}__rounds.json", fl_log)
    for c, net in nets.items():
        torch.save(net.state_dict(), outdir / "models" / f"{tag}__{c}.pt")
    meta = dict(tag=tag, method=method, variant=variant, family=family, seed=seed, seconds=time.time() - t0, scaler=sc.to_json(),
                n_train={c: int(len(cl[c]["ytr"])) for c in cl}, n_val={c: int(len(cl[c]["yva"])) for c in cl}, protocol_hash=P.protocol_hash(),
                records={c: {k: v for k, v in r.items() if k != "rounds"} for c, r in recs.items()})
    atomic_write_json(outdir / "training" / f"{tag}.json", meta)
    log(f"{tag} {time.time() - t0:.0f}s " + str({c: r.get('best_epoch', r.get('best_round')) for c, r in recs.items()}))
    return nets, sc


@dataclasses.dataclass
class Gates:
    cal: object
    cs_beta: np.ndarray
    cs_thr: float
    wh_thr: float


def fit_gates(S, sp) -> Gates:
    """RCX gate calibration from the TRAIN segments only (pooled over clients) - same estimators as ``A22.make_fold``."""
    parts = [(S[k], sp[k]["train"]) for k in S]
    cal = Q.fit_calib(parts)
    D = np.vstack([A22._cs_design(s.spd, s.wl, s.wr)[lo:hi + 1] for s, (lo, hi) in parts])
    yi = np.concatenate([s.i[lo:hi + 1] for s, (lo, hi) in parts])
    beta = np.linalg.lstsq(D, yi, rcond=None)[0]
    res = lambda f: np.concatenate([f(s)[lo:hi + 1] for s, (lo, hi) in parts])  # noqa: E731
    cs = res(lambda s: A22.cs_residual(beta, s, s.i, s.spd))
    wh = res(lambda s: A22.wheel_residual(s, s.spd))
    from . import protocol as _p  # noqa: F401
    from ..rcr22 import protocol as P22
    return Gates(cal, beta, float(np.nanquantile(cs, P22.CS_Q)), float(np.nanquantile(wh, P22.CS_Q)))


def predict_client(net, sc, family, s, v, i, spd, rows):
    X = C.make_seq(s.t, v, i, spd, rows)
    out = L.predict_raw(net, sc.apply(X, C.level(v, rows), family))
    return L.to_dv(family, out, v[rows], sc)


def route_member_preds(gt: Gates, s2, rows, v, i, spd, members, scs, gate=None):
    """RCX-L in Protocol B: gates from train-segment calibration; members (Full, Vfree, Sonly) see the gate-cleaned inputs."""
    c = gate if gate is not None else Q.clean_arm("E", P.KAPPA, s2.t, v, i, spd, gt.cal)
    uI = A22._ctx_frac(s2, A22.cs_residual(gt.cs_beta, s2, i, spd) > gt.cs_thr, rows)
    uS = A22._ctx_frac(s2, A22.wheel_residual(s2, spd) > gt.wh_thr, rows)
    uV = np.clip(A22._ctx_frac(s2, ~c.trust_v, rows) - uI, 0.0, 1.0)
    pr = {k: predict_client(members[k], scs[k], k, s2, c.v, c.i, c.spd, rows) for k in ("Full", "Vfree", "Sonly")}
    return (1 - uS) * ((1 - uI) * ((1 - uV) * pr["Full"] + uV * pr["Vfree"]) + uI * pr["Sonly"]), dict(uV=uV, uI=uI, uS=uS), c


# ----------------------------------------------------------------------------- orchestration
JOBS = ([(m, v, f, sd) for f in ("Full", "V") for (m, vs) in (("Central", ("raw", "FO", "FT")), ("Local", ("raw", "FO")), ("FedAvg", ("raw", "FO", "FT")),
                                                              ("FedProx", ("raw", "FO", "FT"))) for v in vs for sd in P.TRAIN_SEEDS]
        + [(m, "raw", f, sd) for f in ("Vfree", "Sonly") for m in ("Central", "FedAvg", "FedProx") for sd in P.TRAIN_SEEDS])


def train_job(args):
    job, outdir = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.set_num_threads(2)
    S, sp = setup()
    m, v, f, sd = job
    tag = f"B__{m}__{v}__{f}__{sd}"
    if (Path(outdir) / "training" / f"{tag}.json").exists():
        return tag, "cached"
    train_one(m, v, f, sd, S, sp, Path(outdir))
    return tag, "trained"


def load_models(outdir: Path):
    """(method, variant, family, seed) -> {client|ALL: (net, scaler)} from disk."""
    out = {}
    for job in JOBS:
        m, v, f, sd = job
        tag = f"B__{m}__{v}__{f}__{sd}"
        meta = json.loads((outdir / "training" / f"{tag}.json").read_text())
        sc = L.Scaler.from_json(meta["scaler"])
        d = {}
        for k in (("session1", "session2", "session3") if m == "Local" else ("ALL",)):
            net = L.init_model(f, sd, sc.v_sd)
            net.load_state_dict(torch.load(outdir / "models" / f"{tag}__{k}.pt"))
            net.eval()
            d[k] = (net, sc)
        out[job] = d
    return out


def eval_client(c, outdir: Path, scenarios=C.ALL_SCENARIOS, seeds=P.ATTACK_SEEDS, log=print):
    from ..forecast13.features import feature_matrix
    from ..forecast13.models import HuberRidge
    from ..rcr22 import protocol as P22
    torch.set_num_threads(2)
    S, sp = setup()
    s = S[c]
    lo, hi = sp[c]["test"]
    gt = fit_gates(S, sp)
    models = load_models(outdir)
    w = C.tail_free(s, (lo, hi))
    rows = w.rows
    # Ridge reference (same stride-3 train rows, pooled TRAIN segments, alpha fixed as Change 22)
    X, y = [], []
    for k in S:
        wk = C.thin(C.tail_free(S[k], sp[k]["train"]), P.TRAIN_STRIDE)
        X.append(feature_matrix(S[k], wk.rows, "B")[0])
        y.append(wk.y)
    X, y = np.vstack(X), np.concatenate(y)
    rfull = HuberRidge(P22.RIDGE_ALPHA, P22.RIDGE_LOSS).fit(X, y)
    rvf = HuberRidge(P22.RIDGE_ALPHA, P22.RIDGE_LOSS).fit(X[:, A22.N_V:], y)
    rvo = HuberRidge(P22.RIDGE_ALPHA, P22.RIDGE_LOSS).fit(X[:, :A22.N_V], y)
    (outdir / "predictions").mkdir(parents=True, exist_ok=True)
    (outdir / "attacks").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for scen in scenarios:
        for seed in (seeds if scen != "null" else (0,)):
            f = outdir / "predictions" / f"B__{c}__{scen}__{seed}.parquet"
            if f.exists():
                continue
            s2, v, i, spd, fam = C.attack_in_segment(s, lo, hi, scen, seed)
            rec, an = clean_segment(v, lo, hi, s.tail_start)
            g = Q.clean_arm("E", P.KAPPA, s.t, v, i, spd, gt.cal)
            g_rec = Q.clean_arm("E", P.KAPPA, s.t, rec, i, spd, gt.cal)
            cols = {"win": np.arange(len(rows), dtype=np.int32), "t": s.t[rows], "v_ref": s.v[rows], "y": w.y, "a_obs": v[rows], "a_gate": g.v[rows], "a_rec": rec[rows]}
            pr = {"persist": np.zeros(len(rows))}
            Xr = feature_matrix(dataclasses.replace(s2, v=v, i=i, spd=spd), rows, "B")[0]
            pr["RIDGE_full"], pr["RIDGE_vfree"], pr["RIDGE_vonly"] = rfull.predict(Xr), rvf.predict(Xr[:, A22.N_V:]), rvo.predict(Xr[:, :A22.N_V])
            for (m, var, fm, sd), d in models.items():
                if fm in ("Vfree", "Sonly"):
                    continue
                net, sc = d.get(c, d.get("ALL"))
                tg = f"{m}_{var}_{fm}_s{sd % 100}"
                pr[tg] = predict_client(net, sc, fm, s, v, i, spd, rows)
                pr[tg + "_off"] = predict_client(net, sc, fm, s, rec, i, spd, rows)           # OFFLINE Olena reconstruction at inference
            for m in ("Central", "FedAvg", "FedProx"):
                for sd in P.TRAIN_SEEDS:
                    mem = {k: models[(m, "raw", k, sd)]["ALL"][0] for k in ("Full", "Vfree", "Sonly")}
                    scs = {k: models[(m, "raw", k, sd)]["ALL"][1] for k in ("Full", "Vfree", "Sonly")}
                    pr[f"RCX-L_{m}_s{sd % 100}"], info, _ = route_member_preds(gt, s2, rows, v, i, spd, mem, scs, g)
                    pr[f"OL+RCX-L_{m}_s{sd % 100}"], _, _ = route_member_preds(gt, s2, rows, rec, i, spd, mem, scs, g_rec)
                    if m == "FedAvg" and sd == P.TRAIN_SEEDS[0]:
                        cols["u_V"], cols["u_I"], cols["u_S"] = info["uV"], info["uI"], info["uS"]
            for k, p in pr.items():
                cols[f"p_{k}"] = np.asarray(p, np.float32)
            masks = C.channels_changed(s, s2, v, i, spd)
            cols["m_V"], cols["m_I"] = masks["V"][rows], masks["I"][rows]
            atomic_write_table(f, pd.DataFrame(cols))
            np.savez_compressed(outdir / "attacks" / f"B__{c}__{scen}__{seed}.npz", **{f"mask_{k}": np.packbits(m) for k, m in masks.items()},
                                anomaly=np.packbits(an), meta=np.array(json.dumps(dict(scenario=scen, family=fam, seed=int(seed), client=c, test_rows=[lo, hi]))))
            log(f"[B {c}] {scen} {seed} {time.time() - t0:.0f}s")


KINDS_X = ("S1_spike1500", "S6_osc30_a500")
JOBS_X = [(m, f"{v}:{k}", "Full", sd) for k in KINDS_X for m in ("FedAvg", "FedProx") for v in ("CRAW", "CCLEAN") for sd in P.TRAIN_SEEDS]


def train_job_x(args):
    job, outdir = args
    torch.set_num_threads(2)
    S, sp = setup()
    m, v, f, sd = job
    tag = f"B__{m}__{v}__{f}__{sd}"
    if (Path(outdir) / "training" / f"{tag}.json").exists():
        return tag, "cached"
    train_one(m, v, f, sd, S, sp, Path(outdir))
    return tag, "trained"


def eval_x(c, outdir: Path, scen_eval=("null", "S1_spike1500", "S6_osc30_a500", "S2_offset300")):
    """Clean + attacked TEST windows of client c for the contaminated-training FL models; writes metrics/X_B__client.parquet (abs-V MAE, obs anchor)."""
    torch.set_num_threads(2)
    S, sp = setup()
    s = S[c]
    lo, hi = sp[c]["test"]
    w = C.tail_free(s, (lo, hi))
    rows = []
    for scen in scen_eval:
        s2, v, i, spd, _ = C.attack_in_segment(s, lo, hi, scen, 25101 if scen != "null" else 0)
        truth = s.v[w.rows] + w.y
        for (m, var, f, sd) in JOBS_X:
            tag = f"B__{m}__{var}__{f}__{sd}"
            meta = json.loads((Path(outdir) / "training" / f"{tag}.json").read_text())
            sc = L.Scaler.from_json(meta["scaler"])
            net = L.init_model(f, sd, sc.v_sd)
            net.load_state_dict(torch.load(Path(outdir) / "models" / f"{tag}__ALL.pt"))
            p = predict_client(net, sc, f, s, v, i, spd, w.rows)
            rows.append(dict(client=c, scenario=scen, method=m, variant=var, seed=sd, mae=float(np.abs(v[w.rows] + p - truth).mean())))
    pd.DataFrame(rows).to_parquet(Path(outdir) / "metrics" / f"X_B__{c}.parquet")
    return c
