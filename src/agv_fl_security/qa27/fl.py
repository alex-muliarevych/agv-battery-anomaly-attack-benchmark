"""Round-wise federated loop with explicit client DELTAS (LSTM, any aggregator, optional model-update attacker). Records every round.

Differences to ``unified25.lstm.fed_train`` (documented, parity-tested): local seeds use a stable client INDEX (``fed_train`` uses ``hash(c)``, which varies with
PYTHONHASHSEED); aggregation acts on deltas d_k = w_k - w_g; the PRIMARY model is selected by the caller (agv.run_cell: best pooled-validation round; last round is the secondary).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v
from torch.nn.utils import vector_to_parameters as v2p

from ..unified25 import lstm as L
from . import attacks_upd as AU
from . import protocol as P
from . import trust

EPS = 1e-12


def local_seed(seed: int, rnd: int, idx: int, legacy_name: str | None = None) -> int:
    if legacy_name is not None:                                   # parity mode only (needs a fixed PYTHONHASHSEED)
        return seed * 100003 + rnd * 97 + hash(legacy_name) % 89
    return seed * 100003 + rnd * 97 + idx * 13


def run_fl(clients: dict, evalsets: dict, seed: int, agg, q: np.ndarray, *, family: str = P.FAMILY, rounds: int = P.ROUNDS, epochs: int = P.LOCAL_EPOCHS, mu: float = 0.0,
           attack: dict | None = None, corrupt_flags: dict | None = None, v_sd: float = 0.0, r_oracle_from_attack: bool = False, legacy_seed: bool = False,
           keep_vectors: bool = True, on_round=None) -> dict:
    """clients[c] = dict(Ztr, ytr, Zva, yva); evalsets[c] = (Zte, y_dv_mV). q aligned with sorted(clients). attack = dict(client, kind, sev, cos_hi) or None."""
    names = sorted(clients)
    K = len(names)
    gm = L.init_model(family, seed, v_sd)
    Zv = np.concatenate([clients[c]["Zva"] for c in names])
    yv = np.concatenate([clients[c]["yva"] for c in names])
    n = np.array([len(clients[c]["Ztr"]) for c in names], float)
    a_idx = names.index(attack["client"]) if attack else None
    astate: dict = {}
    log, deltas, gw, curve, deltas_h = [], [], [], [], []
    t0 = time.time()

    def _eval(model):
        out, kn = {}, {}
        for c in names:
            Zt, yt, *km = evalsets[c]
            e = np.abs(L.predict_raw(model, Zt) * 100.0 - yt)
            out[c] = float(e.mean())
            kn[c] = float(e[km[0]].mean()) if km and km[0].any() else float("nan")
        return out, kn

    init_mae, init_knee = _eval(gm)
    persist = {c: float(np.abs(evalsets[c][1]).mean()) for c in names}
    for r in range(1, rounds + 1):
        g_vec = p2v(gm.parameters()).detach().clone()
        glob = L.get_flat(gm)
        H = []
        loc = []
        for idx, c in enumerate(names):
            lm = L.init_model(family, seed, v_sd)
            lm.load_state_dict(gm.state_dict())
            tl, _ = L.train_epochs(lm, clients[c]["Ztr"], clients[c]["ytr"], epochs, local_seed(seed, r, idx, c if legacy_seed else None), mu=mu, glob=glob if mu > 0 else None)
            H.append((p2v(lm.parameters()).detach() - g_vec).double().numpy())
            loc.append(tl[-1])
        H = np.stack(H)
        S_ = H.copy()
        if attack:
            peers = [H[j] for j in range(K) if j != a_idx]
            S_[a_idx] = AU.submit(attack["kind"], H[a_idx], peers, r, seed, attack.get("sev"), attack.get("cos_hi", 0.3), astate)
        ro = None
        if r_oracle_from_attack:
            ro = np.ones(K)
            if attack:
                ro[a_idx] = P.R_MIN
        delta, info = agg.step(S_, n, q, r, r_oracle=ro)
        with torch.no_grad():
            v2p(torch.from_numpy((g_vec.double().numpy() + delta)).float(), gm.parameters())
        ev = trust.evidence(S_)
        evh = trust.evidence(H)
        mean_peer = lambda D, k: (lambda m: float(D[k] @ m / max(np.linalg.norm(D[k]) * np.linalg.norm(m), EPS)))(np.delete(D, k, 0).mean(0))  # noqa: E731
        vl = L.val_loss(gm, Zv, yv)
        mae, knee = _eval(gm)
        for k, c in enumerate(names):
            log.append(dict(round=r, client=c, n=int(n[k]), q=float(info["q_used"][k]), r=float(info["r_used"][k]), alpha=float(info["alpha"][k]) if np.isfinite(info["alpha"][k]) else np.nan,
                            base_alpha=float(info["base"][k]) if np.isfinite(info["base"][k]) else np.nan, clip_factor=float(info["clip_factor"][k]),
                            norm_submitted=float(ev["norm"][k]), norm_honest=float(evh["norm"][k]), cos_peer_mean_sub=mean_peer(S_, k), cos_peer_mean_honest=mean_peer(H, k),
                            max_peer_cos_sub=float(ev["max_peer_cos"][k]), local_train_loss=float(loc[k]), is_attacker=int(attack is not None and k == a_idx),
                            is_corrupted=int(bool(corrupt_flags and corrupt_flags.get(c, 0))), applied_norm=float(np.linalg.norm(info["alpha"][k] * (S_[k] * info["clip_factor"][k]))) if np.isfinite(info["alpha"][k]) else np.nan))
        curve.append(dict(round=r, val_loss=vl, norm_applied=float(np.linalg.norm(delta)), **{f"mae_{c}": mae[c] for c in names}, **{f"knee_{c}": knee[c] for c in names}, mae_macro=float(np.mean(list(mae.values()))),
                          mae_worst=float(max(mae.values())), seconds=time.time() - t0))
        if keep_vectors:
            deltas.append(S_.astype(np.float16))
            deltas_h.append(H.astype(np.float32))                 # pre-attack honest updates (Change 28 closure; additive, no behavioural change)
            gw.append(p2v(gm.parameters()).detach().numpy().copy())
        if on_round:
            on_round(r, gm, log)
    return dict(init_mae=init_mae, init_knee=init_knee, persist=persist, log=log, curve=curve, deltas=np.stack(deltas) if keep_vectors else None, global_w=np.stack(gw) if keep_vectors else None, deltas_honest=np.stack(deltas_h) if keep_vectors else None, final=gm, names=names)
