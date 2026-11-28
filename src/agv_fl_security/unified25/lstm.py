"""Torch LSTM forecaster for the unified 60 s task (stacked LSTM 64+32, Huber; V20.9 shape, new framework/protocol).

Heads: 'dv' (target dV/100 mV; inputs relative to V(t) - no absolute level) or 'abs' (direct absolute future voltage; extra
level channel). One trainer serves LOSO (early stopping), FedAvg/FedProx (local epochs + optional prox term) and local-only.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from . import protocol as P

FAMILY_CH = {"Full": [0, 1, 2], "V": [0], "Vfree": [1, 2], "Sonly": [2], "Vabs": [0, 3]}   # channel 3 = V(t) level (abs head only)


class Net(nn.Module):
    def __init__(self, n_in: int, skip_gain: float = 0.0):
        super().__init__()
        self.gain = skip_gain                          # Vabs only: v_sd / 100 mV, level channel is the LAST input channel
        self.sw = nn.Parameter(torch.tensor(1.0)) if skip_gain else None
        self.l1 = nn.LSTM(n_in, P.HIDDEN[0], batch_first=True)
        self.l2 = nn.LSTM(P.HIDDEN[0], P.HIDDEN[1], batch_first=True)
        self.d = nn.Dropout(P.DROPOUT)
        self.o = nn.Linear(P.HIDDEN[1], 1)

    def forward(self, x):
        h, _ = self.l1(x)
        h, _ = self.l2(self.d(h))
        out = self.o(self.d(h[:, -1])).squeeze(-1)
        if self.sw is not None:                        # identity-initialised skip: output starts at the (learned) level, trained on ABSOLUTE targets
            out = out + self.sw * x[:, -1, -1] * self.gain
        return out


class Scaler:
    """Train-only statistics: I and speed standardised; V relative channel fixed /100 mV (already scaled); level + abs target by train mean/std."""
    def __init__(self):
        self.mu = np.zeros(4, np.float32)
        self.sd = np.ones(4, np.float32)
        self.v_mu, self.v_sd = 0.0, 1.0

    def fit(self, X: np.ndarray, lvl: np.ndarray):
        flat = X.reshape(-1, X.shape[2])
        self.mu[1:3], self.sd[1:3] = flat[:, 1:3].mean(0), flat[:, 1:3].std(0) + 1e-6
        self.v_mu, self.v_sd = float(lvl.mean()), float(lvl.std() + 1e-6)
        return self

    def apply(self, X: np.ndarray, lvl: np.ndarray, family: str) -> np.ndarray:
        Z = X.copy()
        Z[:, :, 1:3] = (Z[:, :, 1:3] - self.mu[1:3]) / self.sd[1:3]
        if family == "Vabs":
            L = ((lvl - self.v_mu) / self.v_sd).astype(np.float32)
            Z = np.concatenate([Z, np.repeat(L[:, None, None], Z.shape[1], 1)], axis=2)
        return Z[:, :, FAMILY_CH[family]]

    @classmethod
    def from_json(cls, d):
        o = cls()
        o.mu, o.sd, o.v_mu, o.v_sd = np.array(d["mu"], np.float32), np.array(d["sd"], np.float32), d["v_mu"], d["v_sd"]
        return o

    def to_json(self):
        return dict(mu=self.mu.tolist(), sd=self.sd.tolist(), v_mu=self.v_mu, v_sd=self.v_sd)


def target(family: str, y_dv, v_now, sc: Scaler):
    """Scaled training target: dV/100 mV (dv heads) or standardised absolute future voltage (abs head)."""
    if family == "Vabs":                               # absolute future voltage relative to the train mean, in 100 mV units
        return ((v_now + y_dv - sc.v_mu) / P.V_SCALE_MV).astype(np.float32)
    return (y_dv / P.V_SCALE_MV).astype(np.float32)


def to_dv(family: str, out: np.ndarray, v_now, sc: Scaler) -> np.ndarray:
    """Model output -> dV in mV (abs head: predicted absolute minus the CURRENT OBSERVED anchor V_obs(t))."""
    if family == "Vabs":
        return out * P.V_SCALE_MV + sc.v_mu - v_now
    return out * P.V_SCALE_MV


def huber(pred, y):
    e = (pred - y).abs()
    d = P.HUBER_DELTA
    return torch.where(e <= d, 0.5 * e * e, d * (e - 0.5 * d)).mean()


def init_model(family: str, seed: int, v_sd: float = 0.0) -> Net:
    torch.manual_seed(seed)
    return Net(len(FAMILY_CH[family]), (v_sd / P.V_SCALE_MV) if family == "Vabs" else 0.0)


@torch.no_grad()
def predict_raw(model: Net, Z: np.ndarray, bs: int = 4096) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(Z[k:k + bs])).numpy() for k in range(0, len(Z), bs)]) if len(Z) else np.zeros(0, np.float32)


def val_loss(model, Zv, yv) -> float:
    with torch.no_grad():
        model.eval()
        return float(huber(model(torch.from_numpy(Zv)), torch.from_numpy(yv)))


def train_epochs(model: Net, Z, y, epochs: int, seed: int, lr: float = P.LR, mu: float = 0.0, glob=None, opt=None, log=None):
    """Mini-batch Adam epochs (optionally FedProx proximal term towards ``glob`` parameters). Returns (per-epoch train losses, optimizer)."""
    g = torch.Generator().manual_seed(seed)
    opt = opt or torch.optim.Adam(model.parameters(), lr=lr)
    Zt, yt = torch.from_numpy(Z), torch.from_numpy(y)
    gp = None if glob is None else [p.detach().clone() for p in glob]
    losses = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Zt), generator=g)
        tot, nb = 0.0, 0
        for k in range(0, len(perm), P.BATCH):
            ix = perm[k:k + P.BATCH]
            loss = huber(model(Zt[ix]), yt[ix])
            if mu > 0 and gp is not None:
                loss = loss + (mu / 2.0) * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), gp))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        losses.append(tot / max(nb, 1))
    return losses, opt


def fit_early_stop(family: str, Ztr, ytr, Zva, yva, seed: int, v_sd: float = 0.0):
    """LOSO / centralised / local training: early stopping on validation Huber loss; best-val weights are the final model."""
    model = init_model(family, seed, v_sd)
    best, best_state, wait, hist = np.inf, None, 0, []
    opt = None
    t0 = time.time()
    for ep in range(P.MAX_EPOCHS):
        tl, opt = train_epochs(model, Ztr, ytr, 1, seed * 1000 + ep, opt=opt)
        vl = val_loss(model, Zva, yva)
        hist.append(dict(epoch=ep + 1, train_loss=tl[0], val_loss=vl))
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= P.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, dict(history=hist, best_val=best, best_epoch=int(np.argmin([h["val_loss"] for h in hist])) + 1, seconds=time.time() - t0,
                       stopped_early=len(hist) < P.MAX_EPOCHS)


def get_flat(model: Net):
    return [p.detach().clone() for p in model.parameters()]


def average_states(states, weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    out = copy.deepcopy(states[0])
    for k in out:
        out[k] = sum(float(wi) * st[k].float() for wi, st in zip(w, states))
    return out


def fed_train(family: str, clients: dict, seed: int, algo: str, log: list, ckpt=None, v_sd: float = 0.0):
    """FedAvg / FedProx. clients[name] = dict(Ztr, ytr, Zva, yva). Global model after each round is evaluated on the pooled validation windows;
    the final model is the best round by that loss (early-stopping decision recorded). Every round/client metric is appended to ``log``."""
    mu = P.FEDPROX_MU if algo == "FedProx" else 0.0
    gm = init_model(family, seed, v_sd)
    names = sorted(clients)
    Zv = np.concatenate([clients[c]["Zva"] for c in names])
    yv = np.concatenate([clients[c]["yva"] for c in names])
    best, best_state, best_round = np.inf, None, 0
    for r in range(1, P.FL_ROUNDS + 1):
        states, counts = [], []
        for c in names:
            lm = init_model(family, seed, v_sd)
            lm.load_state_dict(gm.state_dict())
            glob = get_flat(gm)
            tl, _ = train_epochs(lm, clients[c]["Ztr"], clients[c]["ytr"], P.FL_LOCAL_EPOCHS, seed * 100003 + r * 97 + hash(c) % 89, mu=mu, glob=glob)
            states.append(lm.state_dict())
            counts.append(len(clients[c]["Ztr"]))
            log.append(dict(round=r, client=c, kind="local", train_loss=tl[-1], local_val_loss=val_loss(lm, clients[c]["Zva"], clients[c]["yva"]),
                            n_train=counts[-1], agg_weight=None))
        w = np.asarray(counts, float) / sum(counts)
        for k, c in enumerate(names):
            log[-len(names) + k]["agg_weight"] = float(w[k])
        gm.load_state_dict(average_states(states, counts))
        vl = val_loss(gm, Zv, yv)
        log.append(dict(round=r, client="GLOBAL", kind="global", val_loss=vl, algo=algo, mu=mu))
        if vl < best - 1e-6:
            best, best_state, best_round = vl, copy.deepcopy(gm.state_dict()), r
        if ckpt:
            ckpt(r, gm, log)
    gm.load_state_dict(best_state)
    return gm, dict(best_round=best_round, best_val=best)
