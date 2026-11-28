"""Content-addressed store of Olena V20.9 native-chain outputs on voltage series (OFFLINE / NONCAUSAL: batch detection + recovery with look-ahead).

Key = SHA-256 of the float64 bytes of the attacked voltage series. The chain is the SAME function Phases 1-3 used (``rcr22.arms.olena_clean``:
self-calibrating ensemble detection -> NaN -> weighted ensemble recovery, client1/R08 constants); this module only caches BOTH of its outputs
(recovered trace and anomaly mask; the historical cache kept only the trace). Writes are atomic (workers never share a partial file); identical
series from different scenarios are computed once. Store content is per-row client-derived data: private, never committed.
"""
from __future__ import annotations

import io
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

from .archive import atomic_write_bytes, sha256_array


def store_stamp() -> dict:
    """Versions and code hashes the cached chain outputs depend on (a different stamp means stale cache: refuse to mix)."""
    import hashlib
    import importlib.metadata as md
    here = Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for rel in sorted(["prior_benchmark/detectors.py", "prior_benchmark/ensemble.py", "prior_benchmark/recovery.py", "prior_benchmark/protocol.py", "rcr22/arms.py"]):
        code.update((here / rel).read_bytes())
    return dict(code_sha256=code.hexdigest(), **{p: md.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")})


class OlenaStore:
    def __init__(self, root: Path, check_stamp: bool = True):
        self.root = Path(root)
        if check_stamp:
            self.root.mkdir(parents=True, exist_ok=True)
            st, f = store_stamp(), self.root / "STAMP.json"
            if f.exists():
                if json.loads(f.read_text()) != st:
                    raise RuntimeError(f"Olena store stamp mismatch (stale cache): {f}")
            else:
                try:
                    atomic_write_bytes(f, json.dumps(st, indent=1, sort_keys=True).encode())
                except OSError:
                    pass

    @staticmethod
    def key(v: np.ndarray) -> str:
        return sha256_array(np.asarray(v, float))

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        p = self.path(key)
        if not p.exists():
            raise KeyError(f"Olena output not in store: {key[:12]} (run the replay-olena stage first)")
        with np.load(p) as z:
            return z["rec"], z["anomaly"]

    def put(self, key: str, rec: np.ndarray, anomaly: np.ndarray, meta: dict) -> None:
        buf = io.BytesIO()
        np.savez_compressed(buf, rec=np.asarray(rec, float), anomaly=np.asarray(anomaly, bool), meta=np.array(json.dumps(meta)))
        atomic_write_bytes(self.path(key), buf.getvalue())

    def keys(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*/*.npz"))


def compute_one(args) -> dict:
    """Worker: run the chain on one voltage series and store it. args = (store_root, key, v)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    from ..rcr22 import arms as A22
    root, key, v = args
    st = OlenaStore(Path(root))
    if st.has(key):
        return dict(key=key, status="cached", seconds=0.0)
    t0 = time.perf_counter()
    rec, an = A22.olena_clean(np.asarray(v, float))
    sec = time.perf_counter() - t0
    meta = dict(n=int(len(v)), seconds=sec, flag_frac=float(an.mean()), mean_abs_change=float(np.abs(rec - v).mean()),
                max_abs_change=float(np.abs(rec - v).max()), pid=os.getpid())
    st.put(key, rec, an, meta)
    return dict(key=key, status="computed", **meta)


def materialize_key(args) -> list[dict]:
    """Worker: materialise scenarios (cheap) and return (run_key, V hash, whether V is modified). args = list of Scen."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    from ..rcr24 import joint as J
    from . import scenarios as SC
    out = []
    for sc in args:
        jf = J.jfold(sc.session)
        inp = SC.materialize(jf, sc)
        out.append(dict(run_key=sc.run_key, set=sc.set, session=sc.session, vkey=OlenaStore.key(inp.v), v_modified=bool(inp.masks["V"].any()),
                        n_v_modified=int(inp.masks["V"].sum())))
    return out


def plan_needs(sets: tuple[str, ...], procs: int = 10) -> list[dict]:
    """Enumerate all scenario runs of ``sets`` and hash their attacked V series (no chain runs). Returns one dict per run."""
    from multiprocessing import Pool

    from . import scenarios as SC
    scen = [s for name in sets for s in SC.enumerate_set(name)]
    chunks = [scen[k::procs * 4] for k in range(procs * 4)]
    with Pool(procs) as pool:
        res = pool.map(materialize_key, [c for c in chunks if c], chunksize=1)
    return [r for part in res for r in part]


def compute_missing(store: OlenaStore, needs: list[dict], procs: int = 10, log=print, reverse: bool = False) -> list[dict]:
    """Run the chain for every unique V key not yet stored. Unique series are recovered by re-materialising one representative run."""
    from multiprocessing import Pool

    from ..rcr24 import joint as J
    from . import scenarios as SC
    rep: dict[str, str] = {}
    for r in needs:
        rep.setdefault(r["vkey"], r["run_key"])
    todo = [k for k in rep if not store.has(k)]
    if reverse:                                             # a second worker pool can drain the same store from the other end (atomic, content-addressed writes)
        todo = todo[::-1]
    log(f"olena: {len(needs)} runs -> {len(rep)} unique V series, {len(todo)} to compute")
    lookup: dict[str, SC.Scen] = {}
    for name in sorted({r["set"] for r in needs}):
        for s in SC.enumerate_set(name):
            lookup[s.run_key] = s
    jobs = []
    for k in todo:
        sc = lookup[rep[k]]
        jobs.append((str(store.root), k, SC.materialize(J.jfold(sc.session), sc).v))
    out = []
    t0 = time.time()
    with Pool(procs) as pool:
        for n, res in enumerate(pool.imap_unordered(compute_one, jobs, chunksize=1)):
            out.append(res)
            if n % 20 == 0:
                log(f"olena: {n + 1}/{len(jobs)} {time.time() - t0:.0f}s")
    return out
