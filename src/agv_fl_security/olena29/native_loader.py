"""Load the frozen notebook code cell VERBATIM into a fresh module namespace.

The notebook source is never edited.  After exec() the only things this module
does are: (a) set the torch intra-op thread count (recorded) and (b) return the
namespace.  `make_config` builds the notebook's own ``Config`` with the data
directory and results directory pointed at local paths.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN_ROOT = REPO_ROOT / "research_artifacts" / "olena-new-benchmark" / "r1-20261122"
DATA_DIR = REPO_ROOT / "data" / "My_Datasets_3client"

NOTEBOOK_SHA256 = "7c181f9ce581a2b82b8b1eedbfc14250832862337a35c85ee6d55c870c7e7916"
CELL0_SHA256 = "dc4056f3e4141d280474c8ec84f1b1b4779d3ffed69dff39bed630662d2b3774"
DATA_SHA256 = {
    "out_client1.csv": "6d9264f21096a0b69fc412813c249d2f6bb7c86154e067afef21bc029e5c3a09",
    "out_client2.csv": "a05cf6c432f7fc4b5d15b07e438d59e0108fd80813e0d4a80451a6fd6e221f4e",
    "out_client3.csv": "19121ad1a35df1ce9b715c0a3c22c827c664393a42543f62769ed9b6765c1390",
    "var_list.txt": "bd12b9c7fe8c150606726e68294126da64bf71ad0bb1fcdb5a9ebc25e59afad6",
}


class NativeIntegrityError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def snapshot_dir(run_root: Path = DEFAULT_RUN_ROOT) -> Path:
    return Path(run_root) / "native_notebook_snapshot"


def cell0_path(run_root: Path = DEFAULT_RUN_ROOT) -> Path:
    return snapshot_dir(run_root) / "cell0_source.py"


def verify_inputs(run_root: Path = DEFAULT_RUN_ROOT, data_dir: Path = DATA_DIR) -> Dict[str, str]:
    """Verify the cell source, the notebook snapshot and the data files; return their hashes."""
    got: Dict[str, str] = {}
    got["cell0_source.py"] = sha256_file(cell0_path(run_root))
    if got["cell0_source.py"] != CELL0_SHA256:
        raise NativeIntegrityError(f"cell0_source.py hash mismatch: {got['cell0_source.py']}")
    nb = snapshot_dir(run_root) / "Anomaly&FL.ipynb"
    got["Anomaly&FL.ipynb"] = sha256_file(nb)
    if got["Anomaly&FL.ipynb"] != NOTEBOOK_SHA256:
        raise NativeIntegrityError(f"notebook hash mismatch: {got['Anomaly&FL.ipynb']}")
    for name, want in DATA_SHA256.items():
        got[name] = sha256_file(Path(data_dir) / name)
        if got[name] != want:
            raise NativeIntegrityError(f"data file {name} hash mismatch: {got[name]}")
    return got


def load_native(
    run_root: Path = DEFAULT_RUN_ROOT,
    threads: Optional[int] = None,
    module_name: str = "olena_nb_native",
    expected_cell0_sha256: str = CELL0_SHA256,
) -> types.ModuleType:
    """exec() the verbatim cell source into a fresh module (so ``__main__`` does not fire).

    Returns the module; ``ns.__dict__`` is the namespace.  ``ns._loader_info`` records
    provenance (thread settings before/after, backend).  The source text is untouched.
    """
    src_path = cell0_path(run_root)
    raw = src_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_cell0_sha256:
        raise NativeIntegrityError(f"cell0_source.py sha256 {digest} != expected {expected_cell0_sha256}")

    # Headless plotting; set BEFORE exec so matplotlib picks it up (not a source edit).
    os.environ.setdefault("MPLBACKEND", "Agg")

    mod = types.ModuleType(module_name)
    mod.__file__ = str(src_path)
    sys.modules[module_name] = mod  # dataclasses look the module up by name
    code = compile(raw.decode("utf-8"), str(src_path), "exec")
    exec(code, mod.__dict__)  # noqa: S102 - verbatim, hash-verified notebook source

    import torch

    info: Dict[str, Any] = {
        "cell0_sha256": digest,
        "module_name": module_name,
        "device": mod.DEVICE,
        "torch_threads_after_exec": int(torch.get_num_threads()),
        "mplbackend": os.environ.get("MPLBACKEND"),
    }
    if threads is not None:
        torch.set_num_threads(int(threads))
    info["torch_threads_final"] = int(torch.get_num_threads())
    info["torch_interop_threads"] = int(torch.get_num_interop_threads())
    mod._loader_info = info  # attribute on our own module object, not notebook code
    if mod.DEVICE != "cpu":
        raise NativeIntegrityError(f"expected CPU device for determinism, got {mod.DEVICE}")
    return mod


def results_dir_for(run_root: Path, mode: str, seed: int) -> Path:
    return Path(run_root) / "raw_replication" / "native" / mode / f"seed{seed}"


def make_config(ns: types.ModuleType, run_root: Path = DEFAULT_RUN_ROOT, mode: Optional[str] = None,
                seed: int = 42, results_dir: Optional[Path] = None, data_dir: Path = DATA_DIR, **overrides):
    """Build the notebook's own Config. Everything not overridden stays at the notebook default."""
    if results_dir is None:
        if mode is None:
            raise ValueError("either results_dir or mode is required")
        results_dir = results_dir_for(run_root, mode, seed) / "native_outputs"
    results_dir = Path(results_dir).resolve()
    kw: Dict[str, Any] = dict(
        base_dir=Path(data_dir),
        results_rel_dir=str(results_dir),  # absolute => _resolve_results_dir uses it verbatim
        fallback_results_dir=results_dir / "_fallback",
        seed=int(seed),
    )
    kw.update(overrides)
    return ns.Config(**kw)


def config_dump(cfg) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for f in dataclasses.fields(cfg):
        v = getattr(cfg, f.name)
        if isinstance(v, Path):
            v = str(v)
        elif isinstance(v, tuple):
            v = list(v)
        out[f.name] = v
    return out


def config_hash(cfg, drop=("results_rel_dir", "fallback_results_dir", "base_dir")) -> str:
    """Hash of the scientific configuration (paths excluded so moves do not invalidate runs)."""
    d = {k: v for k, v in config_dump(cfg).items() if k not in drop}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
