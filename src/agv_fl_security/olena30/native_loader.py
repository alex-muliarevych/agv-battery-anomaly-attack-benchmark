"""Load the frozen V2 notebook code cell VERBATIM into a fresh module namespace.

The notebook source is never edited.  After exec() this module only (a) sets the torch
intra-op thread count (and records it before/after) and (b) returns the namespace.
``make_config`` builds the notebook's own ``Config`` and changes only the data directory,
the results directory and the seed.

Frozen inputs (Change 30 protocol):
  notebook   Anomaly&FL_Final_v2.ipynb  sha256 a586c159...944a3
  code cell  cell1_source.py            sha256 cf4a3fde...85b29
  data       unchanged from Change 29 (hashes imported from olena29.native_loader)
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

from agv_fl_security.olena29.native_loader import DATA_SHA256, sha256_file  # notebook independent

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_C30_ROOT = REPO_ROOT / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
DATA_DIR = REPO_ROOT / "data" / "My_Datasets_3client"

NOTEBOOK_NAME = "Anomaly&FL_Final_v2.ipynb"
CELL_NAME = "cell1_source.py"
NOTEBOOK_SHA256 = "a586c1591c23b407a45a82272939a66cb05c583b0877f1bea2a0c028e68944a3"
CELL_SHA256 = "cf4a3fde44b31b11f22cb33854073cd75c323ccea552772b6824a7009af85b29"
EXPERIMENT_PREFIX = "c30-r1-20261124/native_v2"
MODES = ("local_only", "fedavg", "fedprox_inv_loss")
SEEDS = (42, 1042, 2042)


class NativeIntegrityError(RuntimeError):
    pass


def snapshot_dir(c30_root: Path = DEFAULT_C30_ROOT) -> Path:
    return Path(c30_root) / "native_notebook_snapshot"


def cell_path(c30_root: Path = DEFAULT_C30_ROOT) -> Path:
    return snapshot_dir(c30_root) / CELL_NAME


def verify_inputs(c30_root: Path = DEFAULT_C30_ROOT, data_dir: Path = DATA_DIR) -> Dict[str, str]:
    """Verify cell source, notebook snapshot and data files; return their hashes."""
    got: Dict[str, str] = {}
    got[CELL_NAME] = sha256_file(cell_path(c30_root))
    if got[CELL_NAME] != CELL_SHA256:
        raise NativeIntegrityError(f"{CELL_NAME} hash mismatch: {got[CELL_NAME]}")
    nb = snapshot_dir(c30_root) / NOTEBOOK_NAME
    got[NOTEBOOK_NAME] = sha256_file(nb)
    if got[NOTEBOOK_NAME] != NOTEBOOK_SHA256:
        raise NativeIntegrityError(f"notebook hash mismatch: {got[NOTEBOOK_NAME]}")
    for name, want in DATA_SHA256.items():
        got[name] = sha256_file(Path(data_dir) / name)
        if got[name] != want:
            raise NativeIntegrityError(f"data file {name} hash mismatch: {got[name]}")
    return got


def load_native(
    c30_root: Path = DEFAULT_C30_ROOT,
    threads: Optional[int] = None,
    module_name: str = "olena_nb_v2_native",
    expected_cell_sha256: str = CELL_SHA256,
) -> types.ModuleType:
    """exec() the verbatim cell source into a fresh module (``__main__`` guard does not fire).

    ``ns._loader_info`` records provenance (threads after exec, after override, backend).
    The torch thread count is set AFTER exec because the notebook sets its own at import.
    """
    src_path = cell_path(c30_root)
    raw = src_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_cell_sha256:
        raise NativeIntegrityError(f"{CELL_NAME} sha256 {digest} != expected {expected_cell_sha256}")

    os.environ.setdefault("MPLBACKEND", "Agg")  # BEFORE exec so matplotlib picks it up (not a source edit)

    mod = types.ModuleType(module_name)
    mod.__file__ = str(src_path)
    mod.__name__ = module_name  # not "__main__": the notebook's `if __name__ == "__main__"` stays inert
    sys.modules[module_name] = mod  # dataclasses look the module up by name
    code = compile(raw.decode("utf-8"), str(src_path), "exec")
    exec(code, mod.__dict__)  # noqa: S102 - verbatim, hash-verified notebook source

    import torch

    info: Dict[str, Any] = {
        "cell_sha256": digest,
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


def unload(module_name: str) -> None:
    sys.modules.pop(module_name, None)


def csv_header_from_source(c30_root: Path = DEFAULT_C30_ROOT) -> List[str]:
    """First ``csv_writer.writerow([...])`` list literal in main(): the notebook's own step-log header.

    Parsed from the frozen source with ``ast`` so it cannot be mistyped.
    """
    tree = ast.parse(cell_path(c30_root).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "writerow"
                and node.args and isinstance(node.args[0], ast.List)
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.args[0].elts)):
            return [e.value for e in node.args[0].elts]
    raise NativeIntegrityError("csv header not found in cell source")


def runs_root(c30_root: Path = DEFAULT_C30_ROOT) -> Path:
    return Path(c30_root) / "native_v2" / "runs"


def results_dir_for(c30_root: Path, mode: str, seed: int) -> Path:
    return runs_root(c30_root) / mode / f"seed{seed}"


def make_config(ns: types.ModuleType, c30_root: Path = DEFAULT_C30_ROOT, mode: Optional[str] = None,
                seed: int = 42, results_dir: Optional[Path] = None, data_dir: Path = DATA_DIR, **overrides):
    """Build the notebook's own Config.  Only base_dir / results dir / seed differ from the defaults."""
    if results_dir is None:
        if mode is None:
            raise ValueError("either results_dir or mode is required")
        results_dir = results_dir_for(c30_root, mode, seed) / "native_outputs"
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
