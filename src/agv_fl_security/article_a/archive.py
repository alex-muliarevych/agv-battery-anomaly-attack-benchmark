"""Article A research-artifact archive: run identity, atomic writes, manifest, stage journal, resume, validation.

One *run* is a directory ``research_artifacts/article_a/<run_id>/`` (see ``LAYOUT``). Everything a stage produces is written
atomically (tmp file in the same directory, fsync, ``os.replace``), hashed (SHA-256) and registered in ``manifest.json``.
A stage is *complete* only when its ``checkpoints/<stage>.done.json`` exists and every output it lists still matches its hash,
so an interrupted run resumes by re-running only the stages that are not complete. Only the coordinating process writes the
manifest; worker processes write their own (uniquely named) files atomically and hand the metadata back.

Data governance: files that contain per-row values derived from the client sensor recordings (attacked/recovered traces,
per-window targets and predictions) are listed in ``PRIVATE_PATTERNS`` and excluded from Git by the run-level ``.gitignore``;
manifests with checksums, aggregates and code are tracked.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "article-a-archive-1"
LAYOUT = (
    "checkpoints", "inputs", "historical/c13", "historical/c15", "historical/c18", "historical/c22", "historical/c23",
    "historical/c24", "olena_replay/detection", "olena_replay/recovery", "olena_replay/diagnostics", "olena_replay/store",
    "aligned_forecasting/predictions", "aligned_forecasting/decisions", "aligned_forecasting/metrics",
    "hybrid/predictions", "hybrid/decisions", "hybrid/metrics", "fallback_analysis", "statistics", "tables", "figures",
    "figure_data/traces", "audit", "paper", "reports",
)
# Per-row values derived from the client recordings: never committed (rights to share the recordings are not established).
PRIVATE_PATTERNS = (
    "aligned_forecasting/predictions/", "aligned_forecasting/decisions/", "aligned_forecasting/inputs/",
    "hybrid/predictions/", "hybrid/decisions/", "olena_replay/store/", "olena_replay/**/*.parquet",
    "olena_replay/**/*.npz", "olena_replay/store/", "figure_data/traces/", "aligned_forecasting/metrics/partitions/", ".manifest.lock", "*.tmp", "**/*.tmp",
)
RUN_FILES = ("manifest.json", "environment.json", "execution_journal.jsonl")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_array(a) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance must never crash a run
        return ""


def git_state(repo: Path) -> dict:
    return dict(commit=git(repo, "rev-parse", "HEAD"), branch=git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
                dirty=bool(git(repo, "status", "--porcelain", "--untracked-files=no", "--", ".", ":!research_artifacts")),
                described=git(repo, "describe", "--tags", "--always", "--dirty"))


def environment_record() -> dict:
    pkgs = {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name:
            pkgs[name.lower()] = d.version
    keep = {k: pkgs[k] for k in sorted(pkgs)}
    return dict(python=sys.version.split()[0], executable=sys.executable, platform=platform.platform(),
                machine=platform.machine(), cpu_count=os.cpu_count(), packages=keep,
                thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                          "MKL_NUM_THREADS", "PYTHONHASHSEED")})


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj, indent: int | None = 1) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, sort_keys=True, default=_json_default) + "\n")


def _json_default(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def atomic_write_table(path: Path, df, fmt: str | None = None) -> None:
    """DataFrame -> .csv / .parquet (zstd) atomically. Parquet is lossless for numeric columns."""
    fmt = fmt or path.suffix.lstrip(".")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        if fmt == "csv":
            df.to_csv(tmp, index=False, float_format="%.12g")
        elif fmt == "parquet":
            df.to_parquet(tmp, index=False, compression="zstd")
        else:
            raise ValueError(fmt)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclass
class StageCtx:
    name: str
    params: dict
    started: str
    t0: float
    outputs: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class RunArchive:
    """Directory-backed archive for one Article A run."""

    def __init__(self, base: Path, run_id: str, repo: Path):
        self.base, self.run_id, self.repo = Path(base), run_id, Path(repo)
        self.root = self.base / run_id

    # ------------------------------------------------------------------ creation / loading
    @classmethod
    def create(cls, base: Path, repo: Path, run_id: str | None = None) -> RunArchive:
        base, repo = Path(base), Path(repo)
        g = git_state(repo)
        if run_id is None:
            existing = sorted(p.name for p in base.glob("r*-*") if p.is_dir()) if base.exists() else []
            n = 1 + max([int(x.split("-")[0][1:]) for x in existing if x.split("-")[0][1:].isdigit()] or [0])
            run_id = f"r{n}-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{g['commit'][:7]}"
        a = cls(base, run_id, repo)
        a.root.mkdir(parents=True, exist_ok=True)
        for d in LAYOUT:
            (a.root / d).mkdir(parents=True, exist_ok=True)
        atomic_write_text(a.root / ".gitignore", "# per-row client-derived data (never commit); see article_a/archive.py PRIVATE_PATTERNS\n"
                          + "\n".join(PRIVATE_PATTERNS) + "\n")
        a._save_manifest(dict(schema=SCHEMA_VERSION, run_id=run_id, created_utc=utc_now(), base_commit=g["commit"],
                              base_branch=g["branch"], stages={}, experiments={}, files={}, notes=[]))
        atomic_write_json(a.root / "environment.json", environment_record())
        atomic_write_text(base / "LATEST", run_id + "\n")
        a.journal("run_created", run_id=run_id, git=g)
        return a

    @classmethod
    def open(cls, base: Path, repo: Path, run_id: str | None = None) -> RunArchive:
        base = Path(base)
        if run_id is None:
            run_id = (base / "LATEST").read_text().strip()
        a = cls(base, run_id, repo)
        if not (a.root / "manifest.json").exists():
            raise FileNotFoundError(a.root / "manifest.json")
        return a

    # ------------------------------------------------------------------ manifest + journal
    @contextlib.contextmanager
    def _lock(self):
        """Inter-process lock for manifest read-modify-write (two pipeline stages may run concurrently)."""
        import fcntl
        with open(self.root / ".manifest.lock", "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    @property
    def manifest(self) -> dict:
        return json.loads((self.root / "manifest.json").read_text())

    def _save_manifest(self, m: dict) -> None:
        atomic_write_json(self.root / "manifest.json", m)

    def journal(self, event: str, **kw) -> None:
        rec = dict(ts=utc_now(), event=event, **kw)
        with open(self.root / "execution_journal.jsonl", "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=_json_default) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def register_file(self, rel: str, *, level: str = "derived", rows: int | None = None, note: str = "") -> dict:
        p = self.root / rel
        ent = dict(sha256=sha256_file(p), bytes=p.stat().st_size, level=level, rows=rows, note=note, registered=utc_now(),
                   private=self.is_private(rel))
        with self._lock():
            m = self.manifest
            m["files"][rel] = ent
            self._save_manifest(m)
        return ent

    def register_many(self, rels, *, level: str = "derived", note: str = "") -> int:
        """Register many files with ONE manifest write (per-file registration would rewrite the manifest once per file)."""
        ents = {rel: dict(sha256=sha256_file(self.root / rel), bytes=(self.root / rel).stat().st_size, level=level, rows=None, note=note,
                          registered=utc_now(), private=self.is_private(rel)) for rel in rels}
        with self._lock():
            m = self.manifest
            m["files"].update(ents)
            self._save_manifest(m)
        return len(rels)

    def register_experiment(self, exp_id: str, **kw) -> None:
        with self._lock():
            m = self.manifest
            m["experiments"][exp_id] = dict(registered=utc_now(), **kw)
            self._save_manifest(m)

    def note(self, text: str) -> None:
        with self._lock():
            m = self.manifest
            m["notes"].append(dict(ts=utc_now(), text=text))
            self._save_manifest(m)

    @staticmethod
    def is_private(rel: str) -> bool:
        from fnmatch import fnmatch
        for pat in PRIVATE_PATTERNS:
            if pat.endswith("/") and rel.startswith(pat):
                return True
            if fnmatch(rel, pat):
                return True
        return False

    # ------------------------------------------------------------------ writing helpers (atomic + hashed + registered)
    def write_json(self, rel: str, obj, *, level: str = "derived", note: str = "") -> str:
        atomic_write_json(self.root / rel, obj)
        self.register_file(rel, level=level, note=note)
        return rel

    def write_text(self, rel: str, text: str, *, level: str = "derived", note: str = "") -> str:
        atomic_write_text(self.root / rel, text)
        self.register_file(rel, level=level, note=note)
        return rel

    def write_table(self, rel: str, df, *, level: str = "derived", note: str = "") -> str:
        atomic_write_table(self.root / rel, df)
        self.register_file(rel, level=level, rows=len(df), note=note)
        return rel

    # ------------------------------------------------------------------ stages
    def stage_done(self, name: str, params: dict | None = None) -> bool:
        """Complete iff the checkpoint exists, every output still matches its hash and (when ``params`` is given) the recorded parameters
        -- which carry the protocol tag/hash -- are identical, so a stage computed under another protocol version is never reused."""
        f = self.root / "checkpoints" / f"{name}.done.json"
        if not f.exists():
            return False
        rec = json.loads(f.read_text())
        if params is not None and json.dumps(rec.get("params"), sort_keys=True, default=_json_default) != json.dumps(params, sort_keys=True, default=_json_default):
            return False
        for rel, h in rec.get("outputs", {}).items():
            p = self.root / rel
            if not p.exists() or sha256_file(p) != h:
                return False
        return rec.get("status") == "ok"

    @contextlib.contextmanager
    def stage(self, name: str, params: dict | None = None, *, force: bool = False):
        """Run a stage once. Yields a StageCtx (or None if already complete and not forced)."""
        params = params or {}
        if not force and self.stage_done(name, params):
            self.journal("stage_skipped_complete", stage=name)
            yield None
            return
        g = git_state(self.repo)
        ctx = StageCtx(name, params, utc_now(), time.time())
        self.journal("stage_start", stage=name, params=params, git=g, cmd=" ".join(sys.argv))
        with self._lock():
            m = self.manifest
            m["stages"][name] = dict(status="running", started=ctx.started, code_commit=g["commit"], code_dirty=g["dirty"], params=params,
                                     command=" ".join(sys.argv))
            self._save_manifest(m)
        try:
            yield ctx
        except BaseException as exc:
            with self._lock():
                m = self.manifest
                m["stages"][name].update(status="failed", ended=utc_now(), error=repr(exc))
                self._save_manifest(m)
            self.journal("stage_failed", stage=name, error=repr(exc), trace=traceback.format_exc()[-2000:])
            raise
        outputs = {rel: self.manifest["files"][rel]["sha256"] for rel in ctx.outputs if rel in self.manifest["files"]}
        with self._lock():
            m = self.manifest
            m["stages"][name].update(status="ok", ended=utc_now(), seconds=round(time.time() - ctx.t0, 2), metrics=ctx.metrics,
                                     n_outputs=len(outputs))
            self._save_manifest(m)
        atomic_write_json(self.root / "checkpoints" / f"{name}.done.json",
                          dict(stage=name, status="ok", ended=utc_now(), outputs=outputs, metrics=ctx.metrics,
                               code_commit=g["commit"], params=params))
        self.journal("stage_done", stage=name, seconds=round(time.time() - ctx.t0, 2), n_outputs=len(outputs), metrics=ctx.metrics)

    # ------------------------------------------------------------------ validation
    def validate(self, *, deep: bool = True) -> dict:
        """Check manifest vs disk. Returns dict(ok, problems[], n_files, n_private, n_experiments)."""
        m = self.manifest
        problems = []
        for rel, ent in m["files"].items():
            p = self.root / rel
            if not p.exists():
                problems.append(f"missing: {rel}")
            elif p.stat().st_size != ent["bytes"]:
                problems.append(f"size changed: {rel}")
            elif deep and sha256_file(p) != ent["sha256"]:
                problems.append(f"sha256 changed: {rel}")
        for name, st in m["stages"].items():
            if st.get("status") == "running":
                problems.append(f"stage still marked running (interrupted): {name}")
        for exp_id, e in m["experiments"].items():
            for need in ("hypothesis", "stage"):
                if need not in e:
                    problems.append(f"experiment {exp_id} lacks '{need}'")
        for tmp in self.root.rglob("*.tmp"):
            problems.append(f"leftover temp file: {tmp.relative_to(self.root)}")
        return dict(ok=not problems, problems=problems, n_files=len(m["files"]), n_private=sum(1 for e in m["files"].values() if e.get("private")),
                    n_experiments=len(m["experiments"]))
