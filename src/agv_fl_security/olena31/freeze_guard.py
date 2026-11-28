"""Change 31 freeze enforcement (protocol section 11.4; R1 findings F2 / F3).

``C31/protocols/confirm31_freeze.json`` records ``code_sha256``: the sha256 of every file that defines the confirmatory computation
(candidate routing, Stage A / B / collector / D, overlay generator, this guard, the Change 30 LVC / bootstrap modules, the Change 29
generator, the native notebook cell, the protocol, and the helper modules those stages import).  ``verify`` recomputes every hash and
refuses on any difference, so a post-freeze code change cannot silently feed a confirmatory number.  In addition ``routing.py`` must
equal the hash recorded in ``C31/protocols/candidate_freeze.json["sha256"]`` (the candidate itself is frozen separately, before
CONFIRM31 existed) and the candidate-freeze file itself must equal the hash stored in the CONFIRM31 freeze.

Callers: ``stage_a.py --set confirm31`` (registry), ``stage_b.py`` for the ``confirm31`` overlay source (pre-flight and every ``one`` run),
``stage_d.py --mode confirm31`` and the CONFIRM31 freeze writer (``overlays31.generate_confirm31`` stores the hashes).

This module deliberately imports nothing heavy (hashlib / json / pathlib only).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[3]
C31 = REPO / "research_artifacts" / "olena-new-benchmark" / "change31-quantile-lvc"
PROT = C31 / "protocols"
FREEZE = PROT / "confirm31_freeze.json"
CAND_FREEZE = PROT / "candidate_freeze.json"

ROUTING_REL = "src/agv_fl_security/olena31/routing.py"
PROTOCOL_REL = "docs/research/olena31/protocols/CHANGE31_PROTOCOL.md"
CELL_REL = "research_artifacts/olena-new-benchmark/change30-final-v2/native_notebook_snapshot/cell1_source.py"

# protocol section 11.4 (the list the protocol names)
CORE_FILES = (
    ROUTING_REL,
    "src/agv_fl_security/olena31/stage_a.py",
    "src/agv_fl_security/olena31/stage_b.py",
    "src/agv_fl_security/olena31/stage_b_collect.py",
    "src/agv_fl_security/olena31/stage_d.py",
    "src/agv_fl_security/olena31/overlays31.py",
    "src/agv_fl_security/olena31/freeze_guard.py",
    "src/agv_fl_security/olena30/lvc.py",
    "src/agv_fl_security/olena30/stats_blocks.py",
    "src/agv_fl_security/olena29/synthetic.py",
    CELL_REL,
    PROTOCOL_REL,
)
# modules that Stage A / B / the collector import and whose behaviour enters a confirmatory number (R1-F2); hashed as well
EXTRA_FILES = (
    "src/agv_fl_security/olena30/fl_impact_stats.py",
    "src/agv_fl_security/olena29/screen.py",
    "src/agv_fl_security/olena30/detect_bench.py",
    "src/agv_fl_security/olena30/repair_bench.py",
    "src/agv_fl_security/olena30/hybrid_screen.py",
    "src/agv_fl_security/olena30/instrument.py",
    "src/agv_fl_security/olena30/runner_native.py",
    "src/agv_fl_security/olena30/native_loader.py",
    "src/agv_fl_security/olena30/attack_runner.py",
)
CODE_FILES = CORE_FILES + EXTRA_FILES


class FreezeMismatch(RuntimeError):
    """The code on disk differs from the CONFIRM31 freeze (or the freeze is incomplete)."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(repo: Path = REPO, files: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """{repo-relative path: sha256}; a missing file raises ``FileNotFoundError`` (a frozen file must exist)."""
    out: Dict[str, str] = {}
    for rel in (CODE_FILES if files is None else files):
        p = Path(repo) / rel
        if not p.is_file():
            raise FileNotFoundError(f"frozen code file missing: {p}")
        out[rel] = sha256_file(p)
    return out


def fingerprint(hashes: Dict[str, str]) -> str:
    """One sha256 over the sorted ``path  sha256`` lines (recorded in Stage A parts and Stage B status files)."""
    return hashlib.sha256("\n".join(f"{k}  {hashes[k]}" for k in sorted(hashes)).encode()).hexdigest()


def current_fingerprint(repo: Path = REPO, files: Optional[Sequence[str]] = None) -> str:
    return fingerprint(code_hashes(repo, files))


def candidate_routing_sha(candidate_freeze: Path, routing_rel: str = ROUTING_REL) -> str:
    """The routing.py hash frozen in ``candidate_freeze.json["sha256"]``; raises ``FreezeMismatch`` if it is not recorded."""
    d = json.loads(Path(candidate_freeze).read_text())
    sha = (d.get("sha256") or {}).get(routing_rel) if isinstance(d.get("sha256"), dict) else None
    if not sha:
        raise FreezeMismatch(f"candidate freeze {candidate_freeze} records no sha256 for {routing_rel}")
    return str(sha)


def _resolve(p: str, repo: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else Path(repo) / q


def verify(freeze_path: Path = FREEZE, candidate_freeze: Optional[Path] = None, repo: Path = REPO, files: Optional[Sequence[str]] = None,
           routing_rel: str = ROUTING_REL, strict: bool = True) -> Dict[str, Any]:
    """Recompute every hash of ``freeze["code_sha256"]`` and compare.  ``strict``: raise ``FreezeMismatch`` listing every problem.

    Checks: (1) the freeze file exists and lists every required file; (2) every listed file hashes to the frozen value; (3) the candidate
    freeze file exists, equals ``freeze["candidate_freeze_sha256"]`` and records the same routing.py hash as the freeze; (4) routing.py
    equals the candidate-freeze hash."""
    required = list(CODE_FILES if files is None else files)
    problems: List[str] = []
    fp = Path(freeze_path)
    if not fp.exists():
        problems.append(f"freeze file {fp} does not exist (CONFIRM31 is not frozen)")
        return _finish(problems, strict, None, 0)
    fr = json.loads(fp.read_text())
    frozen = fr.get("code_sha256")
    if not isinstance(frozen, dict) or not frozen:
        problems.append(f"{fp.name} has no 'code_sha256' (written by a freeze step older than protocol v1.2)")
        return _finish(problems, strict, None, 0)
    for rel in required:
        if rel not in frozen:
            problems.append(f"{rel}: not recorded in code_sha256")
    now: Dict[str, str] = {}
    for rel, want in frozen.items():
        p = Path(repo) / rel
        if not p.is_file():
            problems.append(f"{rel}: file missing (frozen {want[:12]})")
            continue
        got = sha256_file(p)
        now[rel] = got
        if got != want:
            problems.append(f"{rel}: sha256 {got[:12]}... != frozen {want[:12]}...")
    # candidate freeze / routing.py
    cand_path = Path(candidate_freeze) if candidate_freeze is not None else _resolve(fr.get("candidate_freeze_path") or str(CAND_FREEZE), repo)
    if not cand_path.is_file():
        problems.append(f"candidate freeze {cand_path} is missing")
    else:
        if fr.get("candidate_freeze_sha256") and sha256_file(cand_path) != fr["candidate_freeze_sha256"]:
            problems.append("candidate freeze file differs from the hash stored in the CONFIRM31 freeze")
        try:
            want_r = candidate_routing_sha(cand_path, routing_rel)
        except FreezeMismatch as e:
            problems.append(str(e))
            want_r = None
        if want_r is not None:
            rp = Path(repo) / routing_rel
            got_r = sha256_file(rp) if rp.is_file() else None
            if got_r != want_r:
                problems.append(f"{routing_rel}: sha256 {str(got_r)[:12]}... != candidate freeze {want_r[:12]}...")
            if fr.get("candidate_routing_sha256") and fr["candidate_routing_sha256"] != want_r:
                problems.append("candidate_routing_sha256 stored in the CONFIRM31 freeze differs from candidate_freeze.json")
    return _finish(problems, strict, fingerprint(now) if now else None, len(now))


def _finish(problems: List[str], strict: bool, fp: Optional[str], n: int) -> Dict[str, Any]:
    res = {"ok": not problems, "problems": problems, "code_fingerprint": fp, "n_files": n}
    if problems and strict:
        shown = "\n  ".join(problems[:12]) + (f"\n  ... {len(problems)} problems" if len(problems) > 12 else "")
        raise FreezeMismatch("CONFIRM31 freeze check FAILED (refusing to run):\n  " + shown +
                             "\nAny change after the freeze is an explicitly labelled amendment (protocol section 8), never a silent edit.")
    return res


def require(freeze_path: Path = FREEZE, **kw: Any) -> Dict[str, Any]:
    """``verify`` that always raises on a problem."""
    kw["strict"] = True
    return verify(freeze_path, **kw)
