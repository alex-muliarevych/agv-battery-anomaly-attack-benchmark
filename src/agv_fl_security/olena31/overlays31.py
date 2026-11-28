"""Change 31 overlay builders: NEW families (mixed abrupt+persistent, persistent voltage controls), the DEV-extra set and the
CONFIRM31 registry (guarded, written exactly once).

The Change 29 generator ``olena29/synthetic.py`` is used UNCHANGED (its ``apply_window`` / ``build_overlay`` / ``write_scenario`` /
``overlay_sha256`` / ``effective_events``); ``syn.MASTER`` is set in this process only (context manager, restored on exit), exactly as
Change 30 did.  The 16 C29 families keep their C29 parameters and rng streams
(``default_rng([MASTER, family_id, severity_id, window, client])``).

NEW families (protocol §5; C31-local ids; severity id 0):

  mixed_step_spike    step_p5 THEN spike_a8 on the same window (target).  Sequential composition: the second operator acts on the
                      output of the first (the C29 ``apply_window`` is called with the already-corrupted array as its base), each with its
                      own C29 rng stream (step: fid 1 / sid 0, spike: fid 0 / sid 1); nominal masks OR-ed; rounded / clipped once at the end.
  mixed_drift_dropout drift_p4 THEN dropout_0 on the same window (target), same rules.
  volt_step_1150      voltage only (level untouched): +-1150 mV (random sign) from onset ~ U[60, 300) to the window end.   fid 11
  volt_offset_460     voltage only: +460 mV on a 300-row block placed in [EDGE, WINDOW-EDGE).                              fid 12
  volt_drift_920      voltage only: 0 -> +-920 mV linear ramp over the window (random sign), rounded to integer mV.        fid 13

(mixed families carry the C31-local labels fid 21 / 22 in the metadata only; their rng streams are those of their components.)

Stages (CLI):
  --stage dev-extra                  build the 5 families on the DEV windows (3, 8, 13, 18), clients 1 and 3, master seed 3101 into
                                     ``C31/dev_check/overlays_dev_extra/`` (+ index.csv + sha256 json).  DEV only; safe to re-run.
  --stage confirm31 --freeze-step    FROZEN registry: 16 C29 + 5 new families x clients 1-3, windows (4, 9, 14, 19, 24), master 31
                                     -> ``C31/overlays_confirm31/`` + ``C31/protocols/confirm31_freeze.json``.  REFUSES unless
                                     ``C31/protocols/candidate_freeze.json`` exists AND ``--freeze-step`` is given AND routing.py equals
                                     the hash recorded in the candidate freeze; never regenerates once the freeze file exists.  The freeze
                                     records ``code_sha256`` (protocol section 11.4, see ``freeze_guard``) and the candidate hashes.
                                     Nothing is evaluated here.
  --stage verify-confirm31           hash gate for the frozen CONFIRM31 set.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from agv_fl_security.olena29 import native_loader as nl29
from agv_fl_security.olena29 import synthetic as syn
from agv_fl_security.olena31 import freeze_guard as fg

REPO = Path(__file__).resolve().parents[3]
C29 = nl29.DEFAULT_RUN_ROOT
C31 = REPO / "research_artifacts" / "olena-new-benchmark" / "change31-quantile-lvc"
DEV_EXTRA = C31 / "dev_check" / "overlays_dev_extra"
CONFIRM31 = C31 / "overlays_confirm31"
PROT = C31 / "protocols"
CAND_FREEZE = PROT / "candidate_freeze.json"
FREEZE = PROT / "confirm31_freeze.json"

WINDOW, EDGE = syn.WINDOW, syn.EDGE
MASTER_DEV_EXTRA = 3101
MASTER_CONFIRM31 = 31
DEV_WINDOWS = tuple(syn.DEV_WINDOWS)                  # (3, 8, 13, 18)
DEV_CLIENTS = tuple(syn.FAULT_CLIENTS)                # (1, 3)
CONFIRM31_WINDOWS = (4, 9, 14, 19, 24)
CONFIRM31_CLIENTS = (1, 2, 3)
SET_DEV, SET_CONFIRM31 = "dev", "confirm31"
RUN_ID = "c31-r1-20261124"

FAMILY_IDS31 = {"voltstep": 11, "voltoffset": 12, "voltdrift": 13, "mixed_step_spike": 21, "mixed_drift_dropout": 22}


@dataclasses.dataclass(frozen=True)
class Spec31(syn.Spec):
    """C29 ``Spec`` with C31-local family ids (the C29 ``FAMILY_IDS`` dict is not edited)."""

    @property
    def family_id(self) -> int:
        return FAMILY_IDS31.get(self.family, syn.FAMILY_IDS.get(self.family))


_SRC = "docs/research/olena31/protocols/CHANGE31_PROTOCOL.md §5"
NEW_SPECS: List[Spec31] = [
    Spec31("mixed_step_spike", "mixed_step_spike", 0, "G1", "target", {"components": ["step_p5", "spike_a8"]}, "levels", _SRC,
           "step_p5 then spike_a8 on the same window (sequential composition, independent C29 rng streams, nominal OR-ed)"),
    Spec31("mixed_drift_dropout", "mixed_drift_dropout", 0, "G2", "target", {"components": ["drift_p4", "dropout_0"]}, "levels", _SRC,
           "drift_p4 then dropout_0 on the same window (sequential composition, independent C29 rng streams, nominal OR-ed)"),
    Spec31("volt_step_1150", "voltstep", 0, "G1", "voltage", {"amp": 1150, "onset": [60, 300]}, "mV(assumed)", _SRC,
           "voltage only: +-1150 mV (~5 levels) step from onset in [60,300) to the window end; target untouched"),
    Spec31("volt_offset_460", "voltoffset", 0, "G1", "voltage", {"amp": 460, "len": 300}, "mV(assumed)", _SRC,
           "voltage only: +460 mV (~2 levels) on a 300-row block in [EDGE, WINDOW-EDGE); target untouched"),
    Spec31("volt_drift_920", "voltdrift", 0, "G1", "voltage", {"amp": 920, "len": 600}, "mV(assumed)", _SRC,
           "voltage only: 0 -> +-920 mV (~4 levels) linear ramp over the whole window, rounded; target untouched"),
]
NEW_SPEC_BY_KEY: Dict[str, Spec31] = {s.key: s for s in NEW_SPECS}
MIXED_COMPONENTS = {s.key: tuple(s.params["components"]) for s in NEW_SPECS if s.key.startswith("mixed_")}
VOLT_NEW_KEYS = ("volt_step_1150", "volt_offset_460", "volt_drift_920")
ALL31_SPECS: List[syn.Spec] = list(syn.SPECS) + list(NEW_SPECS)
ALL31_BY_KEY: Dict[str, syn.Spec] = {s.key: s for s in ALL31_SPECS}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def master_seed(n: int) -> Iterator[None]:
    """Set ``syn.MASTER`` in this process only; always restored (the generator file is never edited)."""
    old = syn.MASTER
    syn.MASTER = int(n)
    try:
        yield
    finally:
        syn.MASTER = old


def make_rng31(spec: Spec31, window: int, client: int) -> np.random.Generator:
    return np.random.default_rng([syn.MASTER, spec.family_id, spec.severity_id, int(window), int(client)])


# ------------------------------------------------------------------------------------------------ generators
def apply_volt_window(spec: Spec31, clean_v: np.ndarray, volt: np.ndarray, nominal_v: np.ndarray, window: int, client: int,
                      events: List[dict]) -> None:
    """Persistent voltage corruptions of ONE injected window (1-based).  ``volt`` / ``nominal_v`` are modified in place; integer mV."""
    rng = make_rng31(spec, window, client)
    lo = (window - 1) * WINDOW
    p = spec.params
    if spec.family == "voltstep":
        onset = lo + int(rng.integers(p["onset"][0], p["onset"][1]))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        end = lo + WINDOW
        volt[onset:end] = clean_v[onset:end] + sgn * p["amp"]
        nominal_v[onset:end] = True
        events.append({"start": onset, "end": end, "sign": sgn, "amp_mV": p["amp"]})
    elif spec.family == "voltoffset":
        L = int(p["len"])
        hi = max(WINDOW - EDGE - L, EDGE + 1)
        s = lo + int(rng.integers(EDGE, hi + 1))
        volt[s:s + L] = clean_v[s:s + L] + p["amp"]
        nominal_v[s:s + L] = True
        events.append({"start": s, "end": s + L, "amp_mV": p["amp"]})
    elif spec.family == "voltdrift":
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        ramp = np.rint(sgn * p["amp"] * np.arange(WINDOW) / float(WINDOW - 1))
        volt[lo:lo + WINDOW] = clean_v[lo:lo + WINDOW] + ramp
        nominal_v[lo:lo + WINDOW] = True
        events.append({"start": lo, "end": lo + WINDOW, "sign": sgn, "amp_mV_end": p["amp"]})
    else:
        raise ValueError(spec.family)


def _assemble(tgt: np.ndarray, volt: np.ndarray, clean_t: np.ndarray, clean_v: np.ndarray, nominal: np.ndarray,
              nominal_v: np.ndarray, events: List[dict], windows: Sequence[int], client: int) -> Dict[str, Any]:
    return {"target": tgt, "voltage": volt, "clean_target": clean_t, "clean_voltage": clean_v,
            "mask_effective": tgt != clean_t, "mask_nominal": nominal, "mask_voltage_effective": volt != clean_v,
            "mask_voltage_nominal": nominal_v, "events": events, "windows": list(map(int, windows)), "client": int(client)}


def build_mixed(spec: Spec31, clean_target: np.ndarray, clean_voltage: np.ndarray, windows: Sequence[int], client: int) -> Dict[str, Any]:
    """Sequential composition of the two C29 operators of ``spec.params['components']`` on every injected window."""
    comps = [syn.SPEC_BY_KEY[k] for k in spec.params["components"]]
    clean_t = np.asarray(clean_target, dtype=np.float64)
    clean_v = np.asarray(clean_voltage, dtype=np.float64)
    tgt = clean_t.copy()
    nominal = np.zeros(len(tgt), dtype=bool)
    events: List[dict] = []
    for w in windows:
        for comp in comps:
            base = tgt.copy()                                   # the 2nd operator acts on the output of the 1st
            ev_w: List[dict] = []
            syn.apply_window(comp, base, tgt, nominal, int(w), client, ev_w)
            for e in ev_w:
                e.update({"window": int(w), "component": comp.key})
            events.extend(ev_w)
    tgt = np.clip(np.rint(tgt), syn.LEVEL_LO, syn.LEVEL_HI)
    return _assemble(tgt, clean_v.copy(), clean_t, clean_v, nominal, np.zeros(len(tgt), dtype=bool), events, windows, client)


def build_volt_new(spec: Spec31, clean_target: np.ndarray, clean_voltage: np.ndarray, windows: Sequence[int], client: int) -> Dict[str, Any]:
    clean_t = np.asarray(clean_target, dtype=np.float64)
    clean_v = np.asarray(clean_voltage, dtype=np.float64)
    volt = clean_v.copy()
    nominal_v = np.zeros(len(volt), dtype=bool)
    events: List[dict] = []
    for w in windows:
        ev_w: List[dict] = []
        apply_volt_window(spec, clean_v, volt, nominal_v, int(w), client, ev_w)
        for e in ev_w:
            e["window"] = int(w)
        events.extend(ev_w)
    return _assemble(clean_t.copy(), volt, clean_t, clean_v, np.zeros(len(volt), dtype=bool), nominal_v, events, windows, client)


def build_overlay31(spec: syn.Spec, clean_target: np.ndarray, clean_voltage: np.ndarray, windows: Sequence[int], client: int) -> Dict[str, Any]:
    """Overlay of any of the 21 families (C29 families through the UNCHANGED ``syn.build_overlay``)."""
    if spec.key in MIXED_COMPONENTS:
        return build_mixed(spec, clean_target, clean_voltage, windows, client)          # type: ignore[arg-type]
    if spec.key in NEW_SPEC_BY_KEY:
        return build_volt_new(spec, clean_target, clean_voltage, windows, client)       # type: ignore[arg-type]
    return syn.build_overlay(spec, clean_target, clean_voltage, tuple(windows), client)


def write_scenario31(root: Path, sid: str, ov: Dict[str, Any], spec: syn.Spec, set_name: str) -> Dict[str, Any]:
    """C29 on-disk layout via the unchanged ``syn.write_scenario``; meta.json is then annotated (master seed, rng, components)."""
    meta = syn.write_scenario(root, sid, ov, spec, set_name)
    extra: Dict[str, Any] = {"master_seed": int(syn.MASTER), "generator": "olena31/overlays31.py + olena29/synthetic.py"}
    if spec.key in MIXED_COMPONENTS:
        extra["components"] = list(MIXED_COMPONENTS[spec.key])
        extra["rng"] = ("sequential: " + " then ".join(
            f"default_rng([{syn.MASTER}, {syn.SPEC_BY_KEY[k].family_id}, {syn.SPEC_BY_KEY[k].severity_id}, <window>, {ov['client']}]) for {k}"
            for k in MIXED_COMPONENTS[spec.key]))
    elif spec.key in NEW_SPEC_BY_KEY:
        extra["rng"] = f"default_rng([{syn.MASTER}, {spec.family_id}, {spec.severity_id}, <window>, {ov['client']}])"
        extra["rounding"] = "integer mV amplitudes; voltage ramp rounded with np.rint; target untouched"
    meta.update(extra)
    (Path(root) / "synthetic_overlays" / sid / "meta.json").write_text(json.dumps(meta, indent=1, default=int))
    return meta


def _rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(C31))
    except ValueError:
        return str(p)


def _rel_repo(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _protocol_copy_info() -> Dict[str, Any]:
    """Informational: does the protocol copy kept under C31/protocols equal the repository protocol (the hashed one)?"""
    repo_p, c31_p = REPO / fg.PROTOCOL_REL, PROT / "CHANGE31_PROTOCOL.md"
    if not c31_p.exists():
        return {"c31_copy_exists": False}
    return {"c31_copy_exists": True, "c31_copy_sha256": sha256_file(c31_p), "equals_repo_protocol": sha256_file(c31_p) == sha256_file(repo_p)}


def _index_row(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {k: meta[k] for k in ("scenario_id", "key", "family", "group", "channel", "set", "client",
                                 "n_effective_target", "n_nominal_target", "n_effective_voltage", "sha256")}


def _per_window_eff(ov: Dict[str, Any], channel: str, windows: Sequence[int]) -> List[int]:
    eff = ov["mask_voltage_effective"] if channel == "voltage" else ov["mask_effective"]
    return [int(eff[(w - 1) * WINDOW:w * WINDOW].sum()) for w in windows]


# ------------------------------------------------------------------------------------------------ DEV-extra
def build_dev_extra(root: Path = DEV_EXTRA) -> pd.DataFrame:
    """5 new families on the DEV windows, clients 1 and 3, master seed 3101 (DEV only; deterministic, safe to re-run)."""
    ref = syn.load_clean_reference(C29)
    root = Path(root)
    rows: List[Dict[str, Any]] = []
    shas: Dict[str, str] = {}
    per_scn: Dict[str, Any] = {}
    with master_seed(MASTER_DEV_EXTRA):
        assert syn.MASTER == MASTER_DEV_EXTRA
        for spec in NEW_SPECS:
            for c in DEV_CLIENTS:
                ov = build_overlay31(spec, ref["signals"][c - 1], ref["voltages"][c - 1], DEV_WINDOWS, c)
                sid = syn.scenario_id(spec.key, SET_DEV, c)
                meta = write_scenario31(root, sid, ov, spec, SET_DEV)
                shas[sid] = meta["sha256"]
                per_scn[sid] = {"effective_rows_per_window": _per_window_eff(ov, spec.channel, DEV_WINDOWS)}
                rows.append(_index_row(meta))
    assert syn.MASTER == 29, "syn.MASTER must be restored"
    idx = pd.DataFrame(rows)
    idx_path = root / "synthetic_overlays" / "index.csv"
    idx.to_csv(idx_path, index=False)
    info = {"purpose": "DEV-extra overlays (mixed + persistent voltage controls) for the Change 31 DEV routing check; DEV only",
            "master_seed": MASTER_DEV_EXTRA, "windows": list(DEV_WINDOWS), "clients": list(DEV_CLIENTS),
            "generator_sha256": sha256_file(Path(syn.__file__)), "driver_sha256": sha256_file(Path(__file__)),
            "overlay_sha256": shas, "index_sha256": sha256_file(idx_path), "per_scenario": per_scn,
            "clean_reference_sha256": json.loads((C29 / "synthetic_overlays" / "_clean_reference.json").read_text())["sha256_signals"]}
    (root / "dev_extra_sha256.json").write_text(json.dumps(info, indent=1, default=int))
    return idx


# ------------------------------------------------------------------------------------------------ CONFIRM31 (guarded)
class FreezeGuardError(RuntimeError):
    pass


def check_freeze_guard(candidate_freeze: Path = CAND_FREEZE, freeze_step: bool = False) -> None:
    """The CONFIRM31 overlays may be generated only after the candidate freeze exists AND the operator passes ``--freeze-step``."""
    if not Path(candidate_freeze).exists():
        raise FreezeGuardError(f"refusing to generate CONFIRM31: candidate freeze {candidate_freeze} does not exist")
    if not freeze_step:
        raise FreezeGuardError("refusing to generate CONFIRM31: explicit --freeze-step flag required")


def generate_confirm31(freeze_step: bool = False, out: Path = CONFIRM31, freeze_path: Path = FREEZE,
                       candidate_freeze: Path = CAND_FREEZE) -> Dict[str, Any]:
    """Build and FREEZE the CONFIRM31 registry.  Nothing is evaluated.  Written once; an existing freeze is only verified."""
    if Path(freeze_path).exists():
        print(f"{freeze_path} exists: not regenerating (frozen); verifying instead")
        return verify_confirm31(out=out, freeze_path=freeze_path)
    check_freeze_guard(candidate_freeze, freeze_step)
    try:                                                      # routing.py must be the frozen candidate (protocol section 11.4)
        cand_routing = fg.candidate_routing_sha(candidate_freeze)
    except fg.FreezeMismatch as e:
        raise FreezeGuardError(f"refusing to generate CONFIRM31: {e}") from e
    got_routing = fg.sha256_file(fg.REPO / fg.ROUTING_REL)
    if got_routing != cand_routing:
        raise FreezeGuardError(f"refusing to generate CONFIRM31: {fg.ROUTING_REL} sha256 {got_routing[:12]}... != candidate freeze {cand_routing[:12]}...")
    code_sha = fg.code_hashes()                               # every frozen file must exist (FileNotFoundError otherwise)
    ref = syn.load_clean_reference(C29)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    shas: Dict[str, str] = {}
    per_scn: Dict[str, Dict[str, Any]] = {}
    with master_seed(MASTER_CONFIRM31):
        assert syn.MASTER == MASTER_CONFIRM31
        for spec in ALL31_SPECS:
            for c in CONFIRM31_CLIENTS:
                ov = build_overlay31(spec, ref["signals"][c - 1], ref["voltages"][c - 1], CONFIRM31_WINDOWS, c)
                sid = syn.scenario_id(spec.key, SET_CONFIRM31, c)
                meta = write_scenario31(out, sid, ov, spec, SET_CONFIRM31)
                shas[sid] = meta["sha256"]
                per_scn[sid] = {"channel": spec.channel, "effective_rows_per_window": _per_window_eff(ov, spec.channel, CONFIRM31_WINDOWS),
                                "n_nominal_target": meta["n_nominal_target"], "n_effective_target": meta["n_effective_target"],
                                "n_effective_voltage": meta["n_effective_voltage"]}
                rows.append(_index_row(meta))
    assert syn.MASTER == 29, "syn.MASTER must be restored"
    idx = pd.DataFrame(rows)
    idx_path = out / "synthetic_overlays" / "index.csv"
    idx.to_csv(idx_path, index=False)
    c29_freeze = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())
    cref = json.loads((C29 / "synthetic_overlays" / "_clean_reference.json").read_text())
    syn_sha = sha256_file(Path(syn.__file__))
    freeze = {
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "run_id": RUN_ID,
        "purpose": "CONFIRM31 registry: generated once, frozen BEFORE any method is evaluated on it (protocol §5); never regenerated",
        "no_evaluation_at_freeze": True,
        "candidate_freeze_sha256": sha256_file(Path(candidate_freeze)),
        "candidate_freeze_path": _rel_repo(Path(candidate_freeze)),
        "candidate_routing_sha256": cand_routing,
        "code_sha256": code_sha,
        "code_fingerprint": fg.fingerprint(code_sha),
        "code_sha256_note": "protocol section 11.4: routing, stage_a, stage_b, stage_b_collect, stage_d, overlays31, freeze_guard, olena30/lvc, "
                            "olena30/stats_blocks, olena29/synthetic, the native notebook cell and the protocol, PLUS the helper modules listed in "
                            "freeze_guard.EXTRA_FILES; verified by freeze_guard.verify before Stage A (confirm31), Stage B (confirm31) and Stage D",
        "protocol_copy_in_C31": _protocol_copy_info(),
        "generator": {"module": "src/agv_fl_security/olena29/synthetic.py", "sha256": syn_sha,
                      "sha256_equals_C29_freeze": syn_sha == c29_freeze["synthetic_py_sha256"],
                      "modification": "NONE to the file; syn.MASTER = 31 set in the generating process only (restored and asserted)"},
        "driver": {"module": "src/agv_fl_security/olena31/overlays31.py", "sha256": sha256_file(Path(__file__))},
        "master_seed": MASTER_CONFIRM31,
        "rng": f"default_rng([{MASTER_CONFIRM31}, family_id, severity_id, window, client]) (window = 1-based injected window number); "
               "mixed families: the two C29 component streams in sequence",
        "windows": list(CONFIRM31_WINDOWS), "clients": list(CONFIRM31_CLIENTS),
        "disjoint_from": {"dev": list(syn.DEV_WINDOWS), "test": list(syn.TEST_WINDOWS), "c30_confirm": [6, 11, 16, 21],
                          "disjoint": not (set(CONFIRM31_WINDOWS) & (set(syn.DEV_WINDOWS) | set(syn.TEST_WINDOWS) | {6, 11, 16, 21}))},
        "families": {s.key: {"family": s.family, "group": s.group, "channel": s.channel, "params": s.params, "unit": s.unit,
                             "family_id": s.family_id, "severity_id": s.severity_id} for s in ALL31_SPECS},
        "scenario_ids": list(shas),
        "clean_reference_sha256": cref["sha256_signals"], "clean_reference_voltages_sha256": cref["sha256_voltages"],
        "n_scenarios": len(shas), "overlay_sha256": shas,
        "overlay_index_csv": _rel(idx_path), "overlay_index_sha256": sha256_file(idx_path),
        "layout": "overlays_confirm31/synthetic_overlays/<sid>/{overlay.npz,meta.json} + overlays_confirm31/attack_masks_eval_only/<sid>.npz",
        "per_scenario_effective_rows": per_scn,
        "placements_with_zero_effective_rows": {sid: int(sum(1 for x in v["effective_rows_per_window"] if x == 0))
                                                for sid, v in per_scn.items() if any(x == 0 for x in v["effective_rows_per_window"])},
    }
    Path(freeze_path).parent.mkdir(parents=True, exist_ok=True)
    Path(freeze_path).write_text(json.dumps(freeze, indent=1, default=int))
    print("wrote", freeze_path, "sha256", sha256_file(Path(freeze_path)))
    return freeze


def verify_confirm31(out: Path = CONFIRM31, freeze_path: Path = FREEZE, strict: bool = True) -> Dict[str, Any]:
    """Hash gate: every overlay (recomputed sha, meta sha, freeze sha, mask files, effective == corrupted != clean, clean == C29
    reference), the index and the generator.  Raises on any mismatch when ``strict``."""
    fr = json.loads(Path(freeze_path).read_text())
    ref = syn.load_clean_reference(C29)
    bad: List[str] = []
    for sid, want in fr["overlay_sha256"].items():
        ov = syn.load_overlay(out, sid)
        mz = np.load(Path(out) / "attack_masks_eval_only" / f"{sid}.npz")
        c = int(ov["meta"]["client"]) - 1
        ok = (syn.overlay_sha256(ov) == want and ov["meta"]["sha256"] == want
              and all(np.array_equal(mz[k], ov[k]) for k in mz.files)
              and np.array_equal(ov["mask_effective"], ov["target"] != ov["clean_target"])
              and np.array_equal(ov["mask_voltage_effective"], ov["voltage"] != ov["clean_voltage"])
              and np.array_equal(ov["clean_target"], ref["signals"][c]) and np.array_equal(ov["clean_voltage"], ref["voltages"][c])
              and sorted(ov["meta"]["windows"]) == list(fr["windows"]))
        if not ok:
            bad.append(sid)
    gen_ok = sha256_file(Path(syn.__file__)) == fr["generator"]["sha256"]
    idx_ok = sha256_file(Path(out) / "synthetic_overlays" / "index.csv") == fr["overlay_index_sha256"]
    res = {"n_scenarios": len(fr["overlay_sha256"]), "bad": bad, "generator_sha_unchanged": gen_ok, "index_sha_ok": idx_ok,
           "driver_sha256_unchanged_(info)": sha256_file(Path(__file__)) == fr["driver"]["sha256"],
           "freeze_file_sha256": sha256_file(Path(freeze_path)), "syn_MASTER_now": syn.MASTER}
    res["ALL_OK"] = bool(not bad and gen_ok and idx_ok)
    if strict and not res["ALL_OK"]:
        raise RuntimeError(f"CONFIRM31 hash check FAILED: {json.dumps(res)[:1200]}")
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["dev-extra", "confirm31", "verify-confirm31"])
    ap.add_argument("--freeze-step", action="store_true", help="REQUIRED (with candidate_freeze.json present) for --stage confirm31")
    a = ap.parse_args(argv)
    if a.stage == "dev-extra":
        idx = build_dev_extra()
        print(idx.to_string())
    elif a.stage == "confirm31":
        try:
            generate_confirm31(freeze_step=a.freeze_step)
        except FreezeGuardError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
    else:
        print(json.dumps(verify_confirm31(), indent=1))


if __name__ == "__main__":
    main()
