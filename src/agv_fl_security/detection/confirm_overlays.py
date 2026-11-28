"""Change 30: generate the CONFIRM overlay set (fresh master seed, fresh placements) with the Change 29 generator, UNCHANGED.

The Change 29 generator ``injection/synthetic.py`` hard-codes ``MASTER = 29`` (read by ``make_rng`` at call time) and takes the
placement windows as an argument of ``build_overlay``.  Here the module constant ``syn.MASTER`` is set to 30 INSIDE THIS PROCESS
only (context manager, restored on exit); ``synthetic.py`` itself is not edited (its sha256 is recorded in the freeze file and
compared with the Change 29 freeze).  Everything else is the C29 code path: the same 16 families / parameters (``syn.SPECS``),
``build_overlay`` (rounding, clipping, notebook ffill, EFFECTIVE mask), ``write_scenario`` (C29 on-disk format) and
``overlay_sha256``.

    master seed 30, windows {6, 11, 16, 21} (disjoint from DEV {3, 8, 13, 18} and TEST {5, 10, 15, 20, 23}), clients 1 and 3
    rng = default_rng([30, family_id, severity_id, window, client]);   scenario ids <key>__confirm__c<client>

NOTHING is evaluated on these overlays here.  Detectors/repair/forecasting must only be run on them after the frozen final
candidates are fixed (protocol-c30.md, C1).  ``protocols/confirm_freeze.json`` is written once; re-running ``generate`` when it
exists only verifies.

Usage: python -m agv_fl_security.detection.confirm_overlays --stage generate|verify
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pandas as pd

from agv_fl_security.injection import native_loader as nl29
from agv_fl_security.injection import synthetic as syn
from agv_fl_security.detection import native_loader as nl30

C30 = nl30.DEFAULT_C30_ROOT
C29 = nl29.DEFAULT_RUN_ROOT
OUT = C30 / "sensor_attacks" / "overlays_confirm"
FREEZE = C30 / "protocols" / "confirm_freeze.json"
MASTER_CONFIRM = 30
CONFIRM_WINDOWS = (6, 11, 16, 21)
CONFIRM_CLIENTS = (1, 3)
SET_NAME = "confirm"
RUN_ID = "c30-r1-20261124"


@contextlib.contextmanager
def master_seed(n: int) -> Iterator[None]:
    """Set ``syn.MASTER`` in this process only; always restored (the generator file is never edited)."""
    old = syn.MASTER
    syn.MASTER = int(n)
    try:
        yield
    finally:
        syn.MASTER = old


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_set(master: int, windows, clients, ref: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{scenario_id: overlay dict} (in memory) with the C29 generator and ``syn.MASTER = master``."""
    out: Dict[str, Dict[str, Any]] = {}
    with master_seed(master):
        for spec in syn.SPECS:
            for c in clients:
                ov = syn.build_overlay(spec, ref["signals"][c - 1], ref["voltages"][c - 1], tuple(windows), c)
                out[syn.scenario_id(spec.key, SET_NAME, c)] = ov
    return out


def generate() -> Dict[str, Any]:
    if FREEZE.exists():
        print(f"{FREEZE} exists: not regenerating (frozen); verifying instead")
        return verify()
    ref = syn.load_clean_reference(C29)                    # cached read-only npz of the C29 clean reference
    OUT.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    shas: Dict[str, str] = {}
    per_scn: Dict[str, Dict[str, Any]] = {}
    with master_seed(MASTER_CONFIRM):
        assert syn.MASTER == MASTER_CONFIRM
        for spec in syn.SPECS:
            for c in CONFIRM_CLIENTS:
                ov = syn.build_overlay(spec, ref["signals"][c - 1], ref["voltages"][c - 1], CONFIRM_WINDOWS, c)
                sid = syn.scenario_id(spec.key, SET_NAME, c)
                meta = syn.write_scenario(OUT, sid, ov, spec, SET_NAME)     # unchanged C29 writer / on-disk format
                shas[sid] = meta["sha256"]
                eff = ov["mask_voltage_effective"] if spec.channel == "voltage" else ov["mask_effective"]
                per_w = [int(eff[(w - 1) * syn.WINDOW:w * syn.WINDOW].sum()) for w in CONFIRM_WINDOWS]
                per_scn[sid] = {"effective_rows_per_window": per_w, "n_nominal_target": meta["n_nominal_target"],
                                "n_effective_target": meta["n_effective_target"], "n_effective_voltage": meta["n_effective_voltage"]}
                rows.append({k: meta[k] for k in ("scenario_id", "key", "family", "group", "channel", "set", "client",
                                                  "n_effective_target", "n_nominal_target", "n_effective_voltage", "sha256")})
    assert syn.MASTER == 29, "syn.MASTER must be restored"
    idx = pd.DataFrame(rows)
    idx_path = OUT / "synthetic_overlays" / "index.csv"
    idx.to_csv(idx_path, index=False)
    # sanity: the same pipeline with master 29 and the C29 TEST windows reproduces the frozen C29 overlays (generator is unchanged)
    c29_freeze = json.loads((C29 / "protocols" / "synthetic_freeze.json").read_text())
    chk_ok = True
    for sid in ("spike_a3__test__c1", "drift_p4__test__c3", "replay_l2w__test__c1", "volt_5000__test__c3", "noise_sd2__test__c1"):
        key, _, c = syn.parse_scenario_id(sid)
        with master_seed(29):
            ov = syn.build_overlay(syn.SPEC_BY_KEY[key], ref["signals"][c - 1], ref["voltages"][c - 1], syn.TEST_WINDOWS, c)
        chk_ok &= syn.overlay_sha256(ov) == c29_freeze["overlay_sha256"][sid]
    # information: same windows, master 29 vs 30 (stochastic families must differ; deterministic ones may coincide)
    same_as_master29: Dict[str, bool] = {}
    ov29 = build_set(29, CONFIRM_WINDOWS, CONFIRM_CLIENTS, ref)
    for sid, ov in ov29.items():
        same_as_master29[sid] = syn.overlay_sha256(ov) == shas[sid]
    syn_sha = sha256_file(Path(syn.__file__))
    freeze = {
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "run_id": RUN_ID, "frozen_by": "Oleksandr Muliarevych (Change 30 A4)",
        "purpose": "CONFIRM overlay set: generated once, frozen BEFORE any method is evaluated on it; used only for the frozen "
                   "final candidates (protocol-c30.md C1); never tuned on; NOT evaluated at generation time",
        "no_evaluation_at_freeze": True,
        "generator": {
            "module": "src/agv_fl_security/injection/synthetic.py", "sha256": syn_sha,
            "sha256_equals_C29_freeze": syn_sha == c29_freeze["synthetic_py_sha256"],
            "functions_used_unchanged": ["SPECS", "build_overlay", "apply_window", "make_rng", "notebook_fill", "overlay_sha256",
                                         "write_scenario", "load_clean_reference", "effective_events"],
            "modification": "NONE to the file. Module constant syn.MASTER is set to 30 in the generating process only "
                            "(contextlib context manager in confirm_overlays.py, restored on exit and asserted); the windows are "
                            "the `windows` argument of build_overlay (the generator's DEV_WINDOWS/TEST_WINDOWS/SETS are not used).",
            "master_29_regression_check_5_test_overlays_equal_C29_freeze": bool(chk_ok)},
        "driver": {"module": "src/agv_fl_security/detection/confirm_overlays.py",
                   "sha256": sha256_file(Path(__file__))},
        "master_seed": MASTER_CONFIRM,
        "rng": f"default_rng([{MASTER_CONFIRM}, family_id, severity_id, window, client]) (window = 1-based injected window number)",
        "windows": list(CONFIRM_WINDOWS), "fault_clients": list(CONFIRM_CLIENTS), "knee_control_client": 2,
        "knee_control_note": "client 2 is never injected (natural knee control), as in C29",
        "disjoint_from": {"dev_windows": list(syn.DEV_WINDOWS), "test_windows": list(syn.TEST_WINDOWS),
                          "disjoint": not (set(CONFIRM_WINDOWS) & (set(syn.DEV_WINDOWS) | set(syn.TEST_WINDOWS)))},
        "note_adjacent_windows": "window 6 follows TEST window 5 and window 21 follows TEST window 20, but every scenario is a separate "
                                 "series with its own injected windows only; injections never overlap other sets",
        "families": {s.key: {"family": s.family, "group": s.group, "channel": s.channel, "params": s.params, "unit": s.unit,
                             "source": s.source, "family_id": s.family_id, "severity_id": s.severity_id} for s in syn.SPECS},
        "rounding": "np.rint to integer, clip to [0,100]; NaN -> notebook ffill/bfill/fillna(0); EFFECTIVE mask = corrupted != clean",
        "clean_reference_sha256": json.loads((C29 / "synthetic_overlays" / "_clean_reference.json").read_text())["sha256_signals"],
        "clean_reference_voltages_sha256": json.loads((C29 / "synthetic_overlays" / "_clean_reference.json").read_text())["sha256_voltages"],
        "n_scenarios": len(shas), "overlay_sha256": shas,
        "overlay_index_csv": str(idx_path.relative_to(C30)), "overlay_index_sha256": sha256_file(idx_path),
        "layout": "overlays_confirm/synthetic_overlays/<sid>/{overlay.npz,meta.json} + overlays_confirm/attack_masks_eval_only/<sid>.npz "
                  "(identical to the C29 layout produced by syn.write_scenario)",
        "per_scenario_effective_rows": per_scn,
        "placements_with_zero_effective_rows": {sid: int(sum(1 for x in v["effective_rows_per_window"] if x == 0))
                                                for sid, v in per_scn.items() if any(x == 0 for x in v["effective_rows_per_window"])},
        "same_overlay_as_master29_same_windows_(info)": same_as_master29,
    }
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(json.dumps(freeze, indent=1, default=int))
    print("wrote", FREEZE, "sha256", sha256_file(FREEZE))
    return freeze


def verify() -> Dict[str, Any]:
    fr = json.loads(FREEZE.read_text())
    bad = []
    for sid, want in fr["overlay_sha256"].items():
        ov = syn.load_overlay(OUT, sid)
        if syn.overlay_sha256(ov) != want or ov["meta"]["sha256"] != want:
            bad.append(sid)
        eff_ok = np.array_equal(ov["mask_effective"], ov["target"] != ov["clean_target"])
        effv_ok = np.array_equal(ov["mask_voltage_effective"], ov["voltage"] != ov["clean_voltage"])
        if not (eff_ok and effv_ok):
            bad.append(sid + ":effective-mask")
    gen_ok = sha256_file(Path(syn.__file__)) == fr["generator"]["sha256"]
    idx_ok = sha256_file(OUT / "synthetic_overlays" / "index.csv") == fr["overlay_index_sha256"]
    res = {"n_scenarios": len(fr["overlay_sha256"]), "bad": bad, "generator_sha_unchanged": gen_ok, "index_sha_ok": idx_ok,
           "freeze_file_sha256": sha256_file(FREEZE), "syn_MASTER_now": syn.MASTER}
    print(json.dumps(res, indent=1))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["generate", "verify"])
    a = ap.parse_args(argv)
    generate() if a.stage == "generate" else verify()


if __name__ == "__main__":
    main()
