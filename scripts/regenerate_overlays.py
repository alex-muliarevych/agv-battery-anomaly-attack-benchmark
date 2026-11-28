"""Regenerate every injected anomaly and attack from the public dataset and check it against the frozen hashes.

The published registries (``meta.json`` and the evaluation masks of each scenario) hold the type, client, windows,
parameters, random seed and SHA-256 of every overlay, but not the overlaid series, because those contain the
dataset. This script rebuilds them with the frozen generators:

1. the clean reference (battery level and cell voltage, 3 x 15 000 rows) through the loader of Olena Pavliuk's
   notebook, checked against the hashes recorded in ``r1-20261122/synthetic_overlays/_clean_reference.json``;
2. the development and test sets (16 types, clients 1 and 3), checked against their hashes and against the index
   frozen in ``r1-20261122/protocols/synthetic_freeze.json``;
3. the confirmation set (16 types, clients 1 and 3, windows 6, 11, 16, 21, master seed 30), checked by
   ``olena30.confirm_overlays.verify`` against ``change30-final-v2/protocols/confirm_freeze.json``;
4. the final confirmation set (21 types, clients 1-3, master seed 31), checked by the hash gate of
   ``olena31.overlays31.verify_confirm31`` against ``change31-quantile-lvc/protocols/confirm31_freeze.json``.

The rebuilt ``meta.json`` and mask files overwrite the published ones with identical bytes (``git status`` stays
clean); the overlay series are written next to them and are ignored by Git. Run after ``scripts/fetch_inputs.py``:

    PYTHONPATH=src python scripts/regenerate_overlays.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from agv_fl_security.olena29 import synthetic as syn
from agv_fl_security.olena30 import confirm_overlays as c30
from agv_fl_security.olena30 import native_loader as nl
from agv_fl_security.olena31 import overlays31 as o31

C29 = o31.C29


def clean_reference() -> None:
    meta = json.loads((C29 / "synthetic_overlays/_clean_reference.json").read_text())
    ns = nl.load_native(threads=2)
    scratch = C29 / "synthetic_overlays/_loader_scratch"
    with redirect_stdout(io.StringIO()):
        cfg = nl.make_config(ns, results_dir=scratch, seed=42)
        signals, voltages = ns.load_and_prepare_clients(cfg)[3:5]
    sig, vol = np.stack(signals).astype(np.float64), np.stack(voltages).astype(np.float64)
    for name, arr, want in (("battery level", sig, meta["sha256_signals"]), ("cell voltage", vol, meta["sha256_voltages"])):
        got = hashlib.sha256(arr.tobytes()).hexdigest()
        if got != want:
            raise SystemExit(f"clean reference ({name}) sha256 {got} != recorded {want}")
    np.savez_compressed(C29 / "synthetic_overlays/_clean_reference.npz", signals=sig, voltages=vol)
    print(f"clean reference: {sig.shape[0]} x {sig.shape[1]} rows, battery level and cell voltage hashes match")


def dev_and_test_sets() -> None:
    ref = syn.load_clean_reference(C29)
    index = pd.read_csv(C29 / "synthetic_overlays/index.csv").set_index("scenario_id")
    rows, bad = [], []
    for set_name in ("dev", "test"):
        for spec in syn.SPECS:
            for client in syn.FAULT_CLIENTS:
                ov = syn.build_overlay(spec, ref["signals"][client - 1], ref["voltages"][client - 1],
                                       syn.SETS[set_name], client)
                sid = syn.scenario_id(spec.key, set_name, client)
                meta = syn.write_scenario(C29, sid, ov, spec, set_name)
                if meta["sha256"] != index.loc[sid, "sha256"]:
                    bad.append(sid)
                rows.append({k: meta[k] for k in ("scenario_id", "key", "family", "group", "channel", "set", "client",
                                                  "n_effective_target", "n_nominal_target", "n_effective_voltage",
                                                  "sha256")})
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    frozen = json.loads((C29 / "protocols/synthetic_freeze.json").read_text())["overlay_index_sha256"]
    index_ok = hashlib.sha256(buf.getvalue().encode()).hexdigest() == frozen
    if bad or not index_ok:
        raise SystemExit(f"development/test overlays differ from the frozen ones: {bad}, index ok: {index_ok}")
    print(f"development and test sets: {len(rows)} overlays, hashes and frozen index match")


def confirmation_set() -> None:
    ref = syn.load_clean_reference(C29)
    overlays = c30.build_set(c30.MASTER_CONFIRM, c30.CONFIRM_WINDOWS, c30.CONFIRM_CLIENTS, ref)
    with c30.master_seed(c30.MASTER_CONFIRM):  # the registry records the seed in force when it was written
        for spec in syn.SPECS:
            for client in c30.CONFIRM_CLIENTS:
                sid = syn.scenario_id(spec.key, c30.SET_NAME, client)
                syn.write_scenario(c30.OUT, sid, overlays[sid], spec, c30.SET_NAME)
    with redirect_stdout(io.StringIO()):
        res = c30.verify()
    if res["bad"] or not (res["generator_sha_unchanged"] and res["index_sha_ok"]):
        raise SystemExit(f"confirmation-set overlays differ from the frozen ones: {res}")
    print(f"confirmation set: {res['n_scenarios']} overlays, hashes and frozen index match")


def final_confirmation_set() -> None:
    ref = syn.load_clean_reference(C29)
    with o31.master_seed(o31.MASTER_CONFIRM31):
        for spec in o31.ALL31_SPECS:
            for client in o31.CONFIRM31_CLIENTS:
                ov = o31.build_overlay31(spec, ref["signals"][client - 1], ref["voltages"][client - 1],
                                         o31.CONFIRM31_WINDOWS, client)
                sid = syn.scenario_id(spec.key, o31.SET_CONFIRM31, client)
                o31.write_scenario31(o31.CONFIRM31, sid, ov, spec, o31.SET_CONFIRM31)
    res = o31.verify_confirm31(strict=True)
    print(f"final confirmation set: {res['n_scenarios']} overlays pass the hash gate of the frozen registry")


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "2")
    clean_reference()
    dev_and_test_sets()
    confirmation_set()
    final_confirmation_set()
