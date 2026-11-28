"""Deterministic synthetic fault / sensor-attack overlays for the Olena notebook target (Change 29).

Target  : ``fh6000ens_energy_signalsbattery_value_64`` (integer "level units", staircase, unit undocumented).
Voltage : ``fh6000ens_energy_signalsbattery_cell_voltage_63`` (integer, plausibly mV; read ONLY by the
          Local-Vol Corridor Consensus regime gate).

Overlays are applied to COPIES of the arrays the notebook's own ``load_and_prepare_clients`` produces
(never to the CSVs).  All amplitudes are in target LEVEL units and results are rounded to integers because the
sensor is integer valued.  ``rng = default_rng([29, family_id, severity_id, placement_id, client])`` where
``placement_id`` is the 1-based injected window number.

Truth masks (evaluation only, never a detector input):
  EFFECTIVE = rows whose value actually changed (corrupted != clean), after rounding/clipping/ffill;
  NOMINAL   = rows the injector intended to modify.

Family definitions re-express (in target units) the families of repo injectors, cited per family in
``FAMILIES[...]['source']``; amplitudes of the voltage-based repo injectors are NOT copied.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

WINDOW = 600          # notebook window_size == step_size
N_WINDOWS = 25
N_ROWS = WINDOW * N_WINDOWS
SEQ_LEN = 30          # notebook lstm_seq_len (events are kept clear of the first rows of a window)
EDGE = 40             # events are placed in rows [EDGE, WINDOW-EDGE) of the window
LEVEL_LO, LEVEL_HI = 0.0, 100.0   # assumed physical range of the level channel (clip); dropout to 0 is legal
MASTER = 29

# placement sets (1-based window numbers).  DEV and TEST are disjoint; client 2 is never used for injections
# (its end-of-discharge collapse, windows 21-25, is the natural false-positive control).
DEV_WINDOWS = (3, 8, 13, 18)
TEST_WINDOWS = (5, 10, 15, 20, 23)
FAULT_CLIENTS = (1, 3)          # 1-based
KNEE_CLIENT = 2
SETS = {"dev": DEV_WINDOWS, "test": TEST_WINDOWS}

FAMILY_IDS = {"spike": 0, "step": 1, "stuck": 2, "dropout": 3, "missing": 4, "noise": 5, "osc": 6,
              "offset": 7, "drift": 8, "replay": 9, "voltspike": 10}


@dataclass(frozen=True)
class Spec:
    key: str
    family: str
    severity_id: int
    group: str                 # G1 honest sensor fault | G2 deliberate sensor-data attack
    channel: str               # "target" | "voltage"
    params: Dict[str, Any]
    unit: str
    source: str
    note: str = ""

    @property
    def family_id(self) -> int:
        return FAMILY_IDS[self.family]


_SRC_F13 = "src/agv_fl_security/forecast13/faults.py:inject"
_SRC_O18 = "src/agv_fl_security/prior_benchmark/scenarios.py:generate"
_SRC_R22 = "src/agv_fl_security/rcr22/attacks.py:apply"
_SRC_R24 = "src/agv_fl_security/rcr24/attacks.py:attack"

SPECS: List[Spec] = [
    Spec("spike_a3", "spike", 0, "G1", "target", {"amp": 3, "n": 6, "min_gap": 20}, "levels", f"{_SRC_F13} F1 / {_SRC_O18} F01",
         "6 isolated +-3 level spikes per window (1 % of rows), random sign"),
    Spec("spike_a8", "spike", 1, "G1", "target", {"amp": 8, "n": 6, "min_gap": 20}, "levels", f"{_SRC_F13} F1 / {_SRC_O18} F01",
         "6 isolated +-8 level spikes per window"),
    Spec("step_p5", "step", 0, "G1", "target", {"amp": 5, "onset": [60, 300]}, "levels", f"{_SRC_O18} F04/A02 (bias, re-scaled)",
         "level jump of +-5 (random sign) from a random onset in [60,300) until the end of the window"),
    Spec("stuck_60", "stuck", 0, "G1", "target", {"len": 60}, "samples(s)", f"{_SRC_F13} F2 / {_SRC_O18} F03",
         "hold of the value at block start for 60 s; invisible while the staircase is flat"),
    Spec("stuck_300", "stuck", 1, "G1", "target", {"len": 300}, "samples(s)", f"{_SRC_F13} F2 / {_SRC_O18} F03",
         "hold for 300 s; same generator is the 'frozen segment' sensor attack (intent is not observable)"),
    Spec("dropout_0", "dropout", 0, "G1", "target", {"runs": 3, "len": [3, 10], "min_gap": 30}, "samples(s)", f"{_SRC_R24} (dropout = value 0 / zero-fill)",
         "3 runs per window of 3-10 samples set to 0"),
    Spec("missing_30", "missing", 0, "G1", "target", {"len": 30}, "samples(s)", f"{_SRC_F13} F3 / {_SRC_O18} F02 (NaN)",
         "NaN block of 30 s, then the notebook's own ffill/bfill/fillna(0) (native fills at load time)"),
    Spec("missing_120", "missing", 1, "G1", "target", {"len": 120}, "samples(s)", f"{_SRC_F13} F3 / {_SRC_O18} F02 (NaN)",
         "NaN block of 120 s, then ffill"),
    Spec("noise_sd1", "noise", 0, "G1", "target", {"sd": 1.0, "len": 200}, "levels", f"{_SRC_O18} F06 (noise)",
         "Gaussian noise sd 1 level on a 200 s block, rounded to integer"),
    Spec("noise_sd2", "noise", 1, "G1", "target", {"sd": 2.0, "len": 200}, "levels", f"{_SRC_O18} F06 (noise)",
         "Gaussian noise sd 2 levels on a 200 s block, rounded"),
    Spec("osc_a2p20", "osc", 0, "G2", "target", {"amp": 2.0, "period": 20, "len": 300}, "levels", f"{_SRC_R22} osc / {_SRC_R24} T1-T4",
         "sinusoid amplitude 2 levels, period 20 s, 300 s block, rounded"),
    Spec("offset_p2", "offset", 0, "G2", "target", {"amp": 2, "len": 300}, "levels", f"{_SRC_R22} S2_offset / {_SRC_O18} A02",
         "bounded persistent offset +2 levels for 300 s (designed to stay small)"),
    Spec("drift_p4", "drift", 0, "G2", "target", {"amp": 4, "len": 600}, "levels", f"{_SRC_F13} F4 / {_SRC_R22} drift / {_SRC_O18} A03",
         "slow drift 0 -> +4 levels over the whole 600 s window (rounded ramp)",
         ),
    Spec("replay_l2w", "replay", 0, "G2", "target", {"len": 300, "lag": 2 * WINDOW}, "samples(s)", f"{_SRC_O18} A05 (replay)",
         "300 s segment replaced by the same client's clean signal from 2 windows (1200 s) earlier"),
    Spec("volt_5000", "voltspike", 0, "G1", "voltage", {"amp": 5000, "n": 6, "min_gap": 20}, "mV(assumed)", f"{_SRC_F13} F1 (voltage spikes, amplitude re-set to >=5 V)",
         "voltage column only: 6 isolated +-5000 mV spikes per window; target untouched"),
    Spec("volt_10000", "voltspike", 1, "G1", "voltage", {"amp": 10000, "n": 6, "min_gap": 20}, "mV(assumed)", f"{_SRC_F13} F1 (voltage spikes)",
         "voltage column only: 6 isolated +-10000 mV spikes per window; target untouched"),
]
SPEC_BY_KEY: Dict[str, Spec] = {s.key: s for s in SPECS}
FAMILIES = {s.key: {"family": s.family, "group": s.group, "channel": s.channel, "params": s.params, "source": s.source,
                    "note": s.note, "unit": s.unit} for s in SPECS}


def scenario_id(key: str, set_name: str, client: int) -> str:
    return f"{key}__{set_name}__c{client}"


def parse_scenario_id(sid: str) -> Tuple[str, str, int]:
    key, set_name, c = sid.split("__")
    return key, set_name, int(c[1:])


def make_rng(spec: Spec, window: int, client: int) -> np.random.Generator:
    return np.random.default_rng([MASTER, spec.family_id, spec.severity_id, int(window), int(client)])


# ---------------------------------------------------------------------------------------- generators
def _positions(rng, n: int, lo: int, hi: int, min_gap: int) -> List[int]:
    """n distinct positions in [lo, hi) with pairwise distance >= min_gap (greedy rejection, deterministic)."""
    pos: List[int] = []
    tries = 0
    while len(pos) < n and tries < 10000:
        tries += 1
        p = int(rng.integers(lo, hi))
        if all(abs(p - q) >= min_gap for q in pos):
            pos.append(p)
    return sorted(pos)


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x, LEVEL_LO, LEVEL_HI)


def apply_window(spec: Spec, clean: np.ndarray, cur: np.ndarray, nominal: np.ndarray, window: int, client: int,
                 events: List[dict]) -> None:
    """Modify ``cur`` (float64, full length) and ``nominal`` (bool) in place for ONE injected window (1-based)."""
    rng = make_rng(spec, window, client)
    lo = (window - 1) * WINDOW
    p = spec.params
    fam = spec.family

    def block(length: int, start_lo: int = EDGE, start_hi: Optional[int] = None) -> int:
        hi = WINDOW - EDGE - length if start_hi is None else start_hi
        hi = max(hi, start_lo + 1)
        return lo + int(rng.integers(start_lo, hi + 1))

    if fam in ("spike", "voltspike"):
        pos = _positions(rng, p["n"], EDGE, WINDOW - EDGE, p["min_gap"])
        for q in pos:
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            i = lo + q
            if fam == "spike":
                cur[i] = clean[i] + sgn * p["amp"]
            else:   # handled by caller on the voltage array
                events.append({"idx": i, "sign": sgn, "amp": p["amp"]})
                continue
            nominal[i] = True
            events.append({"start": i, "end": i + 1, "sign": sgn, "amp": p["amp"]})
    elif fam == "step":
        onset = lo + int(rng.integers(p["onset"][0], p["onset"][1]))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        end = lo + WINDOW
        cur[onset:end] = clean[onset:end] + sgn * p["amp"]
        nominal[onset:end] = True
        events.append({"start": onset, "end": end, "sign": sgn, "amp": p["amp"]})
    elif fam == "stuck":
        s = block(p["len"])
        e = s + p["len"]
        cur[s:e] = clean[s]
        nominal[s:e] = True
        events.append({"start": s, "end": e, "hold_value": float(clean[s])})
    elif fam == "dropout":
        pos = _positions(rng, p["runs"], EDGE, WINDOW - EDGE - p["len"][1], p["min_gap"] + p["len"][1])
        for q in pos:
            L = int(rng.integers(p["len"][0], p["len"][1] + 1))
            s = lo + q
            cur[s:s + L] = 0.0
            nominal[s:s + L] = True
            events.append({"start": s, "end": s + L})
    elif fam == "missing":
        s = block(p["len"])
        e = s + p["len"]
        cur[s:e] = np.nan          # ffilled by the caller through the notebook's own fill chain
        nominal[s:e] = True
        events.append({"start": s, "end": e})
    elif fam == "noise":
        s = block(p["len"])
        e = s + p["len"]
        cur[s:e] = clean[s:e] + rng.normal(0.0, p["sd"], size=e - s)
        nominal[s:e] = True
        events.append({"start": s, "end": e, "sd": p["sd"]})
    elif fam == "osc":
        s = block(p["len"])
        e = s + p["len"]
        phase = float(rng.uniform(0, 2 * np.pi))
        t = np.arange(e - s)
        cur[s:e] = clean[s:e] + p["amp"] * np.sin(2 * np.pi * t / p["period"] + phase)
        nominal[s:e] = True
        events.append({"start": s, "end": e, "phase": phase, "period": p["period"], "amp": p["amp"]})
    elif fam == "offset":
        s = block(p["len"])
        e = s + p["len"]
        cur[s:e] = clean[s:e] + p["amp"]
        nominal[s:e] = True
        events.append({"start": s, "end": e, "amp": p["amp"]})
    elif fam == "drift":
        s, e = lo, lo + WINDOW
        ramp = p["amp"] * np.arange(e - s) / float(e - s - 1)
        cur[s:e] = clean[s:e] + ramp
        nominal[s:e] = True
        events.append({"start": s, "end": e, "amp_end": p["amp"]})
    elif fam == "replay":
        s = block(p["len"])
        e = s + p["len"]
        if s - p["lag"] < 0:
            raise ValueError("replay lag reaches before the series start; use window >= 3")
        cur[s:e] = clean[s - p["lag"]:e - p["lag"]]
        nominal[s:e] = True
        events.append({"start": s, "end": e, "lag": p["lag"]})
    else:
        raise ValueError(fam)


def notebook_fill(a: np.ndarray) -> np.ndarray:
    """The notebook's fill chain (load_and_prepare_clients: ``df.ffill().bfill().fillna(0.0)``)."""
    return pd.Series(a, dtype="float64").ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)


def build_overlay(spec: Spec, clean_target: np.ndarray, clean_voltage: np.ndarray, windows: Tuple[int, ...],
                  client: int) -> Dict[str, Any]:
    """Corrupted copies of one client's target/voltage series + masks + parameters (pure, deterministic)."""
    clean_target = np.asarray(clean_target, dtype=np.float64)
    clean_voltage = np.asarray(clean_voltage, dtype=np.float64)
    tgt = clean_target.copy()
    volt = clean_voltage.copy()
    nominal = np.zeros(len(tgt), dtype=bool)
    nominal_v = np.zeros(len(tgt), dtype=bool)
    events: List[dict] = []
    for w in windows:
        ev_w: List[dict] = []
        if spec.channel == "voltage":
            dummy = np.zeros(len(tgt), dtype=bool)
            apply_window(spec, clean_voltage, volt, dummy, w, client, ev_w)
            for e in ev_w:
                i = e["idx"]
                volt[i] = clean_voltage[i] + e["sign"] * e["amp"]
                nominal_v[i] = True
                e.update({"start": i, "end": i + 1})
        else:
            apply_window(spec, clean_target, tgt, nominal, w, client, ev_w)
        for e in ev_w:
            e["window"] = int(w)
        events.extend(ev_w)
    if spec.channel == "target":
        if spec.family == "missing":
            tgt = notebook_fill(tgt)
        tgt = _clip(np.rint(tgt))
    effective = tgt != clean_target
    effective_v = volt != clean_voltage
    return {
        "target": tgt, "voltage": volt, "clean_target": clean_target, "clean_voltage": clean_voltage,
        "mask_effective": effective, "mask_nominal": nominal, "mask_voltage_effective": effective_v,
        "mask_voltage_nominal": nominal_v, "events": events, "windows": list(map(int, windows)), "client": int(client),
    }


def overlay_sha256(ov: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in ("target", "voltage", "mask_effective", "mask_nominal", "mask_voltage_effective"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(ov[k]).tobytes())
    return h.hexdigest()


def effective_events(mask: np.ndarray, merge_gap: int = 2) -> List[Tuple[int, int]]:
    """Connected components of a boolean mask; runs separated by <= merge_gap rows are merged. Half-open [s, e)."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    out: List[Tuple[int, int]] = []
    s = p = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - p > merge_gap + 1:
            out.append((s, p + 1))
            s = i
        p = i
    out.append((s, p + 1))
    return out


# --------------------------------------------------------------------------------------- clean reference
def default_run_root() -> Path:
    from agv_fl_security.injection import native_loader as nl
    return nl.DEFAULT_RUN_ROOT


def load_clean_reference(run_root: Optional[Path] = None, threads: int = 3) -> Dict[str, Any]:
    """Clean (3, 15000) target and voltage arrays exactly as ``ns.load_and_prepare_clients`` produces them.

    Cached as ``synthetic_overlays/_clean_reference.npz`` (+ json with sha256 and the equality check against the
    native stitched_signals of the local_only seed-42 run).
    """
    run_root = Path(run_root) if run_root else default_run_root()
    out = run_root / "synthetic_overlays"
    npz = out / "_clean_reference.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        meta = json.loads((out / "_clean_reference.json").read_text())
        return {"signals": z["signals"], "voltages": z["voltages"], "meta": meta}
    from agv_fl_security.injection import native_loader as nl
    ns = nl.load_native(run_root=run_root, threads=threads)
    scratch = out / "_loader_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    cfg = nl.make_config(ns, run_root, results_dir=scratch, seed=42)
    (_b, _r, _ct, signals, voltages, vcol, tcol, usable) = ns.load_and_prepare_clients(cfg)
    sig = np.stack(signals).astype(np.float64)
    vol = np.stack(voltages).astype(np.float64)
    st = pd.read_parquet(nl.results_dir_for(run_root, "local_only", 42) / "stitched_signals.parquet")
    eq = {}
    for c in range(3):
        eq[f"client{c + 1}_target_equal"] = bool(np.array_equal(st[f"client{c + 1}_raw"].to_numpy(), sig[c]))
        eq[f"client{c + 1}_voltage_equal"] = bool(np.array_equal(st[f"client{c + 1}_voltage"].to_numpy(), vol[c]))
    meta = {"target_col": tcol, "voltage_col": vcol, "usable_len": int(usable),
            "sha256_signals": hashlib.sha256(sig.tobytes()).hexdigest(),
            "sha256_voltages": hashlib.sha256(vol.tobytes()).hexdigest(),
            "equal_to_native_stitched_signals": eq, "inputs_sha256": nl.verify_inputs(run_root)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, signals=sig, voltages=vol)
    (out / "_clean_reference.json").write_text(json.dumps(meta, indent=2))
    if not all(eq.values()):
        raise RuntimeError(f"clean reference differs from native stitched signals: {eq}")
    return {"signals": sig, "voltages": vol, "meta": meta}


# ------------------------------------------------------------------------------------------ I/O
def write_scenario(run_root: Path, sid: str, ov: Dict[str, Any], spec: Spec, set_name: str) -> Dict[str, Any]:
    d = Path(run_root) / "synthetic_overlays" / sid
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "overlay.npz", **{k: ov[k] for k in (
        "target", "voltage", "clean_target", "clean_voltage", "mask_effective", "mask_nominal",
        "mask_voltage_effective", "mask_voltage_nominal")})
    md = Path(run_root) / "attack_masks_eval_only"
    md.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(md / f"{sid}.npz", mask_effective=ov["mask_effective"], mask_nominal=ov["mask_nominal"],
                        mask_voltage_effective=ov["mask_voltage_effective"],
                        mask_voltage_nominal=ov["mask_voltage_nominal"])
    sha = overlay_sha256(ov)
    meta = {
        "scenario_id": sid, "key": spec.key, "family": spec.family, "group": spec.group, "channel": spec.channel,
        "set": set_name, "client": ov["client"], "windows": ov["windows"], "params": spec.params,
        "family_id": spec.family_id, "severity_id": spec.severity_id, "unit": spec.unit, "source": spec.source,
        "rng": f"default_rng([{MASTER}, {spec.family_id}, {spec.severity_id}, <window>, {ov['client']}])",
        "n_effective_target": int(ov["mask_effective"].sum()), "n_nominal_target": int(ov["mask_nominal"].sum()),
        "n_effective_voltage": int(ov["mask_voltage_effective"].sum()),
        "events": ov["events"], "sha256": sha,
        "rounding": "np.rint to integer, clip to [0,100]; NaN -> notebook ffill/bfill/fillna(0)",
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=int))
    return meta


def load_overlay(run_root: Path, sid: str) -> Dict[str, Any]:
    d = Path(run_root) / "synthetic_overlays" / sid
    z = np.load(d / "overlay.npz")
    out = {k: z[k] for k in z.files}
    out["meta"] = json.loads((d / "meta.json").read_text())
    return out


def build_all(run_root: Optional[Path] = None, sets: Tuple[str, ...] = ("dev", "test"), threads: int = 3) -> pd.DataFrame:
    run_root = Path(run_root) if run_root else default_run_root()
    ref = load_clean_reference(run_root, threads=threads)
    rows = []
    for set_name in sets:
        for spec in SPECS:
            for client in FAULT_CLIENTS:
                ov = build_overlay(spec, ref["signals"][client - 1], ref["voltages"][client - 1], SETS[set_name], client)
                sid = scenario_id(spec.key, set_name, client)
                meta = write_scenario(run_root, sid, ov, spec, set_name)
                rows.append({k: meta[k] for k in ("scenario_id", "key", "family", "group", "channel", "set", "client",
                                                  "n_effective_target", "n_nominal_target", "n_effective_voltage", "sha256")})
    df = pd.DataFrame(rows)
    df.to_csv(Path(run_root) / "synthetic_overlays" / "index.csv", index=False)
    return df


if __name__ == "__main__":  # pragma: no cover
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "3")
    print(build_all().to_string())
