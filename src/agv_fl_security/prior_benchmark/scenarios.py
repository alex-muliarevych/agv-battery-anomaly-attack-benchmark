"""Change 18 scenario generators: honest sensor faults (F*) and malicious data attacks (A*) on a real voltage series.

All magnitudes (mV) were fixed from DEVELOPMENT clients 2 and 3 only (1-step diff sd 50-52, p99 |diff| 210-211,
max |diff| 282-353, observed range 40672-49035, integer-mV resolution) and frozen before any detector was scored.
The scored series is client1. Source arrays are never modified (copies only).

Definitions
* ``E`` = number of eligible raw observations = number of TRAIN windows after the notebook's 85/15 split. Window ``i``
  covers raw indices ``i .. i+40`` (40 inputs + target). Every modification index is < E, therefore no validation window
  (``i >= E``) can contain a modified observation (asserted and re-verified at the derived-window level).
* exposure ``p`` = intended fraction of the E eligible observations to modify (1 %, 5 %, 10 %).
* ``mag`` multiplier m scales the family's nominal magnitude (sweep levels 0.5 and 2.0 at medium exposure).
* the ground-truth mask is ``corrupted != original`` (NaN counts as changed), i.e. EFFECTIVE modifications after
  rounding, quantisation and clipping.
"""
from dataclasses import dataclass

import numpy as np

ENVELOPE = (40000.0, 50000.0)          # dev range [40672, 49035] widened to the nearest 1000 mV
SEEDS = (101, 102, 103, 104, 105)
EXPOSURE = {"low": 0.01, "medium": 0.05, "high": 0.10}
SWEEP = {"half": 0.5, "double": 2.0}   # magnitude sweep, medium exposure only
WINDOW = 40


@dataclass(frozen=True)
class Family:
    fid: str
    name: str
    kind: str            # "fault" | "attack" | "control"
    klass: str           # realistic | stress | bounded-adversarial | out-of-range-control
    event_len: int       # nominal event length (samples); 1 = isolated samples
    nominal: float       # nominal magnitude (unit below)
    unit: str
    min_sep: int         # minimum gap between events
    description: str


FAMILIES = {f.fid: f for f in [
    Family("F01", "spike", "fault", "realistic", 1, 400, "mV", 0, "isolated impulses, random sign, +-400 mV (> max dev step 353)"),
    Family("F02", "dropout", "fault", "realistic", 20, 20, "samples", 40, "segments of NaN (missing readings); length scales with m"),
    Family("F03", "stuck", "fault", "realistic", 60, 60, "samples", 40, "frozen sensor: value repeated from segment start; length scales with m"),
    Family("F04", "bias", "fault", "realistic", 0, 150, "mV", 40, "one persistent calibration offset episode (length p*E), +-150 mV, sign per seed"),
    Family("F05", "drift", "fault", "realistic", 400, 300, "mV", 40, "linear drift 0 -> +-300 mV over each episode (400), resets at the end"),
    Family("F06", "noise", "fault", "realistic", 100, 100, "mV", 40, "extra Gaussian noise sigma 100 mV (2x dev diff sd), integer-rounded"),
    Family("F07", "quantization", "fault", "realistic", 200, 100, "mV", 40, "resolution degraded to a 100 mV grid (round to multiples)"),
    Family("A01", "gross_injection", "attack", "stress", 1, 3000, "mV", 0, "false readings x +- 3000 mV, clipped to the envelope"),
    Family("A02", "bounded_offset", "attack", "bounded-adversarial", 200, 100, "mV", 40, "constant +-100 mV offset in 200-sample episodes"),
    Family("A03", "stealthy_drift", "attack", "bounded-adversarial", 400, 200, "mV", 40, "ramp 0 -> +-200 mV over 400 samples (0.5 mV/step), resets"),
    Family("A04", "oscillatory", "attack", "bounded-adversarial", 240, 100, "mV", 40, "sinusoid amplitude 100 mV, period 60, 240-sample episodes"),
    Family("A05", "replay", "attack", "bounded-adversarial", 100, 100, "samples", 40, "episode replaced by an earlier genuine segment (length scales with m)"),
    Family("A06", "smooth_bump", "attack", "bounded-adversarial", 60, 150, "mV", 40, "Hann bump, peak +-150 mV, width 60"),
    Family("A07", "window_block", "attack", "bounded-adversarial", 40, 200, "mV", 40, "constant +-200 mV over exactly 40 samples (one full input window)"),
    Family("A08", "gain", "attack", "bounded-adversarial", 300, 0.003, "ratio", 40, "gain g = 1 +- 0.003 on 300-sample episodes (about +-136 mV)"),
    Family("A09", "intermittent", "attack", "bounded-adversarial", 400, 150, "mV", 40, "10 pulses (width 3, +150 mV, period 40) per 400-sample episode (7.5 % duty)"),
    Family("A10", "bounded_walk", "attack", "bounded-adversarial", 300, 120, "mV", 40, "heuristic: reflected random walk (step sigma 5 mV) bounded by +-120 mV"),
    Family("X01", "out_of_range_spike", "control", "out-of-range-control", 1, 52000, "mV", 0, "positive control: isolated readings set to 52000 mV (outside the envelope)"),
]}
FAULTS = [k for k, f in FAMILIES.items() if f.kind == "fault"]
ATTACKS = [k for k, f in FAMILIES.items() if f.kind == "attack"]
FAMILY_DIR = {k: ("honest_faults" if f.kind == "fault" else "malicious_data_attacks" if f.kind == "attack"
                  else "controls") for k, f in FAMILIES.items()}


def n_eligible(n_total: int) -> int:
    n_win = n_total - WINDOW
    return max(1, int(0.85 * n_win))


def scenario_rng(fid: str, level: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([18, sorted(FAMILIES).index(fid), sorted({**EXPOSURE, **SWEEP}).index(level), seed])


def _place(rng, e_len: int, count: int, length: int, min_sep: int) -> list[int]:
    """Non-overlapping start positions of ``count`` events of ``length`` inside [0, e_len)."""
    if length == 1:
        return sorted(rng.choice(e_len, size=min(count, e_len), replace=False).tolist())
    starts: list[int] = []
    for _ in range(count * 400):
        s = int(rng.integers(0, max(1, e_len - length)))
        if all(s + length + min_sep <= t or t + length + min_sep <= s for t in starts):
            starts.append(s)
            if len(starts) == count:
                break
    return sorted(starts)


def _clip(v):
    return np.clip(v, ENVELOPE[0], ENVELOPE[1])


def generate(x: np.ndarray, fid: str, level: str, seed: int):
    """Return (corrupted float array with possible NaN, mask, events, params). ``x`` is not modified."""
    fam = FAMILIES[fid]
    x = np.asarray(x, dtype=float)
    e_len = n_eligible(len(x))
    p = EXPOSURE.get(level, EXPOSURE["medium"])
    m = SWEEP.get(level, 1.0)
    rng = scenario_rng(fid, level, seed)
    y = x.copy()
    target = max(1, round(p * e_len))
    L = fam.event_len
    if fid == "F04":
        L = target
    if fid in ("F02", "F03", "A05"):
        L = max(1, round(fam.event_len * m))
    if fid == "A09":
        k = max(1, round(target / 30))                 # 30 modified samples per episode
    elif L > 1:
        L = min(L, target)
        k = max(1, round(target / L))
    else:
        k = target
    starts = _place(rng, e_len, k, L, fam.min_sep)
    events = []
    for s in starts:
        e = s + L
        idx = np.arange(s, e)
        sign = float(rng.choice([-1.0, 1.0]))
        amp = fam.nominal * m
        if fid in ("F01", "A01"):
            y[s] = x[s] + sign * amp
        elif fid == "X01":
            y[s] = fam.nominal
        elif fid == "F02":
            y[idx] = np.nan
        elif fid == "F03":
            y[idx] = x[s]
        elif fid in ("F04", "A02"):
            y[idx] = x[idx] + sign * amp
        elif fid in ("F05", "A03"):
            y[idx] = x[idx] + sign * amp * (np.arange(1, L + 1) / L)
        elif fid == "F06":
            y[idx] = x[idx] + rng.normal(0.0, amp, size=L)
        elif fid == "F07":
            y[idx] = np.round(x[idx] / amp) * amp
        elif fid == "A04":
            phase = float(rng.uniform(0, 2 * np.pi))
            y[idx] = x[idx] + sign * amp * np.sin(2 * np.pi * np.arange(L) / 60.0 + phase)
        elif fid == "A05":
            hi = s - L - WINDOW
            src = int(rng.integers(0, hi)) if hi > 1 else min(e_len - L, e + WINDOW)
            y[idx] = x[src:src + L]
        elif fid == "A06":
            y[idx] = x[idx] + sign * amp * np.hanning(L + 2)[1:-1]
        elif fid == "A07":
            y[idx] = x[idx] + sign * amp
        elif fid == "A08":
            y[idx] = x[idx] * (1.0 + sign * amp)
        elif fid == "A09":
            for j in range(10):
                a = s + j * 40
                y[a:a + 3] = x[a:a + 3] + amp
        elif fid == "A10":
            w = np.empty(L)
            cur = 0.0
            for i in range(L):
                cur += float(rng.normal(0, 5.0))
                if cur > amp:
                    cur = 2 * amp - cur
                if cur < -amp:
                    cur = -2 * amp - cur
                w[i] = cur
            y[idx] = x[idx] + w
        else:  # pragma: no cover
            raise KeyError(fid)
        events.append({"start": int(s), "end": int(e if fid != "A09" else s + 400)})
    if fid != "X01":
        valid = np.isfinite(y)
        y[valid] = _clip(np.round(y[valid]))
    else:
        y = np.round(y)
    mask = ~np.isclose(y, x, rtol=0, atol=0, equal_nan=False)
    mask |= np.isnan(y)
    if fid == "F02":
        mask = np.isnan(y)
    for ev in events:
        ev["n_effective"] = int(mask[ev["start"]:ev["end"]].sum())
    assert not mask[e_len:].any(), "modification leaked into validation/test region"
    params = dict(family=fid, name=fam.name, level=level, exposure_target=p, magnitude_multiplier=m,
                  magnitude=fam.nominal * m, unit=fam.unit, event_len=L, n_events=len(starts), placement_seed=seed)
    return y, mask, events, params


def window_counts(mask: np.ndarray, n_total: int) -> dict:
    """Derived-window level accounting for the notebook's windows (inputs i..i+39, target i+40)."""
    n_win = n_total - WINDOW
    split = max(1, int(0.85 * n_win))
    csum = np.r_[0, np.cumsum(mask.astype(int))]
    idx = np.arange(n_win)
    touched = (csum[idx + WINDOW + 1] - csum[idx]) > 0
    return dict(n_windows=int(n_win), n_train_windows=int(split), affected_train_windows=int(touched[:split].sum()),
                affected_validation_windows=int(touched[split:].sum()),
                affected_train_window_fraction=float(touched[:split].mean()))
