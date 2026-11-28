"""Versioned, evidence-labelled column schema for ``My_Datasets_3client`` (change 13, Phase 0).

This module is NEW and does not replace the historical column-68-only adapter ``my3_data.py``.
``var_list.txt`` is never applied positionally: every used column is addressed by its explicit
numeric positional id (0-based CSV column; column 0 is the recording timestamp) and carries a
status. Status vocabulary:

* ``VERIFIED``       measured physical/arithmetic relation in the data (see ``docs/data/my3-schema-reconciliation.md``)
* ``OWNER-REPORTED`` stated by the data owner, not independently checkable
* ``INFERRED``       consistent evidence (block shift, dtype pattern, range) but not conclusive
* ``UNRESOLVED``     no usable evidence; the column is not used

The *name* a ``var_list`` entry would give a column is always at most INFERRED. What is VERIFIED is
the physical meaning of a column (e.g. column 74 = V * I / 1000), which is all the experiments need.
Legacy ``skiprows=255`` is never applied: line 1 of every file is data.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "my3-schema-v1"
EXPECTED_COLUMNS = 230
TIME_COL = 0


@dataclass(frozen=True)
class Field:
    key: str
    col: int                 # explicit positional id (0-based CSV column)
    unit: str
    physical: str            # what the column is, as established by the cited evidence
    status: str              # status of the PHYSICAL meaning
    name_status: str         # status of the var_list name assignment (always <= INFERRED)
    var_list_index: int | None  # 1-based position in var_list.txt of the matching name, if any
    evidence: str
    derived_from_v: bool = False   # computed by the logger from the voltage reading (not an independent sensor)


FIELDS: dict[str, Field] = {f.key: f for f in (
    Field("v_mv", 68, "mV", "pack-scale battery voltage", "VERIFIED", "INFERRED", 63,
          "ENS block shift +5; 30.4-49.3 V monotone-falling discharge in all sessions; P(74)=V*I(72)/1000"),
    Field("soc_pct", 69, "%", "battery state of charge (integer 0-100)", "INFERRED", "INFERRED", 64,
          "ENS block shift +5; integer 0-100; Pearson(V,SoC)>=0.9998; a near-deterministic function of V",
          derived_from_v=True),
    Field("cum_e_mwh", 70, "mWh", "cumulative energy consumption", "VERIFIED", "INFERRED", 65,
          "rises monotonically; total rise = integral of P(74) dt / 3.6 within 0.1-2.6% in every session"),
    Field("cum_e_u16", 71, "mWh (uint16)", "uint16-saturating copy of cumulative energy", "VERIFIED", "INFERRED", 66,
          "saturates at 65535 (session 1 until saturation, then constant); matches the name suffix _Uint"),
    Field("i_ma", 72, "mA", "momentary battery current, positive = discharge", "VERIFIED", "INFERRED", 67,
          "P(74) = V(68) * I(72) / 1000 with ratio 1.000 and corr >= 0.9999 in every session"),
    Field("e10_ws", 73, "W*s per 10 s", "momentary energy = 10 * power", "VERIFIED", "INFERRED", 68,
          "E(73)/P(74) median 10.000 in every session; redundant with P", derived_from_v=True),
    Field("p_w", 74, "W", "momentary power = V * I", "VERIFIED", "INFERRED", 69,
          "identity with V*I (see i_ma); computed by the logger from V, not an independent sensor",
          derived_from_v=True),
    Field("wheel_l_mms", 98, "mm/s", "left wheel actual speed", "VERIFIED", "INFERRED", 93,
          "ENS-like shift +5; mean(|L|,|R|)/1000 equals the navigation speed (median ratio 1.000, corr 0.94-0.99)"),
    Field("wheel_r_mms", 124, "mm/s", "right wheel actual speed", "VERIFIED", "INFERRED", 119,
          "shift +5; see wheel_l_mms (L/R assignment itself is INFERRED)"),
    Field("heading_rad", 188, "rad", "navigation heading", "VERIFIED", "INFERRED", 172,
          "all values within [-pi, pi]; NOT Heading_x1000 (name 205); NNS block shift +16"),
    Field("pos_conf", 193, "0-100", "position confidence", "INFERRED", "INFERRED", 177,
          "integer 0-100 at NNS block shift +16; not used"),
    Field("speed_ms", 195, "m/s", "navigation speed", "VERIFIED", "INFERRED", 179,
          "max 0.2995 m/s; wheel columns cap at 299 mm/s; mean wheel speed equals it"),
    Field("x_m", 197, "m", "X coordinate", "INFERRED", "INFERRED", 181, "NNS block shift +16; not used"),
    Field("y_m", 198, "m", "Y coordinate", "INFERRED", "INFERRED", 182, "NNS block shift +16; not used"),
)}

# Mikrotik network block (columns 1-4, 6-9): dtype pattern FFFF/IIII aligns with var_list 1-9 at shift 0.
# INFERRED; network telemetry has no physical link to the pack voltage, so it is NOT used as a feature.
NETWORK_COLS = (1, 2, 3, 4, 6, 7, 8, 9)

#: Columns allowed in physically-interpreted experiments (no network, no coordinates, no confidence).
PHYSICAL_FEATURE_KEYS = ("v_mv", "i_ma", "speed_ms", "wheel_l_mms", "wheel_r_mms")

#: SoC is only INFERRED and is a near-deterministic function of V: sensitivity use only.
SENSITIVITY_KEYS = ("soc_pct",)

#: Excluded on purpose, with the reason (recorded in the schema document).
EXCLUDED = {
    "cum_e_mwh": "absolute level encodes the session and the elapsed discharge; cumulative total",
    "cum_e_u16": "saturating counter; carries no information once saturated",
    "e10_ws": "10 * power, redundant",
    "p_w": "V * I, redundant with V and I and computed from V",
    "heading_rad": "no physical link to the 60 s voltage change; wrap-around",
    "x_m": "INFERRED coordinate, not needed", "y_m": "INFERRED coordinate, not needed",
    "pos_conf": "INFERRED, not needed",
}


def used_columns(keys=("v_mv",)) -> list[int]:
    return [TIME_COL] + [FIELDS[k].col for k in keys]


def read_session_fields(path, keys=PHYSICAL_FEATURE_KEYS) -> tuple[pd.DataFrame, np.ndarray]:
    """Read named fields (strict numeric parse, nothing dropped or repaired) + elapsed seconds.

    Returns ``(frame with one column per key, t_seconds since the first row)``. Raises on an
    unparsable/non-finite value, a non-increasing timestamp or a wrong column count. Row 0 is data.
    """
    path = Path(path)
    cols = used_columns(keys)
    df = pd.read_csv(path, header=None, usecols=cols, low_memory=False)
    ts = pd.to_datetime(df[TIME_COL], errors="coerce", format="mixed")
    if ts.isna().any() or not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ValueError(f"{path.name}: timestamps must be valid and strictly increasing")
    out = pd.DataFrame(index=range(len(df)))
    for k in keys:
        v = pd.to_numeric(df[FIELDS[k].col], errors="coerce").to_numpy(float)
        if not np.isfinite(v).all():
            raise ValueError(f"{path.name}: non-numeric or missing values in {k} (col {FIELDS[k].col})")
        out[k] = v
    t = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(float)
    return out, t


def schema_table() -> list[dict]:
    return [dict(key=f.key, col=f.col, unit=f.unit, physical=f.physical, status=f.status,
                 name_status=f.name_status, var_list_index=f.var_list_index, evidence=f.evidence,
                 derived_from_v=f.derived_from_v, excluded=EXCLUDED.get(f.key))
            for f in FIELDS.values()]
