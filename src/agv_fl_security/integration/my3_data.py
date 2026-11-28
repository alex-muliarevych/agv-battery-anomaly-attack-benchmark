"""TF-free data side of the `My_Datasets_3client` V7 baseline feasibility run (change 04, slice V).

EXPLORATORY: the target is CSV column 68, an INFERRED pack-voltage mapping (not confirmed by
the export-schema owner). The three sessions are three logical clients of ONE reported AGV.
Only columns 0 (timestamp) and 68 (target) are read; ``var_list.txt`` is never used positionally.
"""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..diagnostics.boundaries import BoundaryConfig, detect_boundaries, segment_ids
from ..diagnostics.windows import window_starts

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/My_Datasets_3client"
MANIFEST = ROOT / "docs/data/my-datasets-3client-manifest.csv"
SESSION_FILES = ("out_client1.csv", "out_client2.csv", "out_client3.csv")
CLIENTS = ("session1", "session2", "session3")
TIME_COL, TARGET_COL, EXPECTED_COLUMNS = 0, 68, 230
WINDOW, HORIZON = 20, 1
TRAIN_RATIO, VAL_RATIO = 0.6, 0.2          # V7 BASE_CFG
MIN_TAIL_ROWS = 30
SEGMENTS = ("train", "val", "test")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_sources(data_dir: Path = DATA_DIR, manifest: Path = MANIFEST) -> dict:
    """Fail closed on any hash, size, row-count or column-count mismatch against the manifest."""
    with open(manifest, newline="") as f:
        rows = {r["file"]: r for r in csv.DictReader(f)}
    report = {}
    for name in SESSION_FILES:
        want, path = rows[name], Path(data_dir) / name
        if not path.is_file():
            raise FileNotFoundError(path)
        got_sha = sha256_file(path)
        if got_sha != want["sha256"]:
            raise ValueError(f"{name}: SHA256 {got_sha} != manifest {want['sha256']}")
        if path.stat().st_size != int(want["size_bytes"]):
            raise ValueError(f"{name}: size differs from manifest")
        counts = {}
        with open(path, newline="") as f:
            for rec in csv.reader(f):
                counts[len(rec)] = counts.get(len(rec), 0) + 1
        n_rows = sum(counts.values())
        if counts != {EXPECTED_COLUMNS: n_rows}:
            raise ValueError(f"{name}: field-count histogram {counts}, expected only {EXPECTED_COLUMNS}")
        if n_rows != int(want["rows"]) or int(want["columns"]) != EXPECTED_COLUMNS:
            raise ValueError(f"{name}: rows/columns differ from manifest")
        report[name] = dict(sha256=got_sha, size_bytes=path.stat().st_size, rows=n_rows,
                            columns=EXPECTED_COLUMNS)
    return report


def read_session(path) -> tuple[pd.Series, np.ndarray]:
    """(timestamps, target mV) from columns 0 and 68; strict checks, nothing dropped or repaired."""
    df = pd.read_csv(path, header=None, usecols=[TIME_COL, TARGET_COL], low_memory=False)
    ts = pd.to_datetime(df[TIME_COL], errors="coerce", format="mixed")
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").to_numpy(float)
    if ts.isna().any() or not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ValueError(f"{Path(path).name}: timestamps must be valid and strictly increasing")
    if not np.isfinite(y).all():
        raise ValueError(f"{Path(path).name}: non-numeric target values (nothing is dropped silently)")
    return ts.reset_index(drop=True), y


def v7_split_slices(n: int, window: int = WINDOW, horizon: int = HORIZON) -> dict:
    """V7 ``make_splits`` (60/20/20 by row, ``window+horizon`` row gap between segments)."""
    gap = window + horizon
    n_tr, n_va = int(n * TRAIN_RATIO), int(n * VAL_RATIO)
    s = dict(train=(0, n_tr), val=(n_tr + gap, n_tr + gap + n_va),
             test=(n_tr + gap + n_va + gap, n))
    return {k: slice(*v) for k, v in s.items()}


def frozen_tail_start(timestamps, values, boundaries, min_rows: int = MIN_TAIL_ROWS):
    """First row of the stale tail, or None.

    Structural rule fixed before any model ran: the LAST selected time-gap boundary starts a tail
    if the target is constant from that row to the end of file for at least ``min_rows`` rows.
    """
    gaps = [b for b in boundaries if b.selected and "time_gap" in b.kinds]
    if not gaps:
        return None
    g = gaps[-1].index
    tail = np.asarray(values)[g:]
    if len(tail) >= min_rows and float(np.ptp(tail)) == 0.0:
        return int(g)
    return None


@dataclass
class SessionPlan:
    name: str
    path: str
    timestamps: pd.Series
    truth: np.ndarray
    slices: dict
    boundaries: list
    seg_id: np.ndarray            # per-row segment id (increments at selected boundaries)
    tail_start: int | None

    @property
    def n(self) -> int:
        return len(self.truth)

    def windows(self, seg: str, window: int = WINDOW, horizon: int = HORIZON) -> dict:
        """Break-aware windows of one split segment (global row indices) + tail flag."""
        sl = self.slices[seg]
        local = window_starts(sl.stop - sl.start, window, horizon, self.seg_id[sl])
        last_in = sl.start + local + window - 1            # global row of the last input sample
        tgt = sl.start + local + window + horizon - 1      # global row of the target
        in_tail = (tgt >= self.tail_start) if self.tail_start is not None else np.zeros(len(tgt), bool)
        return dict(local=local, last_in=last_in, target=tgt, in_tail=in_tail)


def plan_session(name: str, path, boundary_cfg: BoundaryConfig = BoundaryConfig()) -> SessionPlan:
    ts, y = read_session(path)
    sl = v7_split_slices(len(y))
    gap = WINDOW + HORIZON
    for a, b in (("train", "val"), ("val", "test")):
        rows_gap = sl[b].start - sl[a].stop
        secs_gap = (ts.iloc[sl[b].start] - ts.iloc[sl[a].stop - 1]).total_seconds()
        # 0.4 s ~ 1st-percentile sampling interval (Slice N): the gap must also span real time
        if rows_gap < gap or secs_gap < gap * 0.4:
            raise AssertionError(f"{name}: {a}/{b} gap too small ({rows_gap} rows, {secs_gap} s)")
    b = detect_boundaries(ts, y, boundary_cfg)
    return SessionPlan(name=name, path=str(path), timestamps=ts, truth=y, slices=sl, boundaries=b,
                       seg_id=segment_ids(len(y), b), tail_start=frozen_tail_start(ts, y, b))


def load_plans(data_dir: Path = DATA_DIR, manifest: Path = MANIFEST) -> tuple[dict, dict]:
    """Validate sources, then plan the three sessions. Returns (plans by client id, source report)."""
    report = validate_sources(data_dir, manifest)
    plans = {c: plan_session(c, Path(data_dir) / f) for c, f in zip(CLIENTS, SESSION_FILES)}
    return plans, report


def assert_no_crossing(plan: SessionPlan, window: int = WINDOW, horizon: int = HORIZON) -> dict:
    """No window (input + target) may span a selected boundary or two split segments."""
    out = {}
    for seg in SEGMENTS:
        w = plan.windows(seg, window, horizon)
        first = w["last_in"] - window + 1
        if len(first) and not (plan.seg_id[first] == plan.seg_id[w["target"]]).all():
            raise AssertionError(f"{plan.name}/{seg}: window crosses a boundary")
        sl = plan.slices[seg]
        if len(first) and (first.min() < sl.start or w["target"].max() >= sl.stop):
            raise AssertionError(f"{plan.name}/{seg}: window leaves its split segment")
        out[seg] = int(len(first))
    return out


def eval_fingerprint(plans: dict) -> str:
    """Hash of the evaluation windows and raw targets; must be identical across arms."""
    h = hashlib.sha256()
    for c in sorted(plans):
        p = plans[c]
        for seg in SEGMENTS:
            w = p.windows(seg)
            for k in ("local", "last_in", "target", "in_tail"):
                h.update(np.ascontiguousarray(w[k]).tobytes())
            h.update(np.ascontiguousarray(p.truth[w["target"]]).tobytes())
    return h.hexdigest()


def _mae_rmse(err: np.ndarray) -> dict:
    if len(err) == 0:
        return dict(n=0, mae=None, rmse=None)
    return dict(n=int(len(err)), mae=float(np.abs(err).mean()),
                rmse=float(np.sqrt((err ** 2).mean())))


def summarize_errors(errors: dict) -> dict:
    """``errors``: {client: signed error array}. Per-session, macro (mean of sessions) and micro (pooled)."""
    per = {c: _mae_rmse(np.asarray(e, float)) for c, e in errors.items()}
    live = [v for v in per.values() if v["n"]]
    pooled = np.concatenate([np.asarray(e, float) for e in errors.values()]) if errors else np.empty(0)
    return dict(per_session=per,
                macro=dict(mae=float(np.mean([v["mae"] for v in live])) if live else None,
                           rmse=float(np.mean([v["rmse"] for v in live])) if live else None),
                micro=_mae_rmse(pooled))


def compare_arms(results: dict, material: float = 0.05, substantially_worse: float = 1.25) -> dict:
    """Decision table from per-arm results (thresholds are the ones declared in change 04, slice V).

    Refuses to compare arms whose evaluation windows or initial weights differ.
    """
    for key in ("eval_fingerprint", "initial_weights_sha256", "seed"):
        if len({r[key] for r in results.values()}) != 1:
            raise ValueError(f"arms are not paired: {key} differs")
    table = {}
    for arm, r in results.items():
        test = r["final"]["segments"]["test"]
        table[arm] = {}
        for var, seg in test.items():
            raw_macro, raw_micro = seg["raw"]["macro"]["mae"], seg["raw"]["micro"]["mae"]
            row = {k: dict(macro_mae=seg[k]["macro"]["mae"], micro_mae=seg[k]["micro"]["mae"],
                           macro_rmse=seg[k]["macro"]["rmse"], micro_rmse=seg[k]["micro"]["rmse"])
                   for k in ("lstm", "raw", "cleaned")}
            ratio = seg["lstm"]["macro"]["mae"] / raw_macro
            row["lstm_over_raw_persistence"] = dict(
                macro=ratio, micro=seg["lstm"]["micro"]["mae"] / raw_micro,
                verdict="better_or_equal" if ratio <= 1 else
                ("substantially_worse" if ratio > substantially_worse else "worse_within_25pct"))
            table[arm][var] = row
    out = dict(arms=table)
    if {"B0", "B1b"} <= set(results):
        d = {}
        for var in table["B0"]:
            a, b = table["B0"][var]["lstm"]["macro_mae"], table["B1b"][var]["lstm"]["macro_mae"]
            rel = (a - b) / b
            d[var] = dict(b0_macro_mae=a, b1b_macro_mae=b, relative_diff=rel,
                          exceeds_screen=bool(abs(rel) > material))
        out["phys_clip_effect_on_trained_lstm"] = dict(
            screen=material, note="single seed: indicative only", by_variant=d)
    return out
