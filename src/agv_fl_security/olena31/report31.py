"""Change 31 / deterministic report builder.

Every number in the four Change 31 reports is read from CSV / JSON evidence (Stage A tables, ``stage_b_collect`` tables, Stage D
``hypothesis_tests.csv`` / ``verdict.json`` / ``descriptive_*.csv``); no number is typed by hand.  The text is limited to short factual sentences
(counts, quoted statuses from ``verdict.json`` / the test rows); interpretation is left to the PI at the ``<!-- PI-INTERPRETATION -->`` line that
opens every ``##`` section.

Outputs (``--out-dir``): ``CHANGE31_REPAIR_RESULTS.md`` (Stage A), ``CHANGE31_FORECASTING_RESULTS.md`` (Stage B),
``CHANGE31_ABLATIONS_AND_FAILURES.md`` (Stage C, exploratory except the predeclared safety rows S), ``CHANGE31_STATISTICAL_ANALYSIS.md`` (Stage D
specification, every test row, verdict path, fragility, degeneracy, multiplicity, incomplete tests) and ``report_numbers.json``.  The builder is
deterministic: no clock, no random numbers (the only computed quantity beyond table formatting is the design diagnostic of the pre-registered
bootstrap plan, which is a pure function of ``stage_d.make_plan``).  It is safe on partial data: a missing or empty input only produces an
explicit "not available" line in the affected section.

    python -m agv_fl_security.olena31.report31 --stats-dir C31/statistics --stage-a-dir C31/stage_a \\
        --collected-dir C31/stage_b/_collected --out-dir docs/research/olena31/reports [--draft]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agv_fl_security.olena31 import stage_d as sd

REPO = Path(__file__).resolve().parents[3]
DEFAULT_PROTOCOL = REPO / "docs" / "research" / "olena31" / "protocols" / "CHANGE31_PROTOCOL.md"
PI = "<!-- PI-INTERPRETATION -->"
BUILDER = "olena31/report31.py v1"

FILES = {"repair": "CHANGE31_REPAIR_RESULTS.md", "forecast": "CHANGE31_FORECASTING_RESULTS.md",
         "ablation": "CHANGE31_ABLATIONS_AND_FAILURES.md", "stats": "CHANGE31_STATISTICAL_ANALYSIS.md"}

# ------------------------------------------------------------------------------------------------ design constants (protocol sections 4-6)
PRIMARY = tuple(sd.PRIMARY)
SECONDARY = ("noise_sd1", "noise_sd2", "osc_a2p20", "replay_l2w", "stuck_60", "stuck_300", "missing_30", "missing_120")
MIXED = ("mixed_step_spike", "mixed_drift_dropout")
VOLT = ("volt_5000", "volt_10000", "volt_step_1150", "volt_offset_460", "volt_drift_920")
FAM_ORDER = PRIMARY + SECONDARY + MIXED + VOLT
N_EXPECTED_FAMILIES = len(FAM_ORDER)
CORE = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC")
ORACLES = ("ORACLE", "ORACLE_CAP", "ORACLE_RECON")
ABLATIONS = ("LVC_NATIVE", "UNION_RECON", "C31_V1", "C31_V2", "C31_V3", "C31_NOCAP", "C31_CAPALL")
POL_A_ALL = CORE + ORACLES + ABLATIONS
POL_B = tuple(sd.POL_B)
SECONDARY_B = ("mixed_step_spike", "volt_step_1150")
SEEDS = tuple(sd.CONFIRM_SEEDS)
CLIENTS = tuple(sd.CONFIRM_CLIENTS)
WSETS = ("INJ", "NEXT", "ALL", "BENIGN")
DET_METHODS = ("QUANT", "CONS", "LVC", "UNION_QL")
SEQ = sd.SEQ                                              # LSTM warm-up rows excluded from every row-level metric
WIN = sd.ROWS_PER_WINDOW + sd.SEQ                         # rows per window
N_CL, N_INJ, N_OOS, N_CLEAN_W = len(sd.CONFIRM_CLIENTS), len(sd.CONFIRM_WINDOWS), len(sd.OOS_WINDOWS), len(sd.CLEAN_WINDOWS)


def recon_tol() -> str:
    """The recovery tolerance of Stage A, read from its source (importing ``stage_a`` would load the engine)."""
    try:
        m = re.search(r"^RECON_TOL\s*=\s*([0-9.]+)", (Path(__file__).parent / "stage_a.py").read_text(), re.M)
        return m.group(1) if m else "n/a"
    except OSError:
        return "n/a"


STATUS_CHAR = {"COMPLETE": "C", "FAILED": "F", "RUNNING": "R", "COLLECT_ERROR": "E"}
DRAFT_BANNER = ("> **DRAFT.** Built with `--draft` from provisional and/or partial evidence (Stage B may be incomplete). Not for citation. "
                "Every number below is read from the CSV/JSON evidence listed under *Sources*; no number is typed by hand.")


# ================================================================================================= formatting
def isnull(x: Any) -> bool:
    if x is None or x is pd.NA:
        return True
    if isinstance(x, (float, np.floating)):
        return not np.isfinite(x)
    if isinstance(x, str):
        return x.strip() == "" or x.strip().lower() in ("nan", "none", "<na>")
    return False


def f(x: Any, nd: int = 4) -> str:
    """Compact number format: integers as integers, otherwise ``nd`` significant digits; missing as ``n/a``."""
    if isnull(x):
        return "n/a"
    if isinstance(x, (bool, np.bool_)):
        return "T" if x else "F"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if float(x).is_integer() and abs(x) < 1e12:
            return str(int(x))
        return f"{x:.{nd}g}"
    return str(x)


def ci(lo: Any, hi: Any, nd: int = 4) -> str:
    return "n/a" if (isnull(lo) or isnull(hi)) else f"[{f(lo, nd)}, {f(hi, nd)}]"


def as_bool(x: Any) -> Optional[bool]:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str):
        s = x.strip().lower()
        return True if s == "true" else (False if s == "false" else None)
    if isinstance(x, (int, np.integer)):
        return bool(x)
    return None


def tf(x: Any) -> str:
    b = as_bool(x)
    return "-" if b is None else ("T" if b else "F")


def esc(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def jclean(x: Any) -> Any:
    """JSON-safe copy: NaN / inf -> None, numpy -> python."""
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if x is pd.NA or x is None:
        return None
    return x if isinstance(x, str) else str(x)


def fam_sort_key(k: str) -> Tuple[int, int, str]:
    return (FAM_ORDER.index(k), 0, k) if k in FAM_ORDER else (len(FAM_ORDER), 0, k)


def order_fams(keys: Iterable[str]) -> List[str]:
    return sorted(set(keys), key=fam_sort_key)


def fam_class(k: str) -> str:
    if k in PRIMARY:
        return "primary"
    if k in SECONDARY:
        return "secondary"
    if k in MIXED:
        return "mixed"
    if k in VOLT:
        return "voltage control"
    if k == "nofault":
        return "no-fault"
    return "other"


def pl(p: str) -> str:
    return f"{p}*" if p in ORACLES else p


def pols_present(df: pd.DataFrame, order: Sequence[str], col: str = "policy") -> List[str]:
    have = set(df[col]) if (len(df) and col in df.columns) else set()
    return [p for p in order if p in have]


def rel(p: Path) -> str:
    try:
        return os.path.relpath(Path(p).resolve(), REPO)
    except ValueError:
        return str(p)


# ================================================================================================= document
class Doc:
    """A Markdown document with registered tables (id -> header) and a PI marker at the top of every ``##`` section."""

    def __init__(self, name: str, title: str, draft: bool, preface: Sequence[str] = ()):
        self.name, self.L, self.tables, self.sections = name, [], {}, []
        if draft:
            self.L += [DRAFT_BANNER, ""]
        self.L += [f"# {title}", ""] + list(preface) + ([""] if preface else [])

    def sec(self, title: str) -> None:
        self.sections.append(title)
        self.L += ["", f"## {title}", PI, ""]

    def sub(self, title: str) -> None:
        self.L += ["", f"### {title}", ""]

    def p(self, *lines: str) -> None:
        for ln in lines:
            self.L += [ln, ""]

    def bullets(self, items: Iterable[str]) -> None:
        items = list(items)
        if items:
            self.L += [f"- {i}" for i in items] + [""]

    def quote(self, text: str) -> None:
        self.L += [("> " + ln) if ln.strip() else ">" for ln in str(text).splitlines()] + [""]

    def table(self, tid: str, header: Sequence[str], rows: Sequence[Sequence[Any]], empty: str = "no rows in the evidence") -> None:
        self.tables[tid] = list(header)
        if not len(rows):
            self.L += [f"*Table `{tid}`: not available ({empty}).*", ""]
            return
        self.L += ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        for r in rows:
            assert len(r) == len(header), (tid, len(r), len(header))
            self.L.append("| " + " | ".join(esc(c) for c in r) + " |")
        self.L.append("")

    def text(self) -> str:
        return "\n".join(self.L).rstrip("\n") + "\n"


# ================================================================================================= evidence loading
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@dataclass
class Evidence:
    stats_dir: Optional[Path] = None
    stage_a_dir: Optional[Path] = None
    collected_dir: Optional[Path] = None
    registry_path: Optional[Path] = None
    protocol_path: Optional[Path] = None
    tests: pd.DataFrame = field(default_factory=pd.DataFrame)
    verdict: Dict[str, Any] = field(default_factory=dict)
    desc: Dict[str, pd.DataFrame] = field(default_factory=dict)
    rep: pd.DataFrame = field(default_factory=pd.DataFrame)
    det: pd.DataFrame = field(default_factory=pd.DataFrame)
    clean: pd.DataFrame = field(default_factory=pd.DataFrame)
    clean_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    status_all: Dict[str, Any] = field(default_factory=dict)
    missing_scenarios: Any = None
    runs: pd.DataFrame = field(default_factory=pd.DataFrame)
    collect_info: Dict[str, Any] = field(default_factory=dict)
    registry: Dict[str, Any] = field(default_factory=dict)
    protocol_text: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    absent: List[Dict[str, str]] = field(default_factory=list)

    def _src(self, p: Path, rows: Optional[int], cat: str) -> None:
        self.sources.append({"path": rel(p), "sha256": _sha(p), "rows": rows, "cat": cat})

    def csv(self, p: Optional[Path], cat: str) -> pd.DataFrame:
        if p is not None and Path(p).exists():
            df = pd.read_csv(p)
            self._src(Path(p), int(len(df)), cat)
            return df
        self.absent.append({"path": rel(p) if p is not None else "(directory not given)", "cat": cat})
        return pd.DataFrame()

    def js(self, p: Optional[Path], cat: str) -> Any:
        if p is not None and Path(p).exists():
            self._src(Path(p), None, cat)
            return json.loads(Path(p).read_text())
        self.absent.append({"path": rel(p) if p is not None else "(directory not given)", "cat": cat})
        return None

    @property
    def label(self) -> str:
        if len(self.tests) and "label" in self.tests.columns:
            return str(self.tests.label.iloc[0])
        return str(self.verdict.get("label", "n/a"))


def load_evidence(stats_dir: Optional[Path], stage_a_dir: Optional[Path], collected_dir: Optional[Path], registry: Optional[Path] = None,
                  protocol: Optional[Path] = None) -> Evidence:
    ev = Evidence(stats_dir=stats_dir, stage_a_dir=stage_a_dir, collected_dir=collected_dir)
    if stats_dir is not None:
        sdir = Path(stats_dir)
        ev.tests = ev.csv(sdir / "hypothesis_tests.csv", "stats")
        ev.verdict = ev.js(sdir / "verdict.json", "stats") or {}
        for p in sorted(sdir.glob("descriptive_*.csv")):
            ev.desc[p.stem[len("descriptive_"):]] = ev.csv(p, "stats")
    else:
        ev.absent.append({"path": "(stats dir not given)", "cat": "stats"})
    if len(ev.tests):
        for c in ("pass_L3", "pass_L1", "pass_both", "loco_reversed", "pass_est_point", "mandatory"):
            if c in ev.tests.columns:
                ev.tests[c] = ev.tests[c].map(as_bool).astype(object)
    if stage_a_dir is not None:
        a = Path(stage_a_dir)
        ev.rep = ev.csv(a / "repair_perwindow.csv", "stage_a")
        ev.det = ev.csv(a / "detection_perwindow.csv", "stage_a")
        ev.clean = ev.csv(a / "clean_series_perwindow.csv", "stage_a")
        ev.clean_summary = ev.csv(a / "clean_series_summary.csv", "stage_a")
        ev.status_all = ev.js(a / "status_all.json", "stage_a") or {}
        ev.missing_scenarios = ev.js(a / "missing_scenarios.json", "stage_a")
    else:
        ev.absent.append({"path": "(stage A dir not given)", "cat": "stage_a"})
    if collected_dir is not None:
        ev.runs = ev.csv(Path(collected_dir) / "runs.csv", "stage_b")
        ev.collect_info = ev.js(Path(collected_dir) / "collect_info.json", "stage_b") or {}
    else:
        ev.absent.append({"path": "(collected dir not given)", "cat": "stage_b"})
    reg = registry
    if reg is None and stage_a_dir is not None:
        cand = Path(stage_a_dir).parent / "protocols" / "confirm31_freeze.json"
        reg = cand if cand.exists() else None
    if reg is not None and Path(reg).exists():
        ev.registry = ev.js(Path(reg), "registry") or {}
        ev.registry_path = Path(reg)
    prot = Path(protocol) if protocol is not None else DEFAULT_PROTOCOL
    ev.protocol_path = prot
    if prot.exists():
        ev.protocol_text = prot.read_text()
        ev._src(prot, None, "protocol")
    else:
        ev.absent.append({"path": rel(prot), "cat": "protocol"})
    return ev


# ================================================================================================= common blocks
def expected_runs() -> List[Tuple[str, str, int]]:
    """The Stage B job list of protocol section 6: primary families x attacked client x 8 policies x 3 seeds, no-fault x 8 x 3, and the secondary
    families x clients x 7 policies (no ORACLE) x 3 seeds."""
    out: List[Tuple[str, str, int]] = []
    scen = ["nofault"] + [f"{fam}__c{c}" for fam in PRIMARY for c in CLIENTS]
    for sc in scen:
        out += [(sc, p, s) for p in POL_B for s in SEEDS]
    for fam in SECONDARY_B:
        out += [(f"{fam}__c{c}", p, s) for c in CLIENTS for p in CORE for s in SEEDS]
    return out


def run_status_map(ev: Evidence) -> Dict[Tuple[str, str, int], str]:
    m: Dict[Tuple[str, str, int], str] = {}
    if len(ev.runs):
        for r in ev.runs.itertuples():
            m[(str(r.scenario), str(r.policy), int(r.seed))] = str(r.status)
    return m


def stage_b_counts(ev: Evidence) -> Dict[str, int]:
    exp = expected_runs()
    sm = run_status_map(ev)
    es = set(exp)
    c = {"expected": len(exp), "COMPLETE": 0, "FAILED": 0, "RUNNING": 0, "COLLECT_ERROR": 0, "other_status": 0, "not_run": 0}
    for k in exp:
        st = sm.get(k)
        if st is None:
            c["not_run"] += 1
        elif st in ("COMPLETE", "FAILED", "RUNNING", "COLLECT_ERROR"):
            c[st] += 1
        else:
            c["other_status"] += 1
    c["unexpected_runs"] = sum(1 for k in sm if k not in es)
    return c


def sources_block(doc: Doc, ev: Evidence, cats: Sequence[str]) -> None:
    """``cats``: source categories (stats, stage_a, stage_b, registry, protocol) shown in this report."""
    rows = [[s["path"], s["sha256"][:12], f(s["rows"]) if s["rows"] is not None else "-", s["cat"]] for s in ev.sources if s["cat"] in cats]
    doc.table("sources", ["file", "sha256 (first 12)", "rows", "kind"], rows, empty="no input file read")
    miss = [a["path"] for a in ev.absent if a["cat"] in cats]
    if miss:
        doc.p("Inputs not found (the sections that need them say so): " + "; ".join(f"`{m}`" for m in miss) + ".")


def completeness_block(doc: Doc, ev: Evidence, stages: Sequence[str]) -> Dict[str, Any]:
    items, out = [], {}
    if "A" in stages:
        n = int(ev.rep.scenario_id.nunique()) if len(ev.rep) else 0
        items.append(f"Stage A: {n} scenarios in `repair_perwindow.csv` (expected {N_EXPECTED_FAMILIES * len(CLIENTS)} = "
                     f"{N_EXPECTED_FAMILIES} families x {len(CLIENTS)} clients).")
        out["stage_a_scenarios"] = n
    if "B" in stages:
        c = stage_b_counts(ev)
        items.append(f"Stage B: {c['COMPLETE']} of {c['expected']} expected runs COMPLETE; {c['FAILED']} FAILED, {c['RUNNING']} RUNNING, "
                     f"{c['COLLECT_ERROR']} COLLECT_ERROR, {c['not_run']} not run (no status file), {c['unexpected_runs']} status files outside the "
                     f"expected matrix.")
        out["stage_b"] = c
        seen = (ev.verdict.get("inputs") or {}).get("n_stage_b_window_rows")
        have = ev.collect_info.get("n_window_rows")
        if seen is not None and have is not None:
            items.append(f"Stage B window rows: `verdict.json` inputs.n_stage_b_window_rows = {f(seen)}; `collect_info.json` n_window_rows = {f(have)}"
                         + (" (equal)." if seen == have else " (they differ: the statistics were computed from a different set of runs than the collected directory)."))
            out["stage_b_window_rows"] = {"stage_d_input": seen, "collected": have}
    if "D" in stages and len(ev.tests):
        st = ev.tests.status.value_counts().to_dict()
        items.append("Stage D test rows by status: " + ", ".join(f"{k} = {v}" for k, v in sorted(st.items())) + f" (label {ev.label}).")
        out["stage_d_status_counts"] = {str(k): int(v) for k, v in st.items()}
    if "D" in stages and ev.verdict:
        items.append(f"`verdict.json`: overall = **{ev.verdict.get('overall')}**, overall_label = {ev.verdict.get('overall_label')}.")
    doc.bullets(items)
    return out


# ------------------------------------------------------------------------------------------------ test tables
TEST_MAIN = ["test", "role", "est", "95% CI L=3", "95% CI L=1", "criterion", "pass L3", "pass L1", "pass both", "status", "reason",
             "cells used/expected", "excl. 0-eff", "0-eff kept", "missing", "rows"]
TEST_LOCO = ["test", "LOCO drop c1", "LOCO drop c2", "LOCO drop c3", "client c1", "client c2", "client c3", "LOCO reversed", "boot valid L3",
             "boot valid L1", "n boot"]


def tests_tables(doc: Doc, ev: Evidence, tid: str, groups: Sequence[str]) -> None:
    t = ev.tests[ev.tests.group.isin(list(groups))] if len(ev.tests) else ev.tests
    rows, loco, notes = [], [], {}
    for r in t.to_dict("records"):
        rows.append([r["test_id"], r["role"], f(r["est"]), ci(r["lo_L3"], r["hi_L3"]), ci(r["lo_L1"], r["hi_L1"]), r["criterion"],
                     tf(r["pass_L3"]), tf(r["pass_L1"]), tf(r["pass_both"]), r["status"], "" if isnull(r["status_reason"]) else r["status_reason"],
                     f"{f(r['n_cells_used'])}/{f(r['n_cells_expected'])}", f(r["n_cells_excluded_zero_eff"]), f(r["n_zero_eff_cells_kept"]),
                     f(r["n_missing"]), f(r["n_rows"])])
        loco.append([r["test_id"], f(r["loco_drop_c1"]), f(r["loco_drop_c2"]), f(r["loco_drop_c3"]), f(r["client_c1"]), f(r["client_c2"]),
                     f(r["client_c3"]), tf(r["loco_reversed"]), f(r["nboot_valid_L3"]), f(r["nboot_valid_L1"]), f(r["n_boot"])])
        if not isnull(r["note"]):
            notes.setdefault(str(r["note"]), []).append(r["test_id"])
    doc.table(f"{tid}.tests", TEST_MAIN, rows, empty=f"no test row of group {', '.join(groups)} in hypothesis_tests.csv")
    doc.table(f"{tid}.loco", TEST_LOCO, loco, empty="no test row")
    if notes:
        doc.p("Notes carried by the test rows (verbatim from `hypothesis_tests.csv`):")
        doc.bullets(f"{', '.join(ids)}: {n}" for n, ids in notes.items())
    doc.p("Pass flags: T = criterion met, F = not met, `-` = not evaluated (INCOMPLETE). `pass both` is the Stage D rule (L = 3 and L = 1 must both pass). "
          "`LOCO drop cK` = point estimate with client K left out; `client cK` = point estimate on client K alone.")


def test_dict(ev: Evidence) -> Dict[str, Any]:
    out = {}
    for r in ev.tests.to_dict("records"):
        out[r["test_id"]] = {k: r[k] for k in ("group", "role", "family", "comparator", "net", "est", "lo_L3", "hi_L3", "lo_L1", "hi_L1", "pass_L3",
                                               "pass_L1", "pass_both", "status", "status_reason", "n_cells_used", "n_cells_expected",
                                               "n_cells_excluded_zero_eff", "n_zero_eff_cells_kept", "n_missing", "n_rows", "loco_drop_c1",
                                               "loco_drop_c2", "loco_drop_c3", "client_c1", "client_c2", "client_c3", "loco_reversed", "nboot_valid_L3",
                                               "nboot_valid_L1") if k in r}
    return out


def headline(ev: Evidence) -> Dict[str, Any]:
    """Compact per-test summary: status, estimate and the larger of the two upper bounds (the number the decision rules compare)."""
    out: Dict[str, Any] = {}
    for r in ev.tests.to_dict("records"):
        ups = [x for x in (r["hi_L3"], r["hi_L1"]) if not isnull(x)]
        out[r["test_id"]] = {"group": r["group"], "status": r["status"], "est": r["est"], "upper_max_L3_L1": max(ups) if ups else None,
                             "criterion": r["criterion"], "pass_both": r["pass_both"]}
    return out


def verdict_subset(ev: Evidence) -> Dict[str, Any]:
    v = ev.verdict
    return {k: v.get(k) for k in ("label", "mode", "overall", "overall_label", "fragile", "fragile_mandatory_tests", "mandatory", "groups", "hypotheses",
                                  "separate_verdicts", "failed_components", "sentence")}


# ------------------------------------------------------------------------------------------------ Stage A family x policy tables
def fam_pol_table(doc: Doc, tid: str, d: pd.DataFrame, fams: Sequence[str], pols: Sequence[str], value: Callable[[Dict[str, Any]], Any],
                  nd: int = 4, lead: bool = True) -> Dict[str, Dict[str, Any]]:
    """Rows = families (class, family, cells, 0-eff cells, E rows), columns = policies; ``d`` = descriptive_repair-like frame (key, policy)."""
    lk = {(r["key"], r["policy"]): r for r in d.to_dict("records")} if len(d) else {}
    header = ["class", "family", "cells", "0-eff cells", "E rows"] + [pl(p) for p in pols]
    rows, num = [], {}
    for k in fams:
        base = lk.get((k, "RAW")) or next((lk[(k, p)] for p in pols if (k, p) in lk), None)
        if base is None:
            continue
        vals = []
        for p in pols:
            r = lk.get((k, p))
            v = value(r) if r is not None else float("nan")
            vals.append(f(v, nd))
            num.setdefault(k, {})[p] = None if isnull(v) else float(v)
        rows.append([fam_class(k), k, f(base["n_cells"]), f(base["n_cells_zero_effective"]), f(base["n_on_corrupted"])] + vals)
    doc.table(tid, header, rows, empty="descriptive_repair.csv missing or no family")
    return num


def repair_value_tables(doc: Doc, ev: Evidence, pols: Sequence[str], tag: str, nums: Dict[str, Any]) -> None:
    d = ev.desc.get("repair", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_repair.csv` is not available in the statistics directory.")
        return
    d = d[d.channel == "target"]
    fams = order_fams(d.key)
    pols = pols_present(d, pols)
    specs = [("mae_after", "MAE vs clean on EFFECTIVE rows after repair [levels]; the RAW column equals the MAE before repair",
              lambda r: r["mae_after"], 4),
             ("rmse_after", "RMSE vs clean on EFFECTIVE rows after repair [levels]", lambda r: r["rmse_after"], 4),
             ("removal_fraction", "error-removal fraction 1 - sum|after| / sum|before| on EFFECTIVE rows", lambda r: r["removal_fraction"], 4),
             ("mae_untouched", "MAE vs clean on UNTOUCHED rows after repair [levels] (damage to rows that were not corrupted)",
              lambda r: r["mae_untouched_rows"], 4),
             ("changed_uncorrupted", "rows changed although not corrupted (summed over cells)", lambda r: r["n_changed_but_uncorrupted"], 4)]
    for key, text, fn, nd in specs:
        doc.sub(f"{text}")
        num = fam_pol_table(doc, f"{tag}.{key}", d, fams, pols, fn, nd)
        if key in ("mae_after", "removal_fraction"):
            nums.setdefault(key, {}).update(num)


# ------------------------------------------------------------------------------------------------ Stage A: data summary
def data_summary(doc: Doc, ev: Evidence, nums: Dict[str, Any]) -> None:
    rep = ev.rep
    if not len(rep):
        doc.p("`repair_perwindow.csv` is not available.")
        return
    raw = rep[rep.policy == "RAW"] if (rep.policy == "RAW").any() else rep[rep.policy == rep.policy.iloc[0]]
    keys = order_fams(rep.key)
    wins, cls_ = sorted(rep.window.unique()), sorted(rep.client.unique())
    nums.update({"n_scenarios": int(rep.scenario_id.nunique()), "n_families": len(keys), "windows": [int(w) for w in wins],
                 "clients": [int(c) for c in cls_], "policies": list(pd.unique(rep.policy)), "n_repair_rows": int(len(rep))})
    doc.bullets([
        f"{rep.scenario_id.nunique()} scenarios (scenario_id) over {len(keys)} families; windows {{{', '.join(str(int(w)) for w in wins)}}}; "
        f"clients {{{', '.join(str(int(c)) for c in cls_)}}}; set(s) {', '.join(sorted(rep["set"].unique()))}.",
        f"{len(rep)} repair rows (scenario x window x policy) for {rep.policy.nunique()} policies: {', '.join(pd.unique(rep.policy))}.",
        f"{len(ev.det)} detection rows; {len(ev.clean)} clean-series rows (client x window x policy).",
    ])
    if ev.status_all:
        s = ev.status_all
        doc.bullets([f"`status_all.json`: set = {s.get('set')}, version = {s.get('version')}, scenarios run = {s.get('scenarios', {}).get('n_run')}, "
                     f"skipped = {s.get('scenarios', {}).get('n_skipped')}, assemble missing = {s.get('assemble', {}).get('missing')}.",
                     f"`missing_scenarios.json`: {ev.missing_scenarios}."])
    rows = []
    zero = []
    for k in keys:
        d = raw[raw.key == k]
        if not len(d):
            continue
        z = d[d.n_eff == 0]
        zero += [f"{k} c{int(r.client)} w{int(r.window)}" for r in z.itertuples()]
        rows.append([fam_class(k), k, d.channel.iloc[0], d.group.iloc[0], f(d.scenario_id.nunique()), f(len(d)), f((d.n_eff == 0).sum()),
                     f((d.n_on_corrupted == 0).sum()), f(d.n_eff.sum()), f(d.n_on_corrupted.sum())])
    doc.table("stageA.registry", ["class", "family", "channel", "group", "scenarios", "(client, window) cells", "cells with 0 effective rows",
                                  f"cells with 0 effective rows >= {SEQ}", "effective rows (all)", f"effective rows (>= {SEQ})"], rows,
              empty="no family")
    doc.p(f"Zero-effective placements (no effective row in the window; Stage A, RAW policy rows): {len(zero)}"
          + (": " + "; ".join(zero) + "." if zero else "."))
    nums["zero_effective_cells"] = zero
    if ev.registry:
        r = ev.registry
        doc.sub("Registry freeze (`confirm31_freeze.json`)")
        doc.bullets([f"run_id = {r.get('run_id')}; frozen_utc = {r.get('frozen_utc')}; master_seed = {r.get('master_seed')}; n_scenarios = "
                     f"{r.get('n_scenarios')}; windows = {r.get('windows')}; clients = {r.get('clients')}.",
                     f"disjoint_from = {r.get('disjoint_from')}.",
                     f"placements_with_zero_effective_rows (registry) = {r.get('placements_with_zero_effective_rows')}.",
                     f"overlay_index_sha256 = {r.get('overlay_index_sha256')}; candidate_routing_sha256 = {r.get('candidate_routing_sha256')}; "
                     f"code_fingerprint = {r.get('code_fingerprint')}."])
        nums["registry"] = {k: r.get(k) for k in ("run_id", "frozen_utc", "master_seed", "n_scenarios", "windows", "clients",
                                                  "placements_with_zero_effective_rows", "overlay_index_sha256")}


# ------------------------------------------------------------------------------------------------ Stage A: detection
def f1_point(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return float("nan") if d <= 0 else 2 * tp / d


def f1_event(p: Any, r: Any) -> float:
    if isnull(p) or isnull(r) or (p + r) <= 0:
        return float("nan")
    return float(2 * p * r / (p + r))


def detection_tables(doc: Doc, ev: Evidence, nums: Dict[str, Any], tag: str = "stageA") -> None:
    d = ev.desc.get("detection", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_detection.csv` is not available in the statistics directory.")
        return
    t = d[(d.channel == "target") & (d.truth == "target")]
    lk = {(r["key"], r["method"]): r for r in t.to_dict("records")}
    rows, num = [], {}
    for k in order_fams(t.key):
        for m in DET_METHODS:
            r = lk.get((k, m))
            if r is None:
                continue
            ef1 = f1_event(r["event_precision"], r["event_recall"])
            pf1 = f1_point(r["tp"], r["fp"], r["fn"])
            rows.append([fam_class(k), k, m, f(r["n_windows"]), f(r["n_true_events"]), f(r["event_recall"], 3), f(r["event_precision"], 3), f(ef1, 3),
                         f(r["event_recall_clean_twin"], 3), f(r["event_lift"], 3), f(r["point_recall"], 3), f(r["point_precision"], 3), f(pf1, 3),
                         f(r["fpr_untouched"], 3), f(r["mean_delay_rows"], 3)])
            num.setdefault(k, {})[m] = {"event_recall": r["event_recall"], "event_precision": r["event_precision"], "event_f1": ef1,
                                        "point_f1": pf1, "fpr_untouched": r["fpr_untouched"], "mean_delay_rows": r["mean_delay_rows"]}
    nums["detection"] = num
    doc.table(f"{tag}.detection_target", ["class", "family", "method", "windows", "true events", "event recall", "event precision", "event F1",
                                           "event recall clean twin", "event lift", "point recall", "point precision", "point F1",
                                           "FPR (untouched rows)", "mean delay [rows]"], rows, empty="no target-channel detection row")
    doc.p("Definitions (Stage D `desc_detection`): event recall = events hit / true events (pooled over the windows); event F1 = 2 P R / (P + R) of event "
          "precision and event recall; point F1 = 2 tp / (2 tp + fp + fn) from the pooled counts; FPR = flagged untouched rows / untouched rows; delay = "
          "first flagged row minus event start; UNION_QL = QUANT or LVC flags; event lift = event recall minus the clean-twin event recall.")
    v = d[d.channel == "voltage"]
    if len(v):
        doc.sub("Voltage-channel controls: detector output (the level target is untouched; truth = voltage EFFECTIVE rows or target)")
        lk2 = {(r["key"], r["truth"], r["method"]): r for r in v.to_dict("records")}
        rows = []
        for k in order_fams(v.key):
            for tr in ("voltage", "target"):
                for m in DET_METHODS:
                    r = lk2.get((k, tr, m))
                    if r is None:
                        continue
                    rows.append([k, tr, m, f(r["n_windows"]), f(r["n_true_events"]), f(r["event_recall"], 3), f(r["event_precision"], 3),
                                 f(r["n_flag_total"]), f(r["n_flag_untouched"]), f(r["n_flag_untouched_clean_twin"]), f(r["fpr_untouched"], 3),
                                 f(r["mean_delay_rows"], 3)])
        doc.table(f"{tag}.detection_voltage", ["family", "truth", "method", "windows", "true events", "event recall", "event precision",
                                                "flags (total)", "flags on untouched rows", "flags on untouched rows (clean twin)",
                                                "FPR (untouched rows)", "mean delay [rows]"], rows, empty="no voltage-channel detection row")


def det_rule_rows(doc: Doc, ev: Evidence) -> None:
    t = ev.tests[ev.tests.group == "DET"] if len(ev.tests) else ev.tests
    rows = [[r["test_id"], r["statistic"], r["criterion"], f(r["est"]), tf(r["pass_both"]), r["status"], f"{f(r['n_cells_used'])}/{f(r['n_cells_expected'])}",
             f(r["n_rows"])] for r in t.to_dict("records")]
    doc.table("stageA.detection_rule", ["test", "statistic", "criterion", "value", "pass", "status", "cells used/expected", "events / rows"], rows,
              empty="no DET row in hypothesis_tests.csv")
    if ev.verdict:
        doc.p(f"`verdict.json`: groups.DET = {ev.verdict.get('groups', {}).get('DET')}; separate_verdicts.detection = "
              f"{ev.verdict.get('separate_verdicts', {}).get('detection')}.")


# ------------------------------------------------------------------------------------------------ Stage A: recovery delays, overlap
def agg_rep(ev: Evidence, cols: Sequence[str], channel: str = "target") -> pd.DataFrame:
    r = ev.rep
    if not len(r):
        return pd.DataFrame()
    r = r[r.channel == channel]
    cols = [c for c in cols if c in r.columns]
    g = r.groupby(["key", "policy"], sort=False)[cols].sum(min_count=1).reset_index()
    return g


def delay_table(doc: Doc, ev: Evidence, tid: str, pols: Sequence[str], nums: Optional[Dict[str, Any]] = None) -> None:
    g = agg_rep(ev, ["n_events_E", "n_events_recovered", "n_events_never", "recon_delay_sum"])
    if not len(g):
        doc.p("Recovery-delay columns are not available in `repair_perwindow.csv`.")
        return
    pols = pols_present(g, pols)
    lk = {(r["key"], r["policy"]): r for r in g.to_dict("records")}
    rows, num = [], {}
    for k in order_fams(g.key):
        cells = []
        for p in pols:
            r = lk.get((k, p))
            if r is None:
                cells.append("n/a")
                continue
            rec, e = r["n_events_recovered"], r["n_events_E"]
            md = r["recon_delay_sum"] / rec if (not isnull(rec) and rec > 0 and not isnull(r["recon_delay_sum"])) else float("nan")
            cells.append(f"{f(rec)}/{f(e)}" + (f" ({f(md, 3)})" if not isnull(md) else ""))
            num.setdefault(k, {})[p] = {"events": None if isnull(e) else int(e), "recovered": None if isnull(rec) else int(rec),
                                        "mean_delay_rows": None if isnull(md) else float(md)}
        rows.append([fam_class(k), k] + cells)
    if nums is not None:
        nums["recovery_delay"] = num
    doc.table(tid, ["class", "family"] + [pl(p) for p in pols], rows, empty="no family")
    doc.p("Cell = events recovered / EFFECTIVE events, and in brackets the mean delay [rows] over the recovered events. Recovery = first row of the event with "
          f"|output - clean| <= {recon_tol()} (protocol section 6, `RECON_TOL`); delay = that row minus the event start; events never recovered are the difference.")


def overlap_table(doc: Doc, ev: Evidence, tid: str, pols: Sequence[str], families: Optional[Sequence[str]] = None) -> None:
    cols = ["n_overlap_QL", "n_overlap_QLP", "n_overlap_changed", "n_overlap_out_eq_recon"]
    g = agg_rep(ev, cols)
    if not len(g) or "n_overlap_QL" not in g.columns:
        doc.p("Overlap columns are not available in `repair_perwindow.csv`.")
        return
    g = g[g.policy.isin(list(pols))]
    rows, zero = [], []
    for k in order_fams(g.key if families is None else [x for x in g.key if x in families]):
        d = g[g.key == k]
        if not len(d) or float(d.n_overlap_QL.max()) == 0:
            zero.append(k)
            continue
        for p in pols_present(d, pols):
            r = d[d.policy == p].iloc[0]
            chg, eq, qlp = r["n_overlap_changed"], r["n_overlap_out_eq_recon"], r["n_overlap_QLP"]
            rows.append([k, pl(p), f(r["n_overlap_QL"]), f(qlp), f(chg), f(qlp - chg if not (isnull(qlp) or isnull(chg)) else float("nan")), f(eq)])
    doc.table(tid, ["family", "policy", "rows flagged by QUANT and LVC", "... and voltage plausible (P)", "of those: output changed",
                    "of those: output unchanged", "of those: output = voltage reconstruction value"], rows,
              empty="no family has an overlap row")
    doc.p("`output = voltage reconstruction value` counts every plausible overlap row whose output equals clip(rint(a v + b), 0, 100), including rows whose observation already "
          "equals that value (unchanged); `changed` and `unchanged` partition the plausible overlap rows.")
    if zero:
        doc.p("Families with 0 overlap rows (all policies): " + ", ".join(zero) + ".")


# ------------------------------------------------------------------------------------------------ Stage A: clean series
def clean_scope_tables(doc: Doc, ev: Evidence, tag: str, pols: Sequence[str], nums: Dict[str, Any]) -> None:
    d = ev.desc.get("clean_series", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_clean_series.csv` is not available in the statistics directory.")
        return
    a = d[d.scope == "all_3x25"]
    pols_ = pols_present(a, pols)
    lk = {r["policy"]: r for r in a.to_dict("records")}
    rows, num = [], {}
    for p in pols_:
        r = lk[p]
        rows.append([pl(p), f(r["n_windows"]), f(r["n_rows"]), f(r["n_changed"]), f(r["rows_changed_per_1000"]), f(r["mae_vs_clean_all_rows"]),
                     f(r.get("rows_changed_per_1000_minus_QUANT")), f(r.get("mae_minus_QUANT")), f(r["n_q_flag"]), f(r["n_cons_flag"]),
                     f(r["n_lvc_flag"]), f(r["n_recon"]), f(r["n_native_repaired"]), f(r.get("n_lvc_implausible_v")), f(r.get("n_c31_added_to_quant"))])
        num[p] = {"n_changed": r["n_changed"], "rows_changed_per_1000": r["rows_changed_per_1000"], "mae_vs_clean_all_rows": r["mae_vs_clean_all_rows"],
                  "rows_changed_per_1000_minus_QUANT": r.get("rows_changed_per_1000_minus_QUANT"), "mae_minus_QUANT": r.get("mae_minus_QUANT")}
    nums.setdefault("clean_series_all_3x25", {}).update(num)
    doc.table(f"{tag}.clean_all", ["policy", "windows", "rows", "rows changed", "changed per 1000", "MAE vs clean (all rows)", "changed per 1000 - QUANT",
                                    "MAE - QUANT", "QUANT flags", "CONS flags", "LVC flags", "rows reconstructed", "rows native-repaired",
                                    "LVC rows voltage-implausible", "C31 flags added to QUANT"], rows, empty="no all_3x25 row")
    doc.p(f"Full clean series = {N_CL} clients x {N_CLEAN_W} windows x {WIN} rows; `changed` = repaired value differs from the observation (every change is damage "
          "because the series is clean).")
    scopes = [s for s in ("all_3x25", "c1", "c2", "c3", "c2_knee_w21_25", "c2_non_knee_w1_20") if (d.scope == s).any()]
    for key, label in (("rows_changed_per_1000", "rows changed per 1000"), ("mae_vs_clean_all_rows", "MAE vs clean over all rows [levels]")):
        lk2 = {(r["scope"], r["policy"]): r for r in d.to_dict("records")}
        rows = [[s, f(lk2[(s, pols_[0])]["n_windows"]) if (s, pols_[0]) in lk2 else "n/a"] + [f(lk2[(s, p)][key]) if (s, p) in lk2 else "n/a" for p in pols_]
                for s in scopes]
        doc.sub(f"Clean series by scope: {label}")
        doc.table(f"{tag}.clean_scope_{key}", ["scope", "windows"] + [pl(p) for p in pols_], rows, empty="no scope")


def knee_table(doc: Doc, ev: Evidence, tag: str, pols: Sequence[str]) -> None:
    c = ev.clean
    if not len(c):
        doc.p("`clean_series_perwindow.csv` is not available.")
        return
    d = c[c.knee_window.map(as_bool).fillna(False).astype(bool)] if "knee_window" in c.columns else c[(c.client == 2) & (c.window >= c.window.max() - 4)]
    pols_ = pols_present(d, pols)
    piv = d.pivot_table(index="window", columns="policy", values="n_changed", aggfunc="first")
    rows = [[f(w)] + [f(piv.loc[w, p]) if p in piv.columns else "n/a" for p in pols_] for w in piv.index]
    doc.table(f"{tag}.knee_n_changed", ["window (client 2)"] + [pl(p) for p in pols_], rows, empty="no knee window")
    doc.p(f"Cells = rows changed (of {WIN}) by the policy on the clean series of that window; knee windows in the data (`knee_window` flag, client 2): "
          + ", ".join(str(int(w)) for w in sorted(d.window.unique())) + ".")
    ref = "C31" if (d.policy == "C31").any() else (pols_[0] if pols_ else None)
    if ref is not None:
        dd = d[d.policy == ref].sort_values("window")
        have = [x for x in ("n_q_flag", "n_cons_flag", "n_lvc_flag", "n_lvc_implausible_v", "n_overlap_q_lvc") if x in dd.columns]
        names = {"n_q_flag": "QUANT flags", "n_cons_flag": "CONS flags", "n_lvc_flag": "LVC flags", "n_lvc_implausible_v": "LVC rows with implausible voltage",
                 "n_overlap_q_lvc": "rows flagged by QUANT and LVC"}
        rows = [[f(r["window"])] + [f(r[x]) for x in have] for r in dd.to_dict("records")]
        doc.table(f"{tag}.knee_flags", ["window (client 2)"] + [names[x] for x in have], rows, empty="no knee window")
        doc.p(f"Detector flag counts per knee window (read from the `{ref}` rows; the detectors do not depend on the policy).")


def per_client_tables(doc: Doc, ev: Evidence, tag: str, pols: Sequence[str]) -> None:
    d = ev.desc.get("repair_by_client", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_repair_by_client.csv` is not available in the statistics directory.")
        return
    d = d[d.channel == "target"]
    pols_ = pols_present(d, pols)
    lk = {(r["key"], r["client"], r["policy"]): r for r in d.to_dict("records")}
    for key, label, nd in (("mae_after", "MAE vs clean on EFFECTIVE rows after repair [levels]", 4),
                           ("removal_fraction", "error-removal fraction on EFFECTIVE rows", 4)):
        rows = []
        for k in order_fams(d.key):
            for c in sorted(d[d.key == k].client.unique()):
                base = lk.get((k, c, "RAW")) or next((lk[(k, c, p)] for p in pols_ if (k, c, p) in lk), None)
                if base is None:
                    continue
                rows.append([fam_class(k), k, f(c), f(base["n_cells"]), f(base["n_cells_zero_effective"]), f(base["n_on_corrupted"])]
                            + [f(lk[(k, c, p)][key], nd) if (k, c, p) in lk else "n/a" for p in pols_])
        doc.sub(label)
        doc.table(f"{tag}.client_{key}", ["class", "family", "client", "cells", "0-eff cells", "E rows"] + [pl(p) for p in pols_], rows,
                  empty="no per-client row")


# ================================================================================================= REPORT 1: repair
def build_repair(ev: Evidence, draft: bool, nums: Dict[str, Any]) -> Doc:
    doc = Doc(FILES["repair"], "Change 31 - Stage A repair results", draft, [
        f"Stage D label: **{ev.label}**. Offline Stage A (repair only; Net1 surrogate; protocol section 6). Oracle baselines are marked `*` (they read the truth "
        "mask; upper bounds, not policies)."])
    n: Dict[str, Any] = nums.setdefault("stage_a", {})
    doc.sec("Sources and completeness")
    sources_block(doc, ev, ("stats", "stage_a", "registry"))
    n["completeness"] = completeness_block(doc, ev, "AD")
    doc.sec("Data and registry summary")
    data_summary(doc, ev, n)
    doc.sec("Stage A hypothesis tests (A1, B1, C2) and detection rule")
    tests_tables(doc, ev, "stageA", ("A1", "B1", "C2"))
    g = ev.verdict.get("groups", {})
    doc.p("`verdict.json` groups: " + ", ".join(f"{k} = {g.get(k)}" for k in ("A1", "B1", "C2")) + ".")
    doc.sub("Detection rule (descriptive confirmation of Change 30)")
    det_rule_rows(doc, ev)
    doc.sec("Repair error by family and policy (EFFECTIVE rows, pooled over cells)")
    doc.p("Primary families first (spike_a3, spike_a8, dropout_0, step_p5, offset_p2, drift_p4), then secondary and mixed families; `cells` = (client, window) "
          f"placements, `0-eff cells` = cells with no effective row >= {SEQ} (excluded from the repair tests), `E rows` = EFFECTIVE rows >= {SEQ} pooled over the cells. "
          "Policies RAW, CONS, QUANT, LVCR, H5T, C31, VREC; oracle baselines are marked `*`.")
    repair_value_tables(doc, ev, CORE + ORACLES, "stageA.family", n)
    doc.sec("Voltage-channel controls (separate: level target untouched)")
    vc = ev.desc.get("voltage_controls_stage_a", pd.DataFrame())
    if len(vc):
        pols_ = pols_present(vc, CORE + ORACLES)
        lk = {(r["key"], r["policy"]): r for r in vc.to_dict("records")}
        num: Dict[str, Any] = {}
        for key, label in (("level_mae_on_vcorrupted_rows", "level MAE vs clean on V-corrupted rows [levels]"),
                           ("level_mae_all_valid_rows", "level MAE vs clean on all valid rows [levels]"),
                           ("n_changed_target_rows", "level rows changed (summed over cells; every change is damage)")):
            rows = []
            for k in order_fams(vc.key):
                base = next((lk[(k, p)] for p in pols_ if (k, p) in lk), None)
                if base is None:
                    continue
                rows.append([k, f(base["n_cells"]), f(base["n_v_corrupted_rows"])] + [f(lk[(k, p)][key]) if (k, p) in lk else "n/a" for p in pols_])
                if key == "level_mae_on_vcorrupted_rows":
                    num[k] = {p: lk[(k, p)][key] for p in pols_ if (k, p) in lk}
            doc.sub(label)
            doc.table(f"stageA.volt_{key}", ["control", "cells", f"V-corrupted rows (>= {SEQ})"] + [pl(p) for p in pols_], rows, empty="no voltage control")
        n["voltage_controls_level_mae_on_vcorrupted"] = num
        doc.p("The predeclared safety rows S (C31 - QUANT on V-corrupted rows) and the ablation policies are in `CHANGE31_ABLATIONS_AND_FAILURES.md`.")
    else:
        doc.p("`descriptive_voltage_controls_stage_a.csv` is not available in the statistics directory.")
    doc.sec("Detection (event recall, F1, FPR, delay)")
    detection_tables(doc, ev, n)
    doc.sec("Recovery (reconstruction) delays")
    delay_table(doc, ev, "stageA.delay", CORE + ORACLES, n)
    doc.sec("Overlap rows (flagged by both detectors) and the operator applied")
    overlap_table(doc, ev, "stageA.overlap", ("C31", "H5T", "LVCR", "QUANT", "CONS"))
    doc.sec("Clean series per policy and client-2 knee windows")
    clean_scope_tables(doc, ev, "stageA", CORE + ORACLES, n)
    doc.sub("Client 2 knee windows, per window")
    knee_table(doc, ev, "stageA", CORE + ORACLES)
    doc.sec("Per-client tables")
    per_client_tables(doc, ev, "stageA", CORE + ORACLES)
    return doc


# ================================================================================================= Stage B helpers
def fcast(ev: Evidence, name: str) -> pd.DataFrame:
    return ev.desc.get(name, pd.DataFrame())


def ec(r: Dict[str, Any], p: str, nd: int = 4) -> List[str]:
    return [f(r.get(f"{p}_est"), nd), ci(r.get(f"{p}_lo_L3"), r.get(f"{p}_hi_L3"), nd), ci(r.get(f"{p}_lo_L1"), r.get(f"{p}_hi_L1"), nd)]


def run_status_matrix(doc: Doc, ev: Evidence, tag: str) -> Dict[str, Any]:
    exp = expected_runs()
    sm = run_status_map(ev)
    scen = list(dict.fromkeys(e[0] for e in exp))
    es = set(exp)
    rows = []
    for sc in scen:
        cells = []
        for p in POL_B:
            if (sc, p, SEEDS[0]) not in es:
                cells.append("-")
                continue
            cells.append("".join(STATUS_CHAR.get(sm.get((sc, p, s), "N"), "?") if (sc, p, s) in sm else "N" for s in SEEDS))
        rows.append([sc] + cells)
    doc.table(f"{tag}.run_matrix", ["scenario"] + list(POL_B), rows, empty="no expected run")
    doc.p("Cell = one character per seed in the order " + ", ".join(str(s) for s in SEEDS) + ": C = COMPLETE, F = FAILED, R = RUNNING, E = COLLECT_ERROR, "
          "N = not run (no status file), ? = other status; `-` = the cell is not part of the matrix (ORACLE is run for primary families and no-fault only).")
    c = stage_b_counts(ev)
    doc.table(f"{tag}.run_counts", ["expected runs", "COMPLETE", "FAILED", "RUNNING", "COLLECT_ERROR", "not run", "status files outside the matrix"],
              [[f(c["expected"]), f(c["COMPLETE"]), f(c["FAILED"]), f(c["RUNNING"]), f(c["COLLECT_ERROR"]), f(c["not_run"]), f(c["unexpected_runs"])]])
    if len(ev.runs):
        w = ev.runs[ev.runs.status == "COMPLETE"].wall_seconds.dropna()
        if len(w):
            doc.p(f"Wall seconds of the COMPLETE runs: n = {len(w)}, mean = {f(w.mean(), 4)}, min = {f(w.min(), 4)}, max = {f(w.max(), 4)}.")
    return c


def failed_runs_table(doc: Doc, ev: Evidence, tag: str) -> None:
    r = ev.runs
    bad = r[r.status != "COMPLETE"] if len(r) else r
    rows = [[x["scenario"], x["policy"], f(x["seed"]), x["status"], "" if isnull(x["exception_type"]) else x["exception_type"],
             "" if isnull(x["exception_msg"]) else str(x["exception_msg"])[:160], f(x["wall_seconds"]), "" if isnull(x["start_utc"]) else x["start_utc"]]
            for x in bad.to_dict("records")]
    rows.sort(key=lambda z: (z[3], z[0], z[1], z[2]))
    doc.table(f"{tag}.runs_not_complete", ["scenario", "policy", "seed", "status", "exception type", "exception message (first 160 chars)", "wall seconds",
                                            "start (UTC)"], rows, empty="every status file found is COMPLETE" if len(r) else "no `runs.csv`")


# ================================================================================================= REPORT 2: forecasting
def build_forecast(ev: Evidence, draft: bool, nums: Dict[str, Any]) -> Doc:
    doc = Doc(FILES["forecast"], "Change 31 - Stage B forecasting results", draft, [
        f"Stage D label: **{ev.label}**. Verbatim V2 pipeline, mode `fedavg` (client-side norm-clipped FedAvg), seeds {', '.join(str(s) for s in SEEDS)}; "
        f"forecasts are scored against the CLEAN target on rows {SEQ}..{WIN - 1} of each window (protocol section 6). Window sets: INJ = attacked client, injected windows; "
        "NEXT = the window after each; ALL = attacked client, steps 2-25; BENIGN = mean of the two other clients, steps 2-25. Oracle baselines are marked `*`."])
    n: Dict[str, Any] = nums.setdefault("stage_b", {})
    doc.sec("Sources and completeness")
    sources_block(doc, ev, ("stats", "stage_b"))
    n["completeness"] = completeness_block(doc, ev, "BD")
    if ev.collect_info:
        ci_ = ev.collect_info
        doc.p(f"`collect_info.json`: status files = {ci_.get('n_status_files')}, COMPLETE = {ci_.get('n_complete')}, COLLECT_ERROR = {ci_.get('n_collect_error')}, "
              f"FAILED = {ci_.get('n_failed')}, RUNNING = {ci_.get('n_running')}, window rows = {ci_.get('n_window_rows')}.")
    doc.sec("Run status per scenario, policy and seed")
    n["run_counts"] = run_status_matrix(doc, ev, "stageB")
    doc.sub("Runs not COMPLETE (every status file found)")
    failed_runs_table(doc, ev, "stageB")
    doc.sec("Stage B hypothesis tests (A2 with Net3 replication, B2, C1, C3, D1, D2) and secondary report S_B")
    tests_tables(doc, ev, "stageB", ("A2", "A2_NET3", "B2", "C1", "C3", "D1", "D2", "S_B"))
    g = ev.verdict.get("groups", {})
    doc.p("`verdict.json` groups: " + ", ".join(f"{k} = {g.get(k)}" for k in ("A2", "B2", "C1", "C3", "D1", "D2")) + ".")
    fm = fcast(ev, "forecast_mse")
    doc.sec("Net2 / Net3 MSE relative to the common clean reference (summary pivots; point estimates)")
    if len(fm):
        pols = pols_present(fm, POL_B)
        for net in (2, 3):
            for ws in WSETS:
                d = fm[(fm.net == net) & (fm.window_set == ws) & (fm.family != "nofault")]
                if not len(d):
                    continue
                lk = {(r["family"], r["policy"]): r for r in d.to_dict("records")}
                rows = []
                for k in order_fams(d.family):
                    rows.append([fam_class(k), k, f(next(lk[(k, p)]["n_cells"] for p in pols if (k, p) in lk))]
                                + [f(lk[(k, p)]["ratio_vs_RAW_nofault_est"], 3) if (k, p) in lk else "n/a" for p in pols])
                doc.sub(f"Net{net}, window set {ws}: mean MSE / mean MSE of the RAW no-fault run (same seed, client, window)")
                doc.table(f"stageB.pivot_net{net}_{ws}", ["class", "family", "cells"] + [pl(p) for p in pols], rows, empty="no family")
                if net == 2 and ws == "INJ":
                    n["net2_INJ_ratio_vs_RAW_nofault"] = {k: {p: {c: lk[(k, p)].get(f"ratio_vs_RAW_nofault_{c}") for c in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")}
                                                              for p in pols if (k, p) in lk} for k in order_fams(d.family)}
    else:
        doc.p("`descriptive_forecast_mse.csv` is not available in the statistics directory (no COMPLETE Stage B run was passed to Stage D).")
    doc.sec("Clean-data degradation per policy (no-fault runs, steps 2-25, all clients)")
    if len(fm):
        d = fm[(fm.family == "nofault")]
        rows = []
        num = {}
        pol_rank = {p: i for i, p in enumerate(POL_B)}
        for r in sorted(d.to_dict("records"), key=lambda r: (r["net"], pol_rank.get(r["policy"], -1))):
            rows.append([f(r["net"]), r["policy"], f(r["n_cells"]), f(r["mse_est"]), ci(r["mse_lo_L3"], r["mse_hi_L3"]), ci(r["mse_lo_L1"], r["mse_hi_L1"])]
                        + ec(r, "ratio_vs_RAW_nofault") + ec(r, "ratio_vs_CONS_nofault"))
            num.setdefault(f"net{int(r['net'])}", {})[r["policy"]] = {c: r.get(f"ratio_vs_RAW_nofault_{c}") for c in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")}
        n["nofault_ratio_vs_RAW"] = num
        doc.table("stageB.nofault", ["net", "policy", "cells", "MSE", "MSE CI L=3", "MSE CI L=1", "vs RAW no-fault", "CI L=3", "CI L=1", "vs CONS no-fault",
                                      "CI L=3", "CI L=1"], rows, empty="no no-fault row")
        doc.p("Net1 consumes the raw input and does not depend on the policy (the row is listed once). C1 and D1 (ratio of Net2 means; C31 vs RAW / VREC) are in the "
              "hypothesis-test table above.")
    else:
        doc.p("No forecast descriptive table.")
    doc.sec("Absolute MSE and ratios by family, policy, window set and net (CIs: L = 3 and L = 1)")
    if not len(fm):
        doc.p("`descriptive_forecast_mse.csv` is not available in the statistics directory.")
    else:
        for ws in WSETS:
            for net in (1, 2, 3):
                d = fm[(fm.window_set == ws) & (fm.net == net) & (fm.family != "nofault")]
                if not len(d):
                    continue
                pol_rank = {p: i for i, p in enumerate(POL_B)}
                recs = sorted(d.to_dict("records"), key=lambda r: (fam_sort_key(r["family"]), pol_rank.get(r["policy"], 99)))
                rows = [[r["family"], r["policy"] if net != 1 else "(raw input)", f(r["n_cells"]), f(r["mse_est"]), ci(r["mse_lo_L3"], r["mse_hi_L3"]),
                         ci(r["mse_lo_L1"], r["mse_hi_L1"])] + ec(r, "ratio_vs_RAW_nofault", 3) + ec(r, "ratio_vs_CONS_nofault", 3) + ec(r, "ratio_vs_own_nofault", 3)
                        for r in recs]
                doc.sub(f"Window set {ws}, Net{net}")
                doc.table(f"stageB.mse_{ws}_net{net}", ["family", "policy", "cells", "MSE", "MSE CI L=3", "MSE CI L=1", "vs RAW no-fault", "CI L=3", "CI L=1",
                                                         "vs CONS no-fault", "CI L=3", "CI L=1", "vs own no-fault", "CI L=3", "CI L=1"], rows, empty="no row")
    doc.sec("Pairwise ratios C31 / X (mean MSE, same cells)")
    pw = fcast(ev, "forecast_pairwise")
    if len(pw):
        for net in (2, 3):
            rows = []
            for r in sorted(pw[pw.net == net].to_dict("records"), key=lambda r: (fam_sort_key(r["family"]), WSETS.index(r["window_set"]), POL_B.index(r["denominator"])
                                                                                    if r["denominator"] in POL_B else 99)):
                rows.append([r["family"], r["window_set"], r["denominator"], f(r["n_cells"])] + ec(r, "ratio", 4))
            doc.sub(f"Net{net}")
            doc.table(f"stageB.pairwise_net{net}", ["family", "window set", "X", "cells", "C31 / X", "CI L=3", "CI L=1"], rows, empty="no row")
            d = pw[(pw.net == net) & (pw.window_set == "INJ")]
            n[f"pairwise_net{net}_INJ"] = {k: {r["denominator"]: {c: r.get(f"ratio_{c}") for c in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")}
                                              for r in d[d.family == k].to_dict("records")} for k in order_fams(d.family)}
    else:
        doc.p("`descriptive_forecast_pairwise.csv` is not available.")
    doc.sec("Persistence comparisons (Net / persistence MSE; INJ and ALL windows)")
    pe = fcast(ev, "forecast_persistence")
    if len(pe):
        for net in (2, 3):
            rows = []
            for r in sorted(pe.to_dict("records"), key=lambda r: (fam_sort_key(r["family"]), r["window_set"], POL_B.index(r["policy"]) if r["policy"] in POL_B else 99)):
                rows.append([r["family"], r["window_set"], r["policy"], f(r["n_cells"])] + ec(r, f"net{net}_vs_persistence_same_input", 3)
                            + ec(r, f"net{net}_vs_persistence_after_repair", 3) + ec(r, f"net{net}_vs_persistence_clean_oracle", 3))
            doc.sub(f"Net{net}")
            doc.table(f"stageB.persistence_net{net}", ["family", "window set", "policy", "cells", "vs same-input persistence", "CI L=3", "CI L=1",
                                                       "vs persistence after repair", "CI L=3", "CI L=1", "vs clean persistence (oracle)", "CI L=3", "CI L=1"],
                      rows, empty="no row")
        d = pe[(pe.window_set == "INJ")]
        n["persistence_INJ"] = {k: {r["policy"]: {f"net{nn}_vs_{w}": r.get(f"net{nn}_vs_persistence_{w}_est") for nn in (2, 3)
                                                  for w in ("same_input", "after_repair", "clean_oracle")} for r in d[d.family == k].to_dict("records")}
                                for k in order_fams(d.family)}
        doc.p("Same-input persistence = y(t-1) on the raw / corrupted window; after repair = y(t-1) on the policy's repaired window; clean = y(t-1) on the clean series "
              "(oracle). A ratio < 1 means the net has the lower MSE. Descriptive: no verdict depends on these rows (protocol section 7).")
    else:
        doc.p("`descriptive_forecast_persistence.csv` is not available.")
    doc.sec("Per attacked client")
    pc = fcast(ev, "forecast_per_client")
    if len(pc):
        for net in (2, 3):
            lk = {(r["family"], r["window_set"], r["policy"], int(r["attacked_client"])): r for r in pc.to_dict("records")}
            keys = sorted({(r["family"], r["window_set"], r["policy"]) for r in pc.to_dict("records")},
                          key=lambda k: (fam_sort_key(k[0]), WSETS.index(k[1]) if k[1] in WSETS else 9, POL_B.index(k[2]) if k[2] in POL_B else 99))
            rows = [[k[0], k[1], k[2]] + [f(lk[k + (c,)][f"mean_mse_net{net}"]) if k + (c,) in lk else "n/a" for c in CLIENTS]
                    + [f(lk[k + (c,)][f"ratio_vs_RAW_nofault_net{net}"], 3) if k + (c,) in lk else "n/a" for c in CLIENTS] for k in keys]
            doc.sub(f"Net{net}")
            doc.table(f"stageB.per_client_net{net}", ["family", "window set", "policy"] + [f"mean MSE, attacked c{c}" for c in CLIENTS]
                      + [f"vs RAW no-fault, attacked c{c}" for c in CLIENTS], rows, empty="no row")
    else:
        doc.p("`descriptive_forecast_per_client.csv` is not available.")
    doc.sec("Robustness index per policy (INJ windows, six primary families)")
    ri = fcast(ev, "robustness_index")
    if len(ri):
        rows = [[r["statistic"], f(r["n_cells"]), f(r["est"]), ci(r["lo_L3"], r["hi_L3"]), ci(r["lo_L1"], r["hi_L1"])] for r in ri.to_dict("records")]
        doc.table("stageB.ri", ["statistic", "cells", "estimate", "CI L=3", "CI L=1"], rows, empty="no RI row")
        n["robustness_index"] = {r["statistic"]: {c: r[c] for c in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")} for r in ri.to_dict("records")}
        doc.p("RI_p = geometric mean over the primary families of (mean Net2 INJ MSE of p / mean Net2 MSE of the RAW no-fault reference on the same cells); "
              "`RI_C31/RI_X` is a joint-draw ratio (protocol section 11.1). C3 and D2 rows in the test table above use the same statistic.")
    else:
        doc.p("`descriptive_robustness_index.csv` is not available.")
    doc.sec("Pipeline repair quality on the injected windows (input vs repaired window, EFFECTIVE rows)")
    pr = fcast(ev, "pipeline_repair")
    if len(pr):
        rows = [[r["family"], r["policy"], f(r["n_cells"]), f(r["n_eff"]), f(r["mae_input_on_eff_rows"]), f(r["mae_repaired_on_eff_rows"]), f(r["removal_fraction"]),
                 f(r["n_changed_on_eff"]), f(r["n_changed_not_eff"])] for r in sorted(pr.to_dict("records"), key=lambda r: (fam_sort_key(r["family"]),
                                                                                                                      POL_B.index(r["policy"]) if r["policy"] in POL_B else 99))]
        doc.table("stageB.pipeline_repair", ["family", "policy", "cells (n_eff > 0)", "effective rows", "MAE input", "MAE repaired", "removal fraction",
                                              "rows changed on effective rows", "rows changed outside effective rows"], rows, empty="no row")
    else:
        doc.p("`descriptive_pipeline_repair.csv` is not available.")
    return doc


# ================================================================================================= REPORT 3: ablations and failures
def stage_a_compare(doc: Doc, ev: Evidence, tid: str, pols: Sequence[str], fams: Sequence[str], nums: Dict[str, Any], key: str) -> None:
    d = ev.desc.get("repair", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_repair.csv` is not available in the statistics directory.")
        return
    d = d[d.channel == "target"]
    fams_ = [k for k in order_fams(d.key) if k in fams]
    pols_ = pols_present(d, pols)
    lk = {(r["key"], r["policy"]): r for r in d.to_dict("records")}
    rows, num = [], {}
    for k in fams_:
        for p in pols_:
            r = lk.get((k, p))
            if r is None:
                continue
            rows.append([fam_class(k), k, p, f(r["n_cells"]), f(r["n_on_corrupted"]), f(r["mae_after"]), f(r["rmse_after"]), f(r["removal_fraction"]),
                         f(r["mae_untouched_rows"]), f(r["n_changed_but_uncorrupted"]), f(r["n_recon"]), f(r["n_native_repaired"]), f(r["n_masked_after_cap"])])
            num.setdefault(k, {})[p] = {"mae_after": r["mae_after"], "removal_fraction": r["removal_fraction"],
                                        "n_changed_but_uncorrupted": r["n_changed_but_uncorrupted"]}
    nums[key] = num
    doc.table(tid, ["class", "family", "policy", "cells", "E rows", "MAE after", "RMSE after", "removal fraction", "MAE on untouched rows",
                    "changed but uncorrupted (rows)", "rows reconstructed", "rows native-repaired", "rows masked after cap"], rows, empty="no row")


def clean_compare(doc: Doc, ev: Evidence, tid: str, pols: Sequence[str], scope: str = "all_3x25", title: str = "") -> None:
    d = ev.desc.get("clean_series", pd.DataFrame())
    if not len(d):
        doc.p("`descriptive_clean_series.csv` is not available in the statistics directory.")
        return
    if title:
        doc.p(f"**{title}**")
    a = d[d.scope == scope]
    rows = []
    for p in pols_present(a, pols):
        r = a[a.policy == p].iloc[0]
        rows.append([p, f(r["n_windows"]), f(r["n_changed"]), f(r["rows_changed_per_1000"]), f(r["mae_vs_clean_all_rows"]), f(r.get("rows_changed_per_1000_minus_QUANT")),
                     f(r.get("mae_minus_QUANT")), f(r["n_recon"]), f(r["n_native_repaired"])])
    doc.table(tid, ["policy", "windows", "rows changed", "changed per 1000", "MAE vs clean (all rows)", "changed per 1000 - QUANT", "MAE - QUANT", "rows reconstructed",
                    "rows native-repaired"], rows, empty=f"no {scope} row")


def stage_b_compare(doc: Doc, ev: Evidence, tid: str, pols: Sequence[str], fams: Sequence[str], wset: str = "INJ", net: int = 2) -> None:
    fm = fcast(ev, "forecast_mse")
    if not len(fm):
        doc.p(f"Table `{tid}`: Stage B descriptive tables are not available (no COMPLETE Stage B run passed to Stage D).")
        doc.tables[tid] = ["family", "policy", "cells", f"Net{net} MSE ({wset})", "vs RAW no-fault", "CI L=3", "CI L=1"]
        return
    d = fm[(fm.window_set == wset) & (fm.net == net) & fm.family.isin(list(fams))]
    pols_ = pols_present(d, pols)
    lk = {(r["family"], r["policy"]): r for r in d.to_dict("records")}
    rows = []
    for k in order_fams(d.family):
        for p in pols_:
            r = lk.get((k, p))
            if r is not None:
                rows.append([k, p, f(r["n_cells"]), f(r["mse_est"])] + ec(r, "ratio_vs_RAW_nofault", 3))
    doc.table(tid, ["family", "policy", "cells", f"Net{net} MSE ({wset})", "vs RAW no-fault", "CI L=3", "CI L=1"], rows, empty="no row for these families / policies")


def build_ablation(ev: Evidence, draft: bool, nums: Dict[str, Any]) -> Doc:
    doc = Doc(FILES["ablation"], "Change 31 - Stage C ablations, safety boundary and failed runs", draft, [
        f"Stage D label: **{ev.label}**. **Everything in this report is EXPLORATORY (protocol section 6, Stage C), except the safety rows S, which are a predeclared "
        "characterisation (protocol section 7).** Ablation policies exist in Stage A only; Stage B contains RAW, CONS, QUANT, LVCR, H5T, C31, VREC (and ORACLE for "
        "primary families). Oracle baselines are marked `*`."])
    n: Dict[str, Any] = nums.setdefault("stage_c", {})
    doc.sec("Sources and completeness")
    sources_block(doc, ev, ("stats", "stage_a", "stage_b"))
    n["completeness"] = completeness_block(doc, ev, "ABD")
    prim, mixed = PRIMARY, MIXED
    doc.sec("EXPLORATORY - Quantile-only vs LVC-only vs C31")
    doc.sub("Stage A (repair; EFFECTIVE rows)")
    stage_a_compare(doc, ev, "stageC.component_A", ("QUANT", "LVCR", "C31"), prim + SECONDARY + mixed, n, "component_repair")
    doc.sub(f"Stage A clean series (full {N_CL} x {N_CLEAN_W} windows)")
    clean_compare(doc, ev, "stageC.component_clean", ("QUANT", "LVCR", "C31"))
    doc.sub("Stage B (Net2, INJ windows; ratio to the RAW no-fault run)")
    stage_b_compare(doc, ev, "stageC.component_B", ("QUANT", "LVCR", "C31"), prim + mixed)
    doc.sec("EXPLORATORY - Native repair vs reconstruction on the same LVC mask (LVC_NATIVE vs LVCR)")
    stage_a_compare(doc, ev, "stageC.native_vs_recon", ("LVC_NATIVE", "LVCR"), prim + SECONDARY + mixed, n, "native_vs_recon")
    clean_compare(doc, ev, "stageC.native_vs_recon_clean", ("LVC_NATIVE", "LVCR"))
    doc.sec("EXPLORATORY - Common vs distinct operators on the union mask (H5T vs C31 vs UNION_RECON)")
    stage_a_compare(doc, ev, "stageC.operators", ("H5T", "C31", "UNION_RECON"), prim + SECONDARY + mixed, n, "operators")
    clean_compare(doc, ev, "stageC.operators_clean", ("H5T", "C31", "UNION_RECON"))
    doc.sub("Stage B (Net2, INJ; ratio to the RAW no-fault run; H5T and C31 only)")
    stage_b_compare(doc, ev, "stageC.operators_B", ("H5T", "C31"), prim + mixed)
    doc.sec("EXPLORATORY - Cap (C31 vs C31_NOCAP vs C31_CAPALL)")
    stage_a_compare(doc, ev, "stageC.cap", ("C31", "C31_NOCAP", "C31_CAPALL"), prim + SECONDARY + mixed, n, "cap")
    clean_compare(doc, ev, "stageC.cap_clean", ("C31", "C31_NOCAP", "C31_CAPALL"))
    doc.sec("EXPLORATORY - Conflict policy (C31 = V1, V2, V3)")
    stage_a_compare(doc, ev, "stageC.conflict", ("C31", "C31_V1", "C31_V2", "C31_V3"), prim + SECONDARY + mixed, n, "conflict")
    doc.sub("Overlap rows and the operator applied")
    overlap_table(doc, ev, "stageC.conflict_overlap", ("C31", "C31_V1", "C31_V2", "C31_V3", "UNION_RECON", "H5T"))
    clean_compare(doc, ev, "stageC.conflict_clean", ("C31", "C31_V1", "C31_V2", "C31_V3"))
    doc.sec("Safety boundary S - voltage-channel controls (predeclared characterisation, not exploratory)")
    tests_tables(doc, ev, "stageC.S", ("S", "S_B"))
    vc = ev.desc.get("voltage_controls_stage_a", pd.DataFrame())
    if len(vc):
        pols_ = pols_present(vc, POL_A_ALL)
        lk = {(r["key"], r["policy"]): r for r in vc.to_dict("records")}
        for key, label in (("level_mae_on_vcorrupted_rows", "level MAE vs clean on V-corrupted rows [levels], all policies"),
                           ("level_mae_all_valid_rows", "level MAE vs clean on all valid rows [levels], all policies"),
                           ("n_changed_target_rows", "level rows changed (summed over cells), all policies")):
            rows = []
            for k in order_fams(vc.key):
                base = next((lk[(k, p)] for p in pols_ if (k, p) in lk), None)
                if base is None:
                    continue
                rows.append([k, f(base["n_cells"]), f(base["n_v_corrupted_rows"])] + [f(lk[(k, p)][key]) if (k, p) in lk else "n/a" for p in pols_])
            doc.sub(label)
            doc.table(f"stageC.volt_{key}", ["control", "cells", f"V-corrupted rows (>= {SEQ})"] + [pl(p) for p in pols_], rows, empty="no voltage control")
        rows, num = [], {}
        for k in order_fams(vc.key):
            for p in ("VREC", "QUANT", "C31"):
                r = lk.get((k, p))
                if r is not None:
                    rows.append([k, p, f(r["level_mae_on_vcorrupted_rows"]), f(r.get("mae_vcorrupt_minus_C31")), f(r.get("mae_vcorrupt_minus_QUANT")),
                                 f(r.get("mae_vcorrupt_minus_VREC"))])
                    num.setdefault(k, {})[p] = {"level_mae_on_vcorrupted_rows": r["level_mae_on_vcorrupted_rows"]}
        n["voltage_policy_comparison"] = num
        doc.sub("VREC vs C31 vs QUANT on the voltage controls (including the voltage spikes volt_5000, volt_10000)")
        doc.table("stageC.volt_vrec_vs_c31", ["control", "policy", "level MAE on V-corrupted rows", "minus C31", "minus QUANT", "minus VREC"], rows,
                  empty="no row")
    else:
        doc.p("`descriptive_voltage_controls_stage_a.csv` is not available in the statistics directory.")
    doc.sub("Stage B: volt_step_1150 (secondary; Net2 and Net3, INJ windows)")
    for net in (2, 3):
        stage_b_compare(doc, ev, f"stageC.volt_step_B_net{net}", CORE, ("volt_step_1150",), "INJ", net)
    pw = fcast(ev, "forecast_pairwise")
    if len(pw):
        d = pw[(pw.family == "volt_step_1150") & (pw.window_set == "INJ")]
        rows = [[f(r["net"]), r["denominator"], f(r["n_cells"])] + ec(r, "ratio", 4) for r in d.to_dict("records")]
        doc.table("stageC.volt_step_pairwise", ["net", "X", "cells", "C31 / X", "CI L=3", "CI L=1"], rows, empty="no volt_step_1150 pairwise row")
    doc.sec("EXPLORATORY - Mixed families")
    stage_a_compare(doc, ev, "stageC.mixed_A", POL_A_ALL, mixed, n, "mixed_repair")
    doc.sub("Stage B (mixed_step_spike; Net2, INJ windows)")
    stage_b_compare(doc, ev, "stageC.mixed_B", CORE, ("mixed_step_spike",))
    doc.sec("EXPLORATORY - Client-2 knee windows and clean-data damage")
    doc.sub("Knee and non-knee scopes, all policies")
    clean_compare(doc, ev, "stageC.knee_c2_knee", POL_A_ALL, "c2_knee_w21_25", "Client 2, knee windows (clean series; scope c2_knee_w21_25)")
    clean_compare(doc, ev, "stageC.knee_c2_non_knee", POL_A_ALL, "c2_non_knee_w1_20", "Client 2, non-knee windows (clean series; scope c2_non_knee_w1_20)")
    doc.sub("Client 2 knee windows, rows changed per window, all policies")
    knee_table(doc, ev, "stageC", POL_A_ALL)
    doc.sub("Clean-data damage on the full clean series, all policies")
    clean_compare(doc, ev, "stageC.clean_all", POL_A_ALL)
    doc.sec("Failed, incomplete and not-run work")
    doc.sub("Stage B runs not COMPLETE")
    failed_runs_table(doc, ev, "stageC")
    c = stage_b_counts(ev)
    n["run_counts"] = c
    exp = expected_runs()
    sm = run_status_map(ev)
    by: Dict[str, int] = {}
    for k in exp:
        if k not in sm:
            by[k[0]] = by.get(k[0], 0) + 1
    rows = [[sc, f(v)] for sc, v in by.items()]
    doc.sub("Expected runs without a status file (not run), by scenario")
    doc.table("stageC.not_run_by_scenario", ["scenario", "runs not run"], rows, empty="every expected run has a status file")
    doc.sub("Stage A")
    doc.bullets([f"`missing_scenarios.json`: {ev.missing_scenarios}.",
                 f"`status_all.json`: assemble.missing = {ev.status_all.get('assemble', {}).get('missing')}; scenarios run = "
                 f"{ev.status_all.get('scenarios', {}).get('n_run')}, skipped = {ev.status_all.get('scenarios', {}).get('n_skipped')}."] if ev.status_all else
                [f"`missing_scenarios.json`: {ev.missing_scenarios}."])
    doc.sub("Stage D test rows with status INCOMPLETE")
    inc = ev.tests[ev.tests.status == "INCOMPLETE"] if len(ev.tests) else ev.tests
    rows = [[r["test_id"], r["group"], "" if isnull(r["status_reason"]) else r["status_reason"], f(r["n_missing"]),
             "" if isnull(r["missing_detail"]) else str(r["missing_detail"])[:200]] for r in inc.to_dict("records")]
    doc.table("stageC.incomplete_tests", ["test", "group", "reason", "missing cells", "missing detail (first 200 chars)"], rows, empty="no INCOMPLETE test row")
    n["incomplete_tests"] = [r[0] for r in rows]
    return doc


# ================================================================================================= REPORT 4: statistical analysis
def protocol_quotes(text: str) -> Dict[str, str]:
    """Verbatim blocks of the protocol: Stage D paragraph of section 6, section 7, and 11.1-11.6."""
    lines = text.splitlines()
    out: Dict[str, str] = {}

    def grab(start: Callable[[str], bool], stop: Callable[[str], bool], include_start: bool = True) -> str:
        for i, ln in enumerate(lines):
            if start(ln):
                j = i + 1
                while j < len(lines) and not stop(lines[j]):
                    j += 1
                return "\n".join(lines[i:j]).rstrip()
        return ""

    out["6 Stage D"] = grab(lambda s: s.startswith("**Stage D"), lambda s: not s.strip())
    out["7"] = grab(lambda s: s.startswith("## 7."), lambda s: s.startswith("## 8."))
    for k in ("11.1", "11.2", "11.3", "11.4", "11.5", "11.6"):
        out[k] = grab(lambda s, k=k: s.startswith(k + " "), lambda s: bool(re.match(r"^(11\.\d |## )", s)) or s.startswith("## Version"))
    return {k: v for k, v in out.items() if v}


def design_diagnostics() -> List[List[str]]:
    """Distinct seeds / window positions per bootstrap replicate under the pre-registered plan (a pure function of ``stage_d.make_plan``)."""
    d = sd.Design(mode="dev")
    rows = []
    for label, wins in (("INJ windows (A1, A2, B1, B2, S, RI)", d.inj), ("OOS windows 2-25 (C1, D1)", d.oos)):
        for L in sd.BLOCKS:
            S, C, W = len(d.seeds), len(d.clients), len(wins)
            plan = sd.make_plan(S, [W] * C, L, sd.N_BOOT)
            ns = (np.diff(np.sort(plan.seed_idx, axis=1), axis=1) != 0).sum(axis=1) + 1
            per_client = [(np.diff(np.sort(plan.win_idx[c], axis=1), axis=1) != 0).sum(axis=1) + 1 for c in range(C)]
            cells = sum(ns * per_client[c] for c in range(C))
            full = float(np.mean(np.all([pc == W for pc in per_client], axis=0)))
            rows.append([label, f(L), f(S), f(C), f(W), f(float(ns.mean()), 4), f(float(np.mean([pc.mean() for pc in per_client])), 4),
                         f(int(min(pc.min() for pc in per_client))), f(float(np.mean(cells)), 4), f(int(cells.min())), f(int(S * C * W)), f(full, 3)])
    return rows


def build_stats(ev: Evidence, draft: bool, nums: Dict[str, Any]) -> Doc:
    doc = Doc(FILES["stats"], "Change 31 - Stage D statistical analysis", draft, [
        f"Stage D label: **{ev.label}**. Specification as implemented in `olena31/stage_d.py` (hash-frozen), the pre-registered protocol text it quotes, every test row, "
        "the verdict path, fragility, near-degeneracy diagnostics, the multiplicity treatment and the INCOMPLETE tests."])
    n: Dict[str, Any] = nums.setdefault("stage_d", {})
    t, v = ev.tests, ev.verdict
    doc.sec("Sources and completeness")
    sources_block(doc, ev, ("stats", "stage_a", "stage_b", "protocol"))
    n["completeness"] = completeness_block(doc, ev, "ABD")
    if v.get("inputs"):
        doc.p("`verdict.json` inputs: " + "; ".join(f"{k} = {x}" for k, x in v["inputs"].items()) + ".")
    quotes = protocol_quotes(ev.protocol_text) if ev.protocol_text else {}
    doc.sec("Estimator and bootstrap specification as implemented")
    doc.p("Constants read from `stage_d.py`:")
    doc.table("stats.constants", ["constant", "value"],
              [["RNG_SEED (fresh `numpy.random.default_rng` per test)", f(sd.RNG_SEED)], ["N_BOOT", f(sd.N_BOOT)], ["block lengths", ", ".join(f(b) for b in sd.BLOCKS)],
               ["ALPHA (percentile interval)", f(sd.ALPHA)], ["SEQ (warm-up rows excluded)", f(sd.SEQ)], ["rows per window used", f(sd.ROWS_PER_WINDOW)],
               ["clients", ", ".join(f(c) for c in sd.CONFIRM_CLIENTS)], ["injected windows", ", ".join(f(w) for w in sd.CONFIRM_WINDOWS)],
               ["seeds", ", ".join(f(s) for s in sd.CONFIRM_SEEDS)], ["OOS windows", f"{min(sd.OOS_WINDOWS)}..{max(sd.OOS_WINDOWS)}"],
               ["primary families", ", ".join(sd.PRIMARY)], ["mandatory groups", ", ".join(sd.MANDATORY)], ["recall threshold (detection rule)", f(sd.RECALL_MIN)]])
    doc.p("Pass criteria per group (`stage_d.CRIT`):")
    doc.table("stats.criteria", ["group", "criterion (`stage_d.CRIT`)"], [[g, c.text] for g, c in sd.CRIT.items()])
    doc.p("Rule common to the interval tests (docstring below, protocol 11.3): the interval criterion must hold under L = 3 and under L = 1, together with the estimate criterion "
          "where the text states one. C2 and the detection rows are deterministic and carry their own criterion text in the test rows.")
    doc.p("The descriptive tables (`descriptive_*.csv`) are written by the same module with the same bootstrap plan (L = 3 and L = 1) and carry no verdict.")
    doc.p("`stage_d.py` module docstring (verbatim):")
    doc.quote((sd.__doc__ or "").strip())
    for key, title in (("6 Stage D", "Protocol section 6, Stage D (verbatim)"), ("11.1", "Protocol 11.1 Estimators (verbatim)"), ("11.2", "Protocol 11.2 Missing data (verbatim)"),
                       ("11.3", "Protocol 11.3 Block length (verbatim)"), ("11.4", "Protocol 11.4 Freeze enforcement (verbatim)"),
                       ("11.5", "Protocol 11.5 Disclosures (verbatim)"), ("11.6", "Protocol 11.6 Implementation resolutions (verbatim)"), ("7", "Protocol section 7 Predeclared decision rules (verbatim)")):
        doc.sub(title)
        if key in quotes:
            doc.quote(quotes[key])
        else:
            doc.p(f"(protocol file `{rel(ev.protocol_path) if ev.protocol_path else 'n/a'}` not found or section {key} not matched)")
    doc.sec("Every hypothesis test row")
    cols = ["test", "group", "role", "family", "comparator", "est", "95% CI L=3", "95% CI L=1", "criterion", "pass L3", "pass L1", "pass both", "status", "reason"]
    rows = [[r["test_id"], r["group"], r["role"], "" if isnull(r["family"]) else r["family"], "" if isnull(r["comparator"]) else r["comparator"], f(r["est"]),
             ci(r["lo_L3"], r["hi_L3"]), ci(r["lo_L1"], r["hi_L1"]), r["criterion"], tf(r["pass_L3"]), tf(r["pass_L1"]), tf(r["pass_both"]), r["status"],
             "" if isnull(r["status_reason"]) else r["status_reason"]] for r in t.to_dict("records")]
    doc.table("stats.all_tests", cols, rows, empty="`hypothesis_tests.csv` missing")
    doc.sub("Cells, rows and bootstrap validity")
    rows = [[r["test_id"], f(r["n_cells_expected"]), f(r["n_cells_used"]), f(r["n_cells_excluded_zero_eff"]), f(r["n_zero_eff_cells_kept"]), f(r["n_missing"]),
             f(r["n_rows"]), f(r["n_boot"]), f(r["nboot_valid_L3"]), f(r["nboot_valid_L1"]), f(r["rng_seed"])] for r in t.to_dict("records")]
    doc.table("stats.cells", ["test", "cells expected", "cells used", "excluded (0 effective rows)", "0-effective cells kept", "missing", "rows", "n boot",
                              "valid draws L=3", "valid draws L=1", "rng seed"], rows, empty="no test row")
    doc.sec("Verdict path from `verdict.json`")
    if v:
        doc.table("stats.verdict_groups", ["group", "status", "test rows (PASS / FAIL / INCOMPLETE / REPORTED / other)"],
                  [[g, v.get("groups", {}).get(g, "n/a"),
                    " / ".join(f(int(((t.group == g) & (t.status == s)).sum())) for s in ("PASS", "FAIL", "INCOMPLETE", "REPORTED"))
                    + f" / {f(int(((t.group == g) & ~t.status.isin(['PASS', 'FAIL', 'INCOMPLETE', 'REPORTED'])).sum()))}"] for g in sd.GROUPS], empty="no group")
        doc.bullets([f"Mandatory components: {v.get('mandatory')}.", f"Hypotheses: {v.get('hypotheses')}.",
                     f"Overall (`overall`): **{v.get('overall')}**; `overall_if_confirmatory`: {v.get('overall_if_confirmatory')}; `overall_label`: {v.get('overall_label')}.",
                     f"FRAGILE: {v.get('fragile')}; fragile mandatory tests: {v.get('fragile_mandatory_tests')}; LOCO-reversed non-mandatory tests: "
                     f"{v.get('loco_reversed_nonmandatory_tests')}.",
                     f"Failed components: {v.get('failed_components')}."])
        doc.table("stats.separate_verdicts", ["separate verdict", "value"], [[k, x] for k, x in v.get("separate_verdicts", {}).items()])
        doc.p("Stage D sentence (verbatim `verdict.json`):")
        doc.quote(str(v.get("sentence", "")))
        doc.p("Rules recorded in `verdict.json`: " + "; ".join(f"{k}: {x}" for k, x in v.get("rules", {}).items()) + ".")
    else:
        doc.p("`verdict.json` is not available.")
    doc.sec("FRAGILE / leave-one-client-out results")
    if len(t):
        rows = []
        for r in t.to_dict("records"):
            if r["group"] in ("S_B",) and isnull(r["loco_drop_c1"]):
                continue
            rows.append([r["test_id"], "yes" if r["group"] in sd.MANDATORY else "no", f(r["est"]), tf(r["pass_est_point"]), f(r["loco_drop_c1"]), f(r["loco_drop_c2"]),
                         f(r["loco_drop_c3"]), f(r["client_c1"]), f(r["client_c2"]), f(r["client_c3"]), tf(r["loco_reversed"])])
        doc.table("stats.loco", ["test", "mandatory", "est", "point criterion met", "LOCO drop c1", "LOCO drop c2", "LOCO drop c3", "client c1", "client c2", "client c3",
                                 "LOCO reversed"], rows, empty="no test row")
        rev = [r["test_id"] for r in t.to_dict("records") if r["loco_reversed"] is True]
        doc.p(f"Tests with `loco_reversed` = T: {len(rev)}" + (": " + ", ".join(rev) + "." if rev else "."))
    doc.sec("Effective units, replicates and near-degeneracy diagnostics")
    doc.p(f"Experimental units are the (client, window) cells: per family {N_CL} clients x {N_INJ} windows (INJ) or {N_CL} clients x {N_OOS} windows (OOS); seeds "
          "are training replicates, never extra units (protocol section 6).")
    try:
        rows = design_diagnostics()
    except Exception as e:  # noqa: BLE001 - diagnostics must not stop the report
        rows = []
        doc.p(f"(design diagnostic failed: {type(e).__name__}: {e})")
    doc.table("stats.design_degeneracy", ["design", "block L", "seeds", "clients", "window positions per client", "mean distinct seeds per replicate",
                                          "mean distinct window positions per client per replicate", "min distinct window positions (any client)",
                                          "mean distinct (seed, client, window) cells per replicate", "min distinct cells per replicate", "cells in the design",
                                          "share of replicates in which every client draws all its window positions"], rows, empty="diagnostic not computed")
    doc.p("Computed from `stage_d.make_plan` with the pre-registered rng seed and draw count (the same plan every interval test uses), independent of the data.")
    if len(t):
        bt = t[(t.n_boot.map(lambda x: not isnull(x) and x > 0))]
        short = [r["test_id"] for r in bt.to_dict("records") if (not isnull(r["nboot_valid_L3"]) and r["nboot_valid_L3"] < r["n_boot"])
                 or (not isnull(r["nboot_valid_L1"]) and r["nboot_valid_L1"] < r["n_boot"])]
        zero_w = [r["test_id"] for r in bt.to_dict("records") if (not isnull(r["lo_L3"]) and r["lo_L3"] == r["hi_L3"]) or (not isnull(r["lo_L1"]) and r["lo_L1"] == r["hi_L1"])]
        det = t[t.n_boot.map(lambda x: isnull(x) or x == 0)]
        doc.bullets([f"Bootstrap tests with fewer valid draws than `n_boot` under L=3 or L=1: {len(short)}" + (": " + ", ".join(short) if short else "") + ".",
                     f"Bootstrap tests with a zero-width interval under L=3 or L=1: {len(zero_w)}" + (": " + ", ".join(zero_w) if zero_w else "") + ".",
                     f"Deterministic rows (n_boot = 0 or not applicable; no bootstrap): {len(det)}" + (": " + ", ".join(det.test_id) if len(det) else "") + "."])
        n["degeneracy"] = {"fewer_valid_draws": short, "zero_width_ci": zero_w, "deterministic": list(det.test_id)}
    doc.sec("Multiplicity treatment (intersection-union)")
    if "6 Stage D" in quotes:
        doc.p("Protocol section 6, Stage D, last sentences (verbatim): " + " ".join(s for s in re.split(r"(?<=\.)\s+", quotes["6 Stage D"]) if "union" in s.lower() or "multiplicity" in s.lower()))
    rows = []
    for h, comps in sd.HYPOTHESES.items():
        rows.append([h, ", ".join(comps), v.get("hypotheses", {}).get(h, "n/a"), "; ".join(f"{c} = {v.get('groups', {}).get(c, 'n/a')}" for c in comps),
                     f(int(t.group.isin(list(comps)).sum())) if len(t) else "0"])
    doc.table("stats.multiplicity", ["hypothesis", "components (all must pass)", "status", "component statuses", "test rows"], rows, empty="no hypothesis")
    doc.sec("INCOMPLETE tests")
    inc = t[t.status == "INCOMPLETE"] if len(t) else t
    rows = [[r["test_id"], r["group"], "" if isnull(r["status_reason"]) else r["status_reason"], f(r["n_missing"]), "" if isnull(r["missing_detail"]) else r["missing_detail"]]
            for r in inc.to_dict("records")]
    doc.table("stats.incomplete", ["test", "group", "reason", "missing cells", "missing detail"], rows, empty="no INCOMPLETE test row")
    n["incomplete_tests"] = [r[0] for r in rows]
    no_rows = [g for g in sd.GROUPS if v.get("groups", {}).get(g) == "INCOMPLETE" and (not len(t) or int((t.group == g).sum()) == 0)]
    doc.p("Groups with `verdict.json` status INCOMPLETE and no test row at all in `hypothesis_tests.csv` (Stage D derives INCOMPLETE from the absence of rows): "
          + (", ".join(no_rows) if no_rows else "none") + ".")
    n["groups_incomplete_without_rows"] = no_rows
    mand_inc = [g for g in sd.MANDATORY if v.get("mandatory", {}).get(g) == "INCOMPLETE"]
    doc.p(f"Mandatory groups with status INCOMPLETE: {', '.join(mand_inc) if mand_inc else 'none'}. (Protocol 11.2: any INCOMPLETE of A1, B1, C1, C2 makes the overall status INCOMPLETE.)")
    return doc


# ================================================================================================= orchestration
def build(stats_dir: Optional[Path], stage_a_dir: Optional[Path], collected_dir: Optional[Path], out_dir: Path, draft: bool = False,
          registry: Optional[Path] = None, protocol: Optional[Path] = None) -> Dict[str, Any]:
    ev = load_evidence(stats_dir, stage_a_dir, collected_dir, registry, protocol)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nums: Dict[str, Any] = {"meta": {"builder": BUILDER, "draft": bool(draft), "label": ev.label, "stats_dir": rel(stats_dir) if stats_dir else None,
                                     "stage_a_dir": rel(stage_a_dir) if stage_a_dir else None, "collected_dir": rel(collected_dir) if collected_dir else None,
                                     "sources": ev.sources, "inputs_not_found": [a["path"] for a in ev.absent]}}
    docs = {"repair": build_repair(ev, draft, nums), "forecast": build_forecast(ev, draft, nums), "ablation": build_ablation(ev, draft, nums),
            "stats": build_stats(ev, draft, nums)}
    nums["verdict"] = verdict_subset(ev)
    nums["tests"] = test_dict(ev)
    nums["headline_tests"] = headline(ev)
    for k, d in docs.items():
        (out / FILES[k]).write_text(d.text())
    (out / "report_numbers.json").write_text(json.dumps(jclean(nums), indent=1, sort_keys=False) + "\n")
    return {"out_dir": str(out), "files": {k: str(out / FILES[k]) for k in docs}, "tables": {k: d.tables for k, d in docs.items()},
            "sections": {k: d.sections for k, d in docs.items()}, "numbers": nums}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Change 31 report builder (deterministic; every number from the CSV/JSON evidence)")
    ap.add_argument("--stats-dir", required=True, help="Stage D output directory (hypothesis_tests.csv, verdict.json, descriptive_*.csv)")
    ap.add_argument("--stage-a-dir", required=True, help="Stage A output directory (repair_perwindow.csv, detection_perwindow.csv, clean_series_*.csv)")
    ap.add_argument("--collected-dir", required=True, help="stage_b_collect output directory (runs.csv, collect_info.json; may be partial)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--draft", action="store_true", help="start every file with a DRAFT banner")
    ap.add_argument("--registry", default=None, help="confirm31_freeze.json (default: <stage-a-dir>/../protocols/confirm31_freeze.json if present)")
    ap.add_argument("--protocol", default=None, help="CHANGE31_PROTOCOL.md (default: the repository copy)")
    a = ap.parse_args(argv)
    r = build(Path(a.stats_dir), Path(a.stage_a_dir), Path(a.collected_dir), Path(a.out_dir), a.draft,
              Path(a.registry) if a.registry else None, Path(a.protocol) if a.protocol else None)
    print(json.dumps({"out_dir": r["out_dir"], "files": r["files"], "n_tables": {k: len(v) for k, v in r["tables"].items()}}, indent=1))


if __name__ == "__main__":
    main()
