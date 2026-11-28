"""Change 31 / figures F01-F12 (PNG + SVG), the exact plotted numbers (``figure_data/<fig>.csv``) and ``figure_index.json``.

Inputs (all read-only; nothing under ``stage_a``, ``protocols``, ``overlays_confirm31`` or ``stage_b`` is ever written):

  --stage-a-dir    ``stage_a/`` (pointwise ``*.npz`` signals and detector outputs; ``../protocols/candidate_freeze.json`` gives the LOSO calibration)
  --stats-dir      Stage D output dir: ``hypothesis_tests.csv``, ``descriptive_repair*.csv``, ``descriptive_clean_series.csv``,
                   ``descriptive_voltage_controls_stage_a.csv`` and, once Stage B is final, ``descriptive_forecast_{mse,pairwise,persistence,
                   per_client}.csv`` + ``descriptive_robustness_index.csv`` + ``verdict.json``
  --collected-dir  ``stage_b/_collected`` (``windows.parquet|csv`` of ``stage_b_collect``).  Used ONLY when ``--stats-dir`` has no final
                   forecast tables: then the Stage D descriptive estimators are applied in DEV mode (same code, partial cells) and every figure
                   that depends on Stage B is marked DRAFT.
  --out-root       C31 root: figures -> ``figures/``, numbers -> ``figure_data/``, index -> ``figure_index.json``
  --only           comma separated figure ids (``F01,F06``); the other entries of an existing ``figure_index.json`` are kept
  --refresh-draft-collect
                   (re)collect the PARTIAL Stage B runs of ``--stage-b-dir`` into ``<out-root>/figures/_scratch_collect/stage_b_view/_collected``
                   (read-only on ``stage_b``: it is exposed through temporary symlinks, because ``stage_b_collect`` writes ``_collected`` next to its
                   input) and use that as ``--collected-dir``.  Single-threaded.

    PYTHONPATH=src python -m agv_fl_security.olena31.figs31 [--only F05,F06]

Stage A figures (F01-F05, F10, F12) do not depend on Stage B.  F06, F07, F08 (panel b), F09 (panel c) and F11 depend on Stage B and are DRAFT
unless the stats dir carries a CONFIRM31 Stage D whose Stage B runs are all COMPLETE / FAILED (see ``stage_b_status``).

Design (dataviz skill): light surface, categorical hues in a fixed order validated with ``validate_palette.js`` (blue, orange, aqua, yellow,
magenta, green: all adjacent pairs pass; the three light-contrast WARN slots are covered by direct labels, per-policy marker shapes and the
CSV table view), RAW and the oracle baselines in neutral inks, thin marks, hairline solid grid, text in ink tokens only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "research_artifacts" / "olena-new-benchmark"
C31 = BENCH / "change31-quantile-lvc"

# ------------------------------------------------------------------------------------------------ constants
PRIMARY = ("spike_a3", "spike_a8", "dropout_0", "step_p5", "offset_p2", "drift_p4")
ABRUPT = ("spike_a3", "spike_a8", "dropout_0")
PERSISTENT = ("step_p5", "offset_p2", "drift_p4")
SECONDARY = ("noise_sd1", "noise_sd2", "osc_a2p20", "replay_l2w", "stuck_60", "stuck_300", "missing_30", "missing_120", "mixed_step_spike",
             "mixed_drift_dropout")
VOLT_PERSISTENT = ("volt_step_1150", "volt_offset_460", "volt_drift_920")
VOLT_SPIKE = ("volt_5000", "volt_10000")
POL_B = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE")
POL_DEPLOY = ("RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC")
CONFIRM_CLIENTS = (1, 2, 3)
STAGE_B_TOTAL_JOBS = 582                 # protocol section 6: 6x3x8x3 + 8x3 + 2x3x7x3
PREF_CLIENT, PREF_WINDOW = 1, 9
ZOOM_BEFORE, ZOOM_AFTER = 25, 50
RULE_TEXT = ("Selection rule (fixed in code, not result dependent): client 1, window 9 of the CONFIRM31 registry; if that cell has no effective "
             "(corrupted) rows, the first (client, window) cell in ascending client / window order that has effective rows.")

# ------------------------------------------------------------------------------------------------ style tokens (light surface)
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

# policy -> (colour, marker, hollow, long name)
PSTYLE: Dict[str, Tuple[str, str, bool, str]] = {
    "RAW": (MUTED, "X", False, "RAW (no repair)"),
    "CONS": (GREEN, "P", False, "CONS (Olena native)"),
    "QUANT": (ORANGE, "s", False, "QUANT (Quantile -> native)"),
    "LVCR": (AQUA, "^", False, "LVCR (LVC -> reconstruction)"),
    "H5T": (YELLOW, "D", False, "H5T (Quantile OR LVC -> native)"),
    "C31": (BLUE, "o", False, "C31 (candidate)"),
    "VREC": (MAGENTA, "v", False, "VREC (ungated voltage)"),
    "ORACLE": (INK, "d", True, "ORACLE* (truth mask, native)"),
    "ORACLE_RECON": (INK2, "h", True, "ORACLE_RECON* (truth mask, recon)"),
    "ORACLE_CAP": (INK2, "p", True, "ORACLE_CAP* (truth mask, cap)"),
    "LVC_NATIVE": (AQUA, "<", True, "LVC_NATIVE (LVC -> native)"),
    "UNION_RECON": (MAGENTA, ">", True, "UNION_RECON (Q OR LVC -> recon)"),
    "C31_V2": (INK2, "s", True, "C31_V2 (Quantile precedence)"),
    "C31_V3": (INK2, "^", True, "C31_V3 (parallel, raw anchors)"),
    "C31_NOCAP": (INK2, "D", True, "C31_NOCAP (no cap on N)"),
    "C31_CAPALL": (INK2, "v", True, "C31_CAPALL (cap on N and M_R)"),
    "C31_V1": (BLUE, "o", False, "C31_V1"),
}
CLIENT_MARK = {1: "o", 2: "s", 3: "^"}
TRACK_COL = {"EFFECTIVE": INK2, "M_Q": ORANGE, "M_R": AQUA, "N": BLUE}


def style_policy(p: str) -> Tuple[str, str, bool, str]:
    return PSTYLE.get(p, (INK2, "o", True, p))


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.edgecolor": SURF,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.linestyle": "-", "axes.axisbelow": True, "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "svg.fonttype": "path", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.dpi": 100, "savefig.dpi": 150, "axes.unicode_minus": True,
    })


# ------------------------------------------------------------------------------------------------ small utilities
@dataclass
class Fig:
    id: str
    stem: str
    title: str
    caption: str
    protocol: List[str]
    sources: List[Path]
    data: pd.DataFrame
    fig: Any
    selection_rule: str = ""
    draft: bool = False
    draft_reason: str = ""
    notes: str = ""


@dataclass
class Ctx:
    stage_a: Path
    stats: Path
    collected: Path
    out_root: Path
    _cache: Dict[str, Any] = field(default_factory=dict)

    def csv(self, name: str, where: str = "stats") -> pd.DataFrame:
        base = self.stats if where == "stats" else self.stage_a
        p = base / name
        if not p.exists():
            raise FileNotFoundError(str(p))
        return pd.read_csv(p)

    def src(self, name: str, where: str = "stats") -> Path:
        return (self.stats if where == "stats" else self.stage_a) / name


def rel(p: Path, root: Path) -> str:
    """Path relative to the C31 root; files of the repository outside it (docs) are written ``repo:<path relative to the repo>``."""
    try:
        return str(Path(p).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        try:
            return "repo:" + str(Path(p).resolve().relative_to(REPO.resolve()))
        except ValueError:
            return str(p)


def runs_of(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous True runs as (start, length)."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return [(int(s), int(e - s)) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def fnum(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def log_ticks(ax: Any, lo: float, hi: float) -> None:
    cand = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500]
    t = [c for c in cand if lo * 0.999 <= c <= hi * 1.001]
    if len(t) > 8:
        t = [c for c in t if c in (0.001, 0.01, 0.1, 1, 10, 100) or len(t) <= 8]
    ax.set_xticks(t)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def log_ticks_y(ax: Any, lo: float, hi: float) -> None:
    cand = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 1, 1.5, 2, 3, 5, 10, 20, 50, 100]
    t = [c for c in cand if lo * 0.999 <= c <= hi * 1.001]
    ax.set_yticks(t)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def hair_grid(ax: Any, axis: str = "x") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def frame(fig: Any, title: str, subtitle: str, handles: Optional[Sequence[Any]] = None, ncol: int = 6, footer: str = "", draft_reason: str = "",
          legend_rows: int = 1) -> Tuple[float, float]:
    """Header (title, subtitle, legend row), footer and DRAFT stamp; returns (top, bottom) fractions for ``subplots_adjust``."""
    W, H = fig.get_size_inches()
    fig.text(0.012, 1 - 0.28 / H, title, fontsize=12, fontweight="bold", color=INK, va="center", ha="left")
    fig.text(0.012, 1 - 0.56 / H, subtitle, fontsize=8.5, color=INK2, va="center", ha="left")
    hdr = 0.85
    if handles:
        fig.legend(handles=list(handles), loc="upper left", bbox_to_anchor=(0.005, 1 - 0.70 / H), ncol=ncol, fontsize=8, frameon=False,
                   handlelength=1.8, columnspacing=1.4, handletextpad=0.5)
        hdr += 0.22 * legend_rows + 0.1
    foot = 0.50
    if footer:
        fig.text(0.012, 0.18 / H, footer, fontsize=7, color=MUTED, va="center", ha="left")
    if draft_reason:
        fig.text(0.012, 0.40 / H, "DRAFT: " + draft_reason, fontsize=7, color=INK2, va="center", ha="left")
        foot = 0.72
        fig.text(0.988, 1 - 0.28 / H, "DRAFT", fontsize=13, fontweight="bold", color=INK2, va="center", ha="right",
                 bbox=dict(boxstyle="round,pad=0.25", fc=SURF, ec=INK2, lw=1.0))
        fig.text(0.5, 0.5, "DRAFT - partial Stage B", fontsize=46, color=INK, alpha=0.06, ha="center", va="center", rotation=22, zorder=0)
    return 1 - hdr / H, foot / H + 0.02


def place_labels(ax: Any, xs: Sequence[float], ys: Sequence[float], labels: Sequence[str], colors: Optional[Sequence[str]] = None, dx: float = 7,
                 min_gap_px: float = 11.0, fontsize: float = 8) -> None:
    """Direct labels to the right of the points; vertical nudges (in display pixels) keep them from overlapping."""
    fig = ax.figure
    fig.canvas.draw()
    pts = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        if np.isfinite(x) and np.isfinite(y):
            px, py = ax.transData.transform((x, y))
            pts.append([i, px, py])
    pts.sort(key=lambda r: r[2])
    adj = [r[2] for r in pts]
    for k in range(1, len(adj)):
        if adj[k] - adj[k - 1] < min_gap_px:
            adj[k] = adj[k - 1] + min_gap_px
    scale = 72.0 / fig.dpi
    for (i, px, py), py2 in zip(pts, adj):
        ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, (py2 - py) * scale), textcoords="offset points", fontsize=fontsize, color=INK,
                    va="center", ha="left", zorder=6)


def pol_handles(pols: Sequence[str], size: float = 6.0, line: bool = False) -> List[Line2D]:
    out = []
    for p in pols:
        c, m, hollow, name = style_policy(p)
        out.append(Line2D([0], [0], marker=m, ms=size, color=c, lw=1.6 if line else 0, markerfacecolor=SURF if hollow else c, markeredgecolor=c,
                          markeredgewidth=1.3 if hollow else 0.8, label=name))
    return out


def ci_pair(ax: Any, y: float, est: float, lo3: float, hi3: float, lo1: float, hi1: float, pol: str, ms: float = 6.5, orient: str = "h") -> None:
    """Point with two nested intervals: thin = block length 1, thick = block length 3 (A30-1)."""
    c, m, hollow, _ = style_policy(pol)
    if not np.isfinite(est):
        return
    for lo, hi, lw, z in ((lo1, hi1, 1.0, 3), (lo3, hi3, 3.2, 4)):
        if np.isfinite(lo) and np.isfinite(hi):
            if orient == "h":
                ax.plot([lo, hi], [y, y], color=c, lw=lw, alpha=0.85, zorder=z, solid_capstyle="butt")
            else:
                ax.plot([y, y], [lo, hi], color=c, lw=lw, alpha=0.85, zorder=z, solid_capstyle="butt")
    xy = (est, y) if orient == "h" else (y, est)
    ax.plot(*xy, marker=m, ms=ms, color=c, markerfacecolor=SURF if hollow else c, markeredgecolor=c if hollow else SURF,
            markeredgewidth=1.4 if hollow else 1.0, ls="none", zorder=5)


CI_HANDLES = [Line2D([0], [0], color=INK2, lw=3.2, alpha=0.85, label="95 % CI, block length 3 (A30-1)"),
              Line2D([0], [0], color=INK2, lw=1.0, alpha=0.85, label="95 % CI, block length 1")]


# ================================================================================================= Stage B tables (final or DRAFT)
@dataclass
class FC:
    mse: pd.DataFrame
    pair: pd.DataFrame
    pers: pd.DataFrame
    per_client: pd.DataFrame
    ri: pd.DataFrame
    draft: bool
    reason: str
    sources: List[Path]
    n_complete: Optional[int] = None


def stage_b_status(stats: Path) -> Tuple[bool, str]:
    """(final?, reason).  Final iff the stats dir was produced by CONFIRM31 Stage D on Stage B window rows and no run was RUNNING / pending."""
    vp = stats / "verdict.json"
    if not (stats / "descriptive_forecast_mse.csv").exists():
        return False, "no descriptive_forecast_mse.csv in the stats dir (Stage D was run without Stage B)"
    if not vp.exists():
        return False, "no verdict.json next to the forecast tables"
    v = json.loads(vp.read_text())
    inp = v.get("inputs") or {}
    if v.get("label") != "CONFIRM31":
        return False, f"stats dir label is {v.get('label')} (not CONFIRM31)"
    if not inp.get("n_stage_b_window_rows"):
        return False, "Stage D saw no Stage B window rows"
    st = inp.get("stage_b_runs_by_status") or {}
    other = {k: n for k, n in st.items() if k not in ("COMPLETE", "FAILED")}
    if other or not st:
        return False, f"Stage B runs not all terminal: {other or 'no run table'}"
    return True, ""


def _partial_ri(win: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    from agv_fl_security.olena31 import stage_d as sd
    design = sd.Design(mode="dev")
    pols = [p for p in sd.POL_B if p in set(win.policy)]
    inj = win[win.in_INJ.astype(bool)]
    fams = [f for f in sd.PRIMARY if all(((inj.family == f) & (inj.policy == p)).any() for p in pols)]
    rows = []
    for p in pols:
        r = {"statistic": f"RI_{p}", "numerator": p, "denominator": "", "n_cells": 0, "est": np.nan, "lo_L3": np.nan, "hi_L3": np.nan,
             "lo_L1": np.nan, "hi_L1": np.nan, "families": ",".join(fams), "n_families": len(fams)}
        if fams and "nofault" in set(win.scenario):
            try:
                cube = sd.ri_cube(win, design, pols, families=fams)
                if cube.n_present:
                    ev = sd.evaluate_cube(cube, sd.ri_stat(cube.names, p, None, families=fams), n_boot)
                    r.update({k: ev[k] for k in ("est", "lo_L3", "hi_L3", "lo_L1", "hi_L1")})
                    r["n_cells"] = cube.n_present
            except Exception as e:  # noqa: BLE001 - a draft must not stop on a partial table
                r["families"] += f" (error: {type(e).__name__})"
        rows.append(r)
    return pd.DataFrame(rows)


def load_fc(ctx: Ctx, n_boot_draft: int = 400) -> FC:
    """Forecast tables: the final Stage D descriptives if present and terminal, otherwise the DEV-mode estimators on the partial collection."""
    if "fc" in ctx._cache:
        return ctx._cache["fc"]
    final, why = stage_b_status(ctx.stats)
    names = {"mse": "descriptive_forecast_mse.csv", "pair": "descriptive_forecast_pairwise.csv", "pers": "descriptive_forecast_persistence.csv",
             "per_client": "descriptive_forecast_per_client.csv", "ri": "descriptive_robustness_index.csv"}
    if (ctx.stats / names["mse"]).exists():
        t = {k: (pd.read_csv(ctx.stats / n) if (ctx.stats / n).exists() else pd.DataFrame()) for k, n in names.items()}
        fc = FC(**t, draft=not final, reason=why, sources=[ctx.stats / n for n in names.values() if (ctx.stats / n).exists()])
        ctx._cache["fc"] = fc
        return fc
    from agv_fl_security.olena31 import stage_d as sd
    win = sd.load_stage_b(ctx.collected)
    n_complete = None
    ci = ctx.collected / "collect_info.json"
    if ci.exists():
        n_complete = int(json.loads(ci.read_text()).get("n_complete", 0))
    reason = (f"partial Stage B: {n_complete if n_complete is not None else '?'} of {STAGE_B_TOTAL_JOBS} runs COMPLETE; Stage D DEV-mode estimators "
              f"({n_boot_draft} draws)")
    if win.empty:
        fc = FC(*(pd.DataFrame() for _ in range(5)), draft=True, reason=reason + "; no window rows", sources=[ctx.collected], n_complete=n_complete)
        ctx._cache["fc"] = fc
        return fc
    design = sd.Design(mode="dev")
    desc = sd.desc_forecast(win, design, n_boot=n_boot_draft)
    ri = _partial_ri(win, n_boot_draft)
    scratch = ctx.out_root / "figures" / "_scratch_collect" / "draft_tables"
    scratch.mkdir(parents=True, exist_ok=True)
    for k, df in list(desc.items()) + [("robustness_index_partial", ri)]:
        df.to_csv(scratch / f"descriptive_{k}.csv", index=False)
    fc = FC(mse=desc["forecast_mse"], pair=desc["forecast_pairwise"], pers=desc["forecast_persistence"], per_client=desc["forecast_per_client"], ri=ri,
            draft=True, reason=why + ("; " if why else "") + reason, sources=[ctx.collected / "windows.csv"] if (ctx.collected / "windows.csv").exists()
            else [ctx.collected], n_complete=n_complete)
    ctx._cache["fc"] = fc
    return fc


def fc_get(fc: FC, family: str, wset: str, policy: str, net: int = 2) -> Optional[pd.Series]:
    if fc.mse.empty:
        return None
    d = fc.mse
    pol = policy if net != 1 else "(raw input; policy independent)"
    r = d[(d.family == family) & (d.window_set == wset) & (d.net == net) & (d.policy == pol)]
    return r.iloc[0] if len(r) else None


# ================================================================================================= Stage A pointwise cells
@dataclass
class Cell:
    key: str
    client: int
    window: int
    rule: str
    eff_name: str
    a: float
    b: float
    z: Dict[str, np.ndarray]
    wi: int

    def sig(self, name: str) -> np.ndarray:
        return self.z[name][self.wi]

    @property
    def eff(self) -> np.ndarray:
        return self.z[self.eff_name][self.wi].astype(bool)

    @property
    def MQ(self) -> np.ndarray:
        return self.sig("q_score") > 0

    @property
    def ML(self) -> np.ndarray:
        return self.sig("lvc_flag").astype(bool)

    @property
    def P(self) -> np.ndarray:
        from agv_fl_security.olena31 import routing as R
        return R.v_plausible(self.sig("volt"), self.a, self.b)

    @property
    def MR(self) -> np.ndarray:
        return self.ML & self.P

    @property
    def N(self) -> np.ndarray:
        return self.MQ & ~self.MR

    def out(self, pol: str) -> np.ndarray:
        return self.z[f"out__{pol}"][self.wi]

    @property
    def onset(self) -> int:
        e = np.flatnonzero(self.eff)
        return int(e[0]) if len(e) else 0

    def mae_eff(self, pol: str, min_row: int = 30) -> float:
        idx = np.flatnonzero(self.eff)
        idx = idx[idx >= min_row]
        return float(np.mean(np.abs(self.out(pol)[idx] - self.sig("clean")[idx]))) if len(idx) else float("nan")


def load_calibration(stage_a: Path) -> List[Dict[str, float]]:
    p = Path(stage_a).parent / "protocols" / "candidate_freeze.json"
    return json.loads(p.read_text())["lvc_calibration_loso"]


def eff_name_for(key: str) -> str:
    return "eff_v" if key.startswith("volt_") else "eff_t"


def pick_cell(stage_a: Path, key: str, pref: Tuple[int, int] = (PREF_CLIENT, PREF_WINDOW), clients: Sequence[int] = CONFIRM_CLIENTS) -> Cell:
    """The fixed selection rule (see ``RULE_TEXT``): preferred (client, window) if it has effective rows, else the first cell with effective rows."""
    cal = load_calibration(stage_a)
    en = eff_name_for(key)

    def load(c: int):
        p = Path(stage_a) / "pointwise" / f"{key}__confirm31__c{c}.npz"
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}

    pc, pw = pref
    z = load(pc)
    if z is not None and pw in list(z["windows"]):
        wi = list(z["windows"]).index(pw)
        if z[en][wi].any():
            return Cell(key, pc, pw, f"preferred cell (client {pc}, window {pw})", en, cal[pc - 1]["a"], cal[pc - 1]["b"], z, wi)
    for c in clients:
        z = load(c)
        if z is None:
            continue
        for wi, w in enumerate(z["windows"]):
            if z[en][wi].any():
                return Cell(key, c, int(w), f"fallback: first cell with effective rows (client {c}, window {int(w)})", en, cal[c - 1]["a"],
                            cal[c - 1]["b"], z, wi)
    raise LookupError(f"no cell with effective rows for {key}")


def cell_frame(cell: Cell, pols: Sequence[str]) -> pd.DataFrame:
    d = {"key": cell.key, "client": cell.client, "window": cell.window, "row": np.arange(600), "clean": cell.sig("clean"),
         "corrupted": cell.sig("x"), "voltage_mV": cell.sig("volt"), "voltage_implied_level": cell.a * cell.sig("volt") + cell.b,
         "EFFECTIVE": cell.eff.astype(int), "M_Q": cell.MQ.astype(int), "M_L": cell.ML.astype(int), "M_R": cell.MR.astype(int),
         "N": cell.N.astype(int)}
    for p in pols:
        d[p] = cell.out(p)
    return pd.DataFrame(d)


# ------------------------------------------------------------------------------------------------ shared pointwise drawing
def draw_masks(ax: Any, cell: Cell) -> None:
    rows = [("EFFECTIVE", "EFFECTIVE rows (truth)", cell.eff), ("M_Q", "M_Q: Quantile flag", cell.MQ), ("M_R", "M_R = M_L & P: reconstructed from voltage", cell.MR),
            ("N", "N = M_Q & ~M_R: native repair", cell.N)]
    for i, (k, lab, m) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.broken_barh(runs_of(m) or [(0, 0)], (y - 0.42, 0.36), facecolors=TRACK_COL[k], alpha=0.9 if k != "EFFECTIVE" else 0.75, linewidth=0)
        ax.text(0.004, y + 0.22, f"{lab}  (n = {int(np.sum(m))})", ha="left", va="center", fontsize=6.8, color=INK2)
        ax.axhline(y - 0.5, color=GRID, lw=0.6)
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.set_yticks([])
    ax.set_xlim(0, 599)
    ax.spines["left"].set_visible(False)


def draw_full(ax: Any, cell: Cell, pols: Sequence[str]) -> None:
    ax.plot(cell.sig("clean"), color=INK, lw=0.9, zorder=3)
    ax.plot(cell.sig("x"), color=MUTED, lw=0.9, alpha=0.9, zorder=2)
    for p in pols:
        c = style_policy(p)[0]
        ax.plot(cell.out(p), color=c, lw=1.5, zorder=4, alpha=0.95)
    ax.set_xlim(0, 599)
    hair_grid(ax, "y")


ZOOM_LINES = [("QUANT", 4.6, "-", 0.6), ("C31", 2.8, "-", 0.95), ("LVCR", 1.7, (0, (4, 2)), 1.0), ("VREC", 0.9, "-", 1.0)]


def draw_zoom(ax: Any, cell: Cell, pols: Sequence[str] = ("QUANT", "C31", "LVCR", "VREC"), annotate_delay: bool = True) -> Tuple[int, int, Optional[int]]:
    e0 = cell.onset
    lo, hi = max(0, e0 - ZOOM_BEFORE), min(600, e0 + ZOOM_AFTER)
    xs = np.arange(lo, hi)
    for k, col, a in (("N", BLUE, 0.13), ("M_R", AQUA, 0.16)):
        m = cell.N if k == "N" else cell.MR
        for s, n in runs_of(m[lo:hi]):
            ax.axvspan(lo + s - 0.5, lo + s + n - 0.5, color=col, alpha=a, lw=0, zorder=1)
    ax.plot(xs, cell.sig("x")[lo:hi], color=MUTED, lw=1.2, marker=".", ms=3.5, zorder=2)
    for p, lw, ls, al in ZOOM_LINES:
        if p in pols:
            ax.plot(xs, cell.out(p)[lo:hi], color=style_policy(p)[0], lw=lw, ls=ls, alpha=al, zorder=4,
                    marker="o" if p == "VREC" else None, ms=2.6)
    ax.plot(xs, cell.sig("clean")[lo:hi], color=INK, lw=1.0, ls=(0, (1, 1.5)), zorder=6)
    ax.axvline(e0, color=INK2, lw=0.8, zorder=5)
    ax.text(e0, 1.0, " onset", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, va="top", ha="left")
    delay = None
    mr = np.flatnonzero(cell.MR[e0:])
    if len(mr) and annotate_delay:
        delay = int(mr[0])
        if delay < ZOOM_AFTER:
            ax.axvline(e0 + delay, color=AQUA, lw=1.0, zorder=5)
            ax.annotate(f"first reconstructed row: onset + {delay}", (e0 + delay, 0.5), xycoords=("data", "axes fraction"), xytext=(5, 0),
                        textcoords="offset points", fontsize=7, color=INK, va="center", ha="left", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec=GRID, alpha=0.95))
    ax.set_xlim(lo - 0.5, hi - 0.5)
    hair_grid(ax, "y")
    return lo, hi, delay


LINE_HANDLES = [Line2D([0], [0], color=INK, lw=1.0, ls=(0, (1, 1.5)), label="clean"), Line2D([0], [0], color=MUTED, lw=1.2, marker=".", ms=4, label="corrupted input"),
                ] + pol_handles(["QUANT", "C31", "LVCR", "VREC"], 5.5, line=True)
MASK_HANDLES = [Patch(fc=BLUE, alpha=0.3, label="N rows (native repair)"), Patch(fc=AQUA, alpha=0.35, label="M_R rows (reconstruction)")]


def example_figure(fid: str, stem: str, title: str, subtitle: str, keys: Sequence[str], ctx: Ctx, caption: str, protocol: List[str],
                   figsize: Tuple[float, float]) -> Fig:
    cells = [pick_cell(ctx.stage_a, k) for k in keys]
    pols = ("QUANT", "C31", "LVCR", "VREC")
    ncol = len(cells)
    fig = plt.figure(figsize=figsize)
    top, bottom = frame(fig, title, subtitle, LINE_HANDLES + MASK_HANDLES, ncol=8,
                        footer="Stage A pointwise outputs (stage_a/pointwise/*.npz); rows 0-599 of one 600-row window; shaded bands = rows flagged for reconstruction / native repair.")
    gs = fig.add_gridspec(3, ncol, height_ratios=[2.6, 2.6, 1.7], hspace=0.5, wspace=0.14, left=0.07, right=0.985, top=top - 0.02,
                          bottom=bottom + 0.02)
    data = []
    info = []
    for j, cell in enumerate(cells):
        a0, a1, a2 = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j]), fig.add_subplot(gs[2, j])
        draw_full(a0, cell, ["C31"])
        a0.set_title(f"{cell.key}  (c{cell.client}, w{cell.window})", loc="left")
        a0.set_title(f"MAE on effective rows: RAW {cell.mae_eff('RAW'):.2f}, C31 {cell.mae_eff('C31'):.2f}", loc="right", fontsize=7.2, fontweight="normal", color=INK2)
        a0.set_xlabel("row in window")
        lo, hi, delay = draw_zoom(a1, cell)
        a1.set_xlabel(f"row in window (zoom {lo}-{hi - 1})")
        draw_masks(a2, cell)
        a2.set_xlabel("row in window")
        if j == 0:
            a0.set_ylabel("level (full window: clean, corrupted, C31)")
            a1.set_ylabel("level (zoom)")
        f = cell_frame(cell, ["RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC"])
        f.insert(0, "figure", fid)
        data.append(f)
        info.append(f"{cell.key}: {cell.rule}; LVC delay (first M_R row - onset) = {delay if delay is not None else 'n/a'}")
    srcs = [ctx.stage_a / "pointwise" / f"{c.key}__confirm31__c{c.client}.npz" for c in cells] + [Path(ctx.stage_a).parent / "protocols" / "candidate_freeze.json"]
    return Fig(fid, stem, title, caption + " " + " | ".join(info), protocol, srcs, pd.concat(data, ignore_index=True), fig, RULE_TEXT)


# ================================================================================================= F01 block diagram
def build_f01(ctx: Ctx) -> Fig:
    fig = plt.figure(figsize=(16, 7.2))
    ORIGIN = {"olena": ("#e9e8e2", INK2, "Olena V2 notebook (unchanged)"), "c30": ("#dbe8fa", BLUE, "ours, Change 30 (unchanged)"),
              "c31": ("#e5e1fa", VIOLET, "ours, new in Change 31")}
    handles = [Patch(fc=ORIGIN[k][0], ec=ORIGIN[k][1], lw=1.4, label=ORIGIN[k][2]) for k in ("olena", "c30", "c31")]
    top, bottom = frame(fig, "F01  C31 hybrid: Quantile -> native repair, LVC -> voltage reconstruction",
                        "Frozen routing of protocol section 3; detectors always read the raw stream, no arrow returns from the repaired window.", handles, ncol=3,
                        footer="Source: docs/research/olena31/reports/CHANGE31_HYBRID_ARCHITECTURE.md (section 2) and protocols/candidate_freeze.json; box coordinates in figure_data/F01_block_diagram.csv.")
    ax = fig.add_axes([0.01, bottom, 0.98, top - bottom])
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 60)
    ax.axis("off")
    boxes: Dict[str, Dict[str, Any]] = {}

    def box(bid: str, x: float, y: float, w: float, h: float, text: str, origin: str, fs: float = 7.8) -> None:
        fc, ec, _ = ORIGIN[origin]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.9", fc=fc, ec=ec, lw=1.4, zorder=2))
        lines = text.split("\n")
        tag = {"olena": "[Olena]", "c30": "[ours, C30]", "c31": "[ours, C31 new]"}[origin]
        ax.text(x + w / 2, y + h - 0.9, lines[0] + "  " + tag, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 3.0, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 0.6, color=INK2, zorder=3, linespacing=1.35)
        boxes[bid] = dict(kind="box", id=bid, label=text.replace("\n", " | "), origin=origin, x=x, y=y, w=w, h=h)

    def pt(bid: str, side: str, t: float = 0.5) -> Tuple[float, float]:
        b = boxes[bid]
        return {"l": (b["x"], b["y"] + t * b["h"]), "r": (b["x"] + b["w"], b["y"] + t * b["h"]), "b": (b["x"] + t * b["w"], b["y"]),
                "t": (b["x"] + t * b["w"], b["y"] + b["h"])}[side]

    arrows: List[Dict[str, Any]] = []

    def arrow(a: str, sa: str, ta: float, b: str, sb: str, tb: float, label: str = "", loff: Tuple[float, float] = (0.0, 0.8)) -> None:
        p0, p1 = pt(a, sa, ta), pt(b, sb, tb)
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11), zorder=1)
        if label:
            ax.text((p0[0] + p1[0]) / 2 + loff[0], (p0[1] + p1[1]) / 2 + loff[1], label, fontsize=7.4, color=INK, ha="center", va="bottom", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.12", fc=SURF, ec="none", alpha=0.9))
        arrows.append(dict(kind="arrow", id=f"{a}->{b}", label=label, x=p0[0], y=p0[1], w=p1[0] - p0[0], h=p1[1] - p0[1]))

    ax.add_patch(FancyBboxPatch((0.8, 2.5), 18.2, 54.0, boxstyle="round,pad=0.0,rounding_size=1.0", fc="none", ec=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=1))
    ax.text(9.9, 55.0, "raw observation stream (immutable)", ha="center", va="center", fontsize=7.8, color=INK2)
    box("Y", 2.5, 33.0, 14.8, 12.5, "level y_t\nbattery_value_64\n(integer 0-100,\nnotebook loader)", "olena")
    box("V", 2.5, 8.0, 14.8, 11.0, "voltage v_t\ncell_voltage_63\n(mV)", "olena")
    box("Q", 28, 42.5, 24, 10.5, "Quantile Thresholding\nwhole 600-row window, q = 0.95\nM_Q = score > 0  (severity = score)", "olena")
    box("L", 28, 22.5, 24, 14.0, "LVC consistency check\nr_t = y_t - (a v_t + b)\ns_t = |median r(t-14..t)|, causal\nM_L = s_t > thr (= 1 level)", "c30")
    box("P", 28, 5.0, 24, 10.5, "Plausibility guard\nP_t: v_t finite and\n-2 <= a v_t + b <= 102", "c31")
    box("N", 58, 42.5, 17, 10.5, "N = M_Q & ~M_R\nrows left to the\nnative repair", "c31")
    box("MR", 58, 19.0, 17, 10.5, "M_R = M_L & P\nrows rebuilt from voltage\n(precedence over M_Q)", "c31")
    box("NAT", 81, 36.0, 20, 17.0, "repair_window_hybrid(x1, N)\nanchor interpolation, LSTM blend,\nboundary taper; 20 % cap on N only\n(Quantile severity); M_R rows\nare clean anchors", "olena")
    box("REC", 81, 13.0, 20, 14.0, "Voltage reconstruction\nx1 = raw window x with\nx1[M_R] = clip(rint(a v + b), 0, 100)\n(integer levels, no cap)", "c30")
    box("OUT", 105, 24.0, 14.2, 14.0, "repaired window x2\nfed to Net2 / Net3\n(prediction input and\ntraining data)", "olena")
    box("NET1", 105, 5.0, 14.2, 10.0, "Net1 (raw input)\nreference only,\nnot a policy", "olena")
    arrow("Y", "r", 0.75, "Q", "l", 0.5)
    arrow("Y", "r", 0.30, "L", "l", 0.75)
    arrow("V", "r", 0.75, "L", "l", 0.25)
    arrow("V", "r", 0.30, "P", "l", 0.5)
    arrow("Q", "r", 0.5, "N", "l", 0.5, "M_Q", (0, 0.6))
    arrow("L", "r", 0.35, "MR", "l", 0.65, "M_L", (0, 0.5))
    arrow("P", "r", 0.6, "MR", "l", 0.2, "P", (0.4, -0.3))
    arrow("MR", "t", 0.5, "N", "b", 0.5, "~M_R", (2.0, -1.2))
    arrow("N", "r", 0.5, "NAT", "l", 0.7, "N", (0, 0.6))
    arrow("MR", "r", 0.5, "REC", "l", 0.55, "M_R", (0, 0.5))
    arrow("REC", "t", 0.5, "NAT", "b", 0.5, "x1", (1.8, -1.2))
    arrow("NAT", "r", 0.4, "OUT", "l", 0.85)
    arrow("REC", "r", 0.5, "OUT", "l", 0.15)
    # raw window feeds Net1: elbow along the bottom of the figure (does not cross any box)
    ax.plot([9.9, 9.9, 112.1], [2.5, 1.2, 1.2], color=INK2, lw=1.2, zorder=1, solid_joinstyle="round")
    ax.annotate("", xy=(112.1, 5.0), xytext=(112.1, 1.2), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11), zorder=1)
    ax.text(62, 1.5, "raw window (no repair) -> Net1", fontsize=7.4, color=INK, ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc=SURF, ec="none"))
    arrows.append(dict(kind="arrow", id="raw stream->NET1", label="raw window (no repair)", x=9.9, y=2.5, w=102.2, h=2.5))
    ax.text(60, 57.6, "Execution mode: Quantile / native branch RETRO-WINDOW (whole current window); LVC + reconstruction branch CAUSAL-POINT; a causal C31 was not tested.",
            fontsize=7.6, color=INK2, ha="center", va="center")
    ax.text(90, 8.2, "no feedback: neither detector nor the LOSO\ncalibration (a, b, thr) ever reads a repaired value", fontsize=7.4, color=INK2, ha="center", va="center", style="italic")
    data = pd.DataFrame(list(boxes.values()) + arrows)
    cap = ("Block diagram of the frozen C31 candidate (protocol section 3). Grey = Olena's unchanged V2 components, blue = our Change 30 components "
           "(LVC detector and voltage reconstruction), violet = new in Change 31 (plausibility guard, precedence rule M_R over M_Q, cap scope). "
           "Rows flagged by both detectors are reconstructed; the native 20 % cap applies to N only.")
    return Fig("F01", "F01_block_diagram", "System block diagram of C31", cap, ["section 3 (frozen candidate; architecture)"],
               [REPO / "docs" / "research" / "olena31" / "reports" / "CHANGE31_HYBRID_ARCHITECTURE.md", ctx.out_root / "protocols" / "candidate_freeze.json"], data, fig,
               "n/a (schematic)")


# ================================================================================================= F02 / F03 / F04 pointwise examples
def build_f02(ctx: Ctx) -> Fig:
    cap = ("Abrupt faults: C31 behaves like QUANT where LVC cannot fire (isolated spikes are shorter than the 8-sample majority LVC needs), and on dropout_0 "
           "the long zero runs reach the LVC branch. Top: whole window (clean, corrupted, C31). Middle: zoom around the first corrupted row with QUANT, "
           "C31, LVCR and VREC outputs. Bottom: routing masks.")
    return example_figure("F02", "F02_spike_dropout_examples", "F02  Repair examples: spike_a8 and dropout_0 (abrupt faults)",
                          "Quantile branch handles isolated anomalies; sustained zero runs are also seen by LVC. Line widths decrease QUANT > C31 > LVCR > VREC so coincident lines stay visible.",
                          ["spike_a8", "dropout_0"], ctx, cap, ["B1 (spike_a8, dropout_0 non-inferiority)", "DET:QUANT:spike_a8", "DET:QUANT:dropout_0"], (13.5, 9.2))


def build_f03(ctx: Ctx) -> Fig:
    cap = ("Persistent level faults: LVC needs a majority of 15 shifted residuals, so C31 reconstructs a persistent fault after a delay of about 7 rows "
           "(zoom panels; the rows before the first reconstructed row keep the corrupted level because the primary does not back-fill). After the delay the "
           "reconstruction is within one quantisation step of the clean level; QUANT cannot remove the fault (its repair has no clean anchor).")
    return example_figure("F03", "F03_persistent_reconstruction_examples", "F03  Reconstruction examples: step_p5, offset_p2, drift_p4 (persistent faults)",
                          "Delay between onset and the first reconstructed row is annotated in each zoom panel (about 7 rows by construction).",
                          ["step_p5", "offset_p2", "drift_p4"], ctx, cap, ["A1 (step_p5, offset_p2, drift_p4)", "DET:LVC:step_p5", "DET:LVC:offset_p2", "DET:LVC:drift_p4"],
                          (16.5, 9.2))


def build_f04(ctx: Ctx) -> Fig:
    keys = ["mixed_step_spike", "mixed_drift_dropout"]
    cells = [pick_cell(ctx.stage_a, k) for k in keys]
    rep = ctx.csv("descriptive_repair.csv")
    variants = ["C31_V1", "C31_V2", "C31_V3", "H5T", "UNION_RECON"]
    vname = {"C31_V1": "C31_V1 (= C31, frozen)", "C31_V2": "C31_V2 (Quantile first)", "C31_V3": "C31_V3 (parallel)", "H5T": "H5T (common native)",
             "UNION_RECON": "UNION_RECON (common recon)"}
    fig = plt.figure(figsize=(14.5, 9.6))
    handles = [Line2D([0], [0], color=INK, lw=1.0, label="clean"), Line2D([0], [0], color=MUTED, lw=1.2, label="corrupted input"),
               Line2D([0], [0], color=BLUE, lw=1.6, label="C31 output"), Line2D([0], [0], color=YELLOW, lw=1.6, label="H5T output")]
    top, bottom = frame(fig, "F04  Mixed-fault routing: step + spike, drift + dropout",
                        "Sequential composition (second fault acts on the output of the first). Where do the two detectors send each row, and what does each routing variant cost?",
                        handles, ncol=4, footer="Stage A pointwise (stage_a/pointwise) and statistics/descriptive_repair.csv (MAE on EFFECTIVE rows, 15 cells per family, rows >= 30).")
    gs = fig.add_gridspec(3, 2, height_ratios=[2.4, 1.5, 1.9], hspace=0.5, wspace=0.34, left=0.16, right=0.985, top=top - 0.02, bottom=bottom + 0.03)
    data = []
    info = []
    for j, (k, cell) in enumerate(zip(keys, cells)):
        a0, a1, a2 = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j]), fig.add_subplot(gs[2, j])
        a0.plot(cell.sig("clean"), color=INK, lw=0.9, zorder=3)
        a0.plot(cell.sig("x"), color=MUTED, lw=0.9, zorder=2)
        a0.plot(cell.out("H5T"), color=YELLOW, lw=1.3, zorder=4)
        a0.plot(cell.out("C31"), color=BLUE, lw=1.6, zorder=5)
        a0.set_xlim(0, 599)
        hair_grid(a0, "y")
        a0.set_title(f"{k}  (client {cell.client}, window {cell.window})", loc="left")
        a0.set_xlabel("row in window")
        if j == 0:
            a0.set_ylabel("level")
        draw_masks(a1, cell)
        a1.set_xlabel("row in window")
        # MAE bars (dots) per variant
        r = rep[(rep.key == k) & (rep.channel == "target")].set_index("policy")
        vals = []
        for i, v in enumerate(variants):
            y = len(variants) - 1 - i
            m = fnum(r.mae_after.get(v, np.nan))
            vals.append(m)
            c, mk, hollow, _ = style_policy(v)
            a2.hlines(y, 0, m, color=GRID if False else AXIS, lw=1.0, zorder=1)
            a2.plot([m], [y], marker=mk, ms=7.5, color=c, markerfacecolor=SURF if hollow else c, markeredgecolor=c if hollow else SURF, markeredgewidth=1.3, ls="none", zorder=4)
            mb_ = fnum(r.mae_before.iloc[0]) if len(r) else 1.0
            if m > 0.8 * mb_:
                a2.text(m - 0.02 * mb_, y, f"{m:.3f}", va="center", ha="right", fontsize=7.5, color=INK)
            else:
                a2.text(m + 0.02 * mb_, y, f"{m:.3f}", va="center", ha="left", fontsize=7.5, color=INK)
        mb = fnum(r.mae_before.iloc[0]) if len(r) else np.nan
        a2.axvline(mb, color=MUTED, lw=1.0)
        a2.text(mb, 1.0, f"RAW (corrupted input) {mb:.2f} ", transform=a2.get_xaxis_transform(), fontsize=7, color=INK2, va="bottom", ha="right")
        a2.set_yticks(range(len(variants)))
        a2.set_yticklabels([vname[v] for v in reversed(variants)])
        a2.set_ylim(-0.6, len(variants) - 0.4)
        a2.set_xlim(0, mb * 1.05)
        a2.set_xlabel("MAE vs clean on EFFECTIVE rows (levels), 15 cells pooled")
        hair_grid(a2, "x")
        for v, m in zip(variants, vals):
            data.append(dict(figure="F04", panel="mae", key=k, policy=v, mae_after=m, mae_before_raw=mb, n_cells=int(r.n_cells.get(v, 0)) if v in r.index else 0))
        f = cell_frame(cell, ["RAW", "QUANT", "H5T", "C31", "C31_V2", "C31_V3", "UNION_RECON"])
        f.insert(0, "figure", "F04")
        f.insert(1, "panel", "pointwise")
        data.append(f)
        info.append(f"{k}: {cell.rule}")
    cap = ("Mixed abrupt + persistent faults. Pointwise (top, middle): the persistent component is routed to reconstruction (M_R), isolated spike / dropout rows stay with "
           "the native repair (N); rows flagged by both go to M_R. Bottom: MAE on effective rows of the frozen routing V1 vs the two predeclared alternatives (V2 Quantile precedence, "
           "V3 parallel) and the common-operator controls H5T / UNION_RECON. " + " | ".join(info))
    df = pd.concat([pd.DataFrame([d]) if isinstance(d, dict) else d for d in data], ignore_index=True)
    srcs = [ctx.src("descriptive_repair.csv")] + [ctx.stage_a / "pointwise" / f"{c.key}__confirm31__c{c.client}.npz" for c in cells]
    return Fig("F04", "F04_mixed_fault_routing", "Mixed-fault routing behaviour", cap, ["section 3 routing / section 6 Stage C (conflict policy V1 vs V2 vs V3)", "A1 / B1 context"],
               srcs, df, fig, RULE_TEXT)


# ================================================================================================= F05 per-family repair comparison
def build_f05(ctx: Ctx) -> Fig:
    rep = ctx.csv("descriptive_repair.csv")
    rep = rep[rep.channel == "target"]
    pols = ["RAW", "CONS", "QUANT", "LVCR", "H5T", "C31", "VREC", "ORACLE", "ORACLE_RECON"]
    floor = 0.002
    tiers = [("primary families (decision rules A1, B1)", list(PRIMARY)), ("secondary families (descriptive)", list(SECONDARY))]
    H = 11.6
    fig = plt.figure(figsize=(12.5, H))
    top, bottom = frame(fig, "F05  Repair quality per fault family: MAE vs clean on effectively corrupted rows",
                        "Dots by policy, dodged within each family row in fixed policy order (top to bottom: RAW ... ORACLE_RECON). Log axis; hollow = oracle baselines (read the truth mask).",
                        pol_handles(pols, 5.5), ncol=5, legend_rows=2,
                        footer=f"Source: statistics/descriptive_repair.csv (CONFIRM31, 15 cells per family, rows >= 30). Values below {floor} are drawn at {floor}. * ORACLE baselines are upper bounds, not deployable.")
    gs = fig.add_gridspec(2, 1, height_ratios=[len(PRIMARY), len(SECONDARY)], hspace=0.13, left=0.19, right=0.975, top=top - 0.01, bottom=bottom + 0.04)
    offs = np.linspace(-0.36, 0.36, len(pols))
    rows_out = []
    for ti, (tname, fams) in enumerate(tiers):
        ax = fig.add_subplot(gs[ti, 0])
        for i, f in enumerate(fams):
            sub = rep[rep.key == f].set_index("policy")
            for pi, p in enumerate(pols):
                if p not in sub.index:
                    continue
                v = fnum(sub.mae_after[p])
                c, mk, hollow, _ = style_policy(p)
                vv = max(v, floor)
                ms = 7.2 if p == "C31" else 5.6
                ax.plot([vv], [i + offs[pi]], marker=mk, ms=ms, color=c, markerfacecolor=SURF if hollow else c, markeredgecolor=c if hollow else SURF,
                        markeredgewidth=1.2 if hollow else 0.7, ls="none", zorder=5 if p == "C31" else 4)
                if p == "C31":
                    ax.text(vv * 1.16, i + offs[pi], f"{v:.3g}", fontsize=7, color=INK, va="center", ha="left")
                rows_out.append(dict(figure="F05", tier="primary" if ti == 0 else "secondary", key=f, policy=p, mae_after=v, mae_before_raw=fnum(sub.mae_before[p]),
                                     n_on_corrupted=int(sub.n_on_corrupted[p]), n_cells=int(sub.n_cells[p]), plotted_value=vv, clipped_to_floor=bool(v < floor)))
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=GRID, alpha=0.35, lw=0, zorder=0)
        ax.set_ylim(len(fams) - 0.5, -0.5)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.8, 120)
        log_ticks(ax, floor, 100)
        hair_grid(ax, "x")
        ax.set_title(tname, loc="left")
        if ti == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("MAE vs clean on EFFECTIVE rows (levels), pooled over 15 cells")
    cap = ("Per-family MAE of every policy on the rows that were actually corrupted. Primary families are the decision families (A1: persistent faults, B1: abrupt faults); "
           "secondary families (noise, oscillation, replay, stuck, missing, mixed) are descriptive. ORACLE and ORACLE_RECON read the truth mask and are drawn hollow: they bound what "
           "detection could achieve for the native / reconstruction operator. VREC is the ungated same-information reference.")
    return Fig("F05", "F05_repair_per_family", "Per-family repair comparison", cap, ["A1", "B1", "descriptive secondary families", "H31-D context (VREC)"],
               [ctx.src("descriptive_repair.csv")], pd.DataFrame(rows_out), fig, "all CONFIRM31 cells of each family (3 clients x 5 windows)")


# ================================================================================================= F06 forecast degradation
def _ci_columns(r: pd.Series, pref: str) -> Tuple[float, float, float, float, float]:
    return (fnum(r[f"{pref}_est"]), fnum(r[f"{pref}_lo_L3"]), fnum(r[f"{pref}_hi_L3"]), fnum(r[f"{pref}_lo_L1"]), fnum(r[f"{pref}_hi_L1"]))


def _no_data(ax: Any, msg: str) -> None:
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color=MUTED)


def small_multiples_ratio(fig: Any, fams: Sequence[str], fc: FC, wset: str, metric: str, pols: Sequence[str], ncols: int, gs: Any, row0: int, xlabel: str,
                          ref_label: str, rows_out: List[Dict[str, Any]], tag: str) -> List[Any]:
    axes = []
    vals = []
    for i, f in enumerate(fams):
        ax = fig.add_subplot(gs[row0 + i // ncols, i % ncols])
        axes.append(ax)
        got = 0
        for pi, p in enumerate(pols):
            y = len(pols) - 1 - pi
            if tag == "F06":
                r = fc_get(fc, f, wset, p, 2)
                est = _ci_columns(r, "ratio_vs_RAW_nofault") if r is not None else None
                n = int(r.n_cells) if r is not None else 0
                extra = dict(mse_est=fnum(r.mse_est)) if r is not None else {}
            else:
                sub = fc.pers[(fc.pers.family == f) & (fc.pers.window_set == wset) & (fc.pers.policy == p)] if not fc.pers.empty else pd.DataFrame()
                r = sub.iloc[0] if len(sub) else None
                est = _ci_columns(r, metric) if r is not None else None
                n = int(r.n_cells) if r is not None else 0
                extra = {}
            if est is None or not np.isfinite(est[0]):
                rows_out.append(dict(figure=tag, family=f, policy=p, window_set=wset, metric=metric, n_cells=n, est=np.nan, lo_L3=np.nan, hi_L3=np.nan, lo_L1=np.nan, hi_L1=np.nan))
                continue
            got += 1
            ci_pair(ax, y, *est, pol=p)
            vals += [v for v in est if np.isfinite(v)]
            rows_out.append(dict(figure=tag, family=f, policy=p, window_set=wset, metric=metric, n_cells=n, est=est[0], lo_L3=est[1], hi_L3=est[2], lo_L1=est[3], hi_L1=est[4], **extra))
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels([("ORACLE*" if p == "ORACLE" else p) for p in reversed(pols)] if i % ncols == 0 else [])
        ax.set_ylim(-0.7, len(pols) - 0.3)
        ax.set_xscale("log")
        ax.axvline(1.0, color=INK2, lw=0.9, zorder=2)
        hair_grid(ax, "x")
        ax.set_title(f"{f}  ({'abrupt' if f in ABRUPT else 'persistent'})", loc="left")
        if got == 0:
            _no_data(ax, "no complete Stage B runs yet")
    lo = min([v for v in vals] + [0.9])
    hi = max([v for v in vals] + [1.2])
    for ax in axes:
        ax.set_xlim(lo / 1.15, hi * 1.2)
        log_ticks(ax, lo / 1.15, hi * 1.2)
        ax.set_xlabel(xlabel, fontsize=7.5)
    return axes


def build_f06(ctx: Ctx) -> Fig:
    fc = load_fc(ctx)
    pols = list(POL_B)
    fig = plt.figure(figsize=(14.5, 8.0))
    top, bottom = frame(fig, "F06  Forecast degradation under fault: Net2 MSE relative to the common clean reference",
                        "Injected windows (INJ), 3 seeds x 5 windows per attacked client. Reference = RAW policy, no-fault run, same seed / client / window (ratio 1 = untouched).",
                        pol_handles(pols, 5.5) + CI_HANDLES, ncol=5, legend_rows=2, draft_reason=fc.reason if fc.draft else "",
                        footer="Source: Stage D descriptive_forecast_mse.csv (ratio_vs_RAW_nofault). * ORACLE = oracle-mask native repair: not a forecasting upper bound (a step lasting to the window end has only a left anchor).")
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.12, left=0.08, right=0.985, top=top - 0.01, bottom=bottom + 0.05)
    rows: List[Dict[str, Any]] = []
    small_multiples_ratio(fig, list(PRIMARY), fc, "INJ", "ratio_vs_RAW_nofault", pols, 3, gs, 0, "Net2 MSE / common clean reference (log)", "clean", rows, "F06")
    cap = ("Net2 forecast error on the injected windows relative to the same windows without fault (RAW no-fault Net2 = 1). Lower is better; 1 means the policy restores "
           "the untouched forecast. Thick bar: 95 % block-bootstrap CI with block length 3, thin bar: block length 1; a result is only counted when it holds under both (protocol 11.3). "
           "Persistent families (bottom row) are where the reconstruction is expected to help; abrupt families test non-inferiority to QUANT.")
    return Fig("F06", "F06_forecast_degradation", "Forecast degradation by family and policy", cap, ["A2 (step_p5, offset_p2, drift_p4)", "B2 (spike_a3, spike_a8, dropout_0)", "C3 (RI inputs)"],
               fc.sources, pd.DataFrame(rows), fig, "INJ windows, Net2, seeds 42 / 1042 / 2042", fc.draft, fc.reason)


# ================================================================================================= F07 clean utility vs robustness
def build_f07(ctx: Ctx) -> Fig:
    fc = load_fc(ctx)
    pols = list(POL_B)
    rows = []
    for p in pols:
        r = fc_get(fc, "nofault", "OOS", p, 2)
        x = _ci_columns(r, "ratio_vs_RAW_nofault") if r is not None else (np.nan,) * 5
        ri = fc.ri[fc.ri.statistic == f"RI_{p}"] if not fc.ri.empty else pd.DataFrame()
        y = _ci_columns(ri.iloc[0], "") if False else ((fnum(ri.iloc[0].est), fnum(ri.iloc[0].lo_L3), fnum(ri.iloc[0].hi_L3), fnum(ri.iloc[0].lo_L1), fnum(ri.iloc[0].hi_L1))
                                                      if len(ri) else (np.nan,) * 5)
        nfam = int(ri.iloc[0].n_families) if (len(ri) and "n_families" in ri.columns and pd.notna(ri.iloc[0].n_families)) else (6 if len(ri) and np.isfinite(y[0]) else 0)
        rows.append(dict(figure="F07", policy=p, nofault_ratio=x[0], nofault_lo_L3=x[1], nofault_hi_L3=x[2], nofault_lo_L1=x[3], nofault_hi_L1=x[4],
                         RI=y[0], RI_lo_L3=y[1], RI_hi_L3=y[2], RI_lo_L1=y[3], RI_hi_L1=y[4], RI_n_families=nfam, nofault_n_cells=int(r.n_cells) if r is not None else 0))
    df = pd.DataFrame(rows)
    partial = bool(len(df) and df.RI_n_families.max() < 6)
    fig = plt.figure(figsize=(10.5, 7.6))
    top, bottom = frame(fig, "F07  Clean-data utility vs robustness index",
                        "x: no-fault Net2 MSE / RAW (C1).  y: robustness index RI over the primary families (C3).",
                        pol_handles(pols, 5.5) + CI_HANDLES, ncol=4, legend_rows=3, draft_reason=fc.reason if fc.draft else "",
                        footer="Sources: descriptive_forecast_mse.csv (family nofault, OOS steps 2-25) and descriptive_robustness_index.csv. Both axes: Net2. * ORACLE = oracle-mask native repair.")
    ax = fig.add_axes([0.085, bottom + 0.03, 0.88, top - bottom - 0.05])
    ax.set_yscale("log")
    xs, ys = [], []
    for _, r in df.iterrows():
        if not (np.isfinite(r.nofault_ratio) and np.isfinite(r.RI)):
            continue
        c, m, hollow, _n = style_policy(r.policy)
        for lo, hi, lw, z in ((r.nofault_lo_L1, r.nofault_hi_L1, 1.0, 2), (r.nofault_lo_L3, r.nofault_hi_L3, 3.0, 3)):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [r.RI, r.RI], color=c, lw=lw, alpha=0.8, zorder=z, solid_capstyle="butt")
        for lo, hi, lw, z in ((r.RI_lo_L1, r.RI_hi_L1, 1.0, 2), (r.RI_lo_L3, r.RI_hi_L3, 3.0, 3)):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([r.nofault_ratio, r.nofault_ratio], [lo, hi], color=c, lw=lw, alpha=0.8, zorder=z, solid_capstyle="butt")
        ax.plot([r.nofault_ratio], [r.RI], marker=m, ms=9 if r.policy == "C31" else 7.5, color=c, markerfacecolor=SURF if hollow else c,
                markeredgecolor=c if hollow else SURF, markeredgewidth=1.4 if hollow else 1.0, ls="none", zorder=5)
        xs.append(r.nofault_ratio)
        ys.append(r.RI)
    ax.axvline(1.0, color=INK2, lw=0.9)
    ax.axvline(1.10, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.axhline(1.0, color=INK2, lw=0.9)
    ax.text(1.10, 1.0, " C1 margin +10 %", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2, va="top", ha="left")
    hair_grid(ax, "both")
    ax.set_xlabel("no-fault Net2 MSE / RAW no-fault Net2 MSE  (clean utility; 1 = no cost)")
    ax.set_ylabel("robustness index RI  (1 = as good as untouched; log)" + ("  [PARTIAL: %d of 6 primary families]" % int(df.RI_n_families.max()) if partial else ""))
    if xs:
        xlo, xhi = min(xs + [0.98]), max(xs + [1.12])
        ax.set_xlim(xlo - 0.02, xhi + 0.06 + 0.1 * (xhi - xlo))
        ylo, yhi = min(ys + [0.9]), max(ys + [1.2])
        ax.set_ylim(ylo / 1.2, yhi * 1.35)
        place_labels(ax, xs, ys, [r.policy + ("*" if r.policy == "ORACLE" else "") for _, r in df.iterrows() if np.isfinite(r.nofault_ratio) and np.isfinite(r.RI)])
        log_ticks_y = [t for t in (0.5, 0.8, 1, 1.5, 2, 3, 5, 8, 10, 20) if ylo / 1.2 <= t <= yhi * 1.35]
        ax.set_yticks(log_ticks_y)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        _no_data(ax, "no complete Stage B runs with both axes yet")
    cap = ("Trade-off between clean-data cost and robustness. C1 asks that C31's no-fault Net2 MSE is at most 10 % above RAW (upper CI bound); C3 asks that RI_C31 / RI_X is below 1 for every "
           "comparator X. Points left/below are better; the ideal corner is (1, 1). Intervals: thick = block length 3, thin = block length 1.")
    if partial:
        cap += (f" PARTIAL: RI uses {int(df.RI_n_families.max())} of 6 primary families in this draft (a family is included only when every policy has runs for it, and only cells "
                "that are complete for all included families and policies enter the estimate).")
    return Fig("F07", "F07_utility_vs_robustness", "Clean utility vs robustness index", cap, ["C1 (clean utility)", "C3 (robustness index vs RAW, CONS, QUANT, LVCR, H5T)", "D1 / D2 (VREC)"],
               fc.sources, df, fig, "no-fault OOS steps 2-25 and INJ windows, Net2", fc.draft, fc.reason)


# ================================================================================================= F08 per-client
def build_f08(ctx: Ctx) -> Fig:
    hyp = ctx.csv("hypothesis_tests.csv")
    clean = ctx.csv("descriptive_clean_series.csv")
    fc = load_fc(ctx)
    fig = plt.figure(figsize=(15, 9.4))
    top, bottom = frame(fig, "F08  Per-client results: is the effect carried by one session?",
                        "Per-client point estimates (open markers) next to the pooled estimate with its CIs (filled); client 2 includes the end-of-discharge knee (windows 21-25).",
                        [Line2D([0], [0], marker="o", color=INK2, ls="none", ms=6, markerfacecolor=SURF, label="client 1"), Line2D([0], [0], marker="s", color=INK2, ls="none", ms=6, markerfacecolor=SURF, label="client 2"),
                         Line2D([0], [0], marker="^", color=INK2, ls="none", ms=6, markerfacecolor=SURF, label="client 3"),
                         Line2D([0], [0], marker="D", color=BLUE, ls="none", ms=6, label="pooled (15 cells / 15 x seeds)")] + CI_HANDLES, ncol=6,
                        draft_reason=fc.reason if fc.draft else "",
                        footer="Sources: hypothesis_tests.csv (client_c1..c3 columns), descriptive_forecast_pairwise / per_client (A2), descriptive_clean_series.csv. Panel (b) depends on Stage B.")
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.17, left=0.065, right=0.985, top=top - 0.015, bottom=bottom + 0.04)
    rows: List[Dict[str, Any]] = []

    def grouped(ax: Any, groups: List[Tuple[str, str, Dict[str, Any]]], ylab: str, thresholds: List[Tuple[float, str]], logy: bool, colour: str) -> None:
        """groups: (family label, comparator label, dict(est, lo_L3.., c1, c2, c3))"""
        x = 0.0
        ticks, labels = [], []
        for gi, (fam, comp, d) in enumerate(groups):
            for ci_, cl in enumerate(CONFIRM_CLIENTS):
                v = fnum(d.get(f"c{cl}"))
                if np.isfinite(v):
                    ax.plot([x + ci_], [v], marker=CLIENT_MARK[cl], ms=6.5, color=INK2, markerfacecolor=SURF, markeredgewidth=1.3, ls="none", zorder=5)
                ticks.append(x + ci_)
                labels.append(f"c{cl}")
            xp = x + 3
            est = fnum(d.get("est"))
            if np.isfinite(est):
                for lo, hi, lw, z in ((d.get("lo_L1"), d.get("hi_L1"), 1.0, 3), (d.get("lo_L3"), d.get("hi_L3"), 3.2, 4)):
                    if np.isfinite(fnum(lo)) and np.isfinite(fnum(hi)):
                        ax.plot([xp, xp], [lo, hi], color=colour, lw=lw, alpha=0.85, zorder=z, solid_capstyle="butt")
                ax.plot([xp], [est], marker="D", ms=6.5, color=colour, markeredgecolor=SURF, ls="none", zorder=5)
            ticks.append(xp)
            labels.append("all")
            ax.text(x + 1.5, -0.2, f"{fam}\nvs {comp}" if comp else fam, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.4, color=INK)
            rows.append(dict(figure="F08", panel=ylab, family=fam, comparator=comp, pooled_est=est, pooled_lo_L3=fnum(d.get("lo_L3")), pooled_hi_L3=fnum(d.get("hi_L3")),
                             pooled_lo_L1=fnum(d.get("lo_L1")), pooled_hi_L1=fnum(d.get("hi_L1")), client1=fnum(d.get("c1")), client2=fnum(d.get("c2")), client3=fnum(d.get("c3"))))
            if gi < len(groups) - 1:
                ax.axvline(x + 4.5, color=GRID, lw=0.8)
            x += 5.0
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("log")
            vals_ = [fnum(v) for _, _, d in groups for v in (d.get("c1"), d.get("c2"), d.get("c3"), d.get("lo_L1"), d.get("hi_L1"), d.get("est"))] + [t for t, _ in thresholds]
            vals_ = [v for v in vals_ if np.isfinite(v) and v > 0]
            if vals_:
                lo_, hi_ = min(vals_) / 1.4, max(vals_) * 1.4
                ax.set_ylim(lo_, hi_)
                log_ticks_y(ax, lo_, hi_)
        for t, lab in thresholds:
            ax.axhline(t, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)
            ax.text(1.0, t, lab + " ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color=INK2)
        hair_grid(ax, "y")
        ax.set_xlim(-0.8, x - 1.2)

    # (a) A1 per client
    ax = fig.add_subplot(gs[0, 0])
    g = []
    for f in PERSISTENT:
        for X in ("QUANT", "CONS"):
            r = hyp[hyp.test_id == f"A1:{f}:C31/{X}"]
            if len(r):
                r = r.iloc[0]
                g.append((f, X, dict(est=r.est, lo_L3=r.lo_L3, hi_L3=r.hi_L3, lo_L1=r.lo_L1, hi_L1=r.hi_L1, c1=r.client_c1, c2=r.client_c2, c3=r.client_c3)))
    grouped(ax, g, "A1: MAE_C31 / MAE_X on effective rows", [(0.5, "A1: est <= 0.50")], True, BLUE)
    ax.set_title("(a) A1 per client: repair error ratio C31 / comparator (lower is better)", loc="left")
    # (b) A2 per client (Stage B)
    ax = fig.add_subplot(gs[0, 1])
    g = []
    for f in PERSISTENT:
        for X in ("QUANT", "CONS"):
            pooled = {}
            pr = fc.pair[(fc.pair.family == f) & (fc.pair.window_set == "INJ") & (fc.pair.net == 2) & (fc.pair.denominator == X)] if not fc.pair.empty else pd.DataFrame()
            if len(pr):
                pr = pr.iloc[0]
                pooled = dict(est=pr.ratio_est, lo_L3=pr.ratio_lo_L3, hi_L3=pr.ratio_hi_L3, lo_L1=pr.ratio_lo_L1, hi_L1=pr.ratio_hi_L1)
            pc = fc.per_client[(fc.per_client.family == f) & (fc.per_client.window_set == "INJ")] if not fc.per_client.empty else pd.DataFrame()
            for cl in CONFIRM_CLIENTS:
                a = pc[(pc.policy == "C31") & (pc.attacked_client == cl)]
                b = pc[(pc.policy == X) & (pc.attacked_client == cl)]
                if len(a) and len(b) and fnum(b.mean_mse_net2.iloc[0]) > 0:
                    pooled[f"c{cl}"] = fnum(a.mean_mse_net2.iloc[0]) / fnum(b.mean_mse_net2.iloc[0])
            g.append((f, X, pooled))
    if any(np.isfinite(fnum(d.get("est"))) or np.isfinite(fnum(d.get("c1"))) for _, _, d in g):
        grouped(ax, g, "A2: Net2 MSE_C31 / MSE_X on INJ windows", [(0.8, "A2: est <= 0.80"), (1.0, "")], True, BLUE)
    else:
        for f, X, d in g:
            rows.append(dict(figure="F08", panel="A2: Net2 MSE_C31 / MSE_X on INJ windows", family=f, comparator=X, pooled_est=np.nan))
        _no_data(ax, "no complete Stage B runs for the persistent families yet")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("(b) A2 per client: forecast error ratio C31 / comparator (Stage B)", loc="left")
    # (c) B1 per client
    ax = fig.add_subplot(gs[1, 0])
    g = []
    for f in ABRUPT:
        r = hyp[hyp.test_id == f"B1:{f}:C31-QUANT"]
        if len(r):
            r = r.iloc[0]
            g.append((f, "", dict(est=r.est, lo_L3=r.lo_L3, hi_L3=r.hi_L3, lo_L1=r.lo_L1, hi_L1=r.hi_L1, c1=r.client_c1, c2=r.client_c2, c3=r.client_c3)))
    grouped(ax, g, "B1: MAE_C31 - MAE_QUANT (levels)", [(0.25, "B1: upper <= +0.25"), (0.0, "")], False, BLUE)
    ax.set_title("(c) B1 per client: C31 minus QUANT repair error on abrupt faults", loc="left")
    # (d) clean series by client / knee
    ax = fig.add_subplot(gs[1, 1])
    scopes = [("c1", "client 1"), ("c2_non_knee_w1_20", "client 2\nwindows 1-20"), ("c2_knee_w21_25", "client 2 knee\nwindows 21-25"), ("c3", "client 3")]
    pols = ["CONS", "QUANT", "C31", "VREC"]
    bw = 0.18
    for si, (sc, lab) in enumerate(scopes):
        for pi, p in enumerate(pols):
            r = clean[(clean.scope == sc) & (clean.policy == p)]
            v = fnum(r.rows_changed_per_1000.iloc[0]) if len(r) else np.nan
            c = style_policy(p)[0]
            xx = si + (pi - 1.5) * (bw + 0.02)
            if np.isfinite(v):
                ax.bar(xx, v, width=bw, color=c, zorder=3, lw=0)
                ax.text(xx, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
            rows.append(dict(figure="F08", panel="clean series rows changed per 1000", scope=sc, policy=p, rows_changed_per_1000=v))
    ax.set_xticks(range(len(scopes)))
    ax.set_xticklabels([s[1] for s in scopes], fontsize=7.5)
    ax.set_ylabel("rows changed per 1000 (clean series, no fault)")
    hair_grid(ax, "y")
    ymax_ = max([r["rows_changed_per_1000"] for r in rows if r.get("panel") == "clean series rows changed per 1000" and np.isfinite(r["rows_changed_per_1000"])] + [1.0])
    ax.set_ylim(0, ymax_ * 1.42)
    ax.legend(handles=[Patch(fc=style_policy(p)[0], label=p) for p in pols], loc="upper left", ncol=4, fontsize=7.5)
    ax.text(0.99, 0.87, "C31 = QUANT = H5T on clean data; LVCR = RAW = 0\n(LVC never fires on clean windows)", transform=ax.transAxes, ha="right", va="top", fontsize=7.4, color=INK2)
    ax.set_title("(d) Clean-data side effects by client and the client-2 knee", loc="left")
    cap = ("Per-client breakdown of the decision statistics. (a) A1 repair ratio and (b) A2 forecast ratio for the persistent families, per client and pooled; (c) B1 difference for the abrupt families "
           "(identical to QUANT for isolated spikes, so zero by construction); (d) rows changed per 1000 on the full clean series, separating client 2's end-of-discharge knee (windows 21-25), where "
           "the natural Quantile flag rate is higher. Per-client points are descriptive (5 windows each); pooled CIs are conditional on these sessions.")
    srcs = [ctx.src("hypothesis_tests.csv"), ctx.src("descriptive_clean_series.csv")] + fc.sources
    return Fig("F08", "F08_per_client", "Per-client results and client-2 knee", cap, ["A1 / A2 per client (client_c1..c3 columns)", "B1 per client", "C2 / client-2 knee (Stage C)", "LOCO fragility (11.3)"],
               srcs, pd.DataFrame(rows), fig, "all CONFIRM31 cells; panel (d) uses the full clean series (3 x 25 windows)", fc.draft, fc.reason + " (panel b only)" if fc.draft else "")


# ================================================================================================= F09 voltage negative controls
def build_f09(ctx: Ctx) -> Fig:
    vc = ctx.csv("descriptive_voltage_controls_stage_a.csv")
    hyp = ctx.csv("hypothesis_tests.csv")
    fc = load_fc(ctx)
    pols = list(POL_DEPLOY)
    fig = plt.figure(figsize=(15, 7.4))
    top, bottom = frame(fig, "F09  Voltage-only negative controls: what happens when the voltage channel is the faulty one",
                        "The level is untouched in every control. Panels (a, b): level damage over the voltage-corrupted rows (Stage A). Panel (c): Stage B forecast ratio on volt_step_1150.",
                        pol_handles(pols, 5.5), ncol=4, legend_rows=2, draft_reason=fc.reason if fc.draft else "",
                        footer="Sources: descriptive_voltage_controls_stage_a.csv, hypothesis_tests.csv (S tests), descriptive_forecast_mse.csv (family volt_step_1150, Stage B queued last).")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.34, left=0.085, right=0.985, top=top - 0.03, bottom=bottom + 0.06)
    rows: List[Dict[str, Any]] = []

    def bars(ax: Any, keys: Sequence[str], title: str, xmax: Optional[float] = None) -> None:
        bh = 0.105
        n = len(pols)
        for gi, k in enumerate(keys):
            sub = vc[vc.key == k].set_index("policy")
            for pi, p in enumerate(pols):
                v = fnum(sub.level_mae_on_vcorrupted_rows.get(p, np.nan))
                y = gi + (pi - (n - 1) / 2) * (bh + 0.012)
                ax.barh(y, v, height=bh, color=style_policy(p)[0], zorder=3, lw=0)
                if p in ("C31", "VREC"):
                    ax.text(v + 0.012 * (xmax or 1), y, f"{v:.2f}", va="center", ha="left", fontsize=7.2, color=INK)
                rows.append(dict(figure="F09", panel=title[:3], control=k, policy=p, level_mae_on_vcorrupted_rows=v, n_v_corrupted_rows=int(sub.n_v_corrupted_rows.get(p, 0)),
                                 n_cells=int(sub.n_cells.get(p, 0))))
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels(keys)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xlabel("level MAE vs clean on voltage-corrupted rows (levels)")
        hair_grid(ax, "x")
        ax.set_title(title, loc="left")

    ax = fig.add_subplot(gs[0, 0])
    bars(ax, VOLT_PERSISTENT, "(a) persistent voltage faults", 6.0)
    ax.set_xlim(0, 11.5)
    lines = []
    for k in VOLT_PERSISTENT:
        r = hyp[hyp.test_id == f"S:{k}:C31-QUANT"]
        if len(r):
            r = r.iloc[0]
            lines.append(f"{k}: {r.est:+.2f} [{r.lo_L3:.2f}, {r.hi_L3:.2f}] -> {'SAFE' if r.pass_both in (True, 'True') else 'UNSAFE'}")
            rows.append(dict(figure="F09", panel="S_test", control=k, policy="C31-QUANT", est=fnum(r.est), lo_L3=fnum(r.lo_L3), hi_L3=fnum(r.hi_L3), lo_L1=fnum(r.lo_L1), hi_L1=fnum(r.hi_L1),
                             status=r.status, criterion=r.criterion))
    ax.text(0.99, 0.30, "Safety boundary S: SAFE iff the upper CI bound of\nC31 - QUANT is <= 0.25 level (levels, 95 % CI L = 3)\n" + "\n".join(lines), transform=ax.transAxes, ha="right", va="center",
            fontsize=6.8, color=INK2, bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID))
    ax = fig.add_subplot(gs[0, 1])
    bars(ax, VOLT_SPIKE, "(b) voltage spikes (5000 / 10000 mV)", 33.0)
    ax.set_xlim(0, 36)
    ax.text(0.99, 0.33, "gating protects the level: C31 and QUANT ignore an\nisolated voltage spike (<= 0.02), VREC rewrites it", transform=ax.transAxes, ha="right", va="center", fontsize=7.2, color=INK2)
    # (c) Stage B volt_step_1150
    ax = fig.add_subplot(gs[0, 2])
    got = 0
    est_all = []
    for pi, p in enumerate(pols):
        y = len(pols) - 1 - pi
        r = fc_get(fc, "volt_step_1150", "INJ", p, 2)
        if r is None or not np.isfinite(fnum(r.ratio_vs_RAW_nofault_est)):
            rows.append(dict(figure="F09", panel="c", control="volt_step_1150", policy=p, est=np.nan))
            continue
        est = _ci_columns(r, "ratio_vs_RAW_nofault")
        ci_pair(ax, y, *est, pol=p)
        est_all += [v for v in est if np.isfinite(v)]
        got += 1
        rows.append(dict(figure="F09", panel="c", control="volt_step_1150", policy=p, est=est[0], lo_L3=est[1], hi_L3=est[2], lo_L1=est[3], hi_L1=est[4], n_cells=int(r.n_cells)))
    ax.set_yticks(range(len(pols)))
    ax.set_yticklabels(list(reversed(pols)))
    ax.set_ylim(-0.7, len(pols) - 0.3)
    ax.set_xscale("log")
    ax.axvline(1.0, color=INK2, lw=0.9)
    hair_grid(ax, "x")
    ax.set_xlabel("Net2 MSE / common clean reference (INJ windows, log)")
    ax.set_title("(c) Stage B volt_step_1150: forecast ratio", loc="left")
    if got:
        lo, hi = min(est_all + [0.9]), max(est_all + [1.2])
        ax.set_xlim(lo / 1.1, hi * 1.2)
        log_ticks(ax, lo / 1.1, hi * 1.2)
    else:
        _no_data(ax, "volt_step_1150 not run yet\n(Stage B queues the secondary scenarios last)")
        ax.set_xlim(0.5, 2.0)
        log_ticks(ax, 0.5, 2.0)
    cap = ("Negative controls for the voltage-trust assumption. The target level is never touched. A persistent voltage fault makes LVC fire and C31 (and LVCR, VREC) rewrite a correct level from the wrong "
           "voltage: the measured damage equals the voltage error in levels (about 5, 2 and 2 levels), i.e. C31 is UNSAFE under voltage-channel compromise (predeclared safety boundary S). For voltage "
           "spikes the Quantile/LVC gating leaves the level alone while ungated VREC damages it. Panel (c): the same step on Stage B, expressed as forecast degradation.")
    srcs = [ctx.src("descriptive_voltage_controls_stage_a.csv"), ctx.src("hypothesis_tests.csv")] + fc.sources
    return Fig("F09", "F09_voltage_negative_controls", "Voltage-only negative controls", cap, ["S (voltage-trust safety boundary)", "Stage B volt_step_1150 Net2 C31 / QUANT (reported)", "H31-D context (gating vs VREC)"],
               srcs, pd.DataFrame(rows), fig, "all CONFIRM31 cells of each control (3 clients x 5 windows)", fc.draft, (fc.reason + " (panel c only)") if fc.draft else "")


# ================================================================================================= F10 failure cases
def build_f10(ctx: Ctx) -> Fig:
    cases = [("volt_step_1150", "C31", "QUANT", "(i) C31 rewrites a correct level (volt_step_1150: voltage step, level untouched)"),
             ("volt_5000", "VREC", "C31", "(ii) VREC copies voltage spikes into the level (volt_5000)"),
             ("dropout_0", "LVCR", "C31", "(iii) LVCR cannot repair short dropouts (dropout_0)"),
             ("step_p5", "C31_CAPALL", "C31", "(iv) one 20 % cap on N and M_R truncates the reconstruction (step_p5)")]
    handles = [Line2D([0], [0], color=INK, lw=1.0, ls=(0, (1, 1.5)), label="clean level"), Line2D([0], [0], color=MUTED, lw=1.1, label="corrupted level input (cases iii, iv)"),
               Line2D([0], [0], color=INK2, lw=2.6, label="failing policy (thick, policy colour)"), Line2D([0], [0], color=INK2, lw=1.2, label="comparator (thin, policy colour)"),
               Patch(fc=RED, alpha=0.18, label="rows where the failing policy is > 0.5 level from clean")]
    fig = plt.figure(figsize=(14.5, 9.2))
    top, bottom = frame(fig, "F10  Failure cases: where the design breaks", "One cell per case; the failing policy is drawn thick, the comparator thin; shading marks the damaged / missed rows.",
                        handles, ncol=3, legend_rows=2, footer="Selection rule: client 1, window 9 of the CONFIRM31 registry; fallback = first cell (client, window ascending) with effective rows. Stage A pointwise outputs.")
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.12, left=0.06, right=0.985, top=top - 0.02, bottom=bottom + 0.04)
    data = []
    info = []
    srcs = []
    for i, (key, fail, comp, title) in enumerate(cases):
        cell = pick_cell(ctx.stage_a, key)
        ax = fig.add_subplot(gs[i // 2, i % 2])
        clean, x = cell.sig("clean"), cell.sig("x")
        bad = np.abs(cell.out(fail) - clean) > 0.5
        for s_, n_ in runs_of(bad):
            ax.axvspan(s_ - 0.5, s_ + n_ - 0.5, color=RED, alpha=0.15, lw=0, zorder=1)
        if not key.startswith("volt_"):
            ax.plot(x, color=MUTED, lw=1.0, zorder=2)
        ax.plot(cell.out(comp), color=style_policy(comp)[0], lw=1.2, zorder=4)
        ax.plot(cell.out(fail), color=style_policy(fail)[0] if fail != "C31_CAPALL" else INK2, lw=2.6, zorder=5, alpha=0.95)
        ax.plot(clean, color=INK, lw=1.0, ls=(0, (1, 1.5)), zorder=6)
        ax.set_xlim(0, 599)
        hair_grid(ax, "y")
        ax.set_title(title, loc="left", fontsize=9, pad=16)
        ax.set_xlabel("row in window")
        ax.set_ylabel("level")
        mf, mo = cell.mae_eff(fail), cell.mae_eff(comp)
        what = "voltage-corrupted rows" if key.startswith("volt_") else "effective rows"
        ax.text(0.0, 1.012, f"MAE on {what}: {fail} {mf:.2f} vs {comp} {mo:.2f}  |  client {cell.client}, window {cell.window}, {int(bad.sum())} damaged rows", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.4, color=INK2)
        ax.legend(handles=[Line2D([0], [0], color=style_policy(fail)[0] if fail != "C31_CAPALL" else INK2, lw=2.6, label=f"{fail} (failing)"),
                           Line2D([0], [0], color=style_policy(comp)[0], lw=1.2, label=f"{comp}")], loc="lower left", fontsize=7.2, ncol=2, framealpha=0.0)
        f = cell_frame(cell, sorted({"RAW", fail, comp}))
        f.insert(0, "figure", "F10")
        f.insert(1, "case", title[:5])
        f.insert(2, "failing_policy", fail)
        f["damaged_row"] = bad.astype(int)
        data.append(f)
        info.append(f"{key}/{fail}: {cell.rule}")
        srcs.append(ctx.stage_a / "pointwise" / f"{cell.key}__confirm31__c{cell.client}.npz")
    cap = ("Failure cases of the design, one cell each. (i) Under a persistent voltage fault the level is correct but LVC fires, and C31 overwrites it with the voltage-implied (wrong) level while QUANT leaves it alone: safety boundary S. "
           "(ii) Ungated voltage reconstruction (VREC) copies isolated voltage spikes into the level, which C31 ignores. (iii) LVCR alone cannot see short zero runs (below the 8-sample majority) and leaves "
           "dropouts mostly unrepaired; the Quantile branch of C31 catches them. (iv) The C31_CAPALL ablation applies one 20 % cap to N and M_R together, so most of a persistent fault stays uncorrected. "
           + " | ".join(info))
    return Fig("F10", "F10_failure_cases", "Failure cases", cap, ["S (voltage trust)", "A1 / B1 failure analysis (Stage C ablations: gating, cap scope)", "protocol 11.5 disclosures"], srcs + [Path(ctx.stage_a).parent / "protocols" / "candidate_freeze.json"],
               pd.concat(data, ignore_index=True), fig, RULE_TEXT)


# ================================================================================================= F11 persistence
def build_f11(ctx: Ctx) -> Fig:
    fc = load_fc(ctx)
    pols = list(POL_B)
    fig = plt.figure(figsize=(15, 8.4))
    top, bottom = frame(fig, "F11  Net2 against persistence: raw-input persistence and persistence after repair",
                        "INJ windows. Ratio < 1: Net2 MSE below persistence y(t-1) of the raw corrupted input fed to Net1 (top; not like-for-like for repairing policies) or of the same repaired window (bottom). Descriptive, no superiority test.",
                        pol_handles(pols, 5.5) + CI_HANDLES, ncol=5, legend_rows=2, draft_reason=fc.reason if fc.draft else "",
                        footer="Source: descriptive_forecast_persistence.csv (net2_vs_persistence_same_input / _after_repair). Descriptive only: no verdict depends on persistence (protocol 7). * ORACLE = oracle-mask repair.")
    gs = fig.add_gridspec(2, 6, hspace=0.5, wspace=0.12, left=0.055, right=0.99, top=top - 0.045, bottom=bottom + 0.05)
    rows: List[Dict[str, Any]] = []
    allv = []
    axes_all = []
    for ri_, (metric, lab, head) in enumerate((("net2_vs_persistence_same_input", "ratio (log)", "Net2 MSE (repaired input) / persistence MSE on the raw corrupted input fed to Net1"),
                                                ("net2_vs_persistence_after_repair", "ratio (log)", "Net2 MSE / persistence MSE on the same repaired window (like-for-like)"))):
        tmp: List[Dict[str, Any]] = []
        axes = small_multiples_ratio(fig, list(PRIMARY), fc, "INJ", metric, pols, 6, gs, ri_, lab, "persistence", tmp, "F11")
        fig.text(0.012, axes[0].get_position().y1 + 0.052, head, fontsize=9.5, fontweight="bold", color=INK, va="bottom", ha="left")
        axes_all += axes
        for t in tmp:
            t["metric"] = metric
        rows += tmp
    # the helper uses ncols=6 so each family is one column; titles fine
    vals = [v for r in rows for v in (r.get("lo_L1"), r.get("hi_L1"), r.get("est")) if v is not None and np.isfinite(v)]
    if vals:
        lo, hi = min(vals + [0.9]), max(vals + [1.2])
        for ax in axes_all:
            ax.set_xlim(lo / 1.15, hi * 1.6)
            log_ticks(ax, lo / 1.15, hi * 1.6)
    for ax in axes_all:
        ax.tick_params(axis="x", labelsize=7)
    cap = ("Descriptive comparison with the persistence forecast y(t-1) on the injected windows. Top: persistence applied to the same (corrupted) input window the network sees; bottom: persistence applied to "
           "the repaired window of the same policy. Ratio 1 marks parity; the protocol never claims superiority over persistence, and failing to beat persistence does not invalidate a supported repair contribution.")
    return Fig("F11", "F11_persistence_comparison", "Net2 vs persistence (same input and after repair)", cap, ["Persistence (protocol section 7, descriptive; no verdict depends on it)"],
               fc.sources, pd.DataFrame(rows), fig, "INJ windows, Net2, seeds 42 / 1042 / 2042", fc.draft, fc.reason)


# ================================================================================================= F12 ablations
def build_f12(ctx: Ctx) -> Fig:
    rep = ctx.csv("descriptive_repair.csv")
    rep = rep[rep.channel == "target"]
    layout = [("Quantile only", ["QUANT"]), ("LVC only: native vs reconstruction", ["LVC_NATIVE", "LVCR"]), ("union mask: common native / distinct / common recon", ["H5T", "C31", "UNION_RECON"]),
              ("conflict policy", ["C31_V2", "C31_V3"]), ("20 % cap scope", ["C31_NOCAP", "C31_CAPALL"])]
    names = {"C31": "C31 (= V1, frozen)"}
    layout = [("Quantile only", ["QUANT"]), ("LVC only: native vs recon", ["LVC_NATIVE", "LVCR"]), ("union mask: operators", ["H5T", "C31", "UNION_RECON"]),
              ("conflict policy", ["C31_V2", "C31_V3"]), ("cap scope", ["C31_NOCAP", "C31_CAPALL"])]
    order = [(g, p) for g, ps in layout for p in ps]
    floor = 0.005
    fig = plt.figure(figsize=(15, 9.4))
    top, bottom = frame(fig, "F12  Ablations: what each design decision contributes (repair MAE on effective rows)",
                        "Primary families, 15 cells each. Log axis. Rows are grouped by the question they answer; C31 appears once (it equals V1).",
                        [Line2D([0], [0], marker="o", color=BLUE, ls="none", ms=6.5, label="C31 (candidate)"), Line2D([0], [0], marker="s", color=ORANGE, ls="none", ms=6, label="QUANT"),
                         Line2D([0], [0], marker="<", color=AQUA, ls="none", ms=6, markerfacecolor=SURF, label="LVC only (native / recon)"),
                         Line2D([0], [0], marker="D", color=YELLOW, ls="none", ms=6, label="H5T (common native operator)"),
                         Line2D([0], [0], marker=">", color=MAGENTA, ls="none", ms=6, markerfacecolor=SURF, label="UNION_RECON (common recon operator)"),
                         Line2D([0], [0], marker="s", color=INK2, ls="none", ms=6, markerfacecolor=SURF, label="other C31 variants")], ncol=6,
                        footer=f"Source: statistics/descriptive_repair.csv (CONFIRM31 Stage A). Values below {floor} are drawn at {floor}. C31_V1 is identical to C31 in every family.")
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.08, left=0.2, right=0.985, top=top - 0.015, bottom=bottom + 0.05)
    rows_out = []
    for i, f in enumerate(PRIMARY):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        sub = rep[rep.key == f].set_index("policy")
        ypos = {}
        y = 0.0
        last_g = None
        for g, p in order:
            if last_g is not None and g != last_g:
                y += 0.55
            ypos[p] = y
            last_g = g
            y += 1.0
        for g, p in order:
            v = fnum(sub.mae_after.get(p, np.nan))
            c, mk, hollow, _ = style_policy(p)
            if p == "LVC_NATIVE":
                c = AQUA
            vv = max(v, floor)
            ax.hlines(ypos[p], floor, vv, color=AXIS, lw=0.9, zorder=1)
            ax.plot([vv], [ypos[p]], marker=mk, ms=7.5 if p == "C31" else 6.2, color=c, markerfacecolor=SURF if hollow else c, markeredgecolor=c if hollow else SURF,
                    markeredgewidth=1.3 if hollow else 0.8, ls="none", zorder=5)
            c31v = fnum(sub.mae_after.get("C31", np.nan))
            if p in ("C31", "QUANT") or not (0.5 <= v / max(c31v, 1e-9) <= 2.0):
                ax.text(vv * 1.18, ypos[p], f"{v:.3g}", va="center", ha="left", fontsize=7, color=INK)
            rows_out.append(dict(figure="F12", key=f, group=g, policy=p, mae_after=v, mae_before_raw=fnum(sub.mae_before.get("RAW", np.nan)), n_on_corrupted=int(sub.n_on_corrupted.get(p, 0)),
                                 n_cells=int(sub.n_cells.get(p, 0)), plotted_value=vv))
        ax.set_yticks([ypos[p] for _, p in order])
        ax.set_yticklabels([names.get(p, p) for _, p in order] if i % 3 == 0 else [])
        ax.set_ylim(y - 0.6, -0.6)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.8, 150)
        log_ticks(ax, floor, 100)
        hair_grid(ax, "x")
        ax.set_title(f"{f} ({'abrupt' if f in ABRUPT else 'persistent'})", loc="left")
        ax.set_xlabel("MAE on effective rows (levels)", fontsize=7.5)
        if i % 3 == 0:
            for g, ps in layout:
                ax.text(-0.5, float(np.mean([ypos[p] for p in ps])), g, transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center", fontsize=6.6, color=MUTED)
        ax.tick_params(axis="y", length=0)
    cap = ("Ablation of the C31 design on the six primary families (repair MAE on effectively corrupted rows). Row groups: Quantile alone; LVC only with the native operator (LVC_NATIVE) versus "
           "reconstruction (LVCR); the same union mask with a common native operator (H5T), the distinct operators of C31, and a common reconstruction operator (UNION_RECON); the conflict policy "
           "(V2 Quantile precedence, V3 parallel with raw anchors; V1 = C31); and the cap scope (NOCAP: no cap on N; CAPALL: one 20 % cap on N and M_R). Stage A only.")
    return Fig("F12", "F12_ablations", "Ablations", cap, ["Stage C ablations (section 6)", "DEV routing rule V1 / V2 / V3 (section 3)", "A1 / B1 context"], [ctx.src("descriptive_repair.csv")],
               pd.DataFrame(rows_out), fig, "all CONFIRM31 cells of each primary family (3 clients x 5 windows)")


BUILDERS: Dict[str, Callable[[Ctx], Fig]] = {"F01": build_f01, "F02": build_f02, "F03": build_f03, "F04": build_f04, "F05": build_f05, "F06": build_f06, "F07": build_f07,
                                              "F08": build_f08, "F09": build_f09, "F10": build_f10, "F11": build_f11, "F12": build_f12}


# ================================================================================================= partial collection (DRAFT inputs)
def refresh_partial_collection(stage_b: Path, scratch: Path, workers: int = 1) -> Path:
    """Run ``stage_b_collect`` on the (running) Stage B tree without writing into it: the scenario dirs are linked into ``scratch/stage_b_view`` for
    the duration of the call (the collector writes ``_collected`` next to its input); the links are removed afterwards.  Returns the ``_collected`` dir."""
    from agv_fl_security.olena31 import stage_b_collect as sbc
    view = Path(scratch) / "stage_b_view"
    view.mkdir(parents=True, exist_ok=True)
    links: List[Path] = []
    try:
        for d in sorted(Path(stage_b).iterdir()):
            if d.is_dir() and not d.name.startswith("_"):
                link = view / d.name
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(d.resolve(), target_is_directory=True)
                links.append(link)
        sbc.collect(view, workers=workers)
    finally:
        for link in links:
            if link.is_symlink():
                link.unlink()
    return view / "_collected"


# ================================================================================================= driver
def save(f: Fig, ctx: Ctx) -> Dict[str, Any]:
    fdir, ddir = ctx.out_root / "figures", ctx.out_root / "figure_data"
    fdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    png, svg, csv = fdir / f"{f.stem}.png", fdir / f"{f.stem}.svg", ddir / f"{f.stem}.csv"
    f.fig.savefig(png, dpi=150, metadata={"Software": None})
    f.fig.savefig(svg, metadata={"Date": None, "Creator": "figs31"})
    plt.close(f.fig)
    f.data.to_csv(csv, index=False)
    root = ctx.out_root
    srcs = []
    for s in f.sources:
        r = rel(Path(s), root)
        if r not in srcs:
            srcs.append(r)
    return {"id": f.id, "stem": f.stem, "title": f.title, "caption": f.caption, "selection_rule": f.selection_rule, "protocol_tests": f.protocol,
            "files": {"png": rel(png, root), "svg": rel(svg, root)}, "data_csv": rel(csv, root), "n_data_rows": int(len(f.data)), "sources": srcs,
            "draft": bool(f.draft), "draft_reason": f.draft_reason, "builder": f"olena31/figs31.py::{BUILDERS[f.id].__name__}",
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Change 31 figures F01-F12")
    ap.add_argument("--stats-dir", default=str(C31 / "statistics"))
    ap.add_argument("--stage-a-dir", default=str(C31 / "stage_a"))
    ap.add_argument("--collected-dir", default=str(C31 / "stage_b" / "_collected"))
    ap.add_argument("--out-root", default=str(C31))
    ap.add_argument("--only", default="", help="comma separated figure ids, e.g. F01,F06")
    ap.add_argument("--refresh-draft-collect", action="store_true", help="collect the partial Stage B runs into <out-root>/figures/_scratch_collect first")
    ap.add_argument("--stage-b-dir", default=str(C31 / "stage_b"), help="only with --refresh-draft-collect (read-only)")
    a = ap.parse_args(argv)
    collected = Path(a.collected_dir)
    if a.refresh_draft_collect:
        collected = refresh_partial_collection(Path(a.stage_b_dir), Path(a.out_root) / "figures" / "_scratch_collect")
    ctx = Ctx(Path(a.stage_a_dir), Path(a.stats_dir), collected, Path(a.out_root))
    ids = [s.strip().upper() for s in a.only.split(",") if s.strip()] or list(BUILDERS)
    bad = [i for i in ids if i not in BUILDERS]
    if bad:
        raise SystemExit(f"unknown figure id(s): {bad}")
    setup_style()
    idx_path = ctx.out_root / "figure_index.json"
    old = json.loads(idx_path.read_text()) if idx_path.exists() else {"figures": []}
    entries = {e["id"]: e for e in old.get("figures", [])}
    for i in ids:
        f = BUILDERS[i](ctx)
        e = save(f, ctx)
        entries[i] = e
        print(f"[figs31] {i} {'DRAFT' if e['draft'] else 'final'} -> {e['files']['png']} ({e['n_data_rows']} data rows)")
    final, why = stage_b_status(ctx.stats)
    out = {"run_id": "c31-r1-20261124", "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"stats_dir": rel(ctx.stats, ctx.out_root), "stage_a_dir": rel(ctx.stage_a, ctx.out_root), "collected_dir": rel(ctx.collected, ctx.out_root),
                      "stage_b_final": final, "stage_b_note": why},
           "figures": [entries[k] for k in sorted(entries)]}
    idx_path.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
