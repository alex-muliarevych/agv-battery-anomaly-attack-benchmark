"""Change 30 / C2: the twelve paper figures F01-F12 (PNG 200 dpi + SVG) with the exactly plotted numbers in CSV.

Output:  C30/figures/paper/Fxx_*.{png,svg}   and   C30/figure_data/paper/Fxx_*.csv
Every figure is built ONLY from saved artifacts under C30 (no experiment is recomputed).  Where a figure needs a number
that is not itself an artifact, the number is derived by a documented function below from saved per-window / per-cell
tables and the intermediate table is saved next to the figure data (``Fxx_*__<what>.csv``); each such place says so.

Run all:  PYTHONPATH=src python -m agv_fl_security.olena30.paper_figs [--only F03,F07]
Every builder returns a ``FigMeta`` (also kept in ``META``) that ``gallery30`` reads for the gallery and ``figure_index.json``.

Palette: validated default categorical slots (blue #2a78d6, orange #eb6834, aqua #1baf7a, yellow, magenta, green, violet, red) in
a fixed entity order (QUANT blue, CONS orange, LVC aqua, exploratory rows hollow / dashed), one-hue sequential ramp for magnitudes,
diverging blue-orange with a neutral midpoint for lift (polarity).  Light surface, recessive grid, direct labels.
Units: levels (target channel), levels^2 (MSE), mV (voltage).  Labels on every figure: threat group (G1 honest fault / G2 data
attack / G3 update attack), causality (RETRO-WINDOW / CAUSAL-POINT), split (DEV / TEST / CONFIRM), one-AGV footnote.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
FIG = C30 / "figures" / "paper"
DAT = C30 / "figure_data" / "paper"
DETD = C30 / "detection"
REPD = C30 / "repair"
STAT = C30 / "statistics"
HYB = C30 / "hybrids"
HCONF = HYB / "confirm"
LVCD = C30 / "our_methods" / "lvc"
TRV = C30 / "our_methods" / "trackv"
FLC = C30 / "sensor_attacks" / "confirm_fl"
UPD = C30 / "update_attacks"
CLEAN = C30 / "clean_data"

# ------------------------------------------------------------------------------------------------ palette / style
INK, INK2, INK3, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                                                         "#6250d6", "#e34948")
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#c7dcf5", "#6aa5e8", "#2a78d6", "#14407a"])
DIV = LinearSegmentedColormap.from_list("div_orange_blue", ["#c8501f", "#f1a98a", "#efeeea", "#86b6ef", "#1c5cab"])
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "svg.fonttype": "none", "axes.titlesize": 9, "axes.titleweight": "normal"})

FOOT = "One AGV, 3 sessions (clients 1-3); all intervals are conditional on these sessions (A30-1), not on other robots."

# families in report order; group from detection/test_detection.csv (G1 honest fault, G2 data attack)
FAMS = ["spike_a3", "spike_a8", "dropout_0", "stuck_60", "stuck_300", "missing_30", "missing_120", "noise_sd1", "noise_sd2",
        "step_p5", "offset_p2", "drift_p4", "osc_a2p20", "replay_l2w"]
GROUP_OF_FAM = {"spike_a3": "G1", "spike_a8": "G1", "dropout_0": "G1", "stuck_60": "G1", "stuck_300": "G1", "missing_30": "G1",
                "missing_120": "G1", "noise_sd1": "G1", "noise_sd2": "G1", "step_p5": "G1", "offset_p2": "G2", "drift_p4": "G2",
                "osc_a2p20": "G2", "replay_l2w": "G2"}
V2_METHODS = ["Quantile Thresholding", "Local-Vol Corridor Consensus", "Median / MAD", "AR", "NMS", "Robust Dyn-Dur",
              "Adaptive Trend-Deriv-Var", "Isolation Forest"]
SHORT = {"Quantile Thresholding": "Quantile (QUANT)", "Local-Vol Corridor Consensus": "Consensus (CONS)", "Median / MAD": "Median/MAD",
         "AR": "AR", "NMS": "NMS", "Robust Dyn-Dur": "Robust Dyn-Dur", "Adaptive Trend-Deriv-Var": "Trend-Deriv-Var",
         "Isolation Forest": "Isolation Forest", "LVC": "LVC (ours)", "H5T": "H5T = QUANT or LVC (EXPLORATORY)"}
CONF_METHOD = {"QUANT": "Quantile Thresholding", "CONS": "Local-Vol Corridor Consensus", "LVC": "LVC", "H5T": "H5T"}


def fam_label(f: str) -> str:
    return f"{f} [{GROUP_OF_FAM[f]}]"


@dataclasses.dataclass
class FigMeta:
    fid: str
    name: str
    title: str
    message: str
    sources: List[str]                  # artifact tables/files (relative to C30)
    function: str
    protocol: str
    report: str                         # report section that carries / should cite the numbers
    threat: str
    causality: str
    split: str
    methods: List[str]
    families: List[str]
    clients: List[str]
    modes: List[str]
    data: List[str] = dataclasses.field(default_factory=list)       # figure_data csv (relative to C30)
    extra_data: List[str] = dataclasses.field(default_factory=list)  # intermediate tables saved with the figure
    caveats: str = ""


META: Dict[str, FigMeta] = {}


def rel(p: Path) -> str:
    return str(Path(p).relative_to(C30)).replace("\\", "/")


def _style(ax, grid: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=2.5, labelsize=7.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def header(fig, title: str, threat: str, causality: str, split: str, y: float = 0.995) -> None:
    fig.text(0.008, y, title, ha="left", va="top", fontsize=11, color=INK, weight="bold")
    fig.text(0.008, y - 0.034, f"Threat: {threat}   |   Causality: {causality}   |   Split: {split}", ha="left", va="top",
             fontsize=8.2, color=INK2)


def footnote(fig, extra: str = "") -> None:
    fig.text(0.008, 0.004, (extra + "  " if extra else "") + FOOT, ha="left", va="bottom", fontsize=7, color=INK3)


def save_fig(fig, fid: str, name: str, df: pd.DataFrame) -> Tuple[Path, Path, Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    DAT.mkdir(parents=True, exist_ok=True)
    png, svg, csv = FIG / f"{fid}_{name}.png", FIG / f"{fid}_{name}.svg", DAT / f"{fid}_{name}.csv"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    df.to_csv(csv, index=False, float_format="%.10g")
    return png, svg, csv


def finish(fig, fid: str, name: str, df: pd.DataFrame, meta: FigMeta, extra: Optional[Dict[str, pd.DataFrame]] = None) -> FigMeta:
    png, svg, csv = save_fig(fig, fid, name, df)
    meta.data = [rel(csv)]
    meta.extra_data = []
    for k, v in (extra or {}).items():
        p = DAT / f"{fid}_{name}__{k}.csv"
        v.to_csv(p, index=False, float_format="%.10g")
        meta.extra_data.append(rel(p))
    META[fid] = meta
    print(f"[paper_figs] {fid} -> {rel(png)} ({len(df)} rows)")
    return meta


def _mk(fid, name, title, message, sources, function, protocol, report, threat, causality, split, methods=(), families=(),
        clients=("1", "2", "3"), modes=(), caveats="") -> FigMeta:
    return FigMeta(fid, name, title, message, list(sources), function, protocol, report, threat, causality, split, list(methods),
                   list(families), list(clients), list(modes), caveats=caveats)


def _hm(ax, M: np.ndarray, xl: Sequence[str], yl: Sequence[str], cmap, vmin: float, vmax: float, fmt: str = "{:.2f}",
        norm=None, fs: float = 6.6, bold_rows: Sequence[int] = (), nan_txt: Optional[np.ndarray] = None,
        hide_y: bool = False) -> None:
    """Annotated heatmap; NaN = hatched grey ('n/a' = method not evaluated, 'undef' = metric undefined)."""
    A = np.ma.masked_invalid(M)
    ax.imshow(np.full(M.shape, 0.5), cmap=LinearSegmentedColormap.from_list("g", ["#efeeea", "#efeeea"]), aspect="auto", vmin=0, vmax=1)
    ax.imshow(A, cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a" if nan_txt is None else nan_txt[i, j], ha="center", va="center", fontsize=fs - 0.8, color=INK3)
            else:
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs, color="white" if (frac > 0.72 or frac < 0.08) and norm is not None or (norm is None and frac > 0.6) else INK)
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, rotation=62, ha="right", fontsize=7)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels([] if hide_y else yl, fontsize=7.3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in bold_rows:
        ax.axhline(i - 0.5, color=INK2, lw=0.8)


# ================================================================================================== F01
F01_CASES = [("spike_a8", "G1", "spikes +8 levels, 6 events"), ("dropout_0", "G1", "dropout to 0, block events"),
             ("drift_p4", "G2", "linear drift to +4 levels"), ("offset_p2", "G2", "offset +2 levels")]
F01_WINDOW = 6          # first injected CONFIRM window (rule: first one, not selected by result)
F01_SEED = 42


def _fl_run(scn: str, pol: str, seed: int = F01_SEED) -> Dict[str, np.ndarray]:
    d = FLC / scn / pol / f"seed{seed}"
    w, o = np.load(d / "windows.npz"), np.load(d / "overlay.npz")
    return {"raw": w["raw"], "repaired": w["repaired"], "mask": w["repair_mask_before_cap"], "mask_cap": w["repair_mask_after_cap"],
            "clean": o["clean_target"], "truth": o["mask_effective"], "volt": o["voltage"]}


def fig_f01() -> FigMeta:
    """4 CONFIRM scenarios, client 1, injected window 6, FedAvg seed-42 pipeline run: clean / corrupted / flags / repairs.

    Flags: QUANT (run QUANT), CONS (run CONS; its repaired window IS the native repair), LVC (run LVC) = repair_mask_before_cap of the
    saved policy runs (windows.npz); LVC-recon (EXPLORATORY) = repaired window of run LVC_RECON.  Truth = overlay mask_effective."""
    rows, W = [], 600
    fig = plt.figure(figsize=(13.2, 15.2))
    outer = fig.add_gridspec(4, 1, hspace=0.34, top=0.915, bottom=0.075, left=0.06, right=0.88)
    i = F01_WINDOW - 1
    for k, (scn, grp, note) in enumerate(F01_CASES):
        R = {p: _fl_run(scn, p) for p in ("CONS", "QUANT", "LVC", "LVC_RECON")}
        cor = R["CONS"]["raw"][i, 0]
        lo = i * W
        clean = R["CONS"]["clean"][lo:lo + W]
        truth = R["CONS"]["truth"][lo:lo + W]
        assert np.allclose(cor, np.load(FLC / scn / "CONS" / f"seed{F01_SEED}" / "overlay.npz")["target"][lo:lo + W])
        nat = R["CONS"]["repaired"][i, 0]
        recon = R["LVC_RECON"]["repaired"][i, 0]
        fq, fc, fl = R["QUANT"]["mask"][i, 0], R["CONS"]["mask"][i, 0], R["LVC"]["mask"][i, 0]
        x = np.arange(W)
        for r in range(W):
            rows.append({"scenario": scn, "group": grp, "client": 1, "fl_step_window": F01_WINDOW, "seed": F01_SEED, "row": r,
                         "clean_level": clean[r], "corrupted_level": cor[r], "native_repair_level": nat[r],
                         "lvc_recon_level_EXPLORATORY": recon[r], "flag_QUANT": bool(fq[r]), "flag_CONS": bool(fc[r]),
                         "flag_LVC": bool(fl[r]), "truth_effective": bool(truth[r])})
        gs = outer[k].subgridspec(2, 1, height_ratios=[3.3, 1.15], hspace=0.07)
        ax = fig.add_subplot(gs[0])
        _style(ax, "y")
        ax.plot(x, clean, color=INK3, lw=1.0, label="clean (reference)", drawstyle="steps-post", zorder=1)
        ax.plot(x, cor, color=BLUE, lw=1.15, label="corrupted input", drawstyle="steps-post", zorder=2)
        ax.plot(x, nat, color=ORANGE, lw=1.1, ls="--", label="native repair (CONS mask, cap 20 %)", drawstyle="steps-post", zorder=3)
        ax.plot(x, recon, color=MAGENTA, lw=1.9, ls=(0, (1.2, 1.6)), label="LVC-recon (EXPLORATORY; V-based)", drawstyle="steps-post", zorder=5)
        if truth.sum() > 40:      # dense truth: shade the effective rows instead of hiding the signal under markers
            ax.fill_between(x, 0, 1, where=truth, transform=ax.get_xaxis_transform(), color=RED, alpha=0.10, lw=0, step="post", zorder=0,
                            label="truth rows (effective; shaded when dense)")
        else:
            ax.scatter(x[truth], cor[truth], s=16, marker="x", color=RED, linewidths=0.9, zorder=4, label="truth rows (effective; marker)")
        ax.set_ylabel("level (target channel)")
        ax.set_title(f"({'abcd'[k]}) {scn} [{grp}] - {note}   (client 1, window {F01_WINDOW})", loc="left", fontsize=9)
        ax.set_xlim(-8, W + 8)
        ax.tick_params(labelbottom=False)
        if scn == "dropout_0":
            ax.set_ylim(-3, 85)
        if k == 0:
            hl = ax.get_legend_handles_labels()
        ax2 = fig.add_subplot(gs[1], sharex=ax)
        for r_, (lab, f, c) in enumerate([("QUANT", fq, BLUE), ("CONS", fc, ORANGE), ("LVC", fl, AQUA)]):
            ax2.scatter(x[f], np.full(int(f.sum()), r_), s=22, marker="|", color=c, linewidths=0.9)
            ax2.text(W + 12, r_, f"{lab}: {int(f.sum())} flags", va="center", fontsize=7.4, color=INK2)
        ax2.scatter(x[truth], np.full(int(truth.sum()), -1), s=22, marker="|", color=RED, linewidths=0.9)
        ax2.text(W + 12, -1, f"truth: {int(truth.sum())} rows", va="center", fontsize=7.4, color=INK2)
        ax2.set_yticks([])
        ax2.set_ylim(-1.7, 2.7)
        for s in ("top", "right", "left"):
            ax2.spines[s].set_visible(False)
        ax2.spines["bottom"].set_color(GRID)
        ax2.tick_params(length=2.5, labelsize=7.5)
        if k == 3:
            ax2.set_xlabel("row in window (retrospective window of 600 rows; flags of QUANT/CONS are available only at row 600, LVC flags are causal)")
    hh = [Line2D([0], [0], color=INK3, lw=1.0, label="clean (reference)"), Line2D([0], [0], color=BLUE, lw=1.2, label="corrupted input"),
          Line2D([0], [0], color=ORANGE, lw=1.1, ls="--", label="native repair (CONS mask, cap 20 %)"),
          Line2D([0], [0], color=MAGENTA, lw=1.9, ls=(0, (1.2, 1.6)), label="LVC-recon (EXPLORATORY; V-based)"),
          Line2D([0], [0], marker="x", color=RED, lw=0, markersize=6, label="truth rows (x = sparse, shaded band = dense)")]
    fig.legend(handles=hh, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.47, 0.03))
    header(fig, "F01  Signals: clean, corrupted, detector flags and repairs (CONFIRM, client 1, window 6)",
           "G1 (spike, dropout) and G2 (drift, offset) sensor faults on the target channel only", "QUANT/CONS RETRO-WINDOW; LVC CAUSAL-POINT",
           "CONFIRM (FedAvg pipeline run, seed 42)")
    footnote(fig, "Flags and repairs are the saved confirm_fl policy runs (windows.npz); Consensus flags use that run's Net1 errors, so counts can differ by a few rows from the offline detection table (R14 sec. 3).")
    meta = _mk("F01", "signals_raw_attacked_flagged_repaired", "Signals: clean, corrupted, flags, native repair, LVC-recon",
               "QUANT flags the abrupt faults (spike, dropout) and the native repair removes them; for drift/offset only LVC flags, and only the exploratory V-based reconstruction restores the level.",
               ["sensor_attacks/confirm_fl/<scenario>/{CONS,QUANT,LVC,LVC_RECON}/seed42/windows.npz",
                "sensor_attacks/confirm_fl/<scenario>/CONS/seed42/overlay.npz"], "paper_figs.fig_f01",
               "protocols/c1_freeze.md (CONFIRM set, candidates); protocols/hybrid_predeclare.md (P-LVC-recon EXPLORATORY)",
               "reports/14_CONFIRM_RESULTS.md sec. 3-5", "G1 / G2", "RETRO-WINDOW (QUANT, CONS); CAUSAL-POINT (LVC)", "CONFIRM",
               ["QUANT", "CONS", "LVC", "LVC-recon (exploratory)", "native repair"], [c[0] for c in F01_CASES], clients=("1",), modes=("fedavg",))
    return finish(fig, "F01", "signals_raw_attacked_flagged_repaired", pd.DataFrame(rows), meta)


# ================================================================================================== F02
KNEE_MV = 38000.0


def fig_f02() -> FigMeta:
    """Natural staircase of the 3 clients (raw levels, windows 1-25) with the V2 Consensus / Quantile flags (clean replay) and the knee.

    Level/voltage rows: native FedAvg-independent raw stream (local_only seed 42 windows.npz = what the native loop passed);
    flags: detection/clean_replay/clean_replay.npz (score > 0).  Knee, primary = windows 21-25 of client 2; secondary = rows with
    V < 38000 mV (forecasting definition)."""
    rd = C30 / "native_v2" / "runs" / "local_only" / "seed42"
    cand = [rd]
    wz = np.load(cand[0] / "windows.npz")
    raw, volt = wz["raw"], wz["voltage"]                       # (25, 3, 600)
    cr = np.load(DETD / "clean_replay" / "clean_replay.npz", allow_pickle=False)
    ms = [str(m) for m in cr["methods"]]
    iq, ic = ms.index("Quantile Thresholding"), ms.index("Local-Vol Corridor Consensus")
    lv_nat = pd.read_csv(LVCD / "natural_clean_summary.csv")
    lv_nat = lv_nat[lv_nat.variant == "LVC"]
    rows = []
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 9.6), sharex=True)
    fig.subplots_adjust(top=0.865, bottom=0.095, left=0.07, right=0.87, hspace=0.12)
    for c in range(3):
        ax = axes[c]
        _style(ax, "y")
        lev = raw[:, c, :].reshape(-1)
        vo = volt[:, c, :].reshape(-1)
        fq = (cr["score"][c, :, iq, :] > 0).reshape(-1)
        fc = (cr["score"][c, :, ic, :] > 0).reshape(-1)
        n = lev.size
        x = np.arange(n)
        kn_primary = np.zeros(n, dtype=bool)
        if c == 1:
            kn_primary[20 * 600:] = True
        kn_v = vo < KNEE_MV
        for r in range(n):
            rows.append({"client": c + 1, "row": r, "window": r // 600 + 1, "level": lev[r], "voltage_mV": vo[r],
                         "flag_QUANT": bool(fq[r]), "flag_CONS": bool(fc[r]), "knee_primary_w21_25": bool(kn_primary[r]),
                         "knee_secondary_V_lt_38000mV": bool(kn_v[r])})
        ax.plot(x, lev, color=BLUE, lw=0.8, drawstyle="steps-post", zorder=2)
        lo_, hi_ = float(np.nanmin(lev)), float(np.nanmax(lev))
        span = hi_ - lo_
        ax.set_ylim(lo_ - 0.30 * span, hi_ + 0.08 * span)
        ax.scatter(x[fq], np.full(int(fq.sum()), lo_ - 0.09 * span), s=10, marker="|", color=BLUE, linewidths=0.6)
        ax.scatter(x[fc], np.full(int(fc.sum()), lo_ - 0.22 * span), s=10, marker="|", color=ORANGE, linewidths=0.6)
        if c == 1:
            ax.axvspan(20 * 600, n, color=YELLOW, alpha=0.16, lw=0, zorder=0)
        if kn_v.any():
            idx = np.flatnonzero(kn_v)
            ax.fill_between(x, hi_ + 0.08 * span, lo_ - 0.30 * span, where=kn_v, color=RED, alpha=0.12, lw=0, step="post", zorder=0)
        for w in range(1, 25):
            ax.axvline(w * 600, color=GRID, lw=0.4, zorder=0)
        ax.set_ylabel(f"client {c + 1}\nlevel")
        ln = lv_nat[lv_nat.client == c + 1].iloc[0]
        txt = (f"QUANT {int(fq.sum())} flags ({1000 * fq.mean():.1f}/1000)    CONS {int(fc.sum())} ({1000 * fc.mean():.1f}/1000)    "
               f"LVC {int(ln.n_flag)} ({ln.flags_per_1000_rows:.1f}/1000)")
        ax.text(1.005, 0.62, txt.replace("    ", "\n"), transform=ax.transAxes, fontsize=7.6, color=INK2, va="center")
        ax.set_title(f"client {c + 1}: min V = {vo.min():.0f} mV, {int(kn_v.sum())} rows with V < 38000 mV" +
                     ("   |   yellow = primary knee (windows 21-25), red = secondary knee (V < 38000 mV)" if c == 1 else ""), loc="left", fontsize=8.6)
    axes[2].set_xlabel("row of the 15 000-row natural stream (25 windows x 600 rows; vertical lines = window borders)")
    axes[2].set_xlim(0, 15000)
    h = [Line2D([0], [0], color=BLUE, lw=1.2, label="raw level (natural, clean)"),
         Line2D([0], [0], marker="|", color=BLUE, lw=0, markersize=8, label="Quantile flag"),
         Line2D([0], [0], marker="|", color=ORANGE, lw=0, markersize=8, label="Consensus flag"),
         Patch(color=YELLOW, alpha=0.3, label="knee, primary (client 2, windows 21-25)"),
         Patch(color=RED, alpha=0.2, label="knee, secondary (V < 38000 mV)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.46, 0.03))
    header(fig, "F02  Natural battery staircase, V2 flags on clean data, and the client-2 knee",
           "none (natural, clean data; every flag is a false alarm)", "RETRO-WINDOW (QUANT, CONS windows of 600 rows)", "all 25 windows (natural stream)", y=0.985)
    footnote(fig, "Stream = the raw windows the V2 native loop passed (local_only seed 42); flags = detection/clean_replay.")
    meta = _mk("F02", "staircase_knee", "Natural staircase, flags on clean data and the knee",
               "On clean data QUANT flags 12 / 1000 rows and Consensus 86 / 1000 (both flag the knee); LVC flags none; the level is a slowly decreasing integer staircase.",
               ["native_v2/runs/local_only/seed42/windows.npz", "detection/clean_replay/clean_replay.npz",
                "our_methods/lvc/natural_clean_summary.csv"], "paper_figs.fig_f02", "protocols/protocol-c30.md (knee definitions)",
               "reports/07_DETECTOR_COMPARISON_V2.md sec. 7 (natural false flags / knee); reports/06_CLEAN_FORECASTING_V2.md sec. 4 (knee windows)",
               "none (natural data)", "RETRO-WINDOW", "natural 25 windows (no split)", ["QUANT", "CONS", "LVC"], [], modes=("local_only",))
    return finish(fig, "F02", "staircase_knee", pd.DataFrame(rows), meta)


# ================================================================================================== F03
def _test_method_family() -> pd.DataFrame:
    t = pd.read_csv(DETD / "test_detection.csv")
    t = t[t.key.isin(FAMS)][["key", "method", "event_lift", "point_f1", "event_recall", "point_recall_lift", "fpr_untouched"]]
    lv = pd.read_csv(LVCD / "lvc_detection_by_family.csv")
    lv = lv[(lv.method == "LVC") & (lv.set == "test") & lv.key.isin(FAMS)][["key", "method", "event_lift", "point_f1", "event_recall", "point_recall_lift", "fpr_untouched"]]
    d = pd.concat([t, lv], ignore_index=True)
    d["split"] = "TEST"
    return d


def _confirm_method_family() -> pd.DataFrame:
    c = pd.read_csv(HCONF / "detection_by_family.csv")
    c = c[c.key.isin(FAMS)][["key", "method", "event_lift", "point_f1", "event_recall", "point_recall_lift", "fpr_untouched"]].copy()
    c["method"] = c.method.map(CONF_METHOD)
    c["split"] = "CONFIRM"
    return c


def fig_f03() -> FigMeta:
    d = pd.concat([_test_method_family(), _confirm_method_family()], ignore_index=True)
    methods = V2_METHODS + ["LVC", "H5T"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.4))
    fig.subplots_adjust(top=0.865, bottom=0.17, left=0.125, right=0.985, hspace=0.50, wspace=0.04)
    rows = []
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    for r, (metric, ttl, cm) in enumerate((("event_lift", "event-recall lift over the clean twin", DIV), ("point_f1", "point F1", SEQ))):
        for cidx, sp in enumerate(("TEST", "CONFIRM")):
            ax = axes[r, cidx]
            M = np.full((len(methods), len(FAMS)), np.nan)
            T = np.full((len(methods), len(FAMS)), "n/a", dtype=object)
            for i, m in enumerate(methods):
                for j, f in enumerate(FAMS):
                    x = d[(d.split == sp) & (d.method == m) & (d.key == f)]
                    v = float(x[metric].iloc[0]) if len(x) else np.nan
                    M[i, j] = v
                    T[i, j] = "n/a" if not len(x) else "undef"
                    rows.append({"split": sp, "metric": metric, "method": m, "family": f, "group": GROUP_OF_FAM[f], "value": v,
                                 "status": ("not evaluated on this split" if not len(x) else ("undefined (no event / no flag)" if np.isnan(v) else "value")),
                                 "exploratory": m == "H5T"})
            if metric == "event_lift":
                _hm(ax, M, [fam_label(f) for f in FAMS], [SHORT[m] for m in methods], DIV, -1, 1, fmt="{:+.2f}", norm=norm, bold_rows=[8], nan_txt=T, hide_y=bool(cidx))
            else:
                _hm(ax, M, [fam_label(f) for f in FAMS], [SHORT[m] for m in methods], SEQ, 0, 1, bold_rows=[8], nan_txt=T, hide_y=bool(cidx))
            ax.set_title(f"{sp}: {ttl}", loc="left", fontsize=9.2)
    fig.text(0.125, 0.045, "n/a = method not evaluated on this split (CONFIRM froze only QUANT, CONS, LVC and the exploratory H5T; H5T was a DEV-screened hybrid, not run on TEST);  "
             "undef = metric undefined (no true event in the placement or no flag).  Rows below the line: our methods; the hybrid is EXPLORATORY.", fontsize=7.4, color=INK2)
    header(fig, "F03  Detection by method and fault family: event-recall lift and point F1 (TEST | CONFIRM)",
           "G1 honest sensor faults and G2 data attacks on the target channel (never pooled; group in brackets)",
           "V2 detectors and QUANT/CONS: RETRO-WINDOW; LVC: CAUSAL-POINT", "TEST (5 windows) and CONFIRM (4 windows), clients 1 and 3", y=0.985)
    footnote(fig, "Lift = value on the faulty window minus the same detector on its clean twin (C29 definition); H5T is EXPLORATORY (failed the frozen hybrid rule).")
    meta = _mk("F03", "detection_heatmap", "Detection heatmap method x family, TEST and CONFIRM",
               "Quantile is the only effective Olena detector (spike, dropout, noise); LVC alone detects the persistent level faults (step, offset, drift, osc, replay); the exploratory union covers both.",
               ["detection/test_detection.csv", "our_methods/lvc/lvc_detection_by_family.csv", "hybrids/confirm/detection_by_family.csv"],
               "paper_figs.fig_f03", "protocols/c1_freeze.md; protocols/hybrid_freeze.json", "reports/07_DETECTOR_COMPARISON_V2.md; reports/14_CONFIRM_RESULTS.md sec. 3",
               "G1 / G2", "RETRO-WINDOW (V2 detectors); CAUSAL-POINT (LVC)", "TEST + CONFIRM", methods, FAMS, clients=("1", "3"))
    return finish(fig, "F03", "detection_heatmap", pd.DataFrame(rows), meta)


# ================================================================================================== F04
def _macro_test() -> pd.DataFrame:
    d = _test_method_family()
    g = d.groupby("method").agg(mean_event_lift=("event_lift", "mean"), mean_point_recall_lift=("point_recall_lift", "mean"),
                                mean_point_f1=("point_f1", "mean"), n_families=("key", "nunique"))
    return g.reset_index()


def fig_f04() -> FigMeta:
    nat = pd.read_csv(DETD / "natural_fp_v2.csv")
    nat = nat[(nat.scope == "all_w1_25") & (nat.client == 0)].set_index("method").flags_per_1000_rows.to_dict()
    nat["LVC"] = float(pd.read_csv(LVCD / "natural_clean_summary.csv").query("variant == 'LVC'").n_flag.sum()) / 45000 * 1000
    mt = _macro_test()
    mc = pd.read_csv(HCONF / "detection_macro.csv").set_index("method")
    nf = pd.read_csv(HCONF / "natural_flags.csv").query("scope == 'full_series_3clients'").set_index("detector").flags_per_1000_rows.to_dict()
    nf["H5T"] = nf["QUANT"] + nf["LVC"]       # union of two flag sets; with 0 LVC flags it equals QUANT (upper bound otherwise)
    rows = []
    for _, r in mt.iterrows():
        rows.append({"split": "TEST", "method": r.method, "natural_flags_per_1000_rows": nat.get(r.method, np.nan),
                     "mean_point_recall_lift": r.mean_point_recall_lift, "mean_event_lift": r.mean_event_lift, "n_families": r.n_families})
    for k in ("QUANT", "CONS", "LVC", "H5T"):
        rows.append({"split": "CONFIRM", "method": CONF_METHOD[k], "natural_flags_per_1000_rows": nf[k],
                     "mean_point_recall_lift": mc.loc[k, "mean_point_recall_lift"], "mean_event_lift": mc.loc[k, "mean_event_lift"], "n_families": 14})
    df = pd.DataFrame(rows)
    col = {"Quantile Thresholding": BLUE, "Local-Vol Corridor Consensus": ORANGE, "LVC": AQUA, "H5T": VIOLET}
    OFF_L = {"Median / MAD": (6, 5), "AR": (-7, -11), "Adaptive Trend-Deriv-Var": (6, -11), "Isolation Forest": (5, 9), "NMS": (-7, 6),
             "Robust Dyn-Dur": (6, -12), "Quantile Thresholding": (-9, 6), "Local-Vol Corridor Consensus": (3, 13), "LVC": (9, 4)}
    OFF_R = {"Median / MAD": (6, 4), "AR": (-9, -3), "Adaptive Trend-Deriv-Var": (6, -11), "Isolation Forest": (5, 8), "NMS": (-7, -3),
             "Robust Dyn-Dur": (-7, 4), "Quantile Thresholding": (9, 5), "Local-Vol Corridor Consensus": (-9, -10), "LVC": (9, 4)}
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8), sharex=True)
    fig.subplots_adjust(top=0.865, bottom=0.17, left=0.07, right=0.985, wspace=0.14)
    for ax, (ycol, ylab) in zip(axes, (("mean_point_recall_lift", "mean point-recall lift (14 target families)"), ("mean_event_lift", "mean event-recall lift (14 target families)"))):
        _style(ax, "both")
        ax.axhline(0, color=INK3, lw=0.8)
        for _, r in df.iterrows():
            c = col.get(r.method, INK3)
            ex = r.method == "H5T"
            test = r.split == "TEST"
            x = r.natural_flags_per_1000_rows
            ax.scatter([x], [r[ycol]], s=70 if test else 62, marker="o" if test else "D", facecolor=c if test and not ex else "none",
                       edgecolor=c, linewidths=1.5, zorder=3)
            lab_off = OFF_L if ycol == "mean_point_recall_lift" else OFF_R
            if test:
                dx = lab_off.get(r.method, (6, 3))
                ax.annotate(SHORT.get(r.method, r.method).split(" (")[0], (x, r[ycol]), xytext=dx, textcoords="offset points", fontsize=7.4,
                            color=c if c != INK3 else INK2, ha="left" if dx[0] > 0 else "right")
            elif ex:
                ax.annotate("H5T (EXPLORATORY)", (x, r[ycol]), xytext=(9, 3), textcoords="offset points", fontsize=7.4, color=VIOLET, ha="left")
        ax.set_xscale("symlog", linthresh=5)
        ax.set_xlim(-0.6, 400)
        ax.set_xticks([0, 1, 5, 10, 20, 50, 100, 200])
        ax.set_xticklabels(["0", "1", "5", "10", "20", "50", "100", "200"])
        ax.set_xlabel("natural false flags per 1000 rows (clean 3 x 15000-row stream; symlog)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.32, 0.86)
    axes[0].legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=INK3, markeredgecolor=INK3, markersize=8, label="TEST (filled)"),
                            Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor=INK2, markersize=7, label="CONFIRM (hollow diamond: QUANT blue, CONS orange, LVC aqua, H5T violet = EXPLORATORY)")],
                   loc="upper right", frameon=False, fontsize=7.5)
    header(fig, "F04  Natural false flags versus detection lift, per method",
           "G1 + G2 families macro-averaged (14 target families, each family weighted equally; G1/G2 never pooled for any claim, see F03)",
           "V2 detectors RETRO-WINDOW; LVC CAUSAL-POINT", "TEST (filled) and CONFIRM (hollow)", y=0.985)
    footnote(fig, "Top-left is better.  H5T natural flags = QUANT + LVC (LVC has 0).  CONFIRM macro: hybrids/confirm/detection_macro.csv.")
    meta = _mk("F04", "fpr_vs_lift", "False flags on clean data versus mean lift",
               "LVC and Quantile are the only methods with high lift at low false-flag cost; Consensus pays 86 flags/1000 for a lift near zero; Median/MAD, AR, Dyn-Dur and Trend-Deriv-Var flag 130-200/1000 of clean rows.",
               ["detection/natural_fp_v2.csv", "detection/test_detection.csv", "our_methods/lvc/lvc_detection_by_family.csv",
                "our_methods/lvc/natural_clean_summary.csv", "hybrids/confirm/detection_macro.csv", "hybrids/confirm/natural_flags.csv"],
               "paper_figs.fig_f04", "protocols/c1_freeze.md", "reports/07_DETECTOR_COMPARISON_V2.md (Tables natural FP / macro); reports/14_CONFIRM_RESULTS.md sec. 3",
               "G1 + G2 (macro, separate in F03)", "RETRO-WINDOW / CAUSAL-POINT", "TEST + CONFIRM", list(CONF_METHOD.values()) + V2_METHODS[2:], FAMS, clients=("1", "3"))
    return finish(fig, "F04", "fpr_vs_lift", df, meta)


# ================================================================================================== F05
REP_VARIANTS = [("no_repair", "none (input as corrupted)", INK3, "s", "full"),
                ("native", "native repair (CONS mask)", ORANGE, "o", "full"),
                ("mask_quantile_thresholding", "QUANT mask", BLUE, "o", "full"),
                ("mask_lvc", "LVC mask", AQUA, "o", "full"),
                ("lvc_recon", "LVC-recon (EXPLORATORY)", MAGENTA, "D", "none"),
                ("oracle_capped", "oracle mask, cap 20 % (upper bound)", INK, "|", "full"),
                ("oracle_uncapped", "oracle mask, no cap (upper bound)", INK, "_", "full")]


def fig_f05() -> FigMeta:
    t = pd.read_csv(REPD / "test_repair_by_family.csv")
    c = pd.read_csv(HCONF / "repair_by_family.csv")
    rows = []
    for sp, d in (("TEST", t), ("CONFIRM", c)):
        for _, r in d[d.key.isin(FAMS)].iterrows():
            if r.variant in [v[0] for v in REP_VARIANTS]:
                rows.append({"split": sp, "family": r.key, "group": GROUP_OF_FAM[r.key], "variant": r.variant, "rmse_on_corrupted": r.rmse_on_corrupted,
                             "rmse_before": r.rmse_before_on_corrupted, "n_corrupted_rows": r.n_on_corrupted, "n_windows": r.n_windows,
                             "exploratory": r.variant == "lvc_recon", "upper_bound": r.variant.startswith("oracle")})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 7.6), sharey=True)
    fig.subplots_adjust(top=0.865, bottom=0.14, left=0.115, right=0.985, wspace=0.05)
    y = np.arange(len(FAMS))[::-1]
    for ax, sp in zip(axes, ("TEST", "CONFIRM")):
        _style(ax, "x")
        for k, f in enumerate(FAMS):
            if k % 2 == 0:
                ax.axhspan(y[k] - 0.5, y[k] + 0.5, color="#f4f3ef", lw=0, zorder=0)
        for v, lab, col, mk, fill in REP_VARIANTS:
            d = df[(df.split == sp) & (df.variant == v)].set_index("family")
            xs = [d.rmse_on_corrupted.get(f, np.nan) for f in FAMS]
            if mk in "|_":
                ax.scatter(xs, y, s=90, marker=mk, color=col, linewidths=1.6, zorder=3, label=lab)
            else:
                ax.scatter(xs, y, s=44, marker=mk, facecolor=col if fill == "full" else "none", edgecolor=col, linewidths=1.3, zorder=3, label=lab)
        ax.set_xscale("log")
        ax.set_xlim(0.04, 150)
        ax.set_xlabel("RMSE vs the clean window on the corrupted rows (levels; log scale; lower is better)")
        ax.set_title(f"{sp}" + ("  (no LVC repair variants exist on TEST: not run)" if sp == "TEST" else "  (clients 1 and 3, 4 windows)"), loc="left", fontsize=9.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([fam_label(f) for f in FAMS], fontsize=7.8)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 0.03))
    header(fig, "F05  Repair: RMSE on the corrupted rows before / after repair, per fault family",
           "G1 honest faults and G2 data attacks (group in brackets), target channel only", "RETRO-WINDOW (repair of a complete 600-row window)", "TEST | CONFIRM", y=0.985)
    footnote(fig, "'none' = RMSE before repair.  Oracle rows use the truth mask (upper bounds, not deployable).  LVC-recon is EXPLORATORY (uses the untouched voltage).")
    meta = _mk("F05", "repair_rmse", "Repair RMSE on corrupted rows per family and repair variant",
               "Mask-driven repair only helps abrupt faults (spike, dropout); for persistent level faults neither the native nor any mask repair beats the input - only the oracle (uncapped) or the exploratory V-based reconstruction does.",
               ["repair/test_repair_by_family.csv", "hybrids/confirm/repair_by_family.csv"], "paper_figs.fig_f05",
               "protocols/c1_freeze.md; olena30/repair_bench.py (repair_window_hybrid, cap 20 %)",
               "reports/08_REPAIR_COMPARISON_V2.md; reports/14_CONFIRM_RESULTS.md sec. 4", "G1 / G2", "RETRO-WINDOW", "TEST + CONFIRM",
               ["native", "QUANT", "LVC", "LVC-recon (exploratory)", "oracle cap", "oracle no cap"], FAMS, clients=("1", "3"))
    return finish(fig, "F05", "repair_rmse", df, meta)


# ================================================================================================== F06
POLICIES = [("CONS", "CONS (native repair)", ORANGE, "o", False), ("QUANT", "QUANT", BLUE, "o", False), ("LVC", "LVC", AQUA, "o", False),
            ("H5T", "H5T (EXPLORATORY)", VIOLET, "D", True), ("LVC_RECON", "LVC-recon (EXPLORATORY)", MAGENTA, "D", True)]
POL_REPVAR = {"CONS": "native", "QUANT": "mask_quantile_thresholding", "LVC": "mask_lvc", "H5T": "mask_h5t", "LVC_RECON": "lvc_recon"}
FL_FAMS = ["spike_a8", "dropout_0", "step_p5", "drift_p4", "offset_p2"]


def fig_f06() -> FigMeta:
    cd = pd.read_csv(FLC / "confirm_fl_clean_degradation.csv")
    cd = cd[(cd.group == "all_clients") & (cd.metric == "net2")].set_index("policy")
    ct = pd.read_csv(HCONF / "repair_clean_twin_summary.csv")
    ct = ct[ct.scope == "all_windows_3clients"].set_index("variant")
    rs = pd.read_csv(FLC / "confirm_fl_ratio_summary.csv")
    rs = rs[(rs.group == "c1_attacked") & (rs.set == "INJ") & (rs.metric == "net2")]
    rows, gm = [], []
    for pol, lab, _c, _m, ex in POLICIES:
        for f in FL_FAMS:
            r = rs[(rs.policy == pol) & (rs.scenario == f)].iloc[0]
            rows.append({"policy": pol, "label": lab, "family": f, "group": GROUP_OF_FAM[f],
                         "clean_net2_mse_ratio": cd.loc[pol, "ratio"], "clean_net2_ci_lo": cd.loc[pol, "ci_lo"], "clean_net2_ci_hi": cd.loc[pol, "ci_hi"],
                         "clean_changed_rows_per_1000": ct.loc[POL_REPVAR[pol], "changed_rows_per_1000"],
                         "fault_net2_ratio_to_clean_run": r.ratio, "fault_ci_lo": r.ci_lo, "fault_ci_hi": r.ci_hi, "exploratory": ex})
    df = pd.DataFrame(rows)
    for pol, *_ in POLICIES:
        for g in ("G1", "G2"):
            d = df[(df.policy == pol) & (df.group == g)]
            gm.append({"policy": pol, "group": g, "families": "|".join(d.family), "geo_mean_fault_ratio": float(np.exp(np.log(d.fault_net2_ratio_to_clean_run).mean())),
                       "clean_net2_mse_ratio": d.clean_net2_mse_ratio.iloc[0], "clean_changed_rows_per_1000": d.clean_changed_rows_per_1000.iloc[0]})
    G = pd.DataFrame(gm)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), sharey="row")
    fig.subplots_adjust(top=0.865, bottom=0.115, left=0.085, right=0.985, hspace=0.30, wspace=0.07)
    mk = {"spike_a8": "o", "dropout_0": "s", "step_p5": "^", "drift_p4": "v", "offset_p2": "P"}
    for r_, g in enumerate(("G1", "G2")):
        for c_, (xc, xl) in enumerate((("clean_net2_mse_ratio", "clean-data Net2 MSE / native clean-run Net2 MSE (all clients; 1 = no harm)"),
                                       ("clean_changed_rows_per_1000", "clean rows rewritten by the repair per 1000 rows (3 x 15000-row clean stream)"))):
            ax = axes[r_, c_]
            _style(ax, "both")
            for pol, lab, col, m_, ex in POLICIES:
                d = df[(df.policy == pol) & (df.group == g)]
                gg = G[(G.policy == pol) & (G.group == g)].iloc[0]
                x0 = d[xc].iloc[0]
                ax.plot([x0, x0], [d.fault_net2_ratio_to_clean_run.min(), d.fault_net2_ratio_to_clean_run.max()], color=col, lw=0.9, alpha=0.6, zorder=2)
                for _, q in d.iterrows():
                    ax.scatter([x0], [q.fault_net2_ratio_to_clean_run], s=26, marker=mk[q.family], facecolor="none", edgecolor=col, linewidths=1.0, zorder=3)
                ax.scatter([x0], [gg.geo_mean_fault_ratio], s=78, marker=m_, facecolor="none" if ex else col, edgecolor=col, linewidths=1.7, zorder=4)
                if c_ == 0:
                    ax.annotate(lab.split(" (")[0] + (" (expl.)" if ex else ""), (x0, gg.geo_mean_fault_ratio), xytext=(7, 5 if pol != "H5T" else -11),
                                textcoords="offset points", fontsize=7.5, color=col)
                if c_ == 1:
                    ax.annotate(lab.split(" (")[0] + (" (expl.)" if ex else ""), (x0, gg.geo_mean_fault_ratio), xytext=(7, 5 if pol not in ("H5T", "LVC_RECON") else -11),
                                textcoords="offset points", fontsize=7.5, color=col)
            ax.axhline(1, color=INK3, lw=0.8)
            ax.set_yscale("log")
            if c_ == 0:
                ax.axvline(1, color=INK3, lw=0.8)
                ax.set_xlim(0.93, 1.12)
            else:
                ax.set_xlim(-6, 92)
            ax.set_xlabel(xl if r_ == 1 else "")
            if c_ == 0:
                ax.set_ylabel(f"{g}: Net2 MSE under fault /\nclean run (injected windows, client 1; log)")
            fam_in = [f for f in FL_FAMS if GROUP_OF_FAM[f] == g]
            ax.set_title(f"{g} families: {', '.join(fam_in)}", loc="left", fontsize=8.8)
    hh = [Line2D([0], [0], marker=mk[f], color="w", markerfacecolor="none", markeredgecolor=INK2, markersize=6, label=f) for f in FL_FAMS]
    hh.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=INK2, markeredgecolor=INK2, markersize=9, label="geometric mean over the group's families"))
    fig.legend(handles=hh, loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.53, 0.03))
    header(fig, "F06  Clean-data cost versus robustness under faults, per repair policy",
           "G1 (spike, dropout, step) and G2 (drift, offset) shown in separate rows, never pooled", "RETRO-WINDOW (policy flags) -> Net2 trained on repaired windows", "CONFIRM (FedAvg, seeds 42 and 1042)", y=0.985)
    footnote(fig, "Bottom-left is best (no clean harm, small fault ratio).  Hollow diamonds = EXPLORATORY policies.  Fault ratio CIs: confirm_fl_ratio_summary.csv (A30-1).")
    meta = _mk("F06", "clean_utility_vs_robustness", "Clean-data degradation versus robustness under faults per policy",
               "No policy is both harmless on clean data and robust: CONS rewrites 78 clean rows/1000, QUANT costs about +5 % clean Net2 MSE, LVC costs nothing but does not help spikes/dropouts; only exploratory LVC-recon fixes the level faults.",
               ["sensor_attacks/confirm_fl/confirm_fl_clean_degradation.csv", "sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv",
                "hybrids/confirm/repair_clean_twin_summary.csv"], "paper_figs.fig_f06", "protocols/c1_freeze.md (hypothesis c)",
               "reports/14_CONFIRM_RESULTS.md sec. 5.1 and 5.3", "G1 / G2", "RETRO-WINDOW", "CONFIRM", [p[1] for p in POLICIES], FL_FAMS, clients=("1",), modes=("fedavg",))
    return finish(fig, "F06", "clean_utility_vs_robustness", df, meta, extra={"group_geo_mean": G})


# ================================================================================================== F07
def fig_f07() -> FigMeta:
    s = pd.read_csv(STAT / "forecast_summary_vs_persistence.csv")
    s = s[(s.client == "ALL") & (s.metric == "mse_all") & s.predictor.isin(["net1", "net2", "net3", "persist", "med5"])]
    rc = pd.read_csv(STAT / "forecast_retro_vs_causal.csv")
    rc = rc[(rc.client == "ALL") & (rc.metric == "mse_all") & (rc.contrast == "vs_persist") & rc.variant.isin(["retro", "causal"])]
    modes = ["local_only", "fedavg", "fedprox_inv_loss"]
    preds = [("net1", "Net1 (raw input)", BLUE, "o"), ("net2", "Net2 (repaired-data training)", ORANGE, "s"), ("net3", "Net3 (server-side FedAvg)", AQUA, "^"),
             ("persist", "persistence y[t-1]", INK2, "D"), ("med5", "median5", VIOLET, "v")]
    A = s.rename(columns={"mean": "mse_all_valid", "mean_lo": "ci_lo", "mean_hi": "ci_hi"})[["mode", "predictor", "label", "mse_all_valid", "ci_lo", "ci_hi", "ratio", "n_seeds", "n_windows_per_seed"]]
    B = rc.rename(columns={"mean": "mse_all_valid"})[["mode", "net", "variant", "mse_all_valid", "ref_mean", "ratio", "ratio_lo", "ratio_hi"]]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.065, right=0.985, wspace=0.17)
    ax = axes[0]
    _style(ax, "y")
    for mi, m in enumerate(modes):
        for pi, (p, lab, col, mk) in enumerate(preds):
            r = A[(A["mode"] == m) & (A.predictor == p)].iloc[0]
            x = mi + (pi - 2) * 0.13
            ax.errorbar([x], [r.mse_all_valid], yerr=[[r.mse_all_valid - r.ci_lo], [r.ci_hi - r.mse_all_valid]], fmt=mk, color=col, ms=6.5, capsize=2.5, lw=1.1, zorder=3,
                        label=lab if mi == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["local_only", "fedavg", "fedprox_inv_loss"])
    ax.set_ylabel("MSE on all valid rows (levels^2; mean with A30-1 CI)")
    ax.set_ylim(0.09, 0.22)
    ax.set_title("(a) all-valid-row MSE, all clients, 3 seeds x 24 OOS windows (median5 is a causal-point baseline)", loc="left", fontsize=8.4)
    ax.legend(frameon=False, fontsize=7.6, loc="center left", ncol=2, bbox_to_anchor=(0.0, 0.62))
    ax = axes[1]
    _style(ax, "y")
    nets = [("net1", "Net1", BLUE, "o"), ("net2", "Net2", ORANGE, "s"), ("net3", "Net3", AQUA, "^")]
    for mi, m in enumerate(modes):
        for ni, (n, lab, col, mk) in enumerate(nets):
            for vi, (v, vl, fill) in enumerate((("retro", "RETRO-WINDOW", True), ("causal", "CAUSAL-POINT", False))):
                r = B[(B["mode"] == m) & (B.net == n) & (B.variant == v)].iloc[0]
                x = mi + (ni - 1) * 0.26 + (vi - 0.5) * 0.10
                ax.errorbar([x], [r.ratio], yerr=[[r.ratio - r.ratio_lo], [r.ratio_hi - r.ratio]], fmt=mk, color=col, mfc=col if fill else "none", ms=6, capsize=2.2, lw=1.0, zorder=3)
    ax.axhline(1.0, color=INK2, lw=0.9)
    ax.text(-0.42, 1.003, "persistence = 1", fontsize=7.2, color=INK2, ha="left", va="bottom")
    ax.set_xticks(range(3))
    ax.set_xticklabels(modes)
    ax.set_ylabel("MSE ratio to persistence (all valid rows; CI A30-1)")
    ax.set_title("(b) retrospective (filled) vs pointwise-causal (hollow) evaluation", loc="left", fontsize=8.4)
    hh = [Line2D([0], [0], marker=mk, color="w", markerfacecolor=col, markeredgecolor=col, markersize=7, label=lab) for _, lab, col, mk in nets]
    hh += [Line2D([0], [0], marker="o", color="w", markerfacecolor=INK2, markeredgecolor=INK2, markersize=7, label="RETRO-WINDOW (filled)"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=INK2, markersize=7, label="CAUSAL-POINT (hollow)")]
    ax.legend(handles=hh, frameon=False, fontsize=7.6, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 0.99))
    ax.set_ylim(0.88, 1.20)
    header(fig, "F07  Forecasting: Net1 / Net2 / Net3 versus persistence and median5, retrospective versus causal",
           "natural clean data (no fault): none", "RETRO-WINDOW (networks, native) and CAUSAL-POINT (causal variant, baselines)", "all 24 out-of-sample windows (no split)", y=0.985)
    fig.text(0.065, 0.065, "Persistence is exactly 0 on plateau rows (all-valid MSE of persistence is carried by the transition rows only); no network-vs-persistence CI excludes 0 after A30-1.", fontsize=7.8, color=INK2)
    footnote(fig, "Source: statistics/forecast_summary_vs_persistence.csv, forecast_retro_vs_causal.csv.")
    meta = _mk("F07", "forecast_mse_networks_persistence", "Forecast MSE of networks vs persistence and median5, retro vs causal",
               "No network beats persistence on all valid rows (ratios 0.95-0.98 retrospective, 0.99-1.02 causal, CIs include 1); median5 is far worse; the LSTMs' retrospective edge is smaller than the seed/window noise.",
               ["statistics/forecast_summary_vs_persistence.csv", "statistics/forecast_retro_vs_causal.csv"], "paper_figs.fig_f07",
               "protocols/stats_amendment_A30-1.md (block bootstrap CIs)", "reports/06_CLEAN_FORECASTING_V2.md", "none (natural data)",
               "RETRO-WINDOW and CAUSAL-POINT", "natural (no split)", ["Net1", "Net2", "Net3", "persistence", "median5"], [], clients=("ALL",), modes=modes)
    return finish(fig, "F07", "forecast_mse_networks_persistence", pd.concat([A.assign(panel="a_mse_levels2"), B.assign(panel="b_retro_vs_causal")], ignore_index=True), meta)


# ================================================================================================== F08
def fig_f08() -> FigMeta:
    d = pd.read_csv(C30 / "figure_data" / "forecasting" / "fig_b_historical_cases_scale_loss_mse.csv")
    cls = pd.read_csv(C30 / "forecasting" / "historical_cases_classification.csv").set_index("case")
    cases = ["A", "B", "C", "D", "E"]
    fig, axes = plt.subplots(3, 5, figsize=(15.0, 8.8), sharex=True)
    fig.subplots_adjust(top=0.855, bottom=0.12, left=0.065, right=0.985, hspace=0.20, wspace=0.27)
    vcol = {"C29": ORANGE, "V2": BLUE}
    for j, cs in enumerate(cases):
        x = d[d.case == cs]
        k0 = int(x.case_k0.iloc[0])
        cstep = int(x.case_step.iloc[0])
        for i, (col, yl, logy) in enumerate((("rep_scale", "robust scale of the repaired window\n(levels)", True), ("net2_train_loss", "Net2 train loss\n(scaled units)", True),
                                             ("net2_all_mse", "Net2 all-valid window MSE\n(levels^2)", False))):
            ax = axes[i, j]
            _style(ax, "y")
            for v in ("C29", "V2"):
                q = x[x.version == v].sort_values("step")
                ax.plot(q.step, q[col], color=vcol[v], lw=1.3, marker="o", ms=2.6, label=v if (i == 0 and j == 0) else None)
            if i == 2:
                q = x[x.version == "V2"].sort_values("step")
                ax.plot(q.step, q.pers_all_mse, color=INK2, lw=1.0, ls="--", label="persistence" if j == 0 else None)
            ax.axvline(cstep, color=RED, lw=0.9, ls=":")
            if logy:
                ax.set_yscale("log")
            if j == 0:
                ax.set_ylabel(yl, fontsize=7.8)
            if i == 0:
                ax.set_title(f"case {cs}: client {int(x.client.iloc[0])}, seed {int(x.seed.iloc[0])}\n{cls.loc[cs, 'label']} (V2)", fontsize=8, loc="left")
            if i == 2:
                ax.set_xlabel("FL step (window)")
    hh = [Line2D([0], [0], color=ORANGE, lw=1.4, marker="o", ms=3, label="Change 29 native (13-detector Consensus, 3-level scale)"),
          Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=3, label="Change 30 V2 (scale floor MAD+IQR+0.25 std)"),
          Line2D([0], [0], color=INK2, lw=1.0, ls="--", label="persistence (V2 run)"), Line2D([0], [0], color=RED, lw=0.9, ls=":", label="spike window of the case")]
    fig.legend(handles=hh, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.52, 0.035))
    header(fig, "F08  Historical spike cases: robust scale, training loss and window MSE, Change 29 versus V2",
           "none (natural clean data; the C29 'spikes' arose without any attack)", "RETRO-WINDOW (Net2 evaluated on its own window)", "natural (5 historical cases, mode local_only)", y=0.985)
    mn29, mn30 = float(d[d.version == "C29"].rep_scale.min()), float(d[d.version == "V2"].rep_scale.min())
    footnote(fig, f"C29 repaired-window scale collapses (min {mn29:.1e}) and the Net2 train loss explodes (up to {d[d.version == 'C29'].net2_train_loss.max():.1e}); V2 keeps the scale >= {mn30:.3f} "
                  "and resolves 4 of 5 cases (case B partially: natural knee window, step 25).")
    meta = _mk("F08", "spikes_scale_history", "Robust scale, train loss, window MSE around historical spike cases",
               "In Change 29 the repaired-window scale collapsed to about 1e-4 and the Net2 training loss exploded (1e5-1e7); V2's scale floor removes the collapse (4/5 cases RESOLVED); the remaining case is the natural client-2 knee window.",
               ["figure_data/forecasting/fig_b_historical_cases_scale_loss_mse.csv", "forecasting/historical_cases_classification.csv"],
               "paper_figs.fig_f08", "forecasting/spike_predeclare.md", "reports/05_SPIKE_ROOT_CAUSE_V2.md", "none (natural data)", "RETRO-WINDOW",
               "natural (no split)", ["Net2", "persistence"], [], clients=("2", "3"), modes=("local_only",))
    return finish(fig, "F08", "spikes_scale_history", d, meta)


# ================================================================================================== F09
TV_GROUPS = [("G2-oblivious", "G2 oblivious"), ("G1-honest", "G1 honest"), ("G2-adaptive", "G2 adaptive")]


def _tv_olena_best(P: pd.DataFrame) -> str:
    o = P[(P.method.str.startswith("olena_v2:")) & (P.set == "dev") & (P.truth == "union")]
    return o.groupby("method").event_f1.mean().sort_values(ascending=False).index[0]


def fig_f09() -> FigMeta:
    P = pd.read_csv(TRV / "trackv_detection_pooled.csv")
    best = _tv_olena_best(P)
    arms = [("rcx_union", "loso", "RCX8 gate union", BLUE), ("vg8_cs99", "loso", "VG8 gate", AQUA),
            (best, "none", f"Olena-V2-on-V, DEV-best ({best.split(':')[1]})", ORANGE),
            ("olena_v2:Local-Vol Corridor Consensus", "none", "Consensus-on-V", YELLOW)]
    rows = []
    for st in ("test", "dev"):
        for g, gl in TV_GROUPS:
            for m, cal, lab, _c in arms:
                d = P[(P.set == st) & (P.group == g) & (P.method == m) & (P.cal == cal) & (P.truth == "union")]
                rows.append({"panel": "detection", "split": st.upper(), "group": g, "arm": lab, "event_lift": d.event_lift.mean(), "point_f1": d.point_f1.mean(),
                             "n_scenarios": d.scenario.nunique(), "n_events_total": int(d.n_true_events.sum())})
    D = pd.DataFrame(rows)
    F = pd.read_csv(TRV / "trackv_forecast_summary.csv")
    F = F[F.set == "test"]
    frows = []
    for g, gl in TV_GROUPS:
        d = F[F.group == g]
        for a, al in (("raw", "raw ridge"), ("vfree", "V-free"), ("RCX8", "RCX8"), ("ATX48", "ATX48"), ("VG8", "VG8")):
            q = d[d.arm == a]
            frows.append({"panel": "forecast", "split": "TEST", "group": g, "arm": al, "mae_attacked_mV": q.mae_attacked.mean(), "mae_clean_mV": q.mae_clean.mean(),
                          "n_scenarios": q.scenario.nunique()})
        frows.append({"panel": "forecast", "split": "TEST", "group": g, "arm": "persistence", "mae_attacked_mV": d.persistence_mae.mean(), "mae_clean_mV": d.persistence_mae.mean(),
                      "n_scenarios": d.scenario.nunique()})
    Fd = pd.DataFrame(frows)
    N = pd.read_csv(TRV / "trackv_natural_clean.csv")
    nrows = []
    for m, cal, lab, _c in arms:
        for c in (1, 2, 3):
            q = N[(N.method == m) & (N.cal == cal) & (N.client == c)]
            nrows.append({"panel": "natural_fp", "arm": lab, "client": c, "flags_per_1000_rows": float(q.flags_per_1000_rows.iloc[0])})
    Nd = pd.DataFrame(nrows)
    fig = plt.figure(figsize=(14.6, 9.4))
    gs = fig.add_gridspec(2, 3, top=0.865, bottom=0.12, left=0.06, right=0.985, hspace=0.42, wspace=0.24)
    colors = [a[3] for a in arms]
    for k, (col, ttl) in enumerate((("event_lift", "(a) event-recall lift (TEST; mean over the group's scenarios)"), ("point_f1", "(b) point F1 (TEST)"))):
        ax = fig.add_subplot(gs[0, k])
        _style(ax, "y")
        for gi, (g, gl) in enumerate(TV_GROUPS):
            for ai, (m, cal, lab, c) in enumerate(arms):
                v = D[(D.split == "TEST") & (D.group == g) & (D.arm == lab)][col].iloc[0]
                x = gi + (ai - 1.5) * 0.19
                ax.bar(x, v, width=0.17, color=c, label=lab if gi == 0 else None, zorder=3)
                ax.text(x, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK2)
                dv = D[(D.split == "DEV") & (D.group == g) & (D.arm == lab)][col].iloc[0]
                ax.scatter([x], [dv], s=14, marker="_", color=INK, linewidths=1.2, zorder=4)
        ax.axhline(0, color=INK3, lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels([g[1] for g in TV_GROUPS])
        ax.set_ylim(-0.25, 1.38)
        ax.set_title(ttl, loc="left", fontsize=8.6)
    axes_l = fig.axes[0]
    axes_l.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    ax.text(0, 0.98, "Track T (Olena's target channel): N/A", fontsize=10, weight="bold", va="top", color=INK)
    ax.text(0, 0.88, "RCX8 / ATX48 / VG8 never read the target channel,\nso they cannot detect or repair any Track T fault\n(see F03, F05 for Track T).  This figure covers\nTrack V only: tampering with V, I, speed, wheels\nwhile the target is untouched.\n\n"
            "Black ticks in (a), (b) = DEV value (arms were\ndeveloped and tuned on these same three sessions:\n'transferred frozen', not independent validation).\n\n"
            "8-10 whole-window events per scenario cell;\nno confidence intervals (event metric credits the\nreturn step: S3 lift 1.00 with point F1 0.00).", fontsize=8.0, va="top", color=INK2)
    ax = fig.add_subplot(gs[1, 0:2])
    _style(ax, "y")
    farms = [("raw", "raw ridge", INK3), ("vfree", "V-free", GREEN), ("RCX8", "RCX8", BLUE), ("ATX48", "ATX48", VIOLET), ("VG8", "VG8", AQUA), ("persistence", "persistence", INK)]
    for gi, (g, gl) in enumerate(TV_GROUPS):
        for ai, (a, al, c) in enumerate(farms):
            v = Fd[(Fd.group == g) & (Fd.arm == al)].mae_attacked_mV.iloc[0]
            x = gi + (ai - 2.5) * 0.14
            if a == "persistence":
                ax.scatter([x], [v], s=60, marker="_", color=c, linewidths=2.2, zorder=4, label=al if gi == 0 else None)
            else:
                ax.scatter([x], [v], s=42, marker="o", color=c, zorder=3, label=al if gi == 0 else None)
            ax.text(x, v * 1.07, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(55, 3000)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[1] for g in TV_GROUPS])
    ax.set_ylabel("dV(t+60 s) MAE on attacked rows (mV; log)")
    ax.set_title("(c) forecasting MAE (TEST, mean over the group's scenarios; clean MAE: raw 76.6, V-free 79.8, RCX8 76.6, ATX48 83.7, VG8 79.8, persistence 150.7)", loc="left", fontsize=8.0)
    ax.legend(frameon=False, fontsize=7.2, ncol=6, loc="upper center")
    ax = fig.add_subplot(gs[1, 2])
    _style(ax, "y")
    for ai, (m, cal, lab, c) in enumerate(arms):
        q = Nd[Nd.arm == lab]
        ax.scatter(np.full(3, ai) + np.array([-0.12, 0, 0.12]), q.flags_per_1000_rows, s=30, color=c, zorder=3)
        ax.text(ai, q.flags_per_1000_rows.max() + 4, f"mean {q.flags_per_1000_rows.mean():.0f}", ha="center", fontsize=6.6, color=INK2)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(["RCX8\nunion", "VG8", "V2-on-V\nbest", "Consensus\non-V"], fontsize=7.4)
    ax.set_ylabel("natural false flags / 1000 rows (3 clients)")
    ax.set_title("(d) natural clean stream (dots = clients 1-3)", loc="left", fontsize=8.6)
    header(fig, "F09  Track V: RCX8 / VG8 gates versus Olena's V2 detectors applied to V (detection and forecasting)",
           "G2 oblivious / G1 honest / G2 adaptive tampering of V, I, speed (separated; never pooled); Track T: N/A", "CAUSAL-POINT gates (row flags); V2 detectors RETRO-WINDOW", "TEST (DEV ticks), sessions of one AGV", y=0.985)
    footnote(fig, "LOSO-calibrated gates (clients other than the evaluated one).  Source: our_methods/trackv/*.csv.")
    meta = _mk("F09", "olena_vs_rcx_atx_vg8", "Track V: Olena V2 detectors versus RCX8 / VG8 gates",
               "RCX8 gates detect V/I/speed tampering that Olena's detectors applied to V cannot (event lift 0.70-1.00 vs ~0.07) and keep dV forecasting within +7 mV of clean on V-only attacks; adaptive attacks push every arm above persistence.",
               ["our_methods/trackv/trackv_detection_pooled.csv", "our_methods/trackv/trackv_forecast_summary.csv", "our_methods/trackv/trackv_natural_clean.csv"],
               "paper_figs.fig_f09", "reports/11_OUR_METHODS_PORTABILITY_AUDIT.md (transferred frozen; same sessions)", "reports/12_OUR_METHODS_INDEPENDENT.md Part 2",
               "G2 oblivious / G1 honest / G2 adaptive (Track V)", "CAUSAL-POINT (gates); RETRO-WINDOW (V2 on V)", "DEV + TEST (CONFIRM NOT RUN by freeze)",
               ["RCX8", "VG8", "Olena V2 on V", "Consensus on V"], [], modes=())
    return finish(fig, "F09", "olena_vs_rcx_atx_vg8", pd.concat([D, Fd, Nd], ignore_index=True, sort=False), meta)


# ================================================================================================== F10
def fig_f10() -> FigMeta:
    R = pd.read_csv(HYB / "rule_evaluation.csv")
    R = R[R.variant == "primary"].copy()
    R["label"] = R.track + ":" + R.hybrid + "  (" + R.components + ")"
    C = pd.read_csv(HCONF / "detection_by_family.csv")
    C = C[C.key.isin(FAMS) & C.method.isin(["QUANT", "LVC", "H5T"])]
    crows = C[["key", "group", "method", "event_lift", "point_f1", "event_recall"]].rename(columns={"key": "family", "group": "threat_group"})
    crows["exploratory"] = crows.method == "H5T"
    fig = plt.figure(figsize=(15.0, 8.6))
    gs = fig.add_gridspec(2, 2, top=0.865, bottom=0.12, left=0.20, right=0.985, hspace=0.45, wspace=0.12, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[:, 0])
    _style(ax, "x")
    y = np.arange(len(R))[::-1]
    ax.barh(y + 0.18, R.mean_lift_best, height=0.32, color=INK3, label="best component (DEV mean event lift)", zorder=3)
    ax.barh(y - 0.18, R.mean_lift_hybrid, height=0.32, color=VIOLET, label="hybrid (union of the two flag sets)", zorder=3)
    for yi, (_, r) in zip(y, R.iterrows()):
        marks = "   ".join(f"{n}:{'pass' if bool(r[c]) else 'FAIL'}" for n, c in (("(1) lift", "crit1_event_lift"), ("(2) clean FPR", "crit2_clean_fpr"), ("(3) knee", "crit3_knee")))
        ax.text(max(r.mean_lift_best, r.mean_lift_hybrid, 0) + 0.02, yi, f"{marks}   -> {'PASS' if bool(r.passes_rule) else 'FAIL'}", va="center", fontsize=6.9, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(R.label, fontsize=7.4)
    ax.set_xlim(-0.12, 1.8)
    ax.axvline(0, color=INK3, lw=0.8)
    ax.set_xlabel("DEV mean event-recall lift over the rule's families (1.0 = every event flagged beyond the clean twin)")
    ax.legend(frameon=False, fontsize=7.4, loc="lower right")
    ax.set_title("(a) frozen DEV rule: criteria (1) lift gain, (2) clean FPR, (3) knee", loc="left", fontsize=8.4)
    for k, (col, ttl) in enumerate((("event_lift", "(b) CONFIRM event-recall lift per family (EXPLORATORY H5T vs components)"), ("point_f1", "(c) CONFIRM point F1 per family"))):
        ax = fig.add_subplot(gs[k, 1])
        _style(ax, "y")
        for mi, (m, lab, c, mk, fill) in enumerate((("QUANT", "QUANT", BLUE, "o", True), ("LVC", "LVC", AQUA, "s", True), ("H5T", "H5T = QUANT or LVC (EXPLORATORY)", VIOLET, "D", False))):
            q = crows[crows.method == m].set_index("family")
            xs = np.arange(len(FAMS)) + (mi - 1) * 0.2
            ax.scatter(xs, [q[col].get(f, np.nan) for f in FAMS], s=38, marker=mk, facecolor=c if fill else "none", edgecolor=c, linewidths=1.4, zorder=3, label=lab)
        ax.set_xticks(range(len(FAMS)))
        ax.set_xticklabels([fam_label(f) for f in FAMS] if k == 1 else [], rotation=62, ha="right", fontsize=7)
        ax.axhline(0, color=INK3, lw=0.8)
        ax.set_ylim(-0.4 if col == "event_lift" else -0.05, 1.08)
        ax.set_title(ttl, loc="left", fontsize=8.4)
        if k == 0:
            ax.legend(frameon=False, fontsize=7.4, ncol=3, loc="lower center")
    header(fig, "F10  Hybrids versus their components: frozen DEV rule (all FAIL) and exploratory CONFIRM comparison",
           "G1 + G2 families (groups in brackets); DEV rule on the target channel (Track T) and sensor channels (Track V)", "RETRO-WINDOW (QUANT, CONS); CAUSAL-POINT (LVC)", "DEV (rule) | CONFIRM (exploratory H5T)", y=0.985)
    footnote(fig, "NO-GO: none of the 6 predeclared hybrids passes the frozen rule (protocols/hybrid_freeze.json); H5T on CONFIRM is descriptive only and carries no claim.")
    meta = _mk("F10", "hybrid_vs_components", "Hybrids versus components: DEV rule and CONFIRM exploratory",
               "No predeclared hybrid beats its best component under the frozen rule; QUANT and LVC are complementary by family (the exploratory union has the best CONFIRM macro lift) but the union pays the natural alarms of Quantile.",
               ["hybrids/rule_evaluation.csv", "hybrids/confirm/detection_by_family.csv", "protocols/hybrid_freeze.json"], "paper_figs.fig_f10",
               "protocols/hybrid_predeclare.md; protocols/hybrid_rule_interpretation.md; protocols/hybrid_freeze.json", "hybrids/DEV_SCREEN.md; reports/14_CONFIRM_RESULTS.md sec. 3; reports/12_OUR_METHODS_INDEPENDENT.md",
               "G1 / G2", "RETRO-WINDOW / CAUSAL-POINT", "DEV + CONFIRM", ["H5T", "QUANT", "LVC", "H5", "H6", "H7", "H8", "H7T"], FAMS, clients=("1", "3"))
    df = pd.concat([R[["track", "hybrid", "components", "best_component", "mean_lift_hybrid", "mean_lift_best", "crit1_event_lift", "crit2_clean_fpr", "crit3_knee", "passes_rule",
                       "shortlisted"]].assign(panel="a_dev_rule"), crows.assign(panel="bc_confirm_exploratory")], ignore_index=True, sort=False)
    return finish(fig, "F10", "hybrid_vs_components", df, meta)


# ================================================================================================== F11
def worst_case_windows() -> pd.DataFrame:
    """Per (mode, client, net): the window (seed, step) with the highest MSE ratio to persistence (all valid rows).

    Derived from clean_data/forecast_cells_long.parquet (3 seeds x 24 OOS windows x 3 clients x 3 modes; predictor net1/2/3/persist).
    Windows where persistence MSE is 0 are excluded (ratio undefined) and counted."""
    f = pd.read_parquet(CLEAN / "forecast_cells_long.parquet")
    p = f[f.predictor == "persist"][["mode", "seed", "client", "step", "mse_all"]].rename(columns={"mse_all": "pers"})
    out = []
    for n in ("net1", "net2", "net3"):
        q = f[f.predictor == n][["mode", "seed", "client", "step", "mse_all"]].merge(p, on=["mode", "seed", "client", "step"])
        q["n_zero_persist"] = q.pers <= 1e-12
        for (m, c), g in q.groupby(["mode", "client"]):
            ok = g[~g.n_zero_persist].copy()
            ok["ratio"] = ok.mse_all / ok.pers
            w = ok.loc[ok.ratio.idxmax()]
            out.append({"mode": m, "client": int(c), "net": n, "worst_ratio_to_persistence": w.ratio, "worst_seed": int(w.seed), "worst_step": int(w.step),
                        "worst_net_mse": w.mse_all, "worst_persist_mse": w.pers, "p95_ratio": float(ok.ratio.quantile(0.95)), "median_ratio": float(ok.ratio.median()),
                        "n_windows": int(len(ok)), "n_windows_persist_zero_excluded": int(g.n_zero_persist.sum())})
    return pd.DataFrame(out)


def fig_f11() -> FigMeta:
    W = worst_case_windows()
    t = pd.read_csv(DETD / "test_detection_by_client.csv")
    lv = pd.read_csv(LVCD / "lvc_detection_by_client.csv")
    lv = lv[(lv.method == "LVC") & (lv.set == "test")] if "set" in lv.columns else lv[lv.method == "LVC"]
    cols = ["key", "method", "client", "event_recall", "event_lift", "point_f1", "n_true_events"]
    d = pd.concat([t[t.key.isin(FAMS)][cols], lv[lv.key.isin(FAMS)][cols]], ignore_index=True)
    d["group"] = d.key.map(GROUP_OF_FAM)
    meths = V2_METHODS + ["LVC"]
    rows = []
    for (g, m, c), q in d.groupby(["group", "method", "client"]):
        q = q.dropna(subset=["event_recall"])
        if len(q):
            w = q.loc[q.event_recall.idxmin()]
            rows.append({"group": g, "method": m, "client": int(c), "worst_family": w.key, "worst_event_recall": w.event_recall, "worst_event_lift": w.event_lift, "n_families": len(q)})
    Dw = pd.DataFrame(rows)
    U = pd.read_csv(UPD / "update_attack_summary.csv")
    U = U[(U.variant == "native") & (U.seed == "pooled") & (U.status == "COMPLETE")][["attack", "mode", "net", "benign_damage_ratio", "benign_ci_lo", "benign_ci_hi"]]
    fig = plt.figure(figsize=(15.4, 9.6))
    gs = fig.add_gridspec(2, 3, top=0.865, bottom=0.115, left=0.06, right=0.985, hspace=0.50, wspace=0.22)
    ax = fig.add_subplot(gs[0, 0])
    _style(ax, "y")
    ncol = {"net1": BLUE, "net2": ORANGE, "net3": AQUA}
    mmk = {"local_only": "o", "fedavg": "s", "fedprox_inv_loss": "^"}
    for ci, c in enumerate((1, 2, 3)):
        for ni, n in enumerate(("net1", "net2", "net3")):
            for mi, m in enumerate(("local_only", "fedavg", "fedprox_inv_loss")):
                r = W[(W.client == c) & (W.net == n) & (W["mode"] == m)].iloc[0]
                ax.scatter([ci + (ni - 1) * 0.27 + (mi - 1) * 0.07], [r.worst_ratio_to_persistence], s=30, marker=mmk[m], color=ncol[n], zorder=3)
    ax.axhline(1, color=INK2, lw=0.9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["client 1", "client 2", "client 3"])
    ax.set_ylabel("worst window MSE / persistence MSE (all valid rows)")
    ax.set_title(f"(a) natural data, no threat: worst of {int(W.n_windows.min())}" + (f"-{int(W.n_windows.max())}" if W.n_windows.max() != W.n_windows.min() else "") + " windows per cell (3 seeds x 24)", loc="left", fontsize=8.2)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=ncol[n], markersize=7, label=n.replace("net", "Net")) for n in ncol] +
              [Line2D([0], [0], marker=mmk[m], color="w", markerfacecolor=INK3, markersize=6, label=m) for m in mmk], frameon=False, fontsize=6.6, ncol=2, loc="upper left")
    for gi, (g, gt) in enumerate((("G1", "(b) G1 honest sensor faults, TEST"), ("G2", "(c) G2 data attacks, TEST"))):
        ax = fig.add_subplot(gs[0, 1 + gi])
        _style(ax, "x")
        q = Dw[Dw.group == g]
        ypos = np.arange(len(meths))[::-1]
        for mi, m in enumerate(meths):
            mc = BLUE if m == "Quantile Thresholding" else ORANGE if m == "Local-Vol Corridor Consensus" else AQUA if m == "LVC" else INK3
            for c, mk, off in ((1, "o", 0.14), (3, "s", -0.14)):
                r = q[(q.method == m) & (q.client == c)]
                if len(r):
                    ax.scatter([r.worst_event_recall.iloc[0]], [ypos[mi] + off], s=30, marker=mk, color=mc, zorder=3)
                    ax.scatter([r.worst_event_lift.iloc[0]], [ypos[mi] + off], s=34, marker=mk, facecolor="none", edgecolor=mc, linewidths=1.1, zorder=3)
        ax.set_yticks(ypos)
        ax.set_yticklabels([SHORT[m].split(" (")[0] for m in meths] if gi == 0 else [], fontsize=7.4)
        ax.set_xlim(-1.05, 1.06)
        ax.axvline(0, color=INK3, lw=0.8)
        ax.set_xlabel("worst family (min over the group): filled = event recall, hollow = event-recall lift")
        ax.set_title(gt, loc="left", fontsize=8.2)
        if gi == 0:
            ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=INK3, markersize=6, label="client 1"),
                               Line2D([0], [0], marker="s", color="w", markerfacecolor=INK3, markersize=6, label="client 3")], frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax = fig.add_subplot(gs[1, :])
    _style(ax, "y")
    atks = ["signflip", "scaling", "inradius_bias"]
    modes = ["local_only", "fedavg", "fedprox_inv_loss"]
    nets = ["net1", "net2", "net3"]
    x = 0
    ticks, tl = [], []
    for a in atks:
        for m in modes:
            for n in nets:
                r = U[(U.attack == a) & (U["mode"] == m) & (U.net == n)]
                if len(r):
                    r = r.iloc[0]
                    ax.errorbar([x], [r.benign_damage_ratio], yerr=[[r.benign_damage_ratio - r.benign_ci_lo], [r.benign_ci_hi - r.benign_damage_ratio]], fmt="o", color=ncol[n], ms=5, capsize=2, lw=1, zorder=3)
                else:
                    ax.text(x, 1.25, "N/A", ha="center", fontsize=6.4, color=INK3)
                x += 1
            ticks.append(x - 2)
            tl.append(f"{m}")
            x += 0.6
        x += 1.2
    ax.axhline(1, color=INK2, lw=0.9)
    ax.set_yscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.replace("fedprox_inv_loss", "fedprox") for t in tl], fontsize=7, rotation=0)
    for i, a in enumerate(atks):
        ax.text(ticks[3 * i + 1], 0.36, f"attack: {a}", ha="center", fontsize=8.6, color=INK, weight="bold", transform=ax.get_xaxis_transform() if False else ax.transData)
    ax.set_ylim(0.3, 6000)
    ax.set_ylabel("benign-client damage (MSE ratio to clean run; log)")
    ax.set_title("(d) G3 model-update attacks (client 3 submits the attack; benign clients 1-2 scored), native defences; pooled 2 seeds, A30-1 CI; N/A = no parameter exchange (local_only Net1/Net2)", loc="left", fontsize=8.2)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=ncol[n], markersize=7, label=n.replace("net", "Net")) for n in nets], frameon=False, fontsize=7.4, ncol=3, loc="upper left")
    header(fig, "F11  Worst case per client, worst family per detector, and G3 benign damage per network (G1 / G2 / G3 separate)",
           "natural (a); G1 (b); G2 (c); G3 (d) - never pooled", "RETRO-WINDOW (a, b, c: V2 detectors/networks); LVC CAUSAL-POINT", "natural (a); TEST (b, c); G3 runs (d)", y=0.985)
    footnote(fig, "(a) is derived by paper_figs.worst_case_windows() from clean_data/forecast_cells_long.parquet (table saved as F11_*__worst_case_windows.csv).")
    meta = _mk("F11", "worst_case_per_client", "Worst case per client / family / network; G3 benign damage",
               "Worst natural windows reach 1.0-2.2x persistence for every network; every detector has a G1 family it misses (worst-family lift <= 0.2; Consensus has high recall only because it also flags the clean twin); in-radius update poisoning damages benign clients by 10^3, sign-flip stays near 1.0, scaling up to 4-5x under fedprox for Net1/Net2.",
               ["clean_data/forecast_cells_long.parquet", "detection/test_detection_by_client.csv", "our_methods/lvc/lvc_detection_by_client.csv", "update_attacks/update_attack_summary.csv"],
               "paper_figs.fig_f11 / paper_figs.worst_case_windows", "protocols/stats_amendment_A30-1.md; reports/13 protocol", "reports/06_CLEAN_FORECASTING_V2.md; reports/07_DETECTOR_COMPARISON_V2.md; reports/13_UPDATE_ATTACK_V2.md",
               "natural / G1 / G2 / G3 (separate panels)", "RETRO-WINDOW / CAUSAL-POINT", "natural, TEST, G3 runs", ["QUANT", "CONS", "LVC", "Net1", "Net2", "Net3"], FAMS,
               modes=("local_only", "fedavg", "fedprox_inv_loss"))
    df = pd.concat([Dw.assign(panel="bc_worst_family_detection"), U.assign(panel="d_g3_benign_damage")], ignore_index=True, sort=False)
    return finish(fig, "F11", "worst_case_per_client", df, meta, extra={"worst_case_windows": W})


# ================================================================================================== F12
TIMING_CSV = DAT / "F12_runtime_vs_effectiveness__v2_detector_timing.csv"


def time_v2_detectors(n_windows: int = 20, reps: int = 5, force: bool = False) -> pd.DataFrame:
    """Time the V2 native ``detect_enabled_methods`` (and the Net1 LSTM inference that feeds it) on 20 CLEAN 600-row windows.

    Not saved by the V2 pipeline, hence measured here from saved inputs: windows = V2 native stream (local_only seed 42 windows.npz),
    pre-update LSTM errors = detection/clean_replay (saved).  Configurations = the cheapest native ``enabled_methods`` setting that still
    yields the detector (the V2 function computes Median/MAD, Quantile, NMS, Robust Dyn-Dur, Trend-Deriv-Var unconditionally; AR, Isolation
    Forest and Consensus can be switched off).  Timing only (disabling AR changes NMS's input): per-window median over ``reps`` repeats, 1 thread."""
    if TIMING_CSV.exists() and not force:
        return pd.read_csv(TIMING_CSV)
    import time as _t
    from agv_fl_security.olena30 import detect_bench as db
    eng = db.Engine30(threads=1)
    cr = np.load(DETD / "clean_replay" / "clean_replay.npz", allow_pickle=False)
    cells = [(c, w) for w in range(2, 10) for c in range(3)][:n_windows]
    base = dict(eng.cfg.enabled_methods)
    from agv_fl_security.olena30 import native_loader as nl30  # noqa: F401
    cfgs = [("base (MAD, Quantile, NMS, Dyn-Dur, Trend-Deriv-Var; AR/IF/Consensus off)", {"AR": False, "Isolation Forest": False, "Local-Vol Corridor Consensus": False},
             ["Median / MAD", "Quantile Thresholding", "NMS", "Robust Dyn-Dur", "Adaptive Trend-Deriv-Var"]),
            ("base + AR", {"AR": True, "Isolation Forest": False, "Local-Vol Corridor Consensus": False}, ["AR"]),
            ("base + Isolation Forest", {"AR": False, "Isolation Forest": True, "Local-Vol Corridor Consensus": False}, ["Isolation Forest"]),
            ("full V2 suite (8 detectors incl. Consensus)", {"AR": True, "Isolation Forest": True, "Local-Vol Corridor Consensus": True}, ["Local-Vol Corridor Consensus"])]
    rows = []
    import dataclasses as dc
    for lab, flags, methods in cfgs:
        cfg = dc.replace(eng.cfg, enabled_methods={**base, **flags})
        per = []
        for c, w in cells:
            win = eng.ns._sanitize_1d(eng.raw[w - 1, c]).copy()
            vwin = eng.ns._sanitize_1d(eng.volt[w - 1, c]).copy()
            err = cr["pre_err"][c, w - 1]
            ts = []
            for _ in range(reps):
                t0 = _t.perf_counter()
                eng.ns.detect_enabled_methods(win, err, cfg, None, rm_state_thresh=cfg.rm_init_thresh, aci_state_alpha=cfg.aci_base_alpha, volt_win=vwin)
                ts.append(_t.perf_counter() - t0)
            per.append(float(np.median(ts)))
        rows.append({"config": lab, "detectors_produced": "|".join(methods), "n_windows": len(cells), "reps": reps, "rows_per_window": 600,
                     "ms_per_window_median": 1000 * float(np.median(per)), "s_per_1000_rows": float(np.median(per)) / 0.6})
    per = []
    for c, w in cells:
        win = eng.ns._sanitize_1d(eng.raw[w - 1, c]).copy()
        ts = []
        for _ in range(reps):
            t0 = _t.perf_counter()
            eng.ns.lstm_window_predict_and_metrics(win, eng.sd[(c, w)], eng.cfg, eval_target=win, reusable_model=eng.model)
            ts.append(_t.perf_counter() - t0)
        per.append(float(np.median(ts)))
    rows.append({"config": "Net1 LSTM inference for one window (input of Robust Dyn-Dur and Consensus)", "detectors_produced": "(prerequisite)", "n_windows": len(cells), "reps": reps,
                 "rows_per_window": 600, "ms_per_window_median": 1000 * float(np.median(per)), "s_per_1000_rows": float(np.median(per)) / 0.6})
    out = pd.DataFrame(rows)
    DAT.mkdir(parents=True, exist_ok=True)
    out.to_csv(TIMING_CSV, index=False, float_format="%.10g")
    return out


def fig_f12() -> FigMeta:
    T = time_v2_detectors()
    tt = T.set_index("config")
    t_base = float(tt.iloc[0].s_per_1000_rows)
    cost_T = {"Median / MAD": t_base, "Quantile Thresholding": t_base, "NMS": t_base, "Robust Dyn-Dur": t_base, "Adaptive Trend-Deriv-Var": t_base,
              "AR": float(tt.iloc[1].s_per_1000_rows), "Isolation Forest": float(tt.iloc[2].s_per_1000_rows), "Local-Vol Corridor Consensus": float(tt.iloc[3].s_per_1000_rows)}
    lvc_rt = json.loads((LVCD / "runtime.json").read_text())["flags_s_per_1000_rows"]
    cost_T["LVC"] = lvc_rt
    mt = _macro_test().set_index("method")
    e2e = json.loads((TRV / "trackv_runtime_end_to_end.json").read_text())
    rt = {k.split(" (")[0]: v["s_per_1000_rows"] for k, v in e2e.items()}
    P = pd.read_csv(TRV / "trackv_detection_pooled.csv")
    best = _tv_olena_best(P)
    arms = [("RCX8 gates (union)", "rcx_union", "loso", rt["RCX8_gates_rcx_evidence"]), ("VG8 gate", "vg8_cs99", "loso", rt["VG8_gate"]),
            ("Olena V2 on V (DEV-best " + best.split(":")[1] + ")", best, "none", rt["OLENA-V2-ON-V"]), ("LVC on V", "lvc_on_V", "loso", rt["LVC"])]
    rows = []
    for m, c in cost_T.items():
        rows.append({"panel": "T_target", "method": m, "threat_group": "G1+G2 macro (14 families)", "split": "TEST", "s_per_1000_rows": c, "mean_event_lift": mt.loc[m, "mean_event_lift"],
                     "mean_point_f1": mt.loc[m, "mean_point_f1"], "runtime_source": "F12_runtime_vs_effectiveness__v2_detector_timing.csv" if m != "LVC" else "our_methods/lvc/runtime.json"})
    for lab, m, cal, c in arms:
        for g, gl in TV_GROUPS:
            d = P[(P.set == "test") & (P.group == g) & (P.method == m) & (P.cal == cal) & (P.truth == "union")]
            rows.append({"panel": "V_sensors", "method": lab, "threat_group": g, "split": "TEST", "s_per_1000_rows": c, "mean_event_lift": d.event_lift.mean(), "mean_point_f1": d.point_f1.mean(),
                         "runtime_source": "our_methods/trackv/trackv_runtime_end_to_end.json"})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.6))
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.065, right=0.985, wspace=0.17)
    col = {"Quantile Thresholding": BLUE, "Local-Vol Corridor Consensus": ORANGE, "LVC": AQUA}
    ax = axes[0]
    _style(ax, "both")
    d = df[df.panel == "T_target"]
    for _, r in d.iterrows():
        c = col.get(r.method, INK3)
        ax.scatter([r.s_per_1000_rows], [r.mean_event_lift], s=62, color=c, zorder=3)
    offs = {"Median / MAD": (6, 5), "Quantile Thresholding": (6, 6), "NMS": (-6, -12), "Robust Dyn-Dur": (6, -12), "Adaptive Trend-Deriv-Var": (-6, -12), "AR": (6, 5), "Isolation Forest": (6, 4),
            "Local-Vol Corridor Consensus": (6, -12), "LVC": (6, 5)}
    for _, r in d.iterrows():
        o = offs.get(r.method, (6, 3))
        ax.annotate(SHORT[r.method].split(" (")[0], (r.s_per_1000_rows, r.mean_event_lift), xytext=o, textcoords="offset points", fontsize=7.4, color=col.get(r.method, INK2), ha="left" if o[0] > 0 else "right")
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("runtime, s per 1000 rows (1 thread; log)")
    ax.set_ylabel("mean event-recall lift (14 target families, TEST)")
    ax.set_title("(a) Track T: Olena's target channel (G1 + G2 macro)", loc="left", fontsize=8.8)
    ax = axes[1]
    _style(ax, "both")
    gm = {"G2-oblivious": ("o", "G2 oblivious"), "G1-honest": ("s", "G1 honest"), "G2-adaptive": ("^", "G2 adaptive")}
    acol = [BLUE, AQUA, ORANGE, GREEN]
    for (lab, m, cal, c), ac in zip(arms, acol):
        for g, (mk, gl) in gm.items():
            r = df[(df.panel == "V_sensors") & (df.method == lab) & (df.threat_group == g)].iloc[0]
            ax.scatter([r.s_per_1000_rows], [r.mean_event_lift], s=58, marker=mk, color=ac, zorder=3)
        ax.annotate(lab, (c, df[(df.panel == "V_sensors") & (df.method == lab)].mean_event_lift.max()), xytext=(6, 7), textcoords="offset points", fontsize=7.4, color=ac)
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("runtime, s per 1000 rows (1 thread; log)")
    ax.set_title("(b) Track V: tampering with V / I / speed (groups separate; the target is untouched)", loc="left", fontsize=8.8)
    ax.legend(handles=[Line2D([0], [0], marker=mk, color="w", markerfacecolor=INK2, markersize=7, label=gl) for mk, gl in gm.values()], frameon=False, fontsize=7.4, loc="center left")
    lstm = float(T.iloc[-1].s_per_1000_rows)
    header(fig, "F12  Runtime versus detection effectiveness",
           "G1 + G2 macro (a); G2 oblivious / G1 honest / G2 adaptive separate (b)", "RETRO-WINDOW (V2 detectors, 600-row windows); CAUSAL-POINT (LVC, gates)", "TEST", y=0.985)
    fig.text(0.065, 0.075, f"V2 detectors: timed here on 20 clean windows (the V2 pipeline saved no detector timing); AR, Isolation Forest and Consensus are switched off to isolate the cheapest native call; "
             f"Robust Dyn-Dur and Consensus additionally need the Net1 LSTM inference ({lstm:.3f} s per 1000 rows, not included in x).", fontsize=7.3, color=INK2, wrap=True)
    footnote(fig, "Gate/LVC runtimes: our_methods/trackv/trackv_runtime_end_to_end.json, our_methods/lvc/runtime.json.  All methods run far faster than real time (1000 rows = 1000 s of data).")
    meta = _mk("F12", "runtime_vs_effectiveness", "Runtime versus detection effectiveness",
               "Cost is not the discriminator: every method needs well under a second per 1000 rows; LVC and the gates are 10-1000x cheaper than the V2 suite and, on their tracks, more effective than any V2 detector.",
               ["our_methods/trackv/trackv_runtime_end_to_end.json", "our_methods/lvc/runtime.json", "figure_data/paper/F12_runtime_vs_effectiveness__v2_detector_timing.csv (measured here)",
                "detection/test_detection.csv", "our_methods/trackv/trackv_detection_pooled.csv"], "paper_figs.fig_f12 / paper_figs.time_v2_detectors",
               "protocols/protocol-c30.md", "reports/12_OUR_METHODS_INDEPENDENT.md (runtime); reports/07_DETECTOR_COMPARISON_V2.md", "G1 + G2 macro / G2 / G1 (separate)",
               "RETRO-WINDOW / CAUSAL-POINT", "TEST", ["QUANT", "CONS", "LVC", "RCX8", "VG8"], FAMS)
    return finish(fig, "F12", "runtime_vs_effectiveness", df, meta, extra={"v2_detector_timing": T})


BUILDERS: Dict[str, Callable[[], FigMeta]] = {"F01": fig_f01, "F02": fig_f02, "F03": fig_f03, "F04": fig_f04, "F05": fig_f05, "F06": fig_f06,
                                              "F07": fig_f07, "F08": fig_f08, "F09": fig_f09, "F10": fig_f10, "F11": fig_f11, "F12": fig_f12}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = [s.strip().upper() for s in a.only.split(",") if s.strip()]
    for fid, fn in BUILDERS.items():
        if only and fid not in only:
            continue
        fn()
    # persist the registry (merged with earlier runs) for gallery30 / index
    reg = C30 / "figure_data" / "paper" / "_registry.json"
    old = json.loads(reg.read_text()) if reg.exists() else {}
    old.update({k: dataclasses.asdict(v) for k, v in META.items()})
    reg.write_text(json.dumps(old, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
