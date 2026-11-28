"""Scientific visualisation of the native replication of Olena Pavliuk's notebook (Change 29, G5).

Figure families (all: PNG >=150 dpi + SVG + source data in ``figure_data`` + a manifest entry):

raw/   twopanel (13 methods x 3 clients x 3 modes) | corridor / corridor_zoom (Local-Vol Corridor Consensus) |
       dyndur_diag (Robust Dyn-Dur internals) | repair / repair_zoom (raw / repaired / difference) |
       heatmap_flag_fraction (detector x client x mode)
forecast/  forecast_full | forecast_zoom | forecast_error  (raw-net vs repaired-net pre-update predictions)
fl/    mse_per_round | train_loss | oos_summary

Threshold semantics (verified against ``instrument.per_index_thresholds``):  the black line is ALWAYS the
actual decision boundary in the plotted units, drawn per window (no connectors between windows) -
a single global constant is never drawn as the boundary.  ``thr_stitched_mean`` (the single number the
notebook draws) is shown only as a dashed grey reference when it differs from the actual boundary.

Palette (semantic, fixed): raw blue, anomalies red, score orange, threshold black, repaired green,
changed-but-unflagged orange-brown, native mean grey, truth purple (reserved for synthetic figures).

Usage:  PYTHONPATH=src python -m agv_fl_security.injection.plots --run-root RUN [--workers 4] [--only a,b]
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import re
import textwrap
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import gallery as gl  # noqa: E402
from .native_loader import DEFAULT_RUN_ROOT  # noqa: E402

MODES = ("local_only", "fedavg", "fedprox_inv_loss")
SEEDS = (42, 1042, 2042)
PRIMARY_SEED = 42
CLIENTS = (1, 2, 3)
WINDOW = 600
N_EXPECTED = 15000
DPI = 150
TARGET_LABEL = "battery_value"  # fh6000ens_energy_signalsbattery_value_64; never mV / % / voltage
SIGNAL_YLABEL = "Сирий сигнал battery_value\n(рівні, одиниця не задокументована)"

C = dict(raw="#1f77b4", anom="#d62728", score="#ff7f0e", thr="#000000", repaired="#2ca02c",
         changed_unflagged="#a0522d", native_mean="#8a8a8a", truth="#7b2d8e",
         band="#bcd4ea", ink="#222222", mute="#777777", grid="#d9d9d9",
         net_raw="#b2182b", net_rep="#2e8b57", comp_lvl="#009988", comp_slope="#cc79a7", comp_var="#b8a000")


class Method:
    __slots__ = ("slug", "name", "rule_uk", "units")

    def __init__(self, slug: str, name: str, rule_uk: str, units: str = "level"):
        self.slug, self.name, self.rule_uk, self.units = slug, name, rule_uk, units


METHODS: Tuple[Method, ...] = (
    Method("median_mad", "Median / MAD", "стала межа level > 1.65 (MAD-рівень), однакова у всіх вікнах"),
    Method("ar", "AR", "стала межа level > 3.1 (залишок AR(5)), однакова у всіх вікнах"),
    Method("huber_regression", "Huber Regression", "стала межа level > 2.9, однакова у всіх вікнах"),
    Method("static_conformal_prediction", "Static Conformal Prediction",
           "стала межа level > 1, де level = похибка LSTM / конформний квантиль калібрування "
           "(квантиль у одиницях похибки свій у кожному вікні)"),
    Method("quantile_thresholding", "Quantile Thresholding", "стала межа level > 0 (поза квантилями q05/q95 вікна)"),
    Method("nms", "NMS", "поріг = квантиль 0.93 від peak_src у кожному вікні (східчаста лінія); додатково NMS "
           "(радіус 10) лишає тільки локальні максимуми, тому поріг необхідний, але не достатній"),
    Method("robust_dyn_dur", "Robust Dyn-Dur", "поріг peak_thr = max(MAD-відсікання, квантиль 0.93-0.97) окремо "
           "для кожного вікна (східчаста лінія)"),
    Method("robbins_monro_adaptive", "Robbins-Monro Adaptive",
           "часозмінний поріг tau_i, який оновлюється на кожній точці (стан переноситься між вікнами)"),
    Method("adaptive_conformal_aci", "Adaptive Conformal (ACI)",
           "часозмінний поріг thr_i = квантиль q(1-alpha_i) калібрувальних похибок, alpha_i оновлюється на кожній "
           "точці; показано в одиницях похибки |y-y_hat| (у шкалі level межа стала = 1)", units="error"),
    Method("adaptive_trend_deriv_var", "Adaptive Trend-Deriv-Var",
           "поріг, свій у кожному вікні (східчаста лінія), + NMS радіус 2: поріг необхідний, але не достатній"),
    Method("diff_corridor_hybrid", "Diff Corridor Hybrid",
           "межа level > 0: коридор у просторі різниць med_d +- k*scale_d, k обирається в кожному вікні "
           "(число, яке малює ноутбук, = середнє k, а не поріг за рівнем)"),
    Method("isolation_forest", "Isolation Forest",
           "порога немає: мітка IsolationForest (contamination 6%); лінія = мінімальний рівень позначених точок вікна"),
    Method("local_vol_corridor_consensus", "Local-Vol Corridor Consensus",
           "часозмінний поріг eff_thr_i = base * regime_gate_i; позначення додатково вимагає >=3 голоси "
           "базових методів і етап 2 (коридор / LSTM)"),
)
METHOD_BY_SLUG = {m.slug: m for m in METHODS}
BASE_SLUGS = tuple(m.slug for m in METHODS if m.slug != "local_vol_corridor_consensus")


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


# ----------------------------------------------------------------------------------------------- style
def _style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": C["grid"], "grid.linestyle": "--",
        "grid.linewidth": 0.5, "grid.alpha": 0.6, "svg.fonttype": "none", "figure.dpi": 100,
        "savefig.facecolor": "white", "axes.facecolor": "white", "legend.frameon": True,
        "legend.framealpha": 0.88, "legend.edgecolor": "#cccccc", "axes.titleweight": "bold",
    })


_style()


# ----------------------------------------------------------------------------------------------- paths / io
def results_dir(run: Path, mode: str, seed: int) -> Path:
    return Path(run) / "raw_replication" / "native" / mode / f"seed{seed}"


def rel(run: Path, p: Path) -> str:
    return Path(p).resolve().relative_to(Path(run).resolve()).as_posix()


@lru_cache(maxsize=64)
def load_signals(run: str, mode: str, seed: int) -> pd.DataFrame:
    return pd.read_parquet(results_dir(Path(run), mode, seed) / "stitched_signals.parquet")


@lru_cache(maxsize=8)
def load_timestamps(run: str) -> Dict[int, pd.DatetimeIndex]:
    tm = pd.read_parquet(Path(run) / "data_registry" / "timestamp_map.parquet")
    out = {}
    for c, g in tm.groupby("client"):
        g = g.sort_values("idx")
        out[int(c)] = pd.DatetimeIndex(g["timestamp"].to_numpy())
    return out


@lru_cache(maxsize=32)
def load_npz(run: str, mode: str, seed: int) -> Dict[str, np.ndarray]:
    z = np.load(results_dir(Path(run), mode, seed) / "predictions.npz")
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=32)
def load_per_window(run: str, mode: str, seed: int) -> pd.DataFrame:
    return pd.read_parquet(results_dir(Path(run), mode, seed) / "per_window.parquet")


@lru_cache(maxsize=8)
def load_fl_rounds(run: str, mode: str) -> pd.DataFrame:
    fr = [pd.read_parquet(results_dir(Path(run), mode, s) / "fl_rounds.parquet") for s in SEEDS
          if (results_dir(Path(run), mode, s) / "fl_rounds.parquet").exists()]
    return pd.concat(fr, ignore_index=True)


def load_method(run: Path, mode: str, seed: int, client: int, mslug: str) -> pd.DataFrame:
    d = results_dir(run, mode, seed) / "per_method" / f"client{client}" / mslug
    sc = pd.read_parquet(d / "scores.parquet")
    mk = pd.read_parquet(d / "masks.parquet")
    th = pd.read_parquet(d / "thresholds.parquet")
    if not (np.array_equal(sc["idx"], mk["idx"]) and np.array_equal(sc["idx"], th["idx"])):
        raise AssertionError(f"idx misaligned in {d}")
    out = pd.concat([sc, mk[["window_mask", "final_mask"]],
                     th[["thr_scalar_native", "thr_level_idx", "thr_aux_idx", "state_idx", "kind",
                         "varies_in_window", "thr_stitched_mean"]]], axis=1)
    return out


def threshold_kind(mslug: str, df: pd.DataFrame, plotted_thr: np.ndarray) -> str:
    if mslug == "isolation_forest":
        return "label_based"
    if bool(df["varies_in_window"].iloc[0]):
        return "per_index"
    wid = df["window_id"].to_numpy()
    per_win = pd.Series(plotted_thr).groupby(wid).nunique().max()
    if per_win and per_win > 1:
        return "per_index"
    return "per_window" if np.ptp(plotted_thr) > 1e-12 else "constant"


# ----------------------------------------------------------------------------------------------- plotting helpers
def _save(fig, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=DPI)
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)


def _footer(fig, text: str, fontsize: float = 7.3) -> None:
    fig.text(0.006, 0.004, text, fontsize=fontsize, color=C["mute"], ha="left", va="bottom", linespacing=1.25)


def _wrap(s: str, width: int = 200) -> str:
    return "\n".join(textwrap.fill(p, width) for p in s.split("\n"))


def _new_fig(nrows: int, height_ratios: Sequence[float], figsize: Tuple[float, float], bottom: float = 0.075):
    fig, axes = plt.subplots(nrows, 1, figsize=figsize, sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": list(height_ratios)})
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom), w_pad=0.03, h_pad=0.04)
    return fig, (axes if nrows > 1 else [axes])


def _window_marks(ax, n: int, window: int = WINDOW, numbers: bool = False, xlim: Optional[Tuple[int, int]] = None):
    lo, hi = xlim if xlim else (0, n)
    for b in range(window, n, window):
        if lo <= b <= hi:
            ax.axvline(b, color="#999999", lw=0.5, ls=":", alpha=0.55, zorder=0)
    if numbers:
        for w in range(n // window):
            xc = (w + 0.5) * window
            if lo <= xc <= hi:
                ax.text(xc, 0.985, str(w + 1), transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=6.3, color="#9a9a9a", zorder=0)


def _time_axis(ax, ts: pd.DatetimeIndex, lo: int = 0, hi: Optional[int] = None, nticks: int = 7) -> None:
    hi = len(ts) if hi is None else hi
    ticks = np.unique(np.linspace(lo, hi - 1, nticks).astype(int))
    sec = ax.secondary_xaxis("top")
    sec.set_xticks(ticks)
    sec.set_xticklabels([ts[i].strftime("%H:%M:%S") for i in ticks], fontsize=6.8, color=C["mute"])
    sec.tick_params(length=2, pad=1, colors=C["mute"])
    sec.spines["top"].set_visible(False)


def _ts_span(ts: pd.DatetimeIndex, lo: int = 0, hi: Optional[int] = None) -> str:
    hi = len(ts) if hi is None else hi
    return f"{ts[lo]:%Y-%m-%d %H:%M:%S} … {ts[hi - 1]:%H:%M:%S}"


def _maybe_symlog(ax, ys: Sequence[np.ndarray], thr: Optional[np.ndarray] = None, ratio: float = 12.0) -> bool:
    ys = [np.asarray(y, float)[np.isfinite(y)] for y in ys if y is not None and len(y)]
    if not ys:
        return False
    ymax = max(float(y.max()) for y in ys)
    tmax = float(np.nanmax(thr)) if thr is not None and np.isfinite(thr).any() else 0.0
    pos = np.concatenate([y[y > 0] for y in ys])
    ref = tmax if tmax > 0 else (float(np.median(pos)) if pos.size else 1.0)
    ref = max(ref, 1e-3)
    if ymax > ratio * ref:
        ax.set_yscale("symlog", linthresh=ref, linscale=1.0)
        ax.set_ylim(bottom=0 if min(float(y.min()) for y in ys) >= 0 else None, top=ymax * 2.0)
        return True
    ax.set_ylim(bottom=0 if min(float(y.min()) for y in ys) >= 0 else None)
    return False


def _step_with_breaks(idx: np.ndarray, y: np.ndarray, wid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Insert NaN at window boundaries so a per-window threshold never gets connector segments."""
    breaks = np.flatnonzero(np.diff(wid) != 0) + 1
    return np.insert(idx.astype(float), breaks, np.nan), np.insert(np.asarray(y, float), breaks, np.nan)


def _fmt(v: float) -> str:
    av = abs(v)
    if av == 0:
        return "0"
    if av >= 1000:
        return f"{v:.0f}"
    if av >= 100:
        return f"{v:.1f}"
    if av < 0.001:
        return f"{v:.1e}"
    return f"{v:.4g}"


def _symlog_ticks(ax, lim: float) -> None:
    from matplotlib.ticker import NullLocator

    ticks = [t for t in (-30, -10, -3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3, 10, 30) if abs(t) <= lim]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())


def _legend(ax, where: str = "above", ncol: int = 4):
    """Legends never sit on the data: 'above' = outside the axes (between panels), 'll' = lower-left corner
    (empty for the monotone discharge curve), 'best' = matplotlib heuristic (only used on short zoom panels)."""
    if where == "above":
        return ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=ncol, borderaxespad=0.15, frameon=False,
                         handlelength=1.8, columnspacing=1.4, fontsize=7.6)
    if where == "ll":
        return ax.legend(loc="lower left", ncol=2, borderaxespad=0.6)
    return ax.legend(loc="best", ncol=2)


# ----------------------------------------------------------------------------------------------- 1. two-panel
def make_two_panel(run: Path, mode: str, client: int, mslug: str, seed: int = PRIMARY_SEED,
                   n_expected: int = N_EXPECTED, window: int = WINDOW,
                   fig_root: Optional[Path] = None, data_root: Optional[Path] = None) -> Dict[str, Any]:
    run = Path(run)
    meth = METHOD_BY_SLUG[mslug]
    fig_root = fig_root or run / "figures" / "raw" / "twopanel"
    data_root = data_root or run / "figure_data" / "raw" / "twopanel"
    df = load_method(run, mode, seed, client, mslug)
    sig_df = load_signals(str(run), mode, seed)
    sig = sig_df[f"client{client}_raw"].to_numpy(float)
    n = len(df)
    # ---- alignment contract
    assert n == n_expected, f"{mode} c{client} {mslug}: {n} points != {n_expected}"
    assert len(sig) == n, f"signal length {len(sig)} != {n}"
    idx = df["idx"].to_numpy()
    assert np.array_equal(idx, np.arange(n)), "idx must be 0..N-1"
    mask = df["final_mask"].to_numpy(bool)
    assert np.array_equal(mask, df["window_mask"].to_numpy(bool)), "final_mask != concatenated window flags"
    assert np.array_equal(mask, df["score"].to_numpy() > 0), "mask != score>0"
    level = df["level"].to_numpy(float)
    assert np.allclose(level, df["final_level"].to_numpy(float), rtol=0, atol=1e-6), "level != final_level"
    wid = df["window_id"].to_numpy()
    thr_lvl = df["thr_level_idx"].to_numpy(float)
    aux = df["thr_aux_idx"].to_numpy(float)
    if meth.units == "error":  # ACI: level = err/thr_i; the time-varying boundary lives in error units
        y, thr_plot = level * aux, aux
    else:
        y, thr_plot = level, thr_lvl
    assert len(thr_plot) == n and np.isfinite(thr_plot).all(), "threshold array must be finite and aligned"
    stitched = float(df["thr_stitched_mean"].iloc[0])
    kind = threshold_kind(mslug, df, thr_plot)
    mflag = np.flatnonzero(mask)
    n_flag = int(mflag.size)
    above = level > thr_lvl + 1e-9
    below_viol = int((mask & (level < thr_lvl - 1e-9)).sum())
    n_above_unfl = int((above & ~mask).sum())
    ts = load_timestamps(str(run))[client]

    fig, (ax1, ax2) = _new_fig(2, (1.0, 1.15), (14, 6.9))
    fig.suptitle(f"Клієнт {client} | Метод: {meth.name} | Режим: {mode} | seed {seed}", fontsize=12, fontweight="bold")
    ax1.plot(idx, sig, color=C["raw"], lw=0.8, alpha=0.9, rasterized=True, label=f"Сирий сигнал (n={n})")
    sc1 = None
    if n_flag:
        sc1 = ax1.scatter(mflag, sig[mflag], s=7, color=C["anom"], lw=0, alpha=0.85, zorder=4, rasterized=True,
                          label=f"Позначено методом ({n_flag} точок)")
    ax1.set_ylabel(SIGNAL_YLABEL)
    _legend(ax1, "ll")
    _window_marks(ax1, n, window, numbers=True)
    _time_axis(ax1, ts)

    ax2.plot(idx, y, color=C["score"], lw=0.55, alpha=0.8, rasterized=True,
             label="Оцінка аномальності (|y-ŷ|, одиниці сигналу)" if meth.units == "error"
             else "Оцінка аномальності (level)")
    if not np.allclose(thr_plot, stitched, rtol=0, atol=1e-12):
        lab = "середнє по вікнах (як у ноутбуці)"
        if mslug == "diff_corridor_hybrid":
            lab = "середнє k по вікнах (як у ноутбуці; не поріг за рівнем)"
        ax2.axhline(stitched, color=C["native_mean"], lw=1.0, ls="--", zorder=2, label=f"{lab} = {_fmt(stitched)}")
        coincide = ""
    else:
        coincide = ", збігається з ноутбуком"
    tx, ty = _step_with_breaks(idx, thr_plot, wid)
    tlab = {"constant": "Поріг рішення (стала межа%s) = %s" % (coincide, _fmt(float(thr_plot[0]))),
            "per_window": f"Поріг рішення (по вікнах, діапазон {_fmt(float(thr_plot.min()))}…{_fmt(float(thr_plot.max()))})",
            "per_index": f"Поріг рішення (по індексах, діапазон {_fmt(float(thr_plot.min()))}…{_fmt(float(thr_plot.max()))})",
            "label_based": "мін. рівень позначених точок у вікні (порога немає)"}[kind]
    (thr_line,) = ax2.plot(tx, ty, color=C["thr"], lw=1.35 if kind in ("constant", "per_window") else 1.0, zorder=5, label=tlab)
    sc2 = None
    if n_flag:
        sc2 = ax2.scatter(mflag, y[mflag], s=7, color=C["anom"], lw=0, alpha=0.85, zorder=6, rasterized=True,
                          label=f"Позначені точки ({n_flag})")
    # ---- what is actually drawn == what the data say (red dots = final_mask indices; threshold = per-index array)
    for sc_ in (sc1, sc2):
        if sc_ is not None:
            assert np.array_equal(np.asarray(sc_.get_offsets())[:, 0].astype(int), mflag), "red dots != final_mask indices"
    assert sc1 is None or np.array_equal(np.asarray(sc1.get_offsets())[:, 1], sig[mflag]), "upper dots misaligned with signal"
    assert sc2 is None or np.array_equal(np.asarray(sc2.get_offsets())[:, 1], y[mflag]), "lower dots misaligned with score"
    drawn = np.asarray(thr_line.get_ydata(), float)
    assert int(np.isfinite(drawn).sum()) == n and np.array_equal(drawn[np.isfinite(drawn)], thr_plot), \
        "drawn threshold != per-index threshold array"
    ylab = "Похибка прогнозу LSTM |y−ŷ|" if meth.units == "error" else "Оцінка аномальності (level)"
    sl = _maybe_symlog(ax2, [y], thr_plot)
    ax2.set_ylabel(ylab + ("\n(симлог-шкала)" if sl else ""))
    ax2.set_xlabel("Індекс точки (0…%d), вікна по %d точок, номери вікон угорі" % (n - 1, window))
    ax2.set_xlim(-n * 0.004, n * 1.004)
    _legend(ax2, "above", 4)
    _window_marks(ax2, n, window)
    foot = (f"Дані: idx 0–{n - 1} = {_ts_span(ts)} (клієнт {client}); цільова змінна fh6000ens_energy_signalsbattery_value_64. "
            f"Червоні точки = final_mask ({n_flag}). Правило: {meth.rule_uk}.")
    _footer(fig, _wrap(foot, 215))
    base = fig_root / mode / f"client{client}_{mslug}"
    _save(fig, base)

    table = pd.DataFrame({"idx": idx, "window_id": wid, "raw": sig, "level": level, "plotted_score": y,
                          "thr_plotted": thr_plot, "thr_level_idx": thr_lvl, "thr_aux_idx": aux,
                          "thr_stitched_mean": stitched, "final_mask": mask})
    dpath = (data_root / mode / f"client{client}_{mslug}.parquet")
    dpath.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(dpath, index=False)

    notes = [meth.rule_uk]
    if mslug in ("nms", "adaptive_trend_deriv_var", "local_vol_corridor_consensus"):
        notes.append(f"Точок вище порога, але не позначених (NMS / голосування / етап 2): {n_above_unfl}.")
    if mslug == "diff_corridor_hybrid":
        notes.append("Нативна лінія ноутбука (середнє k) НЕ є межею за рівнем: позначається все, де level > 0.")
    if meth.units == "error":
        notes.append("level = похибка / thr_i; у шкалі level межа стала = 1.0, тому часозмінність видно лише в одиницях похибки.")
    if mslug == "isolation_forest":
        notes.append("IsolationForest позначає за міткою (contamination), а не за порогом на level.")
    nat = results_dir(run, mode, seed) / "native_outputs" / f"client_{client}_{mode}_{mslug}.png"
    cap = (f"Клієнт {client}, метод {meth.name}, режим {mode}, seed {seed}. Верх: сирий сигнал battery_value (рівні) і "
           f"{n_flag} позначених точок. Низ: оцінка аномальності, актуальний поріг рішення "
           f"({ {'constant': 'стала межа', 'per_window': 'східчастий по вікнах', 'per_index': 'часозмінний по індексах', 'label_based': 'мітка, не поріг'}[kind] }) "
           f"і позначені точки. Позначення = final_mask.")
    extra = dict(native_ref=rel(run, nat)) if nat.exists() else {}
    return gl.make_entry(
        id=gl.safe_id(f"twopanel__{mode}__c{client}__{mslug}__s{seed}"), type="twopanel", client=client, mode=mode,
        method=mslug, seed=seed, png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")),
        data=rel(run, dpath), caption_uk=cap, threshold_kind=kind, notes=notes, method_label=meth.name,
        counts=dict(n_points=n, n_flagged=n_flag, n_windows=int(len(np.unique(wid))),
                    n_above_thr_unflagged=n_above_unfl, n_flagged_below_thr=below_viol,
                    thr_min=float(thr_plot.min()), thr_max=float(thr_plot.max()),
                    thr_native_stitched_mean=stitched, plotted_units=meth.units), **extra)


# ----------------------------------------------------------------------------------------------- native diagnostics
def _dyndur_components(ns, win: np.ndarray, cfg, lstm_errs: np.ndarray) -> Dict[str, Any]:
    """Step-by-step transcription of ``detect_robust_dyn_dur`` (cell0 l.1500-1572) exposing intermediates.
    Verified numerically against the native function (see compute_native_diagnostics)."""
    n = len(win)
    prm = ns.estimate_dyn_dur_params_from_signal(win, cfg)
    w_sm = max(1, min(int(prm["smooth_win"]), n))
    w_var = max(1, min(int(prm["var_win"]), n))
    min_dur = max(1, int(prm["min_dur"]))
    s = pd.Series(win, dtype=np.float64)
    smooth_sig = s.rolling(window=w_sm, min_periods=1).mean().to_numpy(dtype=np.float64)
    med_s = float(np.median(smooth_sig))
    mad_s = float(np.median(np.abs(smooth_sig - med_s))) * 1.4826 + 1e-4
    roll_mean = s.rolling(window=w_var, min_periods=1).mean().to_numpy(dtype=np.float64)
    norm_lvl = (np.abs(win - roll_mean) / mad_s) / max(prm["lvl_thresh"], 1e-4)
    deriv = np.zeros(n, dtype=np.float64)
    if n > 1:
        deriv[1:] = np.diff(smooth_sig)
    med_d = float(np.median(deriv))
    mad_d = float(np.median(np.abs(deriv - med_d))) * 1.4826 + 1e-4
    norm_slope = (np.abs(deriv - med_d) / mad_d) / max(prm["slope_thresh"], 1e-4)
    loc_var = s.rolling(window=w_var, min_periods=1).var(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    med_v = float(np.median(loc_var))
    mad_v = float(np.median(np.abs(loc_var - med_v))) * 1.4826 + 1e-4
    norm_var = (loc_var / max(med_v + mad_v, 1e-4)) / max(prm["var_thresh"], 1e-4)
    up_run = np.zeros(n, dtype=np.int32)
    down_run = np.zeros(n, dtype=np.int32)
    slope_cut = prm["slope_k"] * mad_d
    for i in range(1, n):
        d_val = deriv[i] - med_d
        if d_val > slope_cut:
            up_run[i] = up_run[i - 1] + 1
            down_run[i] = 0
        elif d_val < -slope_cut:
            down_run[i] = down_run[i - 1] + 1
            up_run[i] = 0
        else:
            up_run[i] = 0
            down_run[i] = 0
    max_run = np.maximum(up_run, down_run)
    excess_ratio = np.clip((max_run - min_dur) / float(min_dur), 0.0, 1.0)
    persistence = 1.0 + prm["pers_alpha"] * excess_ratio
    base_norm = np.sqrt(0.35 * norm_lvl ** 2 + 0.40 * norm_slope ** 2 + 0.25 * norm_var ** 2)
    raw_level = base_norm * persistence * prm["level_boost"]
    level, thr = ns.recalculate_elevated_level_and_peak_cut(
        dyn_level=raw_level, norm_lvl=norm_lvl, norm_slope=norm_slope, norm_var=norm_var, excess_ratio=excess_ratio,
        peak_quantile=float(prm["peak_quantile"]), cfg=cfg, lstm_errs=lstm_errs)
    return dict(prm=prm, norm_lvl=norm_lvl, norm_slope=norm_slope, norm_var=norm_var, max_run=max_run.astype(float),
                min_dur=float(min_dur), excess_ratio=excess_ratio, persistence=persistence, base_norm=base_norm,
                raw_level=raw_level, level=level, thr=float(thr), score=(level > thr).astype(float) * level)


def native_dir(run: Path) -> Path:
    return Path(run) / "figure_data" / "raw" / "_native"


def compute_native_diagnostics(run: Path, threads: int = 2, dyn_modes: Sequence[str] = ("local_only", "fedavg"),
                               seed: int = PRIMARY_SEED) -> Dict[str, Any]:
    """Recompute Local-Vol corridor (raw window only) and Robust Dyn-Dur internals with the NATIVE functions.

    Writes parquet tables below figure_data/raw/_native and ``native_recompute_checks.json``.
    Asserts (a) stitched raw signal == concatenated windows of predictions.npz, (b) native Consensus recomputed
    from stored base scores == stored level/score/threshold, (c) native Dyn-Dur == stored level/score/threshold
    and my step-by-step transcription == native (max abs diff < 1e-9).
    """
    from . import native_loader as nl

    run = Path(run)
    out = native_dir(run)
    out.mkdir(parents=True, exist_ok=True)
    ns = nl.load_native(run, threads=threads)
    cfg = nl.make_config(ns, run_root=run, mode="local_only", seed=seed)
    checks: Dict[str, Any] = {"seed": seed, "corridor": {}, "consensus": {}, "dyndur": {}, "signal_alignment": {}}

    # ---- (a) signal alignment and mode independence of windows
    base_npz = load_npz(str(run), "local_only", seed)
    for mode in MODES:
        z = load_npz(str(run), mode, seed)
        sig = load_signals(str(run), mode, seed)
        for c in CLIENTS:
            cat = z["win"][:, c - 1, :].reshape(-1)
            d = float(np.abs(cat - sig[f"client{c}_raw"].to_numpy()).max())
            checks["signal_alignment"][f"{mode}_c{c}"] = d
            assert d == 0.0, f"stitched raw != predictions.npz windows ({mode} c{c})"
        assert np.array_equal(z["win"], base_npz["win"]), f"raw windows differ between modes ({mode})"

    # ---- corridor (mode independent: raw window only)
    n_steps = base_npz["win"].shape[0]
    for c in CLIENTS:
        rows = []
        for w in range(n_steps):
            win = base_npz["win"][w, c - 1]
            lo, up, viol, kw = ns.compute_local_volatility_corridor(win, cfg)
            center = 0.5 * (lo + up)
            sigma = (up - lo) / (2.0 * kw)
            rows.append(pd.DataFrame({"idx": w * WINDOW + np.arange(WINDOW), "window_id": w + 1, "raw": win,
                                      "center": center, "sigma_loc": sigma, "lower": lo, "upper": up,
                                      "viol_level": viol, "k_w": kw}))
        pd.concat(rows, ignore_index=True).to_parquet(out / f"corridor_client{c}.parquet", index=False)

    # ---- (b) Consensus recomputation from stored base scores for every mode (LSTM dependent)
    base_names = ns.get_active_base_methods(cfg)
    assert [slug(n) for n in base_names] == list(BASE_SLUGS), "base method order/names differ from registry"
    cons_rows = []
    for mode in MODES:
        z = load_npz(str(run), mode, seed)
        for c in CLIENTS:
            base_sc = {m: load_method(run, mode, seed, c, slug(m))["score"].to_numpy(float) for m in base_names}
            st = load_method(run, mode, seed, c, "local_vol_corridor_consensus")
            for w in range(n_steps):
                sl = slice(w * WINDOW, (w + 1) * WINDOW)
                lvl, sc, thr = ns.detect_corridor_consensus(
                    z["win"][w, c - 1], {m: a[sl] for m, a in base_sc.items()}, cfg,
                    lstm_errs=z["pre_err_raw"][w, c - 1], volt_win=z["volt"][w, c - 1])
                cons_rows.append(dict(mode=mode, client=c, window=w + 1,
                                      max_abs_level=float(np.abs(lvl - st["level"].to_numpy()[sl]).max()),
                                      max_abs_score=float(np.abs(sc - st["score"].to_numpy()[sl]).max()),
                                      abs_thr=float(abs(thr - st["thr_scalar_native"].to_numpy()[sl][0])),
                                      flags_equal=bool(np.array_equal(sc > 0, st["final_mask"].to_numpy()[sl]))))
    cons = pd.DataFrame(cons_rows)
    cons.to_csv(out / "consensus_recompute_check.csv", index=False)
    checks["consensus"] = dict(n_windows_checked=len(cons), max_abs_level=float(cons.max_abs_level.max()),
                               max_abs_score=float(cons.max_abs_score.max()), max_abs_thr=float(cons.abs_thr.max()),
                               all_flags_equal=bool(cons.flags_equal.all()))
    assert checks["consensus"]["max_abs_level"] < 1e-9 and checks["consensus"]["all_flags_equal"], checks["consensus"]

    # ---- (c) Robust Dyn-Dur recomputation
    dyn_rows = []
    for mode in dyn_modes:
        z = load_npz(str(run), mode, seed)
        for c in CLIENTS:
            st = load_method(run, mode, seed, c, "robust_dyn_dur")
            frames = []
            for w in range(n_steps):
                sl = slice(w * WINDOW, (w + 1) * WINDOW)
                win, pre = z["win"][w, c - 1], z["pre_err_raw"][w, c - 1]
                nat_l, nat_s, nat_t = ns.detect_robust_dyn_dur(win, cfg, lstm_errs=pre)
                comp = _dyndur_components(ns, win, cfg, pre)
                d_tr = float(max(np.abs(comp["level"] - nat_l).max(), np.abs(comp["score"] - nat_s).max(),
                                 abs(comp["thr"] - nat_t)))
                d_st = float(max(np.abs(nat_l - st["level"].to_numpy()[sl]).max(),
                                 np.abs(nat_s - st["score"].to_numpy()[sl]).max(),
                                 abs(nat_t - st["thr_level_idx"].to_numpy()[sl][0])))
                dyn_rows.append(dict(mode=mode, client=c, window=w + 1, transcription_vs_native=d_tr,
                                     native_vs_stored=d_st, **{f"prm_{k}": v for k, v in comp["prm"].items()}))
                frames.append(pd.DataFrame({
                    "idx": np.arange(w * WINDOW, (w + 1) * WINDOW), "window_id": w + 1, "raw": win, "pre_err": pre,
                    "norm_lvl": comp["norm_lvl"], "norm_slope": comp["norm_slope"], "norm_var": comp["norm_var"],
                    "max_run": comp["max_run"], "min_dur": comp["min_dur"], "excess_ratio": comp["excess_ratio"],
                    "persistence_factor": comp["persistence"], "base_norm": comp["base_norm"],
                    "raw_level": comp["raw_level"], "level": comp["level"], "peak_thr": comp["thr"],
                    "flagged": comp["score"] > 0, "stored_level": st["level"].to_numpy()[sl],
                    "stored_flag": st["final_mask"].to_numpy()[sl]}))
            pd.concat(frames, ignore_index=True).to_parquet(out / f"dyndur_{mode}_client{c}.parquet", index=False)
    dyn = pd.DataFrame(dyn_rows)
    dyn.to_csv(out / "dyndur_recompute_check.csv", index=False)
    checks["dyndur"] = dict(n_windows_checked=len(dyn), max_transcription_vs_native=float(dyn.transcription_vs_native.max()),
                            max_native_vs_stored=float(dyn.native_vs_stored.max()), modes=list(dyn_modes))
    assert checks["dyndur"]["max_transcription_vs_native"] < 1e-9, checks["dyndur"]
    assert checks["dyndur"]["max_native_vs_stored"] < 1e-9, checks["dyndur"]
    checks["corridor"] = dict(k_w_range=[float(pd.read_parquet(out / f"corridor_client{c}.parquet").k_w.min()) for c in CLIENTS],
                              note="corridor recomputed with native compute_local_volatility_corridor on RAW windows; "
                                   "center=(lower+upper)/2; sigma_loc=(upper-lower)/(2*k_w)")
    (out / "native_recompute_checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    return checks


# ----------------------------------------------------------------------------------------------- 2. corridor
def make_corridor(run: Path, mode: str, client: int, seed: int = PRIMARY_SEED, zoom: bool = False) -> Dict[str, Any]:
    run = Path(run)
    cor = pd.read_parquet(native_dir(run) / f"corridor_client{client}.parquet")
    cons = load_method(run, mode, seed, client, "local_vol_corridor_consensus")
    n = len(cor)
    assert n == N_EXPECTED and np.array_equal(cor["idx"], cons["idx"])
    assert np.array_equal(cor["raw"].to_numpy(), load_signals(str(run), mode, seed)[f"client{client}_raw"].to_numpy())
    mask = cons["final_mask"].to_numpy(bool)
    idx = cor["idx"].to_numpy()
    raw, lo, up, ctr = (cor[c].to_numpy() for c in ("raw", "lower", "upper", "center"))
    viol = cor["viol_level"].to_numpy() > 0
    ts = load_timestamps(str(run))[client]
    flags_per_win = pd.Series(mask).groupby(cons["window_id"].to_numpy()).sum()
    wstar = int(flags_per_win.idxmax())
    lo_i, hi_i = (0, n) if not zoom else ((wstar - 1) * WINDOW, wstar * WINDOW)
    sl = slice(lo_i, hi_i)
    kind_dir = "corridor_zoom" if zoom else "corridor"
    if not zoom:
        fig, (a1, a2, a3) = _new_fig(3, (3.0, 1.2, 0.9), (14, 8.0), bottom=0.08)
    else:
        fig, (a1, a2) = _new_fig(2, (2.2, 1.3), (14, 6.6), bottom=0.075)
    ttl = (f"Клієнт {client} | Local-Vol Corridor Consensus | Режим: {mode} | seed {seed}"
           + (f" | збільшення: вікно {wstar} (idx {lo_i}–{hi_i - 1}, найбільше позначень: {int(flags_per_win[wstar])})" if zoom else ""))
    fig.suptitle(ttl, fontsize=11.5, fontweight="bold")
    xs = idx[sl]
    a1.fill_between(xs, lo[sl], up[sl], color=C["band"], alpha=0.75, lw=0, rasterized=True,
                    label="коридор [centre − k_w·σ_loc, centre + k_w·σ_loc]")
    a1.plot(xs, ctr[sl], color="#4a6f94", lw=0.8, ls="--", rasterized=True, label="centre(t) = ковзна медіана (9)")
    a1.plot(xs, raw[sl], color=C["raw"], lw=0.9 if not zoom else 1.1, rasterized=True, label="сирий сигнал battery_value")
    if zoom:
        v = np.flatnonzero(viol[sl] & ~mask[sl])
        if v.size:
            a1.scatter(xs[v], raw[sl][v], s=26, facecolors="none", edgecolors="#555555", lw=0.8, zorder=4,
                       label=f"поза коридором, але Consensus не підтвердив ({v.size})")
    f = np.flatnonzero(mask[sl])
    a1.scatter(xs[f], raw[sl][f], s=9 if not zoom else 24, color=C["anom"], lw=0, zorder=5, rasterized=True,
               label=f"позначено Consensus ({f.size})")
    a1.set_ylabel(SIGNAL_YLABEL)
    _legend(a1, "best" if zoom else "ll")
    _window_marks(a1, n, WINDOW, numbers=not zoom, xlim=(lo_i, hi_i))
    _time_axis(a1, ts, lo_i, hi_i)
    half = 0.5 * (up - lo)
    a1.text(0.995, 0.90 if not zoom else 0.02, f"півширина коридору: медіана {_fmt(float(np.median(half[sl])))}, макс {_fmt(float(half[sl].max()))} "
            f"(на сходинкових цілочисельних даних σ_loc лежить на підлозі, коридор майже нульової ширини)",
            transform=a1.transAxes, ha="right", va="top" if not zoom else "bottom", fontsize=7.2, color=C["mute"])
    if not zoom:
        sg = cor["sigma_loc"].to_numpy()
        a2.plot(idx, sg, color="#4a6f94", lw=0.8, rasterized=True, label="σ_loc(t) (локальна MAD-волатильність, з підлогою)")
        a2.plot(idx, cor["k_w"].to_numpy() * sg, color=C["mute"], lw=0.7, ls="--", rasterized=True, label="півширина коридору k_w·σ_loc")
        a2.set_yscale("log")
        a2.set_ylabel("σ_loc(t), лог-шкала")
        _legend(a2, "above", 2)
        _window_marks(a2, n, WINDOW)
        kw = cor.groupby("window_id")["k_w"].first()
        for w, k in kw.items():
            a3.hlines(k, (w - 1) * WINDOW, w * WINDOW, color=C["thr"], lw=1.6)
            a3.text((w - 0.5) * WINDOW, k, f"{k:.2f}", ha="center", va="bottom", fontsize=6.2, color=C["ink"])
        a3.set_ylim(2.3, 4.9)
        a3.set_ylabel("k_w по вікнах\n(межі 2.5…4.6)")
        a3.set_xlabel("Індекс точки; вікна по 600 точок")
        _window_marks(a3, n, WINDOW)
        a3.set_xlim(-n * 0.004, n * 1.004)
    else:
        lvl = cons["level"].to_numpy()[sl]
        thr = cons["thr_level_idx"].to_numpy()[sl]
        a2.plot(xs, lvl, color=C["score"], lw=0.9, label="Consensus level (комбінований)")
        a2.plot(xs, thr, color=C["thr"], lw=1.2, label="поріг eff_thr_i = base·regime_gate_i (по індексах)")
        a2.scatter(xs[f], lvl[f], s=22, color=C["anom"], lw=0, zorder=5, label="позначені точки")
        sl2 = _maybe_symlog(a2, [lvl], thr)
        a2.set_ylabel("Consensus level" + ("\n(симлог-шкала)" if sl2 else ""))
        a2.set_xlabel(f"Індекс точки (вікно {wstar}: {lo_i}…{hi_i - 1})")
        _legend(a2, "above", 3)
        a2.set_xlim(lo_i, hi_i - 1)
    nflag_all = int(mask.sum())
    foot = (f"Коридор перераховано нативною compute_local_volatility_corridor на СИРОМУ вікні (без LSTM; однаковий для всіх режимів), "
            f"centre=(lower+upper)/2, σ_loc=(upper−lower)/(2k_w). Позначення Consensus (final_mask, {nflag_all}) залежать від режиму. "
            f"Перерахунок Consensus з збережених базових оцінок збігається зі збереженим level (|Δ|<1e-9) у всіх 225 вікнах.")
    _footer(fig, _wrap(foot, 215))
    base = run / "figures" / "raw" / kind_dir / mode / f"client{client}"
    _save(fig, base)
    tab = cor.copy()
    tab["consensus_level"] = cons["level"].to_numpy()
    tab["consensus_thr"] = cons["thr_level_idx"].to_numpy()
    tab["consensus_flag"] = mask
    dpath = run / "figure_data" / "raw" / kind_dir / mode / f"client{client}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    (tab if not zoom else tab.iloc[sl]).to_parquet(dpath, index=False)
    cap = (f"Клієнт {client}, режим {mode}: фактичний коридор Local-Vol (нижня/верхня межа по індексах), centre(t), σ_loc(t), "
           f"k_w по вікнах і точки, позначені Consensus." if not zoom else
           f"Клієнт {client}, режим {mode}: збільшення вікна {wstar} з найбільшою кількістю позначень Consensus; "
           f"коридор, точки поза коридором і Consensus level проти порога eff_thr_i.")
    return gl.make_entry(
        id=gl.safe_id(f"{kind_dir}__{mode}__c{client}__s{seed}"), type=kind_dir, client=client, mode=mode,
        method="local_vol_corridor_consensus", seed=seed, png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath), caption_uk=cap, threshold_kind="per_index",
        method_label="Local-Vol Corridor Consensus",
        notes=["Коридор не зберігається ноутбуком; перерахований нативною функцією на сирому вікні.",
               "Не кожне позначення лежить поза коридором: етап 2 допускає також LSTM-канали (dual/strong)."],
        counts=dict(n_points=n, n_flagged=int(mask.sum()) if not zoom else int(f.size), zoom_window=wstar if zoom else 0,
                    n_outside_corridor=int(viol.sum()), n_flagged_outside_corridor=int((mask & viol).sum())))


# ----------------------------------------------------------------------------------------------- 3. dyn-dur
def make_dyndur(run: Path, mode: str, client: int, seed: int = PRIMARY_SEED) -> Dict[str, Any]:
    run = Path(run)
    d = pd.read_parquet(native_dir(run) / f"dyndur_{mode}_client{client}.parquet")
    n = len(d)
    assert n == N_EXPECTED
    idx = d["idx"].to_numpy()
    mask = d["flagged"].to_numpy(bool)
    assert np.array_equal(mask, d["stored_flag"].to_numpy(bool)), "recomputed flags != stored"
    assert np.abs(d["level"] - d["stored_level"]).max() < 1e-9
    ts = load_timestamps(str(run))[client]
    wid = d["window_id"].to_numpy()
    fig, ax = _new_fig(5, (1.7, 1.5, 1.0, 0.8, 1.7), (14, 11.2), bottom=0.06)
    a1, a2, a3, a4, a5 = ax
    fig.suptitle(f"Клієнт {client} | Robust Dyn-Dur: внутрішня діагностика | Режим: {mode} | seed {seed}",
                 fontsize=11.5, fontweight="bold")
    mi = np.flatnonzero(mask)
    a1.plot(idx, d["raw"], color=C["raw"], lw=0.8, rasterized=True, label="сирий сигнал battery_value")
    a1.scatter(mi, d["raw"].to_numpy()[mi], s=8, color=C["anom"], lw=0, zorder=4, rasterized=True, label=f"позначено ({mi.size})")
    a1.set_ylabel(SIGNAL_YLABEL)
    _legend(a1, "ll")
    _window_marks(a1, n, WINDOW, numbers=True)
    _time_axis(a1, ts)
    for col, cc, lab, lw_, al_, z_ in (("norm_slope", C["comp_slope"], "norm_slope (нахил / поріг_slope)", 0.5, 0.55, 2),
                                       ("norm_lvl", C["comp_lvl"], "norm_lvl (|x−ковз.середнє|/MAD / поріг_lvl)", 0.7, 0.9, 3),
                                       ("norm_var", C["comp_var"], "norm_var (локальна дисперсія / поріг_var)", 0.7, 0.9, 4)):
        a2.plot(idx, d[col], color=cc, lw=lw_, alpha=al_, zorder=z_, rasterized=True, label=lab)
    a2.axhline(1.0, color=C["thr"], lw=0.8, ls="--", label="1 = компонента на власному порозі")
    _maybe_symlog(a2, [d[c].to_numpy() for c in ("norm_lvl", "norm_slope", "norm_var")], np.array([1.0]))
    a2.set_ylabel("Нормовані компоненти\n(симлог-шкала)")
    _legend(a2, "above", 4)
    _window_marks(a2, n, WINDOW)
    a3.plot(idx, d["max_run"], color="#444444", lw=0.8, drawstyle="steps-post", rasterized=True,
            label="max_run: довжина поточної монотонної серії (точок)")
    for w, g in d.groupby("window_id"):
        a3.hlines(g["min_dur"].iloc[0], g["idx"].iloc[0], g["idx"].iloc[-1], color=C["anom"], lw=1.4,
                  label="min_dur вікна (мінімальна тривалість)" if w == 1 else None)
    a3.set_ylabel("Тривалість\n(точок)")
    _legend(a3, "above", 2)
    _window_marks(a3, n, WINDOW)
    a4.plot(idx, d["persistence_factor"], color="#6a4c93", lw=0.8, drawstyle="steps-post", rasterized=True,
            label="persistence_factor = 1 + α·excess_ratio")
    a4.set_ylabel("Множник\nстійкості")
    _legend(a4, "above", 1)
    _window_marks(a4, n, WINDOW)
    a5.plot(idx, d["level"], color=C["score"], lw=0.7, rasterized=True, label="фінальний level (з LSTM-підсиленням)")
    tx, ty = _step_with_breaks(idx, d["peak_thr"].to_numpy(), wid)
    a5.plot(tx, ty, color=C["thr"], lw=1.4, zorder=5, label="peak_thr (по вікнах)")
    a5.scatter(mi, d["level"].to_numpy()[mi], s=8, color=C["anom"], lw=0, zorder=6, rasterized=True, label=f"level > peak_thr ({mi.size})")
    sl = _maybe_symlog(a5, [d["level"].to_numpy()], d["peak_thr"].to_numpy())
    a5.set_ylabel("Фінальний level vs поріг" + ("\n(симлог-шкала)" if sl else ""))
    a5.set_xlabel("Індекс точки; вікна по 600 точок")
    _legend(a5, "above", 3)
    a5.set_xlim(-n * 0.004, n * 1.004)
    _window_marks(a5, n, WINDOW)
    foot = ("Перераховано через нативні estimate_dyn_dur_params_from_signal / recalculate_elevated_level_and_peak_cut; "
            "pre_err = |вікно − передбачення raw-мережі| (перші 30 точок вікна = 0). Перевірка: перерахований level/score/поріг "
            f"збігаються зі збереженими (|Δ|<1e-9); {mi.size} позначень.")
    _footer(fig, _wrap(foot, 215))
    base = run / "figures" / "raw" / "dyndur_diag" / mode / f"client{client}"
    _save(fig, base)
    dpath = run / "figure_data" / "raw" / "dyndur_diag" / mode / f"client{client}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"dyndur_diag__{mode}__c{client}__s{seed}"), type="dyndur_diag", client=client, mode=mode,
        method="robust_dyn_dur", seed=seed, png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")),
        data=rel(run, dpath), threshold_kind="per_window", method_label="Robust Dyn-Dur",
        caption_uk=f"Клієнт {client}, режим {mode}: компоненти рівня/нахилу/дисперсії, тривалість і множник стійкості, "
                   f"фінальний level проти peak_thr (у кожному вікні свій).",
        notes=["Перерахунок через нативні функції; max|Δ| проти збережених < 1e-9 (див. native_recompute_checks.json)."],
        counts=dict(n_points=n, n_flagged=int(mi.size), peak_thr_min=float(d.peak_thr.min()), peak_thr_max=float(d.peak_thr.max())))


# ----------------------------------------------------------------------------------------------- 4. repair triptych
def make_repair(run: Path, mode: str, client: int, seed: int = PRIMARY_SEED, window_no: Optional[int] = None) -> Dict[str, Any]:
    run = Path(run)
    zoom = window_no is not None
    sg = load_signals(str(run), mode, seed)
    raw = sg[f"client{client}_raw"].to_numpy(float)
    rep = sg[f"client{client}_repaired_stitched"].to_numpy(float)
    n = len(raw)
    assert n == N_EXPECTED
    diff = rep - raw
    rp = pd.read_parquet(results_dir(run, mode, seed) / "repairs.parquet")
    rp = rp[rp["client"] == client]
    src = np.zeros(n, bool)
    src[rp.loc[rp.in_src_mask, "idx"].to_numpy()] = True
    cap = np.zeros(n, bool)
    cap[rp.loc[rp.in_capped_mask, "idx"].to_numpy()] = True
    changed = diff != 0
    assert set(np.flatnonzero(changed)) == set(rp.loc[rp.changed, "idx"].to_numpy()), "changed set != repairs.parquet"
    cons = load_method(run, mode, seed, client, "local_vol_corridor_consensus")
    assert np.array_equal(cons["final_mask"].to_numpy(bool), src), "repair source mask != Consensus mask"
    ts = load_timestamps(str(run))[client]
    lo_i, hi_i = (0, n) if not zoom else ((window_no - 1) * WINDOW, window_no * WINDOW)
    sl = slice(lo_i, hi_i)
    x = np.arange(n)[sl]
    ch_fl = changed & src
    ch_unfl = changed & ~src
    fig, (a1, a2, a3) = _new_fig(3, (1.4, 1.4, 1.2), (14, 8.3), bottom=0.07)
    ttl = f"Клієнт {client} | Відновлення сигналу (raw → repaired) | Режим: {mode} | seed {seed}"
    if zoom:
        ttl += f" | збільшення: вікно {window_no} (idx {lo_i}–{hi_i - 1})"
    fig.suptitle(ttl, fontsize=11.5, fontweight="bold")
    mk = dict(rasterized=True)
    a1.plot(x, raw[sl], color=C["raw"], lw=0.9 if not zoom else 1.1, label="сирий сигнал", **mk)
    fi = np.flatnonzero(src[sl])
    a1.scatter(x[fi], raw[sl][fi], s=8 if not zoom else 22, color=C["anom"], lw=0, zorder=4,
               label=f"позначено Consensus = маска відновлення ({int(src[sl].sum())})", **mk)
    a1.set_ylabel(SIGNAL_YLABEL)
    _legend(a1, "best" if zoom else "ll")
    a2.plot(x, rep[sl], color=C["repaired"], lw=0.9 if not zoom else 1.1, label="відновлений (зліплений) сигнал", **mk)
    a2.plot(x, raw[sl], color=C["raw"], lw=0.5, alpha=0.35, label="сирий (для порівняння)", **mk)
    a2.set_ylabel("Відновлений сигнал\n(рівні battery_value)")
    _legend(a2, "above", 2)
    a3.axhline(0, color="#444444", lw=0.6)
    if zoom:
        a3.vlines(x, 0, diff[sl], color="#bbbbbb", lw=0.5)
    ui = np.flatnonzero(ch_unfl[sl])
    fi2 = np.flatnonzero(ch_fl[sl])
    a3.scatter(x[ui], diff[sl][ui], s=5 if not zoom else 16, color=C["changed_unflagged"], lw=0, alpha=0.8, zorder=3,
               label=f"змінено, але не позначено Consensus ({int(ch_unfl[sl].sum())})", **mk)
    a3.scatter(x[fi2], diff[sl][fi2], s=8 if not zoom else 22, color=C["anom"], lw=0, alpha=0.9, zorder=4,
               label=f"змінено і позначено Consensus ({int(ch_fl[sl].sum())})", **mk)
    amax = float(np.abs(diff[sl]).max()) if diff[sl].size else 0.0
    sl3 = amax > 0.2
    if sl3:
        a3.set_yscale("symlog", linthresh=0.05, linscale=0.8)
    a3.set_ylim(-1.6 * amax - 0.02, 1.6 * amax + 0.02)
    if sl3:
        _symlog_ticks(a3, 1.6 * amax)
    a3.set_ylabel("Різниця repaired − raw" + ("\n(симлог, лін. до ±0.05)" if sl3 else ""))
    a3.set_xlabel("Індекс точки; вікна по 600 точок" if not zoom else f"Індекс точки (вікно {window_no}: {lo_i}…{hi_i - 1})")
    _legend(a3, "above", 2)
    for a in (a1, a2, a3):
        _window_marks(a, n, WINDOW, numbers=(a is a1 and not zoom), xlim=(lo_i, hi_i))
    a3.set_xlim((-n * 0.004, n * 1.004) if not zoom else (lo_i, hi_i - 1))
    _time_axis(a1, ts, lo_i, hi_i)
    big = changed & (np.abs(diff) > 0.01)
    scope = f"у вікні {window_no}" if zoom else "у всьому ряді"
    foot = (f"Позначення = маска Consensus (збігається з in_src_mask у repairs.parquet); обмеження max_repair_ratio=0.2 викинуло "
            f"{int((src & ~cap)[sl].sum())} позначених точок з відновлення {scope}. Змінено {int(changed[sl].sum())} точок, із них "
            f"{int(ch_unfl[sl].sum())} не позначені Consensus (побічне згладжування біля позначених), |Δ|>0.01: {int(big[sl].sum())}. "
            f"idx {lo_i}–{hi_i - 1} = {_ts_span(ts, lo_i, hi_i)}.")
    _footer(fig, _wrap(foot, 215))
    tag = f"client{client}" if not zoom else f"client{client}_w{window_no}"
    kind = "repair" if not zoom else "repair_zoom"
    base = run / "figures" / "raw" / kind / mode / tag
    _save(fig, base)
    tab = pd.DataFrame({"idx": np.arange(n), "raw": raw, "repaired": rep, "diff": diff, "consensus_flag": src,
                        "in_capped_mask": cap, "changed": changed, "changed_not_flagged": ch_unfl})
    dpath = run / "figure_data" / "raw" / kind / mode / f"{tag}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    (tab if not zoom else tab.iloc[sl]).to_parquet(dpath, index=False)
    eid = f"{kind}__{mode}__c{client}__s{seed}" + (f"__w{window_no}" if zoom else "")
    return gl.make_entry(
        id=gl.safe_id(eid), type=kind, client=client, mode=mode, method="local_vol_corridor_consensus", seed=seed,
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        threshold_kind="per_index", method_label="Local-Vol Corridor Consensus (маска відновлення)",
        caption_uk=(f"Клієнт {client}, режим {mode}: сирий / відновлений / різниця; червоні = змінені точки, позначені Consensus, "
                    f"коричнево-оранжеві = змінені, але не позначені." + (f" Збільшення: вікно {window_no}." if zoom else "")),
        notes=["Відновлення керується маскою Consensus, обмеженою max_repair_ratio; частина змін — побічне згладжування."],
        counts=dict(n_points=n, n_flagged=int(src[sl].sum()), n_changed=int(changed[sl].sum()),
                    n_changed_flagged=int(ch_fl[sl].sum()), n_changed_not_flagged=int(ch_unfl[sl].sum()),
                    n_changed_not_flagged_abs_gt_0p01=int((ch_unfl & (np.abs(diff) > 0.01))[sl].sum()),
                    n_flagged_dropped_by_cap=int((src & ~cap)[sl].sum()), window=window_no or 0))


# ----------------------------------------------------------------------------------------------- 5. forecast
def _roll_rmse(abs_err: np.ndarray, win: int = 31) -> np.ndarray:
    e2 = pd.Series(np.asarray(abs_err, float) ** 2)
    return np.sqrt(e2.rolling(win, center=True, min_periods=8).mean().to_numpy())


def _concat_client(z: Dict[str, np.ndarray], key: str, client: int) -> np.ndarray:
    return z[key][:, client - 1, :].reshape(-1)


def _forecast_arrays(run: Path, mode: str, client: int, seed: int):
    z = load_npz(str(run), mode, seed)
    tgt = _concat_client(z, "win", client)
    pr, pp = _concat_client(z, "pred_raw", client), _concat_client(z, "pred_rep", client)
    e_raw = _concat_client(z, "pre_err_raw", client)
    e_rep = _concat_client(z, "err_rep_vs_raw_target", client)
    clean = _concat_client(z, "clean_mask", client).astype(bool)
    n = tgt.size
    valid = np.zeros(n, bool)
    seq = 30
    for w in range(1, n // WINDOW):  # window 1 has no model (pred == target), first 30 pts of each window are priming
        valid[w * WINDOW + seq:(w + 1) * WINDOW] = True
    return tgt, pr, pp, e_raw, e_rep, clean, valid


def make_forecast(run: Path, mode: str, client: int, kind: str, seed: int = PRIMARY_SEED) -> Dict[str, Any]:
    assert kind in ("forecast_full", "forecast_zoom", "forecast_error")
    run = Path(run)
    tgt, pr, pp, e_raw, e_rep, clean, valid = _forecast_arrays(run, mode, client, seed)
    n = tgt.size
    assert n == N_EXPECTED
    pw = load_per_window(str(run), mode, seed)
    pw = pw[(pw["client"] == client)].sort_values("fl_step")
    ts = load_timestamps(str(run))[client]
    x = np.arange(n)
    ae_raw = np.where(valid, np.abs(tgt - pr), np.nan)
    ae_rep = np.where(valid, np.abs(tgt - pp), np.nan)
    assert np.allclose(np.nan_to_num(ae_raw), np.where(valid, e_raw, 0.0), atol=1e-9), "pre_err_raw != |win - pred_raw|"
    assert np.allclose(np.nan_to_num(ae_rep), np.where(valid, e_rep, 0.0), atol=1e-9), "err_rep != |win - pred_rep|"
    prn, ppn = np.where(valid, pr, np.nan), np.where(valid, pp, np.nan)
    oos = pw[pw["is_prequential_oos"]]
    wstar = int(oos.loc[oos[["raw_net_mse", "rep_net_mse"]].max(axis=1).idxmax(), "fl_step"])
    mode_dir = {"forecast_full": "full", "forecast_zoom": "zoom", "forecast_error": "error"}[kind]
    tag = f"client{client}"
    if kind == "forecast_full":
        fig, (a1, a2) = _new_fig(2, (2.0, 1.1), (14, 6.6), bottom=0.075)
        a1.plot(x, tgt, color=C["raw"], lw=0.9, rasterized=True, label="ціль: сирий battery_value")
        a1.plot(x, prn, color=C["net_raw"], lw=0.6, alpha=0.85, rasterized=True, label="raw-мережа (до оновлення)")
        a1.plot(x, ppn, color=C["net_rep"], lw=0.6, alpha=0.85, rasterized=True, label="repaired-мережа (до оновлення)")
        a1.set_ylabel(SIGNAL_YLABEL)
        _legend(a1, "ll")
        _window_marks(a1, n, WINDOW, numbers=True)
        _time_axis(a1, ts)
        pw_oos = pw[pw["is_prequential_oos"]]
        for w, g in pw_oos.iterrows():
            lo_x, hi_x = (int(g.fl_step) - 1) * WINDOW, int(g.fl_step) * WINDOW
            a2.hlines(g.raw_net_mse, lo_x, hi_x, color=C["net_raw"], lw=1.5,
                      label="OOS MSE raw-мережі (чисті точки)" if w == pw_oos.index[0] else None)
            a2.hlines(g.rep_net_mse, lo_x, hi_x, color=C["net_rep"], lw=1.5,
                      label="OOS MSE repaired-мережі" if w == pw_oos.index[0] else None)
        a2.set_ylabel("MSE по вікну\n(лише чисті точки)")
        a2.set_xlabel("Індекс точки; вікно 1 — без моделі (прогноз = ціль), перші 30 точок кожного вікна — розігрів")
        _legend(a2, "above", 2)
        a2.set_xlim(-n * 0.004, n * 1.004)
        _window_marks(a2, n, WINDOW)
        cap = (f"Клієнт {client}, режим {mode}: передбачення двох LSTM-мереж до оновлення проти цілі (повний ряд) і MSE по вікнах. "
               f"На повній довжині різниця малопомітна — див. збільшення та похибки.")
    elif kind == "forecast_zoom":
        lo_i, hi_i = (wstar - 1) * WINDOW, wstar * WINDOW
        sl = slice(lo_i, hi_i)
        fig, (a1, a2) = _new_fig(2, (1.9, 1.2), (14, 6.6), bottom=0.075)
        a1.plot(x[sl], tgt[sl], color=C["raw"], lw=1.1, label="ціль: сирий battery_value")
        a1.plot(x[sl], prn[sl], color=C["net_raw"], lw=0.9, label="raw-мережа (до оновлення)")
        a1.plot(x[sl], ppn[sl], color=C["net_rep"], lw=0.9, label="repaired-мережа (до оновлення)")
        nc = np.flatnonzero(~clean[sl] & valid[sl])
        a1.scatter(x[sl][nc], tgt[sl][nc], s=14, marker="x", color="#777777", lw=0.7, zorder=3,
                   label=f"не чисті точки (виключені з MSE): {nc.size}")
        a1.set_ylabel(SIGNAL_YLABEL)
        _legend(a1, "best")
        a2.plot(x[sl], ae_raw[sl], color=C["net_raw"], lw=0.9, label=f"|похибка| raw-мережі; MSE={float(pw.loc[pw.fl_step == wstar, 'raw_net_mse'].iloc[0]):.4f}")
        a2.plot(x[sl], ae_rep[sl], color=C["net_rep"], lw=0.9, label=f"|похибка| repaired-мережі; MSE={float(pw.loc[pw.fl_step == wstar, 'rep_net_mse'].iloc[0]):.4f}")
        _maybe_symlog(a2, [ae_raw[sl], ae_rep[sl]], np.array([0.5]))
        a2.set_ylabel("|ціль − передбачення|\n(рівні battery_value)")
        a2.set_xlabel(f"Індекс точки (вікно {wstar}: {lo_i}…{hi_i - 1}); вікно з найбільшим OOS MSE")
        _legend(a2, "above", 2)
        a2.set_xlim(lo_i, hi_i - 1)
        _time_axis(a1, ts, lo_i, hi_i)
        for a in (a1, a2):
            _window_marks(a, n, WINDOW, xlim=(lo_i, hi_i))
        tag = f"client{client}_w{wstar}"
        cap = f"Клієнт {client}, режим {mode}: збільшення вікна {wstar} (найбільший OOS MSE серед двох мереж) — передбачення проти цілі та модулі похибок."
    else:
        fig, (a1, a2, a3) = _new_fig(3, (1.3, 1.3, 1.2), (14, 8.0), bottom=0.07)
        rm_raw, rm_rep = _roll_rmse(ae_raw), _roll_rmse(ae_rep)
        for a, ae, rm, cc, nm in ((a1, ae_raw, rm_raw, C["net_raw"], "raw-мережі"), (a2, ae_rep, rm_rep, C["net_rep"], "repaired-мережі")):
            a.plot(x, ae, color=cc, lw=0.4, alpha=0.35, rasterized=True, label=f"|ціль − прогноз| {nm}")
            a.plot(x, rm, color=cc, lw=1.6, rasterized=True, label=f"ковзний RMSE {nm} (31 точка)")
            a.set_ylabel("|похибка| та RMSE\n(рівні battery_value)")
            a.set_ylim(bottom=0)
            _legend(a, "best" if a is a1 else "above", 2)
        dlt = rm_rep - rm_raw
        a3.axhline(0, color="#444444", lw=0.6)
        a3.fill_between(x, 0, dlt, where=np.nan_to_num(dlt) > 0, color=C["anom"], lw=0, alpha=0.85, rasterized=True,
                        label="repaired-мережа гірша")
        a3.fill_between(x, 0, dlt, where=np.nan_to_num(dlt) < 0, color=C["repaired"], lw=0, alpha=0.85, rasterized=True,
                        label="repaired-мережа краща")
        a3.set_ylabel("Δ ковзного RMSE\n(repaired − raw)")
        a3.set_xlabel("Індекс точки; вікно 1 без моделі, перші 30 точок кожного вікна — розігрів")
        _legend(a3, "above", 2)
        a3.set_xlim(-n * 0.004, n * 1.004)
        for a in (a1, a2, a3):
            _window_marks(a, n, WINDOW, numbers=(a is a1))
        _time_axis(a1, ts)
        extra_cols = {"roll_rmse_raw_net": rm_raw, "roll_rmse_rep_net": rm_rep, "delta_roll_rmse": dlt}
        cap = (f"Клієнт {client}, режим {mode}: модулі похибок двох мереж проти сирої цілі (тонко), ковзний RMSE (жирно) "
               f"і різниця RMSE repaired − raw (червоне = repaired гірша).")
    fig.suptitle(f"Клієнт {client} | Прогноз LSTM (до оновлення): raw- vs repaired-мережа | Режим: {mode} | seed {seed}",
                 fontsize=11.5, fontweight="bold")
    _footer(fig, _wrap("Ціль = сирий battery_value (рівні, одиниця не задокументована). MSE лічиться лише на чистих точках "
                       "(спільна маска), похибки на графіку — на всіх валідних точках. Вікно 1 — без моделі, прогноз = ціль.", 215))
    base = run / "figures" / "forecast" / mode_dir / mode / tag
    _save(fig, base)
    tab = pd.DataFrame({"idx": x, "window_id": x // WINDOW + 1, "target": tgt, "pred_raw_net": prn, "pred_rep_net": ppn,
                        "abs_err_raw_net": ae_raw, "abs_err_rep_net": ae_rep, "clean_mask": clean, "valid": valid,
                        **(extra_cols if kind == "forecast_error" else {})})
    dpath = run / "figure_data" / "forecast" / mode_dir / mode / f"{tag}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(dpath, index=False)
    mse_raw = float(oos["raw_net_mse"].mean())
    mse_rep = float(oos["rep_net_mse"].mean())
    return gl.make_entry(
        id=gl.safe_id(f"{kind}__{mode}__c{client}__s{seed}"), type=kind, client=client, mode=mode, method="", seed=seed,
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=cap, threshold_kind="none",
        notes=["MSE лічиться на чистих точках; графік похибок — на всіх валідних точках (вікно 1 та розігрів виключені)."],
        counts=dict(n_points=n, oos_mse_raw_net_seed_mean=mse_raw, oos_mse_rep_net_seed_mean=mse_rep,
                    zoom_window=wstar if kind == "forecast_zoom" else 0))


# ----------------------------------------------------------------------------------------------- 5b. fl figures
def _seed_style(seed: int):
    return dict(lw=1.8, alpha=1.0, marker="o", ms=3.2, zorder=4) if seed == PRIMARY_SEED else \
        dict(lw=0.8, alpha=0.7, marker=None, ls="--" if seed == 1042 else ":", zorder=3)


def make_mse_per_round(run: Path, mode: str, client: int) -> Dict[str, Any]:
    run = Path(run)
    rows = []
    for s in SEEDS:
        pw = load_per_window(str(run), mode, s)
        rows.append(pw[(pw["client"] == client) & pw["is_prequential_oos"]][["seed", "fl_step", "raw_net_mse", "rep_net_mse"]])
    d = pd.concat(rows, ignore_index=True)
    fig, (a1, a2) = _new_fig(2, (1, 1), (11, 6.4), bottom=0.07)
    ymax = float(d[["raw_net_mse", "rep_net_mse"]].max().max())
    for ax, col, cc, nm in ((a1, "raw_net_mse", C["net_raw"], "raw-мережа (net1, навчання на сигналі з аномаліями)"),
                            (a2, "rep_net_mse", C["net_rep"], "repaired-мережа (net2, навчання на відновленому сигналі)")):
        for s in SEEDS[::-1]:
            g = d[d.seed == s].sort_values("fl_step")
            ax.plot(g.fl_step, g[col], color=cc, label=f"seed {s}" + (" (основний)" if s == PRIMARY_SEED else ""), **_seed_style(s))
        ax.set_ylabel("OOS MSE за вікно\n(чисті точки)")
        ax.set_title(nm, fontsize=9, loc="left")
        ax.set_ylim(0, ymax * 1.08)
        ax.legend(loc="best", ncol=3)
    a2.set_xlabel("Крок вікна fl_step (prequential OOS, кроки 2…25)")
    fig.suptitle(f"Клієнт {client} | OOS MSE по раундах | Режим: {mode}", fontsize=11.5, fontweight="bold")
    _footer(fig, "Три seed: тонкі лінії (1042 пунктир, 2042 крапки), жирна лінія = seed 42 (основний). Спільна вісь Y для обох мереж.")
    base = run / "figures" / "fl" / "mse_per_round" / mode / f"client{client}"
    _save(fig, base)
    dpath = run / "figure_data" / "fl" / "mse_per_round" / mode / f"client{client}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"mse_per_round__{mode}__c{client}__s3"), type="mse_per_round", client=client, mode=mode, seed="all",
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=f"Клієнт {client}, режим {mode}: OOS MSE двох мереж по вікнах для трьох seed (жирна — seed 42).",
        threshold_kind="none", counts=dict(n_rows=len(d), max_mse=ymax),
        notes=["Спайки rep-мережі у local_only: c2 s42 крок 17, c2 s2042 крок 25, c3 s1042 крок 6."] if mode == "local_only" else "")


def make_train_loss(run: Path, mode: str, client: int) -> Dict[str, Any]:
    run = Path(run)
    fr = load_fl_rounds(str(run), mode)
    d = fr[fr["client"] == client][["seed", "fl_step", "net", "train_loss", "epochs_run_true"]].copy()
    fig, (a1, a2) = _new_fig(2, (1, 1), (11, 6.4), bottom=0.07)
    for ax, net, cc, nm in ((a1, "raw", C["net_raw"], "raw-мережа"), (a2, "rep", C["net_rep"], "repaired-мережа")):
        for s in SEEDS[::-1]:
            g = d[(d.seed == s) & (d.net == net)].sort_values("fl_step")
            ax.plot(g.fl_step, g.train_loss, color=cc, label=f"seed {s}" + (" (основний)" if s == PRIMARY_SEED else ""), **_seed_style(s))
        ax.set_yscale("log")
        ax.set_ylabel("Втрата навчання\n(лог-шкала)")
        ax.set_title(f"{nm}: втрата навчання клієнта {client} у кроці fl_step", fontsize=9, loc="left")
        ax.legend(loc="best", ncol=3)
    a2.set_xlabel("Крок вікна fl_step (1…25; крок 1 — розігрів)")
    fig.suptitle(f"Клієнт {client} | Втрата навчання по раундах | Режим: {mode}", fontsize=11.5, fontweight="bold")
    _footer(fig, "Тонкі лінії: seed 1042 (пунктир) і 2042 (крапки); жирна — seed 42. У fedavg / fedprox_inv_loss — локальна втрата клієнта перед агрегацією.")
    base = run / "figures" / "fl" / "train_loss" / mode / f"client{client}"
    _save(fig, base)
    dpath = run / "figure_data" / "fl" / "train_loss" / mode / f"client{client}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=gl.safe_id(f"train_loss__{mode}__c{client}__s3"), type="train_loss", client=client, mode=mode, seed="all",
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk=f"Клієнт {client}, режим {mode}: втрата навчання raw- і repaired-мережі по fl_step, три seed.",
        threshold_kind="none", counts=dict(n_rows=len(d)), notes="")


def make_oos_summary(run: Path) -> Dict[str, Any]:
    run = Path(run)
    sm = run / "raw_replication" / "native" / "_summary"
    ours = pd.read_csv(sm / "native_oos_summary_ours.csv")
    emb = pd.read_csv(sm / "native_oos_summary_embedded.csv")
    seeds_rows = []
    for m in MODES:
        for s in SEEDS:
            pw = load_per_window(str(run), m, s)
            g = pw[pw["is_prequential_oos"]].groupby("client")[["raw_net_mse", "rep_net_mse"]].mean().reset_index()
            g["fl_mode"], g["seed"] = m, s
            seeds_rows.append(g)
    ps = pd.concat(seeds_rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(13, 5.8), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
    groups = [(m, c) for m in MODES for c in CLIENTS]
    rows = []
    for gi, (m, c) in enumerate(groups):
        o = ours[(ours.fl_mode == m) & (ours.client == c)].iloc[0]
        e = emb[(emb.fl_mode == m) & (emb.client == c)].iloc[0]
        for dx, col, cc, nm in ((-0.2, "net1_oos_mse", C["net_raw"], "net1"), (0.2, "net2_oos_mse", C["net_rep"], "net2")):
            ax.bar(gi + dx, o[col], width=0.36, color=cc, alpha=0.55, lw=0, zorder=2)
            ax.scatter([gi + dx], [e[col]], marker="D", s=46, facecolors="white", edgecolors="black", lw=1.2, zorder=6)
            sv = ps[(ps.fl_mode == m) & (ps.client == c)]["raw_net_mse" if nm == "net1" else "rep_net_mse"]
            ax.scatter(np.full(len(sv), gi + dx), sv, s=9, color="#444444", lw=0, zorder=5)
            rows.append(dict(fl_mode=m, client=c, net=nm, ours_3seed_mean=float(o[col]), embedded=float(e[col]),
                             ratio_ours_over_embedded=float(o[col] / e[col]),
                             seed_means=";".join(f"{v:.6f}" for v in sv)))
            if abs(o[col] / e[col] - 1) > 0.2:
                ax.annotate(f"ноутбук {e[col]:.4f}\nнаш {o[col]:.4f}", (gi + dx, max(o[col], e[col])), xytext=(0, 10),
                            textcoords="offset points", ha="center", fontsize=7, color=C["ink"])
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 2.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{m}\nклієнт {c}" for m, c in groups], fontsize=7.5)
    ax.set_ylabel("OOS MSE (середнє по 3 seed × 24 вікнах), лог-шкала")
    ax.grid(axis="x", visible=False)
    for k in (2.5, 5.5):
        ax.axvline(k, color="#aaaaaa", lw=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C["net_raw"], alpha=0.55), plt.Rectangle((0, 0), 1, 1, color=C["net_rep"], alpha=0.55),
               Line2D([], [], marker="D", ls="", mfc="white", mec="black", mew=1.2, ms=6),
               Line2D([], [], marker="o", ls="", color="#444444", ms=3.5)]
    ax.legend(handles, ["net1 (raw), наш запуск", "net2 (repaired), наш запуск", "значення, вбудовані в ноутбук (порожній маркер)",
                        "середнє окремого seed"], loc="upper right", ncol=2)
    fig.suptitle("OOS MSE двох мереж: наш нативний запуск (стовпчики) проти вбудованого результату ноутбука (порожні ромби)",
                 fontsize=11.5, fontweight="bold")
    _footer(fig, "net1 збігається з вбудованими значеннями до 6 знаків у всіх 9 клітинках; net2 відрізняється (напр. local_only, клієнт 2: 0.0120 проти 0.0705) — "
                 "див. журнал паритету. Точки = середнє окремого seed.")
    base = run / "figures" / "fl" / "oos_summary" / "oos_mse_summary"
    _save(fig, base)
    dpath = run / "figure_data" / "fl" / "oos_summary" / "oos_mse_summary.csv"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dpath, index=False)
    return gl.make_entry(
        id="oos_summary__all__s3", type="oos_summary", client="all", mode="all", seed="all",
        png=rel(run, base.with_suffix(".png")), svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath),
        caption_uk="Середній OOS MSE (3 seed) по режиму та клієнту для двох мереж: наш запуск проти значень, вбудованих у ноутбук.",
        threshold_kind="none", counts=dict(n_groups=len(groups)),
        notes=["net1 збігається з ноутбуком до 6 знаків; net2 відрізняється (див. parity)."])


# ----------------------------------------------------------------------------------------------- 6. heatmap
def make_heatmap(run: Path, seeds: Sequence[int]) -> Dict[str, Any]:
    run = Path(run)
    recs = []
    for m in MODES:
        for s in seeds:
            pw = load_per_window(str(run), m, s)
            for c in CLIENTS:
                g = pw[pw["client"] == c]
                for me in METHODS:
                    nf = int(g[f"nflag__{me.slug}"].sum())
                    recs.append(dict(mode=m, seed=s, client=c, method=me.slug, n_flagged=nf, fraction=nf / N_EXPECTED))
    d = pd.DataFrame(recs)
    if len(seeds) == 1:  # cross-check against masks of the primary seed
        for m in MODES:
            for c in CLIENTS:
                for me in METHODS[:3] + METHODS[-1:]:
                    mk = pd.read_parquet(results_dir(run, m, seeds[0]) / "per_method" / f"client{c}" / me.slug / "masks.parquet")
                    assert int(mk["final_mask"].sum()) == int(d[(d["mode"] == m) & (d.client == c) & (d.method == me.slug)].n_flagged.iloc[0])
    agg = d.groupby(["mode", "client", "method"]).agg(fraction=("fraction", "mean"), fraction_std=("fraction", "std")).reset_index()
    cols = [(m, c) for m in MODES for c in CLIENTS]
    mat = np.array([[float(agg[(agg["mode"] == m) & (agg.client == c) & (agg.method == me.slug)].fraction.iloc[0]) for (m, c) in cols]
                    for me in METHODS])
    fig, ax = plt.subplots(figsize=(13.5, 7.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.075, 1, 0.925))
    im = ax.imshow(mat * 100, aspect="auto", cmap="YlOrBr", vmin=0, vmax=max(40.0, float(mat.max() * 100)))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"клієнт {c}" for _, c in cols])
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([me.name for me in METHODS])
    for i in range(len(METHODS)):
        for j in range(len(cols)):
            v = mat[i, j] * 100
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > 0.62 * im.get_clim()[1] else C["ink"])
    for k in (2.5, 5.5):
        ax.axvline(k, color="white", lw=3)
    sec = ax.secondary_xaxis("top")
    sec.set_xticks([1, 4, 7])
    sec.set_xticklabels(list(MODES), fontsize=10, fontweight="bold")
    sec.tick_params(length=0)
    sec.spines["top"].set_visible(False)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
    cb.set_label("частка позначених точок, %")
    which = f"seed {seeds[0]}" if len(seeds) == 1 else f"середнє по {len(seeds)} seed"
    fig.suptitle(f"Частка точок, позначених кожним детектором, на реальних даних ({which})", fontsize=12, fontweight="bold")
    _footer(fig, "частка позначених точок на реальних даних — не точність (немає ручної розмітки). Знаменник = 15000 точок клієнта; "
                 "різні режими відрізняються лише для LSTM-залежних методів (Static CP, NMS, Dyn-Dur, ACI, Consensus).")
    tag = "heatmap_seed42" if len(seeds) == 1 else "heatmap_3seed_mean"
    base = run / "figures" / "raw" / "heatmap_flag_fraction" / tag
    _save(fig, base)
    dpath = run / "figure_data" / "raw" / "heatmap_flag_fraction" / f"{tag}.parquet"
    dpath.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dpath, index=False)
    return gl.make_entry(
        id=f"heatmap_flag_fraction__{tag}", type="heatmap_flag_fraction", client="all", mode="all",
        seed=seeds[0] if len(seeds) == 1 else "all", png=rel(run, base.with_suffix(".png")),
        svg=rel(run, base.with_suffix(".svg")), data=rel(run, dpath), threshold_kind="none",
        caption_uk="Теплокарта «детектор × клієнт × режим»: частка позначених точок на реальних даних — не точність (немає ручної розмітки).",
        notes=["Це частота позначень, а не якість детекції."], counts=dict(n_cells=int(mat.size), max_fraction_pct=float(mat.max() * 100)))


def audit_counts(run: Path) -> pd.DataFrame:
    """Compare the n_flagged of every two-panel entry with the notebook's OWN anomaly_counts.csv of the same run."""
    run = Path(run)
    mf = gl.read_manifest(run / "figures" / "raw" / "figure_manifest_raw.json")
    names = {m.name: m.slug for m in METHODS}
    rows = []
    for mode in MODES:
        ac = pd.read_csv(results_dir(run, mode, PRIMARY_SEED) / "native_outputs" / "anomaly_counts.csv")
        for e in mf:
            if e["type"] != "twopanel" or e["mode"] != mode or e["seed"] != PRIMARY_SEED:
                continue
            row = ac[ac["Клієнт"] == f"Client {e['client']}"].iloc[0]
            nat = int(row[METHOD_BY_SLUG[e["method"]].name])
            rows.append(dict(mode=mode, client=e["client"], method=e["method"], figure_red_dots=e["counts"]["n_flagged"],
                             notebook_anomaly_counts_csv=nat, equal=e["counts"]["n_flagged"] == nat,
                             n_flagged_below_thr=e["counts"]["n_flagged_below_thr"],
                             n_above_thr_unflagged=e["counts"]["n_above_thr_unflagged"], threshold_kind=e["threshold_kind"]))
    df = pd.DataFrame(rows)
    out = run / "audits"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "figure_flag_count_audit.csv", index=False)
    return df


# ----------------------------------------------------------------------------------------------- orchestration
def _job(spec: Tuple[str, Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
    name, kw = spec
    t0 = time.time()
    try:
        fn = JOBS[name]
        e = fn(**kw)
        return name, e, None
    except Exception:  # noqa: BLE001
        return name, None, f"{name} {kw}: {traceback.format_exc(limit=4)}"
    finally:
        plt.close("all")


JOBS = {
    "twopanel": lambda run, mode, client, mslug: make_two_panel(Path(run), mode, client, mslug),
    "corridor": lambda run, mode, client: make_corridor(Path(run), mode, client, zoom=False),
    "corridor_zoom": lambda run, mode, client: make_corridor(Path(run), mode, client, zoom=True),
    "dyndur_diag": lambda run, mode, client: make_dyndur(Path(run), mode, client),
    "repair": lambda run, mode, client: make_repair(Path(run), mode, client),
    "repair_zoom": lambda run, mode, client, window_no: make_repair(Path(run), mode, client, window_no=window_no),
    "forecast_full": lambda run, mode, client: make_forecast(Path(run), mode, client, "forecast_full"),
    "forecast_zoom": lambda run, mode, client: make_forecast(Path(run), mode, client, "forecast_zoom"),
    "forecast_error": lambda run, mode, client: make_forecast(Path(run), mode, client, "forecast_error"),
    "mse_per_round": lambda run, mode, client: make_mse_per_round(Path(run), mode, client),
    "train_loss": lambda run, mode, client: make_train_loss(Path(run), mode, client),
    "oos_summary": lambda run: make_oos_summary(Path(run)),
    "heatmap_flag_fraction": lambda run, seeds: make_heatmap(Path(run), tuple(seeds)),
}
RAW_TYPES = ("twopanel", "corridor", "corridor_zoom", "dyndur_diag", "repair", "repair_zoom", "heatmap_flag_fraction")
FORECAST_TYPES = ("forecast_full", "forecast_zoom", "forecast_error")
FL_TYPES = ("mse_per_round", "train_loss", "oos_summary")


def job_list(run: Path, only: Optional[Sequence[str]] = None) -> List[Tuple[str, Dict[str, Any]]]:
    r = str(run)
    jobs: List[Tuple[str, Dict[str, Any]]] = []
    for m in MODES:
        for c in CLIENTS:
            for me in METHODS:
                jobs.append(("twopanel", dict(run=r, mode=m, client=c, mslug=me.slug)))
    for m in MODES:
        for c in CLIENTS:
            for t in ("corridor", "corridor_zoom", "repair", "forecast_full", "forecast_zoom", "forecast_error",
                      "mse_per_round", "train_loss"):
                jobs.append((t, dict(run=r, mode=m, client=c)))
    for m in ("local_only", "fedavg"):
        for c in CLIENTS:
            jobs.append(("dyndur_diag", dict(run=r, mode=m, client=c)))
    for m in MODES:
        for w in (17, 25):
            jobs.append(("repair_zoom", dict(run=r, mode=m, client=2, window_no=w)))
    jobs.append(("oos_summary", dict(run=r)))
    jobs.append(("heatmap_flag_fraction", dict(run=r, seeds=[42])))
    jobs.append(("heatmap_flag_fraction", dict(run=r, seeds=list(SEEDS))))
    if only:
        jobs = [j for j in jobs if j[0] in only]
    return jobs


EXPECTED = {"twopanel": 117, "corridor": 9, "corridor_zoom": 9, "dyndur_diag": 6, "repair": 9, "repair_zoom": 6,
            "heatmap_flag_fraction": 2, "forecast_full": 9, "forecast_zoom": 9, "forecast_error": 9,
            "mse_per_round": 9, "train_loss": 9, "oos_summary": 1}


def generate_all(run: Path, workers: int = 4, only: Optional[Sequence[str]] = None, native: bool = True) -> Dict[str, Any]:
    run = Path(run)
    workers = max(1, min(int(workers), 4))
    t0 = time.time()
    if native and (not only or any(t in only for t in ("corridor", "corridor_zoom", "dyndur_diag"))):
        compute_native_diagnostics(run)
    jobs = job_list(run, only)
    entries: List[Dict[str, Any]] = []
    failures: List[str] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, e, err in ex.map(_job, jobs, chunksize=2):
            if e is not None:
                entries.append(e)
            else:
                failures.append(err or name)
    by_family = {"figure_manifest_raw.json": RAW_TYPES, "figure_manifest_forecast.json": FORECAST_TYPES,
                 "figure_manifest_fl.json": FL_TYPES}
    subdir = {"figure_manifest_raw.json": "raw", "figure_manifest_forecast.json": "forecast", "figure_manifest_fl.json": "fl"}
    for fname, types in by_family.items():
        ents = [e for e in entries if e["type"] in types]
        if only is None or any(t in only for t in types):
            existing = []
            mp = run / "figures" / subdir[fname] / fname
            if only is not None and mp.exists():
                existing = [e for e in gl.read_manifest(mp) if e["type"] not in only]
            gl.write_manifest(mp, existing + ents)
    counts: Dict[str, int] = {}
    for e in entries:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    gal = gl.build_gallery(run)
    audit = audit_counts(run) if (run / "figures" / "raw" / "figure_manifest_raw.json").exists() else pd.DataFrame()
    return dict(audit_rows=int(len(audit)), audit_all_equal=bool(audit["equal"].all()) if len(audit) else None,
                seconds=round(time.time() - t0, 1), produced=counts, expected=EXPECTED, failures=failures,
                gallery_entries=gal["n_entries"], gallery_problems=gal["problems"])


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated figure types")
    ap.add_argument("--skip-native-compute", action="store_true")
    a = ap.parse_args(argv)
    only = [t for t in a.only.split(",") if t] or None
    res = generate_all(Path(a.run_root), a.workers, only, native=not a.skip_native_compute)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if res["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
