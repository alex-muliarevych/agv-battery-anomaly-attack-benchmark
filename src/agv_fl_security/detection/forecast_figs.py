"""Change 30 / A2-A3 figures (PNG + SVG, 150 dpi) with the plotted numbers in figure_data/forecasting/*.csv."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agv_fl_security.detection import forecast_analysis as fa  # noqa: E402

# validated categorical slots (dataviz reference palette, light surface); persistence is the neutral reference ink
COL = {"net1": "#2a78d6", "net2": "#eb6834", "net3": "#1baf7a", "med5": "#6250d6", "persist": "#52514e", "rangef": "#e87ba4"}
LAB = {"net1": "Net1 (raw)", "net2": "Net2 (repaired)", "net3": "Net3 (server FedAvg)", "persist": "persistence y[t-1]",
       "med5": "median5", "rangef": "range filter"}
MARK = {"net1": "o", "net2": "s", "net3": "^", "persist": "D", "med5": "v", "rangef": "P"}
BG = "#fcfcfb"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2dd"


def _style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name: str):
    fa.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(BG)
    fig.savefig(fa.FIG_DIR / f"{name}.png", dpi=150, facecolor=BG, bbox_inches="tight")
    fig.savefig(fa.FIG_DIR / f"{name}.svg", facecolor=BG, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- (a)
def fig_a(summary: pd.DataFrame) -> None:
    preds = ["net1", "net2", "net3", "persist", "med5"]
    d = summary[(summary.metric == "mse_all") & (summary.predictor.isin(preds))].copy()
    fa.FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    d[["mode", "client", "predictor", "mean", "mean_lo", "mean_hi", "diff", "diff_lo", "diff_hi", "ratio"]].to_csv(
        fa.FIGDATA_DIR / "fig_a_forecast_mse_all_valid.csv", index=False, float_format="%.12g")
    clients = ["1", "2", "3", "ALL"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    modes = list(fa.MODES)
    for ax, c in zip(axes, clients):
        _style(ax)
        for mi, m in enumerate(modes):
            for pi, p in enumerate(preds):
                r = d[(d["mode"] == m) & (d.client == c) & (d.predictor == p)].iloc[0]
                x = mi + (pi - (len(preds) - 1) / 2) * 0.13
                ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r["mean_lo"]], [r["mean_hi"] - r["mean"]]], fmt=MARK[p], color=COL[p],
                            markersize=5, capsize=2, linewidth=1.2, markeredgecolor=BG, markeredgewidth=0.8,
                            label=LAB[p] if (mi == 0 and c == "1") else None)
        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels(["local_only", "fedavg", "fedprox\ninv_loss"], fontsize=8)
        ax.set_title("client " + c if c != "ALL" else "pooled (3 clients)", fontsize=9, color=INK, loc="left")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("all-valid MSE [level$^2$], rows 30-599, raw target", fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Final V2, native evaluation (RETRO-WINDOW): all-valid forecast MSE, mean over 24 OOS windows x 3 seeds; "
                 "bars = 95% crossed block bootstrap (A30-1: seeds; per-client circular blocks of 3 windows shared across seeds)", fontsize=9, color=INK, x=0.01, ha="left", y=1.02)
    _save(fig, "fig_a_forecast_mse_all_valid")


# ---------------------------------------------------------------------------------------------- (b)
def fig_b(hist: pd.DataFrame) -> None:
    cases = sorted(hist["case"].unique())
    d = hist[hist.is_case_mode].copy()
    cols = ["case", "version", "mode", "seed", "client", "step", "case_step", "case_k0", "raw_scale", "rep_scale", "net2_train_loss",
            "net2_clean_mse", "net2_all_mse", "pers_all_mse"]
    fa.FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    d[cols].to_csv(fa.FIGDATA_DIR / "fig_b_historical_cases_scale_loss_mse.csv", index=False, float_format="%.12g")
    fig, axes = plt.subplots(len(cases), 3, figsize=(11.5, 2.2 * len(cases)), sharex=True)
    vcol = {"C29": "#eb6834", "V2": "#2a78d6"}
    for i, cid in enumerate(cases):
        sub = d[d["case"] == cid]
        k = int(sub.case_step.iloc[0])
        for j, (col, ttl, logy) in enumerate((("rep_scale", "repaired-window robust scale [level]", True),
                                              ("net2_train_loss", "Net2 train loss", True),
                                              ("net2_all_mse", "Net2 all-valid MSE of the window [level$^2$]", False))):
            ax = axes[i, j]
            _style(ax)
            for ver in ("C29", "V2"):
                s = sub[sub.version == ver].sort_values("step")
                ax.plot(s.step, s[col], color=vcol[ver], linewidth=1.4, marker="o", markersize=2.8, label=ver)
            if col == "net2_all_mse":
                s = sub[sub.version == "V2"].sort_values("step")
                ax.plot(s.step, s.pers_all_mse, color=INK2, linewidth=0.9, linestyle=":", label="persistence")
            ax.axvline(k, color=INK2, linewidth=0.8, linestyle="--")
            if logy:
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(ttl, fontsize=8.5, color=INK, loc="left")
            if j == 0:
                m = sub["mode"].iloc[0]
                ax.set_ylabel(f"case {cid}: {m}\nseed {int(sub.seed.iloc[0])}, c{int(sub.client.iloc[0])}", fontsize=8, color=INK2)
            if i == len(cases) - 1:
                ax.set_xlabel("FL step (window)", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
    axes[0, 2].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Change 29 spike cases, matched mode / seed / client / window: C29 (orange) vs Final V2 (blue); dashed = C29 spike step",
                 fontsize=9, color=INK, x=0.01, ha="left", y=1.005)
    fig.tight_layout()
    _save(fig, "fig_b_historical_spike_cases_c29_vs_v2")


# ---------------------------------------------------------------------------------------------- (c)
def fig_c(mode: str = "fedavg", seed: int = 1042, client: int = 2) -> None:
    run = fa.load_v2_run(mode, seed)
    ts = fa.read_timestamps()[client]
    rows_out = []
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2))
    panels = [(25, (fa.SEQ, fa.WLEN), "worst V2 spike: client 2 step 25 (end-of-discharge knee, V < 38 000 mV in the whole window)"),
              (25, (480, fa.WLEN), "zoom rows 480-599: floor segment and the 213.67 s timestamp gap before stream row 14 984 (window row 584)"),
              (24, (fa.SEQ, fa.WLEN), "knee precedent: client 2 step 24 (V < 38 000 mV in all 600 rows; window 23 has 197 such rows), no spike")]
    for ax, (step, (lo, hi), ttl) in zip(axes, panels):
        _style(ax)
        k, c = step - 1, client - 1
        y = run.z["target_raw_window"][k, c]
        x = np.arange(lo, hi)
        ax.step(x, y[lo:hi], where="post", color=INK, linewidth=1.3, label="target (raw)")
        pers = fa.persistence_pred(y)
        ax.step(x, pers[lo:hi], where="post", color=COL["persist"], linewidth=1.0, linestyle=":", label=LAB["persist"])
        for n in fa.NETS:
            p = run.z[fa.NET_KEYS[n][0]][k, c]
            ax.plot(x, p[lo:hi], color=COL[n], linewidth=1.0, linestyle="--" if n == "net3" else "-", label=LAB[n])
            mse = fa._mse(p[fa.ALL_ROWS] - y[fa.ALL_ROWS])
            rows_out.append(dict(panel=ttl[:20], step=step, net=n, mse_all_window=mse))
        mse_p = fa._mse(pers[fa.ALL_ROWS] - y[fa.ALL_ROWS])
        if step == 25 and lo == fa.SEQ:
            ax.set_title(f"{ttl}\n{mode} seed {seed}; window all-valid MSE: " + ", ".join(
                f"{n} {fa._mse(run.z[fa.NET_KEYS[n][0]][k, c][fa.ALL_ROWS] - y[fa.ALL_ROWS]):.3f}" for n in fa.NETS) + f", persistence {mse_p:.3f}",
                fontsize=8.5, color=INK, loc="left")
        else:
            ax.set_title(ttl, fontsize=8.5, color=INK, loc="left")
        if step == 25 and lo == 480:
            ax.axvline(584, color="#b02020", linewidth=0.9, linestyle="--")
            ax.text(584.8, ax.get_ylim()[1] * 0.92, "213.67 s gap", fontsize=7.5, color="#b02020", va="top")
        ax.set_ylabel("battery_value [level]", fontsize=8, color=INK2)
        ax.set_xlabel("row within window", fontsize=8, color=INK2)
        for xi, yi, pi in zip(x, y[lo:hi], range(len(x))):
            pass
        df = pd.DataFrame({"row": x, "target": y[lo:hi], "persistence": pers[lo:hi]})
        for n in fa.NETS:
            df[n] = run.z[fa.NET_KEYS[n][0]][k, c][lo:hi]
        df["voltage_mV"] = run.w["voltage"][k, c][lo:hi]
        df["timestamp"] = ts[k * fa.WLEN + lo:k * fa.WLEN + hi].astype(str)
        df.to_csv(fa.FIGDATA_DIR / f"fig_c_trace_{mode}_s{seed}_c{client}_step{step}_rows{lo}-{hi}.csv", index=False, float_format="%.12g")
    axes[0].legend(fontsize=7.5, frameon=False, ncol=5, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig_c_window_traces_knee_spike")


def make_all() -> None:
    fa.FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(fa.STAT_DIR / "forecast_summary_vs_persistence.csv", dtype={"client": str})
    fig_a(summary)
    hist = pd.read_csv(fa.FC_DIR / "historical_cases_history.csv")
    fig_b(hist)
    fig_c()


if __name__ == "__main__":
    make_all()
