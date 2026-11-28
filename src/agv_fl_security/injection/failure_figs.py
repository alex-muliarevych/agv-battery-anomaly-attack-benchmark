"""Figures (PNG+SVG, Ukrainian labels) and figure source data for the client-2/3 spike root-cause analysis."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agv_fl_security.injection import failure_cases as F  # noqa: E402
from agv_fl_security.injection import native_loader as nl  # noqa: E402

# Okabe-Ito (colour-blind safe)
C_BLUE, C_VERM, C_ORANGE, C_GREEN, C_PURPLE, C_GREY, C_BLACK = "#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7", "#8c8c8c", "#222222"
SEQ = 30


def _runs(mask):
    """(start, end_exclusive) of contiguous True runs."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def case_frame(arrays, win_start) -> pd.DataFrame:
    win, rep = arrays["win"], arrays["rep_win"]
    n = len(win)
    capped, clean = arrays["capped_mask"], arrays["clean_mask"]
    changed = rep != win
    pr, pp, pw = arrays["pred_raw_on_raw"], arrays["pred_rep_on_rep"], arrays["pred_rep_on_raw"]
    sq_r = (pr - win) ** 2
    sq_p = (pp - win) ** 2
    sq_pw = (pw - win) ** 2
    valid = np.arange(n) >= SEQ
    return pd.DataFrame({
        "idx_global": win_start + np.arange(n), "local_idx": np.arange(n), "raw": win, "repaired": rep, "delta": rep - win,
        "flagged_capped_consensus": capped, "changed": changed, "changed_not_flagged": changed & ~capped,
        "clean_mask_row": clean & valid, "all_valid_row": valid,
        "pred_raw_net_on_raw": np.where(valid, pr, np.nan), "pred_rep_net_on_repaired": np.where(valid, pp, np.nan),
        "pred_rep_net_on_raw": np.where(valid, pw, np.nan), "persistence": np.where(valid, arrays["pers"], np.nan),
        "sq_err_raw_net": np.where(valid, sq_r, np.nan), "sq_err_rep_net": np.where(valid, sq_p, np.nan),
        "sq_err_rep_net_on_raw": np.where(valid, sq_pw, np.nan),
    })


def _save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(base) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(base) + ".svg", bbox_inches="tight")
    plt.close(fig)


def stack_figure(case, df: pd.DataFrame, summary: dict, out_base: Path, xlim: Optional[tuple] = None, zoom_tag: str = ""):
    cid, mode, seed, c, step, k0 = case
    x = df["idx_global"].to_numpy()
    sel = np.ones(len(df), dtype=bool) if xlim is None else (x >= xlim[0]) & (x <= xlim[1])
    fig, ax = plt.subplots(4, 1, figsize=(12.5, 11), sharex=True, gridspec_kw={"height_ratios": [2.0, 2.0, 1.6, 1.2]})
    for a in ax:
        a.set_axisbelow(True)
        a.grid(alpha=0.25, lw=0.5)
        a.axvspan(x[0], x[SEQ - 1] + 0.5, color=C_GREY, alpha=0.12, lw=0)  # first 30 rows: input context only
        for s, e in _runs(df["clean_mask_row"]):
            if a is not ax[0] and a is not ax[1]:
                a.axvspan(x[s] - 0.5, x[e - 1] + 0.5, color=C_GREEN, alpha=0.10, lw=0)
    # 1: raw vs repaired
    a = ax[0]
    a.plot(x, df["raw"], color=C_BLUE, lw=1.1, drawstyle="steps-mid", label="сирий сигнал")
    a.plot(x, df["repaired"], color=C_GREEN, lw=1.0, drawstyle="steps-mid", alpha=0.9, label="відновлений сигнал")
    fl = df["flagged_capped_consensus"].to_numpy()
    cn = df["changed_not_flagged"].to_numpy()
    a.scatter(x[fl], df["raw"][fl], s=14, color=C_VERM, zorder=4, label=f"позначено Consensus (n={int(fl.sum())})")
    a.scatter(x[cn], df["repaired"][cn], s=14, color=C_ORANGE, zorder=3, marker="D",
              label=f"змінено, але не позначено (згладжування) (n={int(cn.sum())})")
    a.set_ylabel("battery_value\n(рівні, од. не задокументована)")
    a.legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
    # 2: forecasts
    a = ax[1]
    a.plot(x, df["raw"], color=C_BLACK, lw=1.0, drawstyle="steps-mid", label="сирий цільовий сигнал")
    a.plot(x, df["pred_raw_net_on_raw"], color=C_BLUE, lw=1.2, label="прогноз raw-мережі (сирий вхід)")
    a.plot(x, df["pred_rep_net_on_repaired"], color=C_VERM, lw=1.2, label="прогноз rep-мережі (відновлений вхід)")
    a.plot(x, df["pred_rep_net_on_raw"], color=C_PURPLE, lw=0.9, ls="--", label="прогноз rep-мережі (сирий вхід)")
    a.set_ylabel("прогноз vs цільове значення")
    a.legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
    # 3: squared error
    a = ax[2]
    a.plot(x, df["sq_err_raw_net"], color=C_BLUE, lw=1.0, label=f"raw-мережа (MSE clean-рядки = {summary['replay_raw_on_raw_clean']:.4f})")
    a.plot(x, df["sq_err_rep_net"], color=C_VERM, lw=1.0, label=f"rep-мережа (MSE clean-рядки = {summary['replay_rep_on_rep_clean']:.4f})")
    a.set_ylabel("квадрат помилки\n(зелена смуга =\nclean-рядки)")
    a.legend(loc="best", fontsize=8, framealpha=0.9)
    # 4: delta
    a = ax[3]
    a.axhline(0, color=C_GREY, lw=0.8)
    a.plot(x, df["delta"], color=C_GREEN, lw=0.9, drawstyle="steps-mid")
    a.scatter(x[fl], df["delta"][fl], s=10, color=C_VERM, zorder=4)
    a.scatter(x[cn], df["delta"][cn], s=10, color=C_ORANGE, zorder=3, marker="D")
    a.set_ylabel("δ = відновлений\n− сирий")
    a.set_xlabel("глобальний індекс точки (вікно {}–{}; сірий фон = перші 30 рядків, лише вхідний контекст)".format(int(x[0]), int(x[-1] + 1)))
    if xlim is not None:
        a.set_xlim(*xlim)

        def _fit(axis, cols, lo0=None):
            vals = np.concatenate([np.asarray(df[c][sel], dtype=float) for c in cols])
            vals = vals[np.isfinite(vals)]
            lo, hi = float(vals.min()), float(vals.max())
            pad = 0.08 * max(hi - lo, 1e-9)
            axis.set_ylim((lo - pad) if lo0 is None else lo0 * pad, hi + pad)

        _fit(ax[0], ["raw", "repaired"])
        _fit(ax[1], ["raw", "pred_raw_net_on_raw", "pred_rep_net_on_repaired", "pred_rep_net_on_raw"])
        _fit(ax[2], ["sq_err_raw_net", "sq_err_rep_net"])
        _fit(ax[3], ["delta"])
    fig.align_ylabels(ax)
    fig.suptitle(
        f"Випадок {cid}: {mode}, seed {seed}, клієнт {c}, крок {step} {zoom_tag}\n"
        f"Збережені MSE (clean): raw {summary['stored_raw_mse']:.4f} / rep {summary['stored_rep_mse']:.4f};  "
        f"зміщення виходу rep-мережі на clean-рядках: {summary['clean_err_mean']:+.3f} рівня (частка зміщення в MSE {summary['clean_offset_share_of_mse']:.0%})",
        fontsize=10.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, out_base)


def per_round_figure(run_root: Path, out_base: Path, data_dir: Path, client: int = 2):
    pw = pd.read_parquet(run_root / "raw_replication/native/_summary/per_window_all.parquet")
    pw = pw[pw["client"] == client].copy()
    pw[["seed", "fl_mode", "fl_step", "raw_net_mse", "rep_net_mse", "repaired_points", "n_changed_not_flagged", "n_clean_mask_valid"]].to_csv(
        data_dir / f"client{client}_per_round_mse_all_modes.csv", index=False)
    modes = [("local_only", "local_only (без обміну)"), ("fedavg", "fedavg"), ("fedprox_inv_loss", "fedprox_inv_loss")]
    cols = {42: C_BLUE, 1042: C_VERM, 2042: C_GREEN}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, (m, lab) in zip(axs, modes):
        d = pw[pw["fl_mode"] == m]
        for s in (42, 1042, 2042):
            e = d[d["seed"] == s].sort_values("fl_step")
            e = e[e["fl_step"] > 1]
            a.plot(e["fl_step"], e["rep_net_mse"].clip(lower=1e-6), color=cols[s], lw=1.4, label=f"rep-мережа, seed {s}")
            a.plot(e["fl_step"], e["raw_net_mse"].clip(lower=1e-6), color=cols[s], lw=0.9, ls="--", alpha=0.8, label=f"raw-мережа, seed {s}")
        a.set_yscale("log")
        a.set_title(lab)
        a.set_xlabel("OOS-крок (вікно 600 точок)")
        a.grid(alpha=0.25, lw=0.5, which="both")
    axs[0].set_ylabel(f"MSE на clean-рядках, клієнт {client} (лог. шкала; <1e-6 обрізано)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"Клієнт {client}: MSE по кроках. Пики rep-мережі є лише в local_only; у FL-режимах вони згладжені усередненням", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    _save(fig, out_base)


def collapse_timeline_figure(run_root: Path, scan: pd.DataFrame, out_base: Path, data_dir: Path, seed: int = 42, client: int = 2):
    d = scan[(scan.seed == seed) & (scan.client == client)].copy()
    d.to_csv(data_dir / f"collapse_timeline_client{client}_seed{seed}.csv", index=False)
    mc = {"local_only": C_VERM, "fedavg": C_BLUE, "fedprox_inv_loss": C_GREEN}
    fig, ax = plt.subplots(4, 1, figsize=(11.5, 11), sharex=True)
    lo = d[d["mode"] == "local_only"].sort_values("fl_step")
    ax[0].plot(lo["fl_step"], lo["raw_scale"].clip(lower=1e-6), color=C_BLUE, lw=1.3, marker="o", ms=3, label="масштаб (MAD) сирого вікна")
    ax[0].plot(lo["fl_step"], lo["rep_scale"].clip(lower=1e-6), color=C_VERM, lw=1.3, marker="o", ms=3, label="масштаб (MAD) відновленого вікна")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("робастний масштаб\n(лог.)")
    ax[0].legend(fontsize=8)
    for m in ("local_only", "fedavg", "fedprox_inv_loss"):
        e = d[d["mode"] == m].sort_values("fl_step")
        ax[1].plot(e["fl_step"], e["rep_train_loss"].clip(lower=1e-6), color=mc[m], lw=1.2, marker="o", ms=3, label=m)
        ax[2].plot(e["fl_step"], e["rep_agg_weight"], color=mc[m], lw=1.2, marker="o", ms=3, label=m) if m != "local_only" else None
        ax[3].plot(e["fl_step"], e["rep_net_mse"].clip(lower=1e-6), color=mc[m], lw=1.2, marker="o", ms=3, label=m)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("train loss rep-мережі\n(у масштабованих одиницях, лог.)")
    ax[1].legend(fontsize=8)
    ax[2].set_ylabel("нормована вага клієнта\nв агрегації rep-мережі")
    ax[2].set_yscale("log")
    ax[2].legend(fontsize=8)
    ax[3].set_yscale("log")
    ax[3].set_ylabel("MSE rep-мережі (clean-рядки)\nна цьому кроці (лог.)")
    ax[3].set_xlabel("крок")
    ax[3].legend(fontsize=8)
    for s in lo[lo["collapse"]]["fl_step"]:
        for a in ax:
            a.axvspan(s - 0.4, s + 0.4, color=C_ORANGE, alpha=0.18, lw=0)
    for a in ax:
        a.grid(alpha=0.25, lw=0.5, which="both")
    fig.suptitle(f"Клієнт {client}, seed {seed}: колапс масштабу відновленого вікна (помаранчеві смуги) → вибух train loss → пик на наступному кроці (local_only)",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out_base)


def main(run_root=None):
    run_root = Path(run_root or nl.DEFAULT_RUN_ROOT)
    fig_dir = run_root / "figures" / "zoom"
    data_dir = run_root / "figure_data" / "client2"
    fc = run_root / "failure_cases" / "client2"
    summ = pd.read_csv(fc / "replay_summary.csv")
    for case in F.CASES:
        cid = case[0]
        arrays = dict(np.load(data_dir / f"case{cid}_arrays.npz"))
        s = summ[summ.case == cid].iloc[0].to_dict()
        df = case_frame(arrays, s["win_start"])
        df.to_csv(data_dir / f"case{cid}_stack_source.csv", index=False)
        df.to_parquet(data_dir / f"case{cid}_stack_source.parquet", index=False)
        stack_figure(case, df, s, fig_dir / f"case{cid}_{case[1]}_seed{case[2]}_c{case[3]}_step{case[4]}")
        if cid == "B":  # zoom on the final rows where the signal sits at the floor value 1
            stack_figure(case, df, s, fig_dir / f"case{cid}_zoom_last80", xlim=(s["win_start"] + 520, s["win_start"] + 600), zoom_tag="(збільшення: останні 80 рядків)")
    scan = pd.read_csv(fc / "collapse_scan_all_native_runs.csv")
    per_round_figure(run_root, fig_dir / "client2_per_round_mse", data_dir, client=2)
    collapse_timeline_figure(run_root, scan, fig_dir / "client2_collapse_timeline_seed42", data_dir, seed=42, client=2)


if __name__ == "__main__":
    main()
