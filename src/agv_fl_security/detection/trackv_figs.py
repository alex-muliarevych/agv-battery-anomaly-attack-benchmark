"""Figures for Change 30 Phase B2 (our methods, LVC + Track V).  PNG + SVG in C30/figures/our_methods, data in C30/figure_data/our_methods.

Palette: validated default categorical slots 1-3 (blue #2a78d6, orange #eb6834, aqua #1baf7a; aqua is below 3:1 on the surface, so it only
appears with visible numeric labels), single-hue blue sequential ramp for magnitudes.  Light surface.  python -m agv_fl_security.detection.trackv_figs
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from agv_fl_security.detection import trackv as TV  # noqa: E402

C30 = TV.C30
FIG = C30 / "figures" / "our_methods"
DAT = C30 / "figure_data" / "our_methods"
LVC = C30 / "our_methods" / "lvc"
TRV = C30 / "our_methods" / "trackv"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#c7dcf5", "#6aa5e8", "#2a78d6", "#14407a"])
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "svg.fonttype": "none"})

SCEN_ORDER = list(TV.SCEN)
GROUP_OF = {k: v["group"] for k, v in TV.SCEN.items()}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def fig_lvc() -> None:
    f = pd.read_csv(LVC / "lvc_detection_by_family.csv")
    f = f[f.method == "LVC"]
    keys = f[f.set == "dev"].sort_values("event_recall", ascending=True).key.tolist()
    d = f.set_index(["key", "set"])
    rows = []
    for k in keys:
        for st in ("dev", "test"):
            r = d.loc[(k, st)]
            rows.append({"family": k, "set": st, "event_recall": r.event_recall, "event_lift": r.event_lift, "point_f1": r.point_f1,
                         "fpr_untouched": r.fpr_untouched, "n_true_events": r.n_true_events, "channel": r.channel,
                         "mean_delay": r.mean_delay_s, "truth_mask": "voltage" if r.channel == "voltage" else "target"})
    DAT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DAT / "fig_lvc_by_family.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.0), sharey=True)
    y = np.arange(len(keys))
    for ax, col, ttl in ((axes[0], "event_recall", "Event recall (= lift: the clean twin never alarms)"), (axes[1], "point_f1", "Point F1")):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for st, c, mk in (("dev", BLUE, "o"), ("test", ORANGE, "s")):
            v = [d.loc[(k, st)][col] for k in keys]
            ax.scatter(np.nan_to_num(v), y, s=26, color=c, marker=mk, zorder=3, label=st.upper())
        ax.set_xlim(-0.04, 1.04)
        ax.set_title(ttl, loc="left", fontsize=9, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y)
    lab = [k + (" [V mask]" if d.loc[(k, "dev")].channel == "voltage" else "") for k in keys]
    axes[0].set_yticklabels(lab)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("LVC (level-voltage consistency, causal): Track T overlays of Change 29, LOSO calibration, thr 1.0 level\n"
                 "Natural clean false alarms: 0 / 1000 rows on all 3 clients (max clean score 0.51 vs thr 1.0)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "lvc_by_family")


def _dev_selected_olena(P: pd.DataFrame) -> str:
    o = P[(P.method.str.startswith("olena_v2:")) & (P.set == "dev") & (P.truth == "union")]
    return o.groupby("method").event_f1.mean().sort_values(ascending=False).index[0]


COLS = [("rcx_union", "loso", "RCX8 gates\nLOSO"), ("rcx_union", "dev", "RCX8 gates\nDEV-cal"), ("vg8_cs99", "loso", "VG8 gate\nLOSO"),
        ("vg8_cs99", "dev", "VG8 gate\nDEV-cal"), (None, "none", "V2-on-V\nDEV-best"), ("olena_v2:Local-Vol Corridor Consensus", "none", "V2-on-V\nConsensus")]


def _cell(P, sc, st, m, cal, col):
    r = P[(P.scenario == sc) & (P.set == st) & (P.method == m) & (P.cal == cal) & (P.truth == "union")]
    return float(r[col].iloc[0]) if len(r) else np.nan


def fig_detection() -> None:
    P = pd.read_csv(TRV / "trackv_detection_pooled.csv")
    best = _dev_selected_olena(P)
    cols = [(best if m is None else m, cal, lab.replace("DEV-best", f"DEV-best\n({best.split(':')[1][:14]})") if m is None else lab) for m, cal, lab in COLS]
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 6.6), sharey=True)
    for ax, st in zip(axes, ("dev", "test")):
        M = np.array([[_cell(P, sc, st, m, cal, "event_lift") for (m, cal, _l) in cols] for sc in SCEN_ORDER])
        for i, sc in enumerate(SCEN_ORDER):
            for j, (m, cal, _l) in enumerate(cols):
                out.append({"set": st, "scenario": sc, "method": m, "cal": cal, "event_lift": M[i, j],
                            "event_recall": _cell(P, sc, st, m, cal, "event_recall"), "point_f1": _cell(P, sc, st, m, cal, "point_f1")})
        ax.imshow(np.clip(M, 0, 1), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=INK2)
                else:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c[2] for c in cols], fontsize=7)
        ax.set_title(f"{st.upper()}: event-recall lift over clean twin", loc="left", fontsize=8.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    ylab = [f"{s}  [{GROUP_OF[s].split('-')[1][:4]}]" for s in SCEN_ORDER]
    axes[0].set_yticks(range(len(SCEN_ORDER)))
    axes[0].set_yticklabels(ylab, fontsize=7.5)
    fig.suptitle("Track V: sensor-channel tampering inside Olena's range (target untouched). Cells below 0 shown as 0 colour, true value printed.\n"
                 "Truth = union of changed channels. Our gates: transferred frozen, developed on the same sessions; DEV-cal is in-sample on DEV. OLENA-V2-ON-V sees V only.", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "trackv_detection_lift")
    pd.DataFrame(out).to_csv(DAT / "fig_trackv_detection_lift.csv", index=False)


def fig_forecast() -> None:
    F = pd.read_csv(TRV / "trackv_forecast_summary.csv")
    arms = ["raw", "vfree", "RCX8", "ATX48", "VG8"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 6.6), sharey=True)
    out = []
    for ax, st in zip(axes, ("dev", "test")):
        rows = []
        for sc in SCEN_ORDER:
            r = F[(F.scenario == sc) & (F.set == st)]
            rows.append([float(r[r.arm == a].mae_attacked.iloc[0]) for a in arms] + [float(r.persistence_mae.iloc[0])])
            for a in arms:
                out.append({"set": st, "scenario": sc, "arm": a, "mae_attacked": float(r[r.arm == a].mae_attacked.iloc[0]),
                            "mae_clean": float(r[r.arm == a].mae_clean.iloc[0])})
        M = np.array(rows)
        ax.imshow(np.clip(M, 60, 340), cmap=SEQ, vmin=60, vmax=340, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.2, color="white" if min(M[i, j], 340) > 220 else INK)
        ax.set_xticks(range(len(arms) + 1))
        ax.set_xticklabels(arms + ["persist.\ndV=0"], fontsize=7.5)
        ax.set_title(f"{st.upper()}: dV(t+60 s) MAE in mV under attack", loc="left", fontsize=8.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(SCEN_ORDER)))
    axes[0].set_yticklabels([f"{s}  [{GROUP_OF[s].split('-')[1][:4]}]" for s in SCEN_ORDER], fontsize=7.5)
    clean = F[(F.scenario == "S1_spike1500") & (F.set == "test")]
    fig.suptitle("Track V forecasting (LOSO as frozen): colour clipped at 340 mV, numbers exact (raw under dropout: >1000 mV).\n"
                 "Clean MAE on the same rows (test windows): " + ", ".join(f"{a} {float(clean[clean.arm == a].mae_clean.iloc[0]):.0f}" for a in arms),
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "trackv_forecast_mae")
    pd.DataFrame(out).to_csv(DAT / "fig_trackv_forecast_mae.csv", index=False)


def fig_natural() -> None:
    N = pd.read_csv(TRV / "trackv_natural_clean.csv")
    P = pd.read_csv(TRV / "trackv_detection_pooled.csv")
    best = _dev_selected_olena(P)
    L = pd.read_csv(LVC / "natural_clean_summary.csv")
    L = L[L.variant == "LVC"]
    sel = [("rcx_union", "loso", "RCX8 gates LOSO"), ("rcx_union", "dev", "RCX8 gates DEV-cal"), ("vg8_cs99", "loso", "VG8 gate LOSO"),
           ("vg8_cs99", "dev", "VG8 gate DEV-cal"), (best, "none", f"V2-on-V {best.split(':')[1]}"),
           ("olena_v2:Local-Vol Corridor Consensus", "none", "V2-on-V Consensus")]
    rows = []
    for m, cal, lab in sel:
        for c in (1, 2, 3):
            r = N[(N.method == m) & (N.cal == cal) & (N.client == c)].iloc[0]
            rows.append({"method": lab, "client": c, "flags_per_1000_rows": r.flags_per_1000_rows})
    for c in (1, 2, 3):
        rows.append({"method": "LVC (Track T)", "client": c, "flags_per_1000_rows": float(L[L.client == c].flags_per_1000_rows.iloc[0])})
    D = pd.DataFrame(rows)
    D.to_csv(DAT / "fig_natural_clean_fp.csv", index=False)
    labs = list(dict.fromkeys(D.method))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.6)
    h = 0.26
    for k, (c, col) in enumerate(((1, BLUE), (2, ORANGE), (3, AQUA))):
        for i, lab in enumerate(labs):
            v = float(D[(D.method == lab) & (D.client == c)].flags_per_1000_rows.iloc[0])
            ax.barh(i + (k - 1) * h, v, height=h - 0.03, color=col, label=f"client {c}" if i == 0 else None)
            ax.text(v + 1.5, i + (k - 1) * h, f"{v:.0f}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ax.set_xlabel("flags per 1000 clean rows (25 windows x 600 rows per client; client 2 contains the discharge knee)")
    ax.legend(frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Natural false alarms on CLEAN data", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "natural_false_alarms")


def main() -> None:
    DAT.mkdir(parents=True, exist_ok=True)
    fig_lvc()
    fig_detection()
    fig_forecast()
    fig_natural()
    print("figures:", sorted(p.name for p in FIG.glob("*")))


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
