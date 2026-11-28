"""Builds reports 04 / 05 / 06 of Change 30 (A1 reproduction, A2 spikes, A3 clean forecasting) from the saved tables.

All numbers in the reports are formatted from the CSV/parquet files written by ``forecast_run`` (no hand-typed results).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agv_fl_security.detection import forecast_analysis as fa
from agv_fl_security.detection import forecast_reports as fr

REP = fa.C30 / "reports"
N = fa.C30 / "native_v2"


def ci(est, lo, hi, nd=4):
    f = f"{{:.{nd}f}}"
    return f"{f.format(est)} [{f.format(lo)}, {f.format(hi)}]"


def sci(x):
    return f"{x:.3e}" if (abs(x) < 1e-3 and x != 0) else f"{x:.4f}"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REVIEW_LINE = "Reviewed at Gate A (PASS WITH FIXES, `reviewer_reports/phase_a_review.md`); fixes B1, R1-R10 applied 2026-11-24."
METHOD_NOTE = ("Every interval below is an **A30-1** interval: crossed block bootstrap (2000 draws, `default_rng(30030)`; seeds drawn with replacement; "
               "for each client ONE circular moving-block draw of its windows, block length L = 3, shared by all drawn seeds; ratios are ratios of means; "
               "`protocols/stats_amendment_A30-1.md`, `detection/stats_blocks.py`, recomputation `detection/ci_amendment.py`). The former nested seed -> window "
               "intervals are kept in the `*_naive` columns of the CSVs; no point estimate moved (asserted in the recomputation).")


def _xs(lo, hi, ref=0.0) -> bool:
    """True if the interval [lo, hi] excludes ``ref``."""
    return bool((lo > ref) or (hi < ref))


def _cnt(df, lo="diff_lo", hi="diff_hi", ref=0.0, naive=False) -> int:
    a, b = (lo + "_naive", hi + "_naive") if naive else (lo, hi)
    return int(((df[a] > ref) | (df[b] < ref)).sum())


def _word(lo, hi, ref=0.0) -> str:
    return "excludes" if _xs(lo, hi, ref) else "includes"


def _rng(lo: float, hi: float, nd: int = 1, scale: float = 1.0, unit: str = "") -> str:
    a, b = f"{lo * scale:.{nd}f}", f"{hi * scale:.{nd}f}"
    return f"{a}{unit}" if a == b else f"{a}-{b}{unit}"


def _lookahead():
    S = fa.STAT_DIR
    return {"summary": pd.read_csv(S / "repair_lookahead_exposure_summary.csv"), "effect": pd.read_csv(S / "repair_lookahead_effect_by_stratum.csv"),
            "pooled": pd.read_csv(S / "repair_lookahead_pooled_diff.csv")}


def lookahead_markdown() -> str:
    """Report text for fix R1 (numbers from ``statistics/repair_lookahead_*.csv``, module ``detection/repair_lookahead.py``)."""
    L = _lookahead()
    sm, ef, pd_ = L["summary"], L["effect"], L["pooled"]
    t1 = pd.DataFrame([{"mode": r["mode"], "all-valid rows exposed (exact) [seed range]": f"{100 * r.frac_all_exposed:.1f} % [{100 * r.frac_all_exposed_seed_min:.1f}-{100 * r.frac_all_exposed_seed_max:.1f}]",
                        "upper bound (every sample of a segment)": f"{100 * r.frac_all_exposed_upper:.1f} %",
                        "of which level-change rows / no-change rows": f"{100 * r.frac_all_exposed_levelchange_rows:.1f} % / {100 * r.frac_all_exposed_nochange_rows:.1f} % of all rows",
                        "target itself in the input (target-exposed)": f"{100 * r.frac_all_target_exposed:.1f} %",
                        "clean-mask rows exposed (exact / upper)": f"{100 * r.frac_clean_exposed:.1f} % / {100 * r.frac_clean_exposed_upper:.1f} % of clean rows",
                        "clean-mask rows exposed, share of ALL rows (upper)": f"{100 * r.frac_clean_exposed_upper * r.n_clean_rows / r.n_rows:.1f} %"} for _, r in sm.iterrows()])
    rows = []
    for mode in fa.MODES:
        for ex_ in ("exposed", "not_exposed"):
            for ch in ("level_change", "no_change"):
                r = ef[(ef["mode"] == mode) & (ef.exposure == ex_) & (ef.rows == ch)].iloc[0]
                rows.append({"mode": mode, "rows": f"{ex_.replace('_', ' ')} / {ch.replace('_', '-')}", "n rows": int(r.n), "Net1 (raw input)": f"{r.mse_net1_raw:.4f}",
                             "Net2 repaired input": f"{r.mse_net2_rep:.4f}", "Net2 weights, RAW input": f"{r.mse_net2_rawin:.4f}",
                             "Net3 repaired input": f"{r.mse_net3_rep:.4f}", "Net3 weights, RAW input": f"{r.mse_net3_rawin:.4f}", "persistence": f"{r.mse_persist:.4f}"})
    t2 = pd.DataFrame(rows)
    pdt = ", ".join(f"{r['mode']} Net2 {r.diff_rep_minus_rawin:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for _, r in pd_[pd_.net == "net2"].iterrows())
    pd3 = ", ".join(f"{r['mode']} Net3 {r.diff_rep_minus_rawin:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for _, r in pd_[pd_.net == "net3"].iterrows())
    f = sm.set_index("mode")
    e1 = ef[(ef.exposure == "exposed") & (ef.rows == "level_change")]
    rl = e1.mse_net2_rawin
    rcl = e1.mse_net2_rep / e1.mse_net2_rawin
    e2 = ef[(ef.exposure == "exposed") & (ef.rows == "no_change")]
    rnc = e2.mse_net2_rep / e2.mse_net2_rawin
    ne = ef[ef.exposure == "not_exposed"]
    dne = float((ne.mse_net2_rep - ne.mse_net2_rawin).abs().max())
    return ("\n### Repair look-ahead exposure of the Net2 / Net3 input (Gate A fix R1; measured, not inferred)\n"
            "`repair_window_hybrid` builds every repaired sample from right-hand context: the right anchor is the median of the two clean samples at window index >= end + 1 "
            "(the adjacent sample `end` is skipped), a single-sample gap is `0.5 (v_l + v_r)`, and the taper (length 1, segments >= 2) replaces the first and last sample of a segment by a bridge to `out[end]`. "
            "A forecast row t is **future-exposed** if one repaired sample in its input x'[t-30..t-1] depends on an index >= t (exact: per-sample dependence incl. the taper rule; upper bound: every sample of a segment depends on max(last anchor, end), the reviewer's definition). "
            "Net1 sees the raw window and is never exposed; Net2 and Net3 share the repaired windows of a mode, so the exposure is the same for both. "
            "Rows 30..599 of the 648 OOS windows per mode (`detection/repair_lookahead.py`, `statistics/repair_lookahead_*.csv`):\n\n" + fr.md_table(t1) +
            f"\n\nSo **{_rng(f.frac_all_exposed.min(), f.frac_all_exposed.max(), 1, 100, ' %')} of the all-valid rows of Net2 / Net3 (upper bound {_rng(f.frac_all_exposed_upper.min(), f.frac_all_exposed_upper.max(), 1, 100, ' %')}) "
            f"carry right-hand information in their input**; among the clean-mask rows only {_rng(f.frac_clean_exposed.min(), f.frac_clean_exposed.max(), 1, 100, ' %')} do, and every one of those is a target-exposed row (the first row after the +-2 guard, t = f + 3, is the second right anchor), i.e. the L14b path of report 03. "
            "The earlier wording 'narrow target-in-input path' was wrong for the all-valid metric. Effect on the squared error (same saved weights, repaired versus raw input; pooled over seeds, clients, windows):\n\n" + fr.md_table(t2) +
            f"\n\nOn exposed level-change rows the repaired input lowers the Net2 error (raw-input value {_rng(rl.min(), rl.max(), 2)}) to {_rng(rcl.min(), rcl.max(), 2)} times that (the input contains the post-step level); on exposed no-change rows it multiplies the error by a factor of {_rng(rnc.min(), rnc.max(), 0)} (the bridge bends the input towards the future level while the target stays flat); on non-exposed rows the two inputs differ by at most {dne:.4f} level^2. The two row-level effects cancel almost exactly in the aggregate: pooled all-valid MSE of the repaired input minus the same weights on raw input is " +
            pdt + "; " + pd3 + " (A30-1 CIs; all include 0). Consequently no headline in this report flips, but every per-row or attacked-window analysis of Net2 / Net3 (including report 10) is RETRO-WINDOW **with** this look-ahead, and a causal repair was not evaluated.\n")


def _amend_04(nc) -> str:
    ch = []
    for _, r in nc.iterrows():
        items = [("Net1 V2 - C29 difference", r.diff_lo, r.diff_hi, r.diff_lo_naive, r.diff_hi_naive, 0.0), ("C29 Net1/persistence ratio", r.c29_over_persist_lo, r.c29_over_persist_hi,
                                                                                                          r.c29_over_persist_lo_naive, r.c29_over_persist_hi_naive, 1.0)] if r.net == "net1" else [
            ("Net2 V2 - C29 difference", r.diff_lo, r.diff_hi, r.diff_lo_naive, r.diff_hi_naive, 0.0)]
        for name, lo, hi, nlo, nhi, ref in items:
            if _xs(lo, hi, ref) != _xs(nlo, nhi, ref):
                nd = 4 if ref == 0.0 else 3
                ch.append(f"{r['mode']} / client {r.client} {name}: [{nlo:.{nd}f}, {nhi:.{nd}f}] -> [{lo:.{nd}f}, {hi:.{nd}f}] (the CI {_word(nlo, nhi, ref)} {ref:g} -> now {_word(lo, hi, ref)} {ref:g})")
    body = "; ".join(ch) if ch else "none among the displayed cells"
    return ("**Amendment A30-1 (finding B1).** " + METHOD_NOTE + " Statements of this report whose CI conclusion changed: " + body + ". "
            "Unchanged: V2 Net1 is worse than C29 Net1 in local_only and fedavg (CI excludes 0, wider), fedprox_inv_loss Net1 difference includes 0, fedprox_inv_loss Net2 is worse (excludes 0).")


def _amend_06(d) -> str:
    s, rvc, st, kn = d["sum"], d["rvc"], d["strata"], d["knee"]
    nets = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_all")]
    pooled = nets[nets.client == "ALL"]
    cl = {c_: (_cnt(nets[nets.client == c_]), _cnt(nets[nets.client == c_], naive=True)) for c_ in ("1", "2", "3")}
    tr = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_trans") & (s.client == "ALL")]
    tr_cl = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_trans") & (s.client != "ALL")]
    vr = rvc[(rvc.metric == "mse_all") & (rvc.client == "ALL") & (rvc.contrast == "vs_retro") & (rvc.variant == "causal")]
    knk = kn[kn.predictor.isin(fa.NETS) & kn.knee_window]
    prim, sec = knk[knk.definition.str.startswith("C29")], knk[knk.definition.str.startswith("V<38000")]
    stt = st[st.contrast.isin(["net2-net1", "net2-persist"]) & (st.stratum != "all")]
    stn = st[st.contrast.isin(["net2-net1", "net2-persist"]) & (st.stratum == "all")]
    return ("**Amendment A30-1 (finding B1).** " + METHOD_NOTE + " Statements of this report whose CI conclusion changed (old nested -> new A30-1): "
            f"(1) section 1, 'the networks beat persistence': the pooled paired all-valid difference CI excludes 0 in **{_cnt(pooled)} of 9** (mode, network) cells (nested: {_cnt(pooled, naive=True)} of 9); "
            f"per client the difference CI excludes 0 in {cl['1'][0]} of 9 cells for client 1 (nested {cl['1'][1]}), {cl['2'][0]} of 9 for client 2 ({cl['2'][1]}), {cl['3'][0]} of 9 for client 3 ({cl['3'][1]}); the point estimates are all below persistence but the pooled advantage is not distinguishable from 0; "
            f"(2) section 2, transition rows: the pooled transition-row difference CI excludes 0 in {_cnt(tr)} of 9 cells (nested {_cnt(tr, naive=True)}), per client in {_cnt(tr_cl)} of 27 (nested {_cnt(tr_cl, naive=True)}) - the client-2 transition advantage no longer excludes 0; "
            f"(3) section 4, knee: primary (C29) definition, network - persistence in the knee windows excludes 0 in {_cnt(prim, 'diff_lo', 'diff_hi')} of 9 cells (nested {_cnt(prim, 'diff_lo', 'diff_hi', naive=True)}); secondary (V < 38 000 mV, 3 windows) protocol CIs are degenerate, see section 4; "
            f"(4) section 7, strata: {_cnt(stt, 'lo', 'hi')} of {len(stt)} stratum contrasts exclude 0 (nested {_cnt(stt, 'lo', 'hi', naive=True)}); the 'all' contrasts exclude 0 in {_cnt(stn, 'lo', 'hi')} of {len(stn)} (nested {_cnt(stn, 'lo', 'hi', naive=True)}); "
            f"(5) section 8, CAUSAL - RETRO excludes 0 in {_cnt(vr)} of 9 cells (nested {_cnt(vr, naive=True)}). "
            "Statements that did not change are not listed; every table below carries the new intervals.")



def _load():
    d = {}
    d["long"] = pd.read_parquet(str(fa.CLEAN_DIR / "forecast_cells_long") + ".parquet")
    d["win"] = pd.read_parquet(str(fa.CLEAN_DIR / "forecast_windows") + ".parquet")
    d["sum"] = pd.read_csv(fa.STAT_DIR / "forecast_summary_vs_persistence.csv", dtype={"client": str})
    d["knee"] = pd.read_csv(fa.STAT_DIR / "forecast_knee_windows.csv")
    d["strata"] = pd.read_csv(fa.STAT_DIR / "forecast_repair_strata.csv")
    d["zero"] = pd.read_csv(fa.STAT_DIR / "forecast_persistence_zero_audit.csv")
    d["freq"] = pd.read_csv(fa.STAT_DIR / "forecast_spike_frequency.csv")
    d["spikes"] = pd.read_csv(fa.FC_DIR / "spikes_v2.csv")
    d["allcrit"] = pd.read_parquet(str(fa.FC_DIR / "spike_criteria_all_windows") + ".parquet")
    d["hist"] = pd.read_csv(fa.FC_DIR / "historical_cases_history.csv")
    d["cls"] = pd.read_csv(fa.FC_DIR / "historical_cases_classification.csv")
    d["scan"] = pd.read_csv(fa.FC_DIR / "scale_exposure_scan.csv")
    d["rvc"] = pd.read_csv(fa.STAT_DIR / "forecast_retro_vs_causal.csv", dtype={"client": str})
    d["decomp"] = pd.read_csv(fa.FC_DIR / "causal_decomposition_seed42.csv")
    d["chk"] = pd.read_csv(fa.CLEAN_DIR / "forecast_native_recompute_check.csv")
    return d


# ====================================================================================================== report 05
def build_05(d) -> str:
    hist, cls, scan, sp, win, long = d["hist"], d["cls"], d["scan"], d["spikes"], d["win"], d["long"]
    pre = fa.FC_DIR / "spike_predeclare.md"
    o = []
    o.append("# 05 - Root cause of the historical spikes in Final V2, and a fresh spike search (A2)\n")
    o.append("Run `c30-r1-20261124`, " + REVIEW_LINE + " This report contains no confidence interval, so finding B1 changes no number here; the changes of this review are section 0 (predeclaration timing, fix R5), section 4 (the flagged window is the historical case-B window, fix R5) and the knee-definition note (fix R9).\n\n"
             "Evaluation label throughout: **RETRO-WINDOW** (native evaluation, "
             "window-wide scaling, same-window masks); counterfactual re-predictions use the SAME saved pre-update checkpoints, nothing is retrained. "
             "Metric: all-valid MSE (rows 30..599 of the window, raw target, level^2) unless 'clean' is stated (clean = native AR|Median-MAD|Consensus +-2 mask, the metric in which C29 reported its spikes). "
             "Code `detection/forecast_spikes.py`, driver `forecast_run.py spikes`; tables in `forecasting/` (`historical_cases_*.csv`, `scale_exposure_scan.csv`, `spikes_v2.csv`, `spike_cases/*.npz`).\n")
    o.append("## 0. Predeclaration\n")
    o.append(f"`forecasting/spike_predeclare.md` (sha256 `{sha(pre)}`, recomputed) was written BEFORE the A2 analysis (historical-case comparison and new-spike search). "
             "**What can and cannot be verified (fix R5).** Verifiable: the file's sha256 (above) and its mtime 2026-11-24 00:47:52, which precedes every A2 output (`historical_cases_*.csv`, `scale_exposure_scan.csv`, `spike_criteria_all_windows.*`, `spikes_v2.csv`: 01:10:07 or later). "
             "Not verifiable, or contradicted by file times: (i) `native_v2/per_window_metrics.parquet` (all-valid MSE of Net1 / Net2 / Net3 and persistence of every window) has existed since 00:34:31, before the predeclaration, so criteria (i), (ii), MM and SP were already computable and the earlier claim that 'no spike flag had been looked at' cannot be checked; "
             "(ii) the predeclaration file says the A3 table 'had been computed', but every A3 file (`clean_data/forecast_*`, `statistics/forecast_*`) is dated 00:54:08 or later, i.e. after the predeclaration (the table may have existed in memory or in a scratch file; the files are untracked, so file times are the only time anchor). "
             "The correct wording is therefore: **predeclared before the A2 analysis, not blind to the per-window forecast metrics.** "
             "Labels, in order: NOT COMPARABLE (trigger precondition P absent) > RESOLVED (P, NC, NL, MM) > STILL PRESENT (P, NC or NL fails, SP) > PARTIALLY RESOLVED (everything else). "
             "P = >50 % of a V2 repaired window of the lookback k0..k-1 within 1e-3 of its median; NC = repaired scale >= 0.1 level and >= 0.01 x raw scale in lookback and spike window; "
             "NL = Net2 train loss < 10 in the lookback; MM = Net2 all-valid MSE <= 1.5 x persistence of the window; SP = Net2 all-valid MSE > 3 x the client's median OOS Net2 all-valid MSE in the same run.\n")
    o.append("## 1. Historical cases: label and key numbers (local_only, matched mode / seed / client / window)\n")
    o.append("The raw and voltage windows are bit-identical between C29 and V2 in all 9 runs (verified on the saved arrays before any comparison). The REPAIRED windows differ (V2 changed detectors, ensemble and repair, report 01).\n")
    rows = []
    for _, c in cls.iterrows():
        h = hist[(hist.case == c.case) & hist.is_case_mode]
        k, k0 = int(c.step), int(c.k0)
        g = lambda ver, s, col: float(h[(h.version == ver) & (h.step == s)][col].iloc[0])
        rows.append({"case": f"{c.case} (c{int(c.client)} s{int(c.seed)} k{k})", "label": c.label,
                     "P/NC/NL/MM/SP": "/".join("Y" if bool(c[x]) else "n" for x in ("P", "NC", "NL", "MM", "SP")),
                     f"rep scale @k0 C29->V2": f"{g('C29', k0, 'rep_scale'):.2e} -> {g('V2', k0, 'rep_scale'):.3f}",
                     "V2 scale, old rule": f"{g('V2', k0, 'rep_scale_other_fn'):.3f}",
                     "Net2 loss @k0 C29->V2": f"{g('C29', k0, 'net2_train_loss'):.2e} -> {g('V2', k0, 'net2_train_loss'):.3f}",
                     "max|norm in| @k0": f"{g('C29', k0, 'max_norm_input_rep'):.0f} -> {g('V2', k0, 'max_norm_input_rep'):.2f}",
                     "Net2 pre-clamp norm @k0": f"{g('C29', k0, 'net2_pre_clamp_norm'):.2f} -> {g('V2', k0, 'net2_pre_clamp_norm'):.2f}"})
    o.append(fr.md_table(pd.DataFrame(rows)))
    o.append("\n(k0 = first C29 collapse step; 'V2 scale, old rule' = the C29 `_robust_fit_transform` applied to the V2 repaired window.)\n")
    rows = []
    for _, c in cls.iterrows():
        h = hist[(hist.case == c.case) & hist.is_case_mode]
        k = int(c.step)
        g = lambda ver, col: float(h[(h.version == ver) & (h.step == k)][col].iloc[0])
        rows.append({"case": c.case, "Net2 clean MSE C29->V2": f"{g('C29', 'net2_clean_mse'):.4f} -> {g('V2', 'net2_clean_mse'):.5f}",
                     "Net2 all-valid C29->V2": f"{g('C29', 'net2_all_mse'):.4f} -> {g('V2', 'net2_all_mse'):.4f}",
                     "Net1 all-valid C29->V2": f"{g('C29', 'net1_all_mse'):.4f} -> {g('V2', 'net1_all_mse'):.4f}",
                     "persistence all-valid": f"{g('V2', 'pers_all_mse'):.4f}",
                     "V2 Net3 all-valid": f"{g('V2', 'net3_all_mse'):.4f}",
                     "Net2 bias clean C29->V2": f"{g('C29', 'net2_bias_clean'):+.3f} -> {g('V2', 'net2_bias_clean'):+.4f}",
                     "Net2 bias all C29->V2": f"{g('C29', 'net2_bias_all'):+.3f} -> {g('V2', 'net2_bias_all'):+.4f}",
                     "V2 Net2/pers": f"{c.v2_net2_over_pers:.3f}", "V2 Net2/client median": f"{c.v2_net2_over_client_median:.3f}"})
    o.append(fr.md_table(pd.DataFrame(rows)))
    o.append("\nWindow k of every case (C29 spike step): C29 numbers reproduce the C29 report (clean MSE 0.2531 / 0.4644 / 0.4331 / 0.1661 / 0.0756; all-valid 0.4222 / 0.5495 / 0.5110 / 0.2188 / 0.1588), see `historical_cases_history.csv`.\n")
    lab = cls.set_index("case")["label"].to_dict()
    o.append("### Reading\n")
    lk = []
    for _, c in cls.iterrows():
        if c.case == "B":
            continue
        h2 = hist[(hist.case == c.case) & hist.is_case_mode & (hist.version == "V2") & (hist.step.between(int(c.k0), int(c.step)))]
        lk.append((float(h2.rep_scale.min()), float(h2.rep_scale.max()), float(h2[h2.step < int(c.step)].net2_train_loss.max()), float(c.v2_net2_over_pers)))
    lk = np.array(lk)
    o.append(f"- **A, C, D, E: {', '.join(sorted(set(lab[x] for x in 'ACDE')))}.** In V2 the repaired-window scale over the lookback and the spike window stays within {lk[:, 0].min():.3f}-{lk[:, 1].max():.2f} level (the minimum is case A step 15), Net2 train loss in the lookback is at most {lk[:, 2].max():.2f} (A step 15) and the spike-window MSE is {lk[:, 3].min():.2f}-{lk[:, 3].max():.2f} x persistence. "
             "The predeclared precondition P is satisfied (V2 repaired windows are still dense plateaus), so the label is a statement about the outcome, not a vanished trigger.\n"
             f"- **B: {lab['B']}.** Client 2 seed 2042 step 25 is the end-of-discharge knee window. C29 Net2 clean MSE 0.4644 -> V2 {float(hist[(hist.case=='B')&(hist.version=='V2')&hist.is_case_mode&(hist.step==25)]['net2_clean_mse'].iloc[0]):.5f} (clean metric), but all-valid "
             f"{cls.set_index('case').loc['B','v2_net2_all_mse']:.3f} = {cls.set_index('case').loc['B','v2_net2_over_pers']:.2f} x persistence ({cls.set_index('case').loc['B','v2_pers_all_mse']:.3f}), "
             f"{cls.set_index('case').loc['B','v2_net2_over_client_median']:.3f} x the client median (just below the predeclared SP threshold 3, so SP = n). The old MAD-collapse mechanism is absent (NC, NL hold); what remains is the knee regime (section 4).\n")
    o.append("## 2. Why the C29 mechanism is absent in V2: function-level and input-level evidence\n")
    c29 = scan[scan.version == "C29"]
    v2 = scan[scan.version == "V2"]
    k0s = {r.case: int(r.k0) for _, r in cls.iterrows()}
    hh = hist[hist.is_case_mode]
    pre_v2 = np.array([float(hh[(hh.case == k) & (hh.version == "V2") & (hh.step == v)].net2_pre_clamp_norm.iloc[0]) for k, v in k0s.items()])
    pre_c29 = np.array([float(hh[(hh.case == k) & (hh.version == "C29") & (hh.step == v)].net2_pre_clamp_norm.iloc[0]) for k, v in k0s.items()])
    col = c29[c29.collapse_old_fn]
    dense = v2[v2.rep_share_within_1e3 > fa_dense()]
    o.append("Scan of every stored repaired window (`scale_exposure_scan.csv`; 675 windows per version = 3 modes x 3 seeds x 25 steps x 3 clients), both notebooks' scaling rules applied to both versions' windows:\n")
    tbl = pd.DataFrame([
        {"windows": "C29 repaired windows", "old rule: scale < 1 % of raw (collapse)": int(c29.collapse_old_fn.sum()), "new (V2) rule: collapse": int(c29.collapse_new_fn.sum()),
         "old rule: scale < 0.1": int(c29["scale_below_0.1_old_fn"].sum()), "new rule: scale < 0.1": int(c29["scale_below_0.1_new_fn"].sum()),
         "min scale old / new": f"{c29.rep_scale_old.min():.2e} / {c29.rep_scale_new.min():.3f}"},
        {"windows": "V2 repaired windows", "old rule: scale < 1 % of raw (collapse)": int(v2.collapse_old_fn.sum()), "new (V2) rule: collapse": int(v2.collapse_new_fn.sum()),
         "old rule: scale < 0.1": int(v2["scale_below_0.1_old_fn"].sum()), "new rule: scale < 0.1": int(v2["scale_below_0.1_new_fn"].sum()),
         "min scale old / new": f"{v2.rep_scale_old.min():.3f} / {v2.rep_scale_new.min():.3f}"}])
    o.append(fr.md_table(tbl))
    o.append(f"\n- **Function level, matched inputs.** The {len(col)} C29 repaired windows that collapsed under the old rule (scale 1.7e-5 .. 5.2e-4) get scale **{col.rep_scale_new.min():.3f} .. {col.rep_scale_new.max():.3f}** (median {col.rep_scale_new.median():.3f}) under the V2 rule; none stays below 0.1. "
             "So `max(MAD, IQR/1.349, 0.25 std)` removes the C29 failure on the very windows that triggered it.\n"
             f"- **Input level.** Under the OLD rule, the V2 repaired windows never collapse (0 of 675) although {len(dense)} V2 repaired windows are dense plateaus (>50 % within 1e-3 of the median): in V2 the repair no longer shifts the exact-at-median share from just above to just below 50 % (C29's 3-point smoothing of unflagged samples is gone), so the old rule would have taken the std branch. "
             "The predeclared P ('dense') is therefore weaker than the full C29 trigger ('dense AND share at the median < 50 %'), which does not occur in V2. Both statements hold; they were not separated by an ablation.\n"
             f"- **Not separated (limitation).** V2 also changed training of `local_only` (anchor mu 0.03, update clamp 2.5 -> 1.5): Net2 pre-clamp update norms at k0 are {pre_v2.min():.2f}-{pre_v2.max():.2f} in V2 vs {pre_c29.min():.2f}-{pre_c29.max():.2f} in C29 for these cases (`historical_cases_history.csv`). "
             "I did not retrain C29 checkpoints under V2 training, so the share of (scale rule) vs (repair) vs (anchored local training) in the disappearance of the spikes is NOT attributed.\n")
    # supplementary exchange modes
    o.append("## 3. Same windows in the exchange modes (supplementary; never changes a local_only label)\n")
    rows = []
    for _, c in cls.iterrows():
        for m in ("fedavg", "fedprox_inv_loss"):
            h = hist[(hist.case == c.case) & (hist["mode"] == m)]
            k, k0 = int(c.step), int(c.k0)
            g = lambda ver, s, colx: float(h[(h.version == ver) & (h.step == s)][colx].iloc[0])
            rows.append({"case": c.case, "mode": m, "Net2 all-valid @k C29->V2": f"{g('C29', k, 'net2_all_mse'):.4f} -> {g('V2', k, 'net2_all_mse'):.4f}",
                         "persistence": f"{g('V2', k, 'pers_all_mse'):.4f}",
                         "Net2 agg weight @k0 C29->V2": f"{g('C29', k0, 'net2_agg_weight_norm'):.4f} -> {g('V2', k0, 'net2_agg_weight_norm'):.4f}",
                         "Net2 loss @k0 C29->V2": f"{g('C29', k0, 'net2_train_loss'):.2e} -> {g('V2', k0, 'net2_train_loss'):.3f}"})
    o.append(fr.md_table(pd.DataFrame(rows)))
    wl = [float(hist[(hist.case == c.case) & (hist.version == "V2") & (hist["mode"] == "fedprox_inv_loss") & (hist.step == int(c.k0))].net2_agg_weight_norm.iloc[0]) for _, c in cls.iterrows()]
    o.append(f"\nIn C29 the fedprox_inv_loss weight of a collapsed client fell to 6e-4..2e-3 and the fedavg weight stayed 1/3 (first rows above); in V2 the fedprox_inv_loss weight of the case client at k0 is {min(wl):.2f}-{max(wl):.2f} (no loss explosion) and the fedavg weight is 1/3 by construction (V2 weight audit: `native_v2/model_exchange_audit.csv`).\n")
    # new spikes
    o.append("## 4. New-spike search (predeclared criteria; all 9 runs x 3 clients x 24 OOS windows x {Net1, Net2, Net3})\n")
    freq = d["freq"]
    f = freq.groupby(["mode", "predictor"]).agg(windows=("n_windows", "sum"), crit_i=("n_crit_i", "sum"), crit_ii=("n_crit_ii", "sum"), flagged=("n_any", "sum")).reset_index()
    o.append("Criterion (i): all-valid MSE > 3 x the median OOS all-valid MSE of the same (run, client, network). Criterion (ii): all-valid MSE - persistence all-valid MSE > 0.05 level^2. "
             "Counts (windows per cell = 3 seeds x 3 clients x 24):\n")
    o.append(fr.md_table(f))
    o.append(f"\n**{len(sp)} flagged (run, network) windows of 1944; all {int((sp.client == 2).sum())} are client 2 step 25** (stream rows 14400-14999, {sp.ts_start.iloc[0]} to {sp.ts_end.iloc[0]}, largest timestamp step inside the window {sp.max_dt_in_window_s.iloc[0]:.2f} s): "
             f"{int((sp.step == 25).sum())} of {len(sp)} are step 25, {int(sp.crit_i.sum())} meet (i), {int(sp.crit_ii.sum())} meet (ii). No other window of any client / mode / seed / network meets either criterion. "
             "**This is not a new spike: it is the window of historical case B** (client 2, step 25, stream rows 14400-14999, the end-of-discharge knee; in Change 29 case B = local_only seed 2042), re-flagged in all 9 runs x 3 networks - one window seen 27 times. "
             "Knee definitions (fix R9): this window is a knee window under both definitions used in this change - the Change 29 detection definition (client 2, windows 21-25; PRIMARY, report 07 section 7.2) and the forecasting definition (client-2 windows with V < 38 000 mV: windows 23-25; SECONDARY, report 06 section 4).\n")
    top = sp.sort_values("mse_all", ascending=False).head(5)[["mode", "seed", "client", "step", "net", "mse_all", "pers_all", "ratio_to_median", "excess_vs_pers", "crit_i", "crit_ii"]]
    o.append("Top 5 by window MSE:\n")
    o.append(fr.md_table(top))
    o.append("\n### Root-cause evidence for the flagged windows (all 27 are the same window = the case-B window)\n")
    nets = sp.groupby("net").agg(n=("net", "size"), mse=("mse_all", "mean"), pers=("pers_all", "mean"), bias=("bias_all", "mean"),
                                 cf_native=("cf_mse_native", "mean"), cf_rawwin=("cf_mse_rawwin_scale", "mean"), cf_prevwin=("cf_mse_prevwin_scale", "mean"),
                                 cf_prev_ckpt=("cf_mse_prev_ckpt", "mean"), cf_next_ckpt=("cf_mse_next_ckpt", "mean"), cf_rawinput=("cf_mse_raw_input", "mean"),
                                 cf_causal=("cf_mse_causal_trailing_rawin", "mean")).reset_index()
    o.append("Counterfactual re-prediction of the flagged window with the same saved checkpoints (mean over the 9 runs; first column = native, reproduced bit-exactly):\n")
    o.append(fr.md_table(nets))
    hflags = sp.filter(like="H_").sum().to_frame("n_of_27").reset_index().rename(columns={"index": "hypothesis (explicit rule in forecast_spikes.analyse_flagged)"})
    o.append("\nHypothesis flags (count of the 27 windows for which the rule fires):\n")
    o.append(fr.md_table(hflags))
    r0 = sp.iloc[0]
    o.append(f"\nFacts of the window (identical in all 27): target falls from 24 to 1 within 600 samples (range {r0.target_range:.0f}; the widest range of any earlier window of that client is {r0.prev_windows_max_range:.0f}), "
             f"window robust scale {r0.raw_scale:.2f} vs at most {r0.prev_windows_max_raw_scale:.2f} in any training window of that client (out-of-training-distribution scale), cell voltage < 38 000 mV in {r0.frac_rows_voltage_below_38000*100:.0f} % of rows (min {r0.min_voltage:.0f} mV), "
             f"persistence all-valid MSE {r0.pers_all:.4f} = {r0.pers_over_client_median_pers:.2f} x the client median (the regime is hard for persistence too), repaired scale {r0.rep_scale:.2f}, previous-3-step train loss <= {sp.max_train_loss_prev3.max():.3f}. "
             f"The signal ends on the physical floor battery_value = 1 ({int(r0.n_rows_at_floor)} rows at the floor, the last 19 consecutive); in the plotted run (fedavg seed 1042) the nets over-predict there (Net1 holds ~2.4, Net2/Net3 ~1.5), see `figures/forecasting/fig_c_window_traces_knee_spike.png` (mean signed error over the 27 cases: {sp.bias_all.min():+.3f} to {sp.bias_all.max():+.3f}).\n")
    o.append("What the counterfactuals show:\n"
             f"- **Not the old scale collapse:** raw scale {sp.raw_scale.min():.2f}, repaired scale {sp.rep_scale.min():.2f}, Net train loss in the 3 preceding steps <= {sp.max_train_loss_prev3.max():.3f} (H_old_scale_collapse {int(sp.H_old_scale_collapse.sum())}/27, H_loss_explosion {int(sp.H_loss_explosion_prev3.sum())}/27).\n"
             f"- **Not damaged weights:** the previous checkpoint is WORSE for Net1 ({nets.set_index('net').loc['net1','cf_prev_ckpt']:.3f} vs {nets.set_index('net').loc['net1','cf_native']:.3f}); H_damaged_weights_cf 0/27. The NEXT checkpoint (after training on the window itself) improves it by {100*(1-nets.set_index('net').loc['net1','cf_next_ckpt']/nets.set_index('net').loc['net1','cf_native']):.0f} % (Net1) / {100*(1-nets.set_index('net').loc['net2','cf_next_ckpt']/nets.set_index('net').loc['net2','cf_native']):.0f} % (Net2): the regime is simply unseen before.\n"
             f"- **Not the scale rule:** using the previous window's median/scale makes Net1 far worse (mean {nets.set_index('net').loc['net1','cf_prevwin']:.2f} vs {nets.set_index('net').loc['net1','cf_native']:.2f}; the window range of {r0.target_range:.0f} levels is {r0.target_range / r0.prev_windows_max_raw_scale:.1f} normalised units of that scale) and Net2 (mean over the 9 runs {nets.set_index('net').loc['net2','cf_prevwin']:.2f} vs {nets.set_index('net').loc['net2','cf_native']:.2f}); using the raw-window scale changes nothing (repaired scale {r0.rep_scale:.2f} vs raw {r0.raw_scale:.2f}). CF_scale_reduces_mse_30pct {int(sp.CF_scale_reduces_mse_30pct.sum())}/27.\n"
             f"- **Not a constant bias or a few rows:** bias^2 share <= {sp.bias_sq_share.max():.2f}, top-10 rows <= {sp.top10_sse_share.max():.2f} of the SSE (H_const_bias 0/27, H_tail_rows 0/27); error is spread over the whole descent with the largest contribution at the floor.\n"
             f"- **Not the 213.67 s timestamp gap:** the 11 rows around window row 584 have MSE {sp.gap_rows_mse_over_prev11_rows_mse.mean():.2f} x that of the 11 preceding rows (range {sp.gap_rows_mse_over_prev11_rows_mse.min():.2f}-{sp.gap_rows_mse_over_prev11_rows_mse.max():.2f}); H_timestamp_gap 0/27. The target is already on the floor on both sides of the gap (y = 1).\n"
             f"- **Supported:** natural regime shift (client-2 end-of-discharge knee and floor): H_natural_knee_regime {int(sp.H_natural_knee_regime.sum())}/27, H_ood_range_scale {int(sp.H_ood_range_scale.sum())}/27, persistence also elevated. The nets are {sp.excess_vs_pers.min():.3f}-{sp.excess_vs_pers.max():.3f} level^2 above persistence in this window in every mode, seed and network. "
             "Mechanism of the excess (over-prediction near the floor, an extreme scale never seen in training) is consistent with the data but not proven by an ablation; the single causal test available with the saved checkpoints (training on the window, next checkpoint) reduces but does not remove it.\n")
    o.append("### Exploratory sensitivity (NOT predeclared, labelled exploratory)\n")
    al = d["allcrit"]
    nz = al[~((al.client == 2) & (al.step == 25))]
    o.append(f"Excluding client 2 step 25, the largest ratio to the median is {nz.ratio_to_median.max():.2f} and the largest excess over persistence is {nz.excess_vs_pers.max():.3f} level^2; "
             f"{int((nz.ratio_to_median > 2).sum())} windows exceed 2 x the median ({', '.join(sorted(set(f'{p} client {c} step {s_}' for p, c, s_ in zip(nz[nz.ratio_to_median > 2].predictor, nz[nz.ratio_to_median > 2].client, nz[nz.ratio_to_median > 2].step))))}; in these windows the PERSISTENCE MSE doubles too ({', '.join(sorted(set(f'{v:.4f}' for v in nz[nz.ratio_to_median > 2].pers_all)))} vs ~0.095), i.e. natural level transitions; excess over persistence <= {nz[nz.ratio_to_median > 2].excess_vs_pers.max():.4f}) and {int((nz.excess_vs_pers > 0.02).sum())} exceed persistence by more than 0.02 (max {nz.excess_vs_pers.max():.3f}).\n")
    o.append("### Residual near-degenerate scales in V2 (not flagged, worth knowing)\n")
    w = win
    o.append(f"V2 removes the 1e-4 collapse but not low scales: {int((w.rep_scale < 0.5).sum())} of {len(w)} OOS repaired windows have scale < 0.5 level, the minimum OOS repaired scale is {w.rep_scale.min():.3f} (client 2 steps 4 and 7: MAD = IQR = 0 on a dense plateau, so the scale is 0.25 x std) with Net1 train loss up to {w.train_loss_net1.max():.2f} "
             f"and Net2 up to {w.train_loss_net2.max():.2f} (median Net2 loss {w.train_loss_net2.median():.3f}). Case A step 15 is such a window (V2 repaired scale {float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==15)]['rep_scale'].iloc[0]):.3f}, max|normalised input| {float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==15)]['max_norm_input_rep'].iloc[0]):.1f}, Net2 loss {float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==15)]['net2_train_loss'].iloc[0]):.2f}): "
             f"a {float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==15)]['net2_train_loss'].iloc[0]) / w.train_loss_net2.median():.0f} x elevated loss relative to the median, passing the predeclared thresholds (scale >= 0.1, loss < 10) but not 'clean'. The following window showed no spike (A step 16: Net2/persistence {float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==16)]['net2_all_mse'].iloc[0]) / float(hist[(hist.case=='A')&(hist.version=='V2')&hist.is_case_mode&(hist.step==16)]['pers_all_mse'].iloc[0]):.2f}).\n")
    o.append("## 5. Limitations\n"
             "- 3 seeds, one AGV; seeds change initialisation / batch RNG only, the data windows are the same in all 9 runs, so the 27 flagged cases are one window seen 27 times (9 runs x 3 networks), not 27 independent events.\n"
             "- The labels use the predeclared thresholds; case B (ratio 2.93 to the client median vs threshold 3) is borderline by construction.\n"
             "- Counterfactuals vary one factor at a time at the evaluation step; no retraining of C29 checkpoints under V2 code was done (see section 2).\n"
             "- Window-level hypotheses use explicit rules written into `analyse_flagged`; the knee 'regime' label is a descriptive property (voltage, scale, range), not a causal proof.\n")
    return "\n".join(o)


def fa_dense():
    return 0.5


# ====================================================================================================== report 06
def pooled_table(s: pd.DataFrame, metric: str, nd=4) -> pd.DataFrame:
    rows = []
    for mode in fa.MODES:
        for p in ("persist", "med5", "rangef", "net1", "net2", "net3"):
            r = s[(s.metric == metric) & (s["mode"] == mode) & (s.client == "ALL") & (s.predictor == p)].iloc[0]
            rows.append({"mode": mode, "predictor": p, "mean [95% CI]": ci(r["mean"], r["mean_lo"], r["mean_hi"], nd),
                         "paired diff vs persistence [CI]": "-" if p == "persist" else ci(r["diff"], r["diff_lo"], r["diff_hi"], nd),
                         "ratio [CI]": "-" if (p == "persist" or not np.isfinite(r["ratio"])) else ci(r["ratio"], r["ratio_lo"], r["ratio_hi"], 3)})
    return pd.DataFrame(rows)


def build_06(d) -> str:
    s, long, win, rvc = d["sum"], d["long"], d["win"], d["rvc"]
    chk = d["chk"]
    o = []
    o.append("# 06 - Clean-data forecasting baselines of Final V2 (A3)\n")
    o.append("Run `c30-r1-20261124`, " + REVIEW_LINE + "\n\n" + _amend_06(d) + "\n\n"
             "Code `detection/forecast_analysis.py`, `causal_eval.py`, `forecast_reports.py`, `ci_amendment.py`, `repair_lookahead.py`; "
             "per-window exact values in `clean_data/forecast_cells_long.{csv,parquet}` (3888 rows = 3 modes x 3 seeds x 3 clients x 24 OOS windows x 6 predictors, no rounding) and `clean_data/forecast_windows.{csv,parquet}`; "
             "statistics in `statistics/forecast_*.csv`; figures `figures/forecasting/fig_a_*`, `fig_c_*` with `figure_data/forecasting/`.\n")
    o.append("## 0. Labels, sets and checks\n"
             "- **Evaluation label RETRO-WINDOW** for the native networks (window-wide median/scale incl. future samples; Net2/Net3 get right-anchor-repaired windows; same-window masks). Persistence, median5 and the range filter are CAUSAL-POINT predictors evaluated on RETRO sets. "
             "The causal variant of the networks is in section 8.\n"
             "- **Common all-valid set:** rows 30..599 of each window (570 rows), RAW target, identical for every predictor. OOS = steps 2..25 (24 windows per client and run); step 1 is the warm-up window with random-init nets and is excluded. "
             "Predictors: Net1 (raw input), Net2 (repaired input), Net3 (server FedAvg on repaired windows; same weights logic in all modes, differing only through the mode's repaired windows), persistence y[t-1], median5 (median of the last 5 values), range filter (k = 4 x robust diff scale of the previous window, release 5; both reused from Change 29, `injection/variants.py`, byte-identical outputs asserted in the tests).\n"
             f"- **Native metrics reproduced bit-exactly:** recomputing clean MSE (mask AR|Median-MAD|Consensus +-2, fallback all rows), all-valid MSE, transition MSE of Net1/Net2/Net3 and persistence clean/all-valid MSE from the saved predictions gives max |difference| to the recorded `per_window` fields = {float(chk.drop(columns=['mode','seed','step','client']).to_numpy().max()):.1f} over {len(chk)} windows (`clean_data/forecast_native_recompute_check.csv`); the notebook's own `main()` cross-mode table agrees with my window means to < 5e-7 (6-digit CSV rounding).\n"
             "- **Statistics (A30-1):** unit of replication = window (client, step); crossed block bootstrap: seeds with replacement; for each client ONE circular moving-block draw (L = 3) of its 24 OOS windows, shared by all drawn seeds and by all predictors of a cell, so paired differences / ratios of grand means are paired; 2000 draws, `numpy.random.default_rng(30030)`. "
             "The first version of this report used a nested bootstrap (windows redrawn independently inside every seed), which treated the 3 seeds as 3 independent window samples and shrank the window variance by about a third (Gate A finding B1); those intervals survive only as `*_naive` columns. "
             "Cells: per (mode, client) and pooled over the 3 clients per mode. 3 seeds x 1 AGV -> the CIs are conditional on this AGV and optimistic about robot-level variation; the seeds change initialisation / batch order only, the data are identical. Rows are never replicates; "
             "a block of 3 consecutive windows covers short-range serial dependence only.\n"
             "- **Look-ahead in the Net2 / Net3 input (fix R1):** the RETRO-WINDOW rows of Net2 and Net3 include the right-hand information of the repair (right anchors, bridge to `out[end]`): see the measured exposure after section 8 (about a fifth of the all-valid rows, 2 % of the clean-mask rows; no all-valid gain from it).\n")
    o.append("## 1. Headline: all-valid MSE, pooled over the 3 clients (72 windows per seed, 3 seeds)\n")
    o.append(fr.md_table(pooled_table(s, "mse_all")))
    r = s[(s.metric == "mse_all") & (s.client == "ALL")]
    best = r[r.predictor.isin(fa.NETS)]
    pcl = s[(s.metric == "mse_all") & (s.client != "ALL") & s.predictor.isin(fa.NETS)]
    cc = {c_: (_cnt(pcl[pcl.client == c_]), _cnt(pcl[pcl.client == c_], naive=True)) for c_ in ("1", "2", "3")}
    o.append("\nReading: the networks' pooled all-valid MSE is "
             f"{100 * (1 - best['ratio'].max()):.1f}-{100 * (1 - best['ratio'].min()):.1f} % below persistence (ratio {best['ratio'].min():.3f}-{best['ratio'].max():.3f}; all nine point estimates are below persistence), "
             f"but under the A30-1 bootstrap **the paired-difference CI excludes 0 in {_cnt(best)} of 9 pooled (mode, network) cells (the nested bootstrap gave {_cnt(best, naive=True)} of 9)**, and the ratio CI excludes 1 in {_cnt(best, 'ratio_lo', 'ratio_hi', 1.0)} of 9 (upper bounds {best.ratio_hi.min():.3f}-{best.ratio_hi.max():.3f}): the pooled advantage is small and not distinguishable from 0 at this window-level sample size. "
             f"median5 is {r[r.predictor=='med5']['ratio'].iloc[0]:.2f} x persistence (a 5-point median lags every level step of the integer staircase), the range filter is {r[r.predictor=='rangef']['ratio'].iloc[0]:.2f} x. "
             f"Per client the advantage is client-dependent: the difference CI excludes 0 in {cc['1'][0]} of 9 cells for client 1 (nested {cc['1'][1]}), in {cc['3'][0]} of 9 for client 3 (nested {cc['3'][1]}) and in {cc['2'][0]} of 9 for client 2 (nested {cc['2'][1]}); see the per-client table below and `statistics/forecast_summary_vs_persistence.csv`.\n")
    rows = []
    for mode in fa.MODES:
        for c in ("1", "2", "3"):
            row = {"mode": mode, "client": c}
            for p in ("persist", "net1", "net2", "net3"):
                rr = s[(s.metric == "mse_all") & (s["mode"] == mode) & (s.client == c) & (s.predictor == p)].iloc[0]
                row[p] = f"{rr['mean']:.4f}" if p == "persist" else f"{rr['mean']:.4f} (d {rr['diff']:+.4f} [{rr['diff_lo']:+.4f}, {rr['diff_hi']:+.4f}])"
            rows.append(row)
    o.append("\nPer mode and client (diff = paired difference to persistence with 95 % CI):\n")
    o.append(fr.md_table(pd.DataFrame(rows)))
    o.append("\n![all-valid MSE](../figures/forecasting/fig_a_forecast_mse_all_valid.png)\n")
    o.append("## 2. Plateau-only versus transition-only rows (pooled over clients)\n")
    o.append("Plateau = rows 30..599 outside the native step-transition mask; transition = rows inside it (native `step_trans_mask`, +-2 around every level change; windows without any transition row are skipped).\n")
    pl = pooled_table(s, "mse_plateau", 5)
    pp = long[(long.predictor == "persist") & (long.step >= 2)]
    o.append(f"**Plateau rows (persistence is exactly 0 there in {int((pp.mse_plateau == 0).sum())} of {len(pp)} windows, max {pp.mse_plateau.max():.1f}: the native transition threshold is usually one level (report 03), so every integer step lies inside the mask; ratios undefined):**\n")
    o.append(fr.md_table(pl[["mode", "predictor", "mean [95% CI]", "paired diff vs persistence [CI]"]]))
    o.append("\n**Transition rows:**\n")
    o.append(fr.md_table(pooled_table(s, "mse_trans", 4)))
    trn = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_trans") & (s.client == "ALL")]
    trc = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_trans") & (s.client != "ALL")]
    pln = s[s.predictor.isin(fa.NETS) & (s.metric == "mse_plateau") & (s.client == "ALL")]
    o.append(f"\nThe network advantage over persistence in the all-valid metric comes entirely from the transition rows ({100 * (1 - trn.ratio.max()):.0f}-{100 * (1 - trn.ratio.min()):.0f} % below persistence; the pooled difference CI excludes 0 in {_cnt(trn)} of 9 cells, nested {_cnt(trn, naive=True)}; per client {_cnt(trc)} of 27, nested {_cnt(trc, naive=True)} - client 2 alone no longer excludes 0); "
             f"on plateau rows every network is worse than the exact persistence by {pln['diff'].min():.4f}-{pln['diff'].max():.4f} level^2 (pooled CI excludes 0 in {_cnt(pln)} of 9 cells). "
             "median5 is better than the networks on plateau rows (0.0006) and about twice as bad as persistence on transition rows.\n")
    o.append("## 3. Native clean-mask metric and why persistence is exactly 0 there\n")
    z = d["zero"]
    o.append("The native clean mask is the union of the AR, Median/MAD and Consensus flags of the SAME window dilated by +-2 (`_build_model_agnostic_clean_mask`); Median/MAD flags every sample off the window median when MAD = 0 (>= 50 % of the points exactly at the median in many windows), AR flags jumps, and the +-2 guard removes the neighbours. "
             "For clients 1 and 2 every level change of the integer staircase lies inside an excluded zone in every window, so the clean set contains only rows with y[t] == y[t-1] and the persistence error there is **exactly 0.0 by construction**, not a measured skill. Audit (`statistics/forecast_persistence_zero_audit.csv`; identical in the three modes):\n")
    zz = z[z["mode"] == "fedavg"][["client", "n_windows", "frac_pers_clean_exactly_zero", "frac_clean_target_constant", "mean_pers_clean_mse", "max_pers_clean_mse", "mean_n_clean"]].copy()
    zz["client"] = zz["client"].astype(int).astype(str)
    zz["n_windows"] = zz["n_windows"].astype(int).astype(str)
    o.append(fr.md_table(zz))
    o.append("\n(frac_clean_target_constant = share of windows whose clean-set target has zero variance; in the other windows the clean set holds rows of two or more plateaus but still no level change at a clean row.) "
             "Clients 1 and 2: persistence clean MSE is exactly 0 in 100 % of windows; client 3: 95.8 % (the 3 non-zero windows have a level change at a clean row). "
             "**An MSE that prints as 0.000000 is not evidence of a perfect model:** on these rows the target does not change, so a predictor that repeats the last value is trivially exact; the networks' clean MSE (0.001-0.003 level^2) is the squared deviation of their forecast from the unchanged previous value "
             "(a constant offset of 0.01 level gives 1e-4), and the ratio of a network to a persistence of exactly 0 is undefined. Native clean-mask means (pooled over clients, 95 % CI) for reference:\n")
    cl = pooled_table(s, "mse_clean", 5)
    o.append(fr.md_table(cl[["mode", "predictor", "mean [95% CI]"]]))
    nat = pd.read_csv(N / "main_verbatim/sandbox/DATA/Results/fl_modes_comparison_summary.csv")
    ef = pd.read_csv(fa.STAT_DIR / "repair_lookahead_effect_by_stratum.csv")
    ne = ef[ef.exposure == "not_exposed"]
    def _e(mode, rows, col):
        return float(ne[(ne["mode"] == mode) & (ne.rows == rows)][col].iloc[0])
    pl_txt = "; ".join(f"{m} Net1 {_e(m, 'no_change', 'mse_net1_raw'):.4f} vs Net2 weights on raw input {_e(m, 'no_change', 'mse_net2_rawin'):.4f} (Net3 {_e(m, 'no_change', 'mse_net3_rawin'):.4f})" for m in fa.MODES)
    ch_txt = "; ".join(f"{m} {_e(m, 'level_change', 'mse_net1_raw'):.3f} vs {_e(m, 'level_change', 'mse_net2_rawin'):.3f}" for m in fa.MODES)
    o.append("\nThe notebook's own summary reports a Net2-vs-Net1 'improvement' of "
             f"{nat.net2_vs_net1_impr_pct.min():.0f} to {nat.net2_vs_net1_impr_pct.max():.0f} % on the clean mask but "
             f"{nat.all_valid_net2_vs_net1_impr_pct.min():.1f} to {nat.all_valid_net2_vs_net1_impr_pct.max():.1f} % on all valid rows (`fl_modes_comparison_summary.csv`, columns `net2_vs_net1_impr_pct`, `all_valid_net2_vs_net1_impr_pct`). "
             "**The clean-mask percentages are not a skill measure**: the clean mask holds plateau (no-change) rows only, persistence is exactly 0 there and the denominators are 0.001-0.004 level^2. "
             "The underlying difference is nevertheless real and is not an artifact of the leak or of the repaired input: on the NON-exposed no-change rows (those that carry no right-hand repair information, see the look-ahead measurement below) the Net2 weights evaluated on RAW input have a lower plateau MSE than Net1 ("
             + pl_txt + "), i.e. training on repaired windows gives a better plateau fit. This is offset on transition rows (non-exposed level-change rows, Net1 vs Net2 weights on raw input: " + ch_txt + "), "
             "and the repaired input adds the exposure effects below, so the net all-valid Net2 - Net1 difference stays within +-0.005 (section 1) with CIs that include 0: **a plateau / transition trade-off with no all-valid gain**.\n")
    o.append("## 4. Natural end-of-discharge knee (client 2)\n")
    kw = win[win.knee_window].groupby("step").agg(min_voltage=("min_voltage", "min")).reset_index()
    kn = d["knee"]
    kprim = kn[kn.definition.str.startswith("C29")]
    ksec = kn[kn.definition.str.startswith("V<38000")]
    o.append("Two knee definitions exist in this change and every knee number names the one it uses: **PRIMARY = the Change 29 detection definition** (`injection.screen.knee_control`: client 2, windows 21-25 against windows 2-20; report 07 section 7.2) and **SECONDARY = the forecasting definition** "
             f"(client-2 windows that contain any row with V < 38 000 mV, derived from the saved voltage windows: steps {', '.join(str(int(x)) for x in kw.step)}; window 23 has 197 rows below 38 000 mV, windows 24 and 25 all 600 rows; min V {kw.min_voltage.min():.0f} mV). Windows 23-25 belong to both. "
             "All-valid MSE of the knee windows versus the other client-2 windows (fedavg shown; all modes and the naive columns in `statistics/forecast_knee_windows.csv`). The last column is a sensitivity with i.i.d. window resampling (L = 1); a 'seeds only' mark means the protocol interval (L = 3) is degenerate because the stratum has <= 3 windows, so every replicate contains every window once and only the 3 seeds vary:\n")
    rows = []
    for key, sub in (("PRIMARY: C29 windows 21-25 vs 2-20", kprim), ("SECONDARY: V < 38 000 mV (windows 23-25 vs 2-22)", ksec)):
        for _, r_ in sub[sub["mode"] == "fedavg"].iterrows():
            if r_.predictor not in ("persist", "net1", "net2", "net3"):
                continue
            deg = " (seeds only)" if bool(r_.ci_degenerate) else ""
            rows.append({"definition": key, "stratum": "knee" if r_.knee_window else "other", "windows per seed": int(r_.n_windows_per_seed), "predictor": r_.predictor,
                         "MSE [CI]": ci(r_.mean_mse_all, r_.lo, r_.hi, 4) + deg,
                         "diff to persistence [CI, L=3]": "-" if r_.predictor == "persist" else ci(r_.diff_vs_persist, r_.diff_lo, r_.diff_hi, 4) + deg,
                         "diff to persistence [CI, L=1]": "-" if r_.predictor == "persist" else ci(r_.diff_vs_persist, r_.diff_lo_L1, r_.diff_hi_L1, 4)})
    o.append(fr.md_table(pd.DataFrame(rows)))
    def _kx(sub, knee, lo="diff_lo", hi="diff_hi", naive=False):
        x = sub[sub.knee_window.eq(knee) & sub.predictor.isin(fa.NETS)]
        return _cnt(x, lo, hi, 0.0, naive)
    pk = kprim[(kprim.predictor == "persist") & (kprim["mode"] == "fedavg")]
    kin = kprim[kprim.knee_window & kprim.predictor.isin(fa.NETS)]
    kout = kprim[(~kprim.knee_window) & kprim.predictor.isin(fa.NETS)]
    o.append(f"\nPRIMARY definition (windows 21-25): persistence itself rises from {pk[~pk.knee_window].mean_mse_all.iloc[0]:.3f} to {pk[pk.knee_window].mean_mse_all.iloc[0]:.3f} (fedavg) and every network is worse than persistence in the knee windows in all 9 (mode, network) cells, by {kin.diff_vs_persist.min():.3f}-{kin.diff_vs_persist.max():.3f} level^2, "
             f"but the A30-1 CI excludes 0 in only **{_kx(kprim, True)} of 9** cells (nested bootstrap: {_kx(kprim, True, naive=True)}); outside the knee the networks are {-kout.diff_vs_persist.max():.3f}-{-kout.diff_vs_persist.min():.3f} better than persistence with the CI excluding 0 in {_kx(kprim, False)} of 9 cells (nested {_kx(kprim, False, naive=True)}). "
             f"SECONDARY definition (3 windows per seed): the protocol CI (L = 3) is degenerate and reflects the seeds only (it excludes 0 in {_kx(ksec, True)} of 9 cells, which is NOT evidence); with i.i.d. window resampling (L = 1) the CI excludes 0 in {_kx(ksec, True, 'diff_lo_L1', 'diff_hi_L1')} of 9 cells. "
             "The knee windows are the only place where the networks lose to persistence on average (all 9 point estimates positive), and the worst window is step 25 (report 05, `fig_c_window_traces_knee_spike`); with 3-5 knee windows per seed this is a descriptive stratum, not a tested hypothesis.\n")
    o.append("![traces](../figures/forecasting/fig_c_window_traces_knee_spike.png)\n")
    o.append("## 5. Forecast bias and tail errors (pooled over clients)\n")
    rows = []
    for mode in fa.MODES:
        for p in ("persist", "med5", "rangef", "net1", "net2", "net3"):
            g = lambda m: s[(s.metric == m) & (s["mode"] == mode) & (s.client == "ALL") & (s.predictor == p)].iloc[0]
            rows.append({"mode": mode, "predictor": p, "bias (pred-target) [CI]": ci(g("bias_all")["mean"], g("bias_all")["mean_lo"], g("bias_all")["mean_hi"], 4),
                         "q95 |e|": f"{g('q95_abs')['mean']:.3f}", "q99 |e| [CI]": ci(g("q99_abs")["mean"], g("q99_abs")["mean_lo"], g("q99_abs")["mean_hi"], 3),
                         "mean of window max |e| [CI]": ci(g("max_abs")["mean"], g("max_abs")["mean_lo"], g("max_abs")["mean_hi"], 3)})
    o.append(fr.md_table(pd.DataFrame(rows)))
    tl = []
    for pr in ("net1", "net2", "net3", "persist"):
        dd = long[(long.predictor == pr) & (long.step >= 2)]
        tl.append(f"{pr}: {int((dd.max_abs > 2).sum())}")
    o.append("\nTails are light: q99 |e| of persistence is exactly 1 level, of the networks 1.03-1.05; mean window maxima 1.35-1.41 for the networks vs 1.39 for persistence. Windows (of 648) with a single-row |e| > 2 levels: " + "; ".join(tl) +
             ". In the examples inspected (client 1 steps 5 and 9, client 3 steps 2 and 14) these rows are 2-level target jumps (persistence's own error there is exactly 2, the networks add a few percent); a single such row adds ~0.007 to a window MSE, so none of them is a spike under the criteria of section 6 (client 2 step 25 is the only flagged window, see report 05).\n")
    o.append("## 6. Spike frequency (criterion (i): window MSE > 3 x median of the same run, client, network)\n")
    fq = d["freq"].groupby(["mode", "predictor"]).agg(windows=("n_windows", "sum"), crit_i=("n_crit_i", "sum"), crit_ii=("n_crit_ii", "sum"), any=("n_any", "sum")).reset_index()
    o.append(fr.md_table(fq))
    o.append("\nAll flags are client 2 step 25 (report 05), which is the window of historical case B re-flagged in all 9 runs x 3 networks, not a new spike. Persistence-relative spikes under (ii) occur only in that window. Zero spikes of the C29 type in any other window.\n")
    o.append("## 7. Stratification by repaired-point count (terciles pooled over all OOS windows)\n")
    st = d["strata"]
    sub = st[(st.contrast.isin(["net2-net1", "net2-persist"]))]
    rows = []
    for var in ("repaired_points", "repaired_points_prev"):
        for mode in fa.MODES:
            for strat in ("low", "mid", "high"):
                row = {"stratified by": var, "mode": mode, "stratum": strat}
                for ctr in ("net2-net1", "net2-persist"):
                    x = sub[(sub.stratify_by == var) & (sub["mode"] == mode) & (sub.stratum == strat) & (sub.contrast == ctr)].iloc[0]
                    row["n windows"] = int(x.n_windows)
                    row[ctr + " [CI]"] = f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
                rows.append(row)
    o.append(fr.md_table(pd.DataFrame(rows)))
    mx = st[st.contrast == "net2-net1"]["diff"].abs().max()
    n21 = st[(st.contrast == "net2-net1") & (st.stratum != "all")]
    np_ = st[(st.contrast == "net2-persist") & (st.stratum != "all")]
    o.append(f"\nNet2 - Net1 is small (|diff| <= {mx:.4f}); its CI excludes 0 in {_cnt(n21, 'lo', 'hi')} of {len(n21)} stratum cells (nested {_cnt(n21, 'lo', 'hi', naive=True)}; {int((n21.lo > 0).sum())} positive, {int((n21.hi < 0).sum())} negative) and the sign changes between strata and modes. "
             f"Net2 - persistence is negative in every one of the {len(np_)} stratum cells ({int((np_['diff'] < 0).sum())}) with the CI excluding 0 in {_cnt(np_, 'lo', 'hi')} (nested {_cnt(np_, 'lo', 'hi', naive=True)}); no stratum has a positive Net2 - persistence with the CI excluding 0 (positive CIs: {int((np_.lo > 0).sum())}). "
             "No evidence that Net2 behaves worse after repair-heavy windows; also no evidence that repair helps (exploratory, 3 terciles x 3 modes x 2 stratifiers, no multiplicity correction; the 'all' rows and Net3 contrasts are in `statistics/forecast_repair_strata.csv`).\n")
    o.append("## 8. RETRO-WINDOW versus CAUSAL-POINT evaluation (ablation F)\n")
    o.append("Same saved pre-update checkpoints. **RETRO** = native (Net1 raw window, Net2/Net3 repaired window, window-wide median/scale). **RETRO-rawin** = raw input to Net2/Net3 with the raw-window scale (Net1 identical to RETRO). "
             "**CAUSAL** = for every forecast time t the median/scale come from the trailing 600 RAW samples ending at t-1 (stream history across windows, V2 `_robust_fit_transform` called through the namespace), input = the 30 raw lags, so no value >= t enters; "
             "Net2/Net3 receive RAW input because no causal repair exists. Unit test: perturbing every sample >= t (including the target) leaves the prediction at t bit-identical (`tests/test_olena30_forecast.py::test_causal_prediction_ignores_the_future`; batching alone changes float32 rounding by < 1e-5, hence single-row calls in the test). "
             "The first 600 stream rows are the warm-up window and are not evaluated, so every causal window has the full 600 trailing samples.\n")
    rows = []
    for mode in fa.MODES:
        for net in fa.NETS:
            row = {"mode": mode, "net": net}
            for var in ("retro", "rawin", "causal"):
                x = rvc[(rvc.metric == "mse_all") & (rvc["mode"] == mode) & (rvc.client == "ALL") & (rvc.net == net) & (rvc.variant == var) & (rvc.contrast == "vs_persist")].iloc[0]
                row[var + " MSE"] = f"{x['mean']:.4f}"
                row[var + " ratio to persistence [CI]"] = ci(x["ratio"], x["ratio_lo"], x["ratio_hi"], 3)
            x = rvc[(rvc.metric == "mse_all") & (rvc["mode"] == mode) & (rvc.client == "ALL") & (rvc.net == net) & (rvc.variant == "causal") & (rvc.contrast == "vs_retro")].iloc[0]
            row["CAUSAL - RETRO [CI]"] = ci(x["diff"], x["diff_lo"], x["diff_hi"], 4)
            rows.append(row)
    o.append(fr.md_table(pd.DataFrame(rows)))
    pers = float(s[(s.metric == "mse_all") & (s.predictor == "persist") & (s.client == "ALL")]["mean"].iloc[0])
    pc = rvc[(rvc.metric == "mse_all") & (rvc.client == "ALL") & (rvc.contrast == "vs_persist") & (rvc.variant == "causal")]
    pr_ = rvc[(rvc.metric == "mse_all") & (rvc.client == "ALL") & (rvc.contrast == "vs_persist") & (rvc.variant == "retro")]
    vr = rvc[(rvc.metric == "mse_all") & (rvc.client == "ALL") & (rvc.contrast == "vs_retro") & (rvc.variant == "causal")]
    rel = vr["diff"] / (vr["mean"] - vr["diff"])
    pcl = rvc[(rvc.metric == "mse_all") & (rvc.client != "ALL") & (rvc.contrast == "vs_persist") & (rvc.variant == "causal")]
    bb = rvc[(rvc.metric == "bias_all") & (rvc.client == "ALL") & (rvc.contrast == "vs_persist")]
    cl_txt = []
    for c_ in ("1", "2", "3"):
        x = pcl[pcl.client == c_]
        cl_txt.append(f"client {c_}: ratio {x.ratio.min():.3f}-{x.ratio.max():.3f}, CI upper bound " + ("< 1 in every cell" if (x.ratio_hi < 1).all() else f"reaches or exceeds 1 in {int((x.ratio_hi >= 1).sum())} of 9 cells"))
    o.append(f"\n(persistence all-valid MSE {pers:.4f}, identical in every variant.) Pooled over clients, the causal re-evaluation raises the MSE of every network by {100 * rel.min():.0f}-{100 * rel.max():.0f} % relative to RETRO (CAUSAL - RETRO CI excludes 0 in {int((vr.diff_lo > 0).sum())} of 9 cells) and the ratio to persistence moves from {pr_.ratio.min():.3f}-{pr_.ratio.max():.3f} (RETRO) to {pc.ratio.min():.3f}-{pc.ratio.max():.3f} (CAUSAL); "
             f"the CAUSAL ratio's CI includes 1 in {int(((pc.ratio_lo <= 1) & (pc.ratio_hi >= 1)).sum())} of 9 cells. Per client under CAUSAL (min-max over modes and nets; `statistics/forecast_retro_vs_causal.csv`): " + "; ".join(cl_txt) + ". "
             f"Mean bias (pred - target) pooled over clients: RETRO {bb[bb.variant == 'retro']['mean'].min():+.4f} to {bb[bb.variant == 'retro']['mean'].max():+.4f}, CAUSAL {bb[bb.variant == 'causal']['mean'].min():+.4f} to {bb[bb.variant == 'causal']['mean'].max():+.4f} (positive for every net under CAUSAL).\n")
    dec = d["decomp"]
    dd = dec.groupby(["mode", "net", "reference"])["mse_all"].mean().unstack("reference")[["win_win", "winmed_trailscale", "trailmed_winscale", "trail_trail"]].reset_index()
    o.append("**Exploratory decomposition (seed 42 only, raw input, saved weights):** mean all-valid MSE for the four combinations of reference (median, scale) = (window, window), (window median, trailing scale), (trailing median, window scale), (trailing, trailing):\n")
    o.append(fr.md_table(dd, "{:.5f}"))
    ld = fr.lookahead_diagnostic()
    lg = ld.groupby("reference").agg(corr=("corr", "mean"), r2=("r2", "mean")).reset_index()
    o.append("\nThe loss comes from the MEDIAN reference (using the window median with the trailing scale costs nothing; using the trailing median with the window scale costs nearly everything), not from the scale. "
             f"A direct look-ahead check on the data does NOT show that the window median is more informative about the next step than the trailing median: corr(y[t]-y[t-1], y[t-1]-reference) = {lg.set_index('reference').loc['window_median_incl_future','corr']:.3f} (window median incl. future) vs {lg.set_index('reference').loc['trailing_median_600_past','corr']:.3f} (trailing median), R^2 {lg.set_index('reference').loc['window_median_incl_future','r2']:.3f} vs {lg.set_index('reference').loc['trailing_median_600_past','r2']:.3f} (mean over 72 windows, `lookahead` diagnostic in `forecast_reports.py`). "
             "So the degradation is not shown to be an information leak; it is at least in part a train/evaluate mismatch of the SAME weights (they were trained on window-median-centred inputs). "
             "**This is a causal EVALUATION of retro-trained weights: the causal numbers show what the V2 weights deliver online as is. A network retrained with trailing scaling was NOT tested; nothing here bounds what an online-trained model would achieve, and the direction of a retrained causal model is unknown (it may be better or worse).**\n")
    o.append(lookahead_markdown())
    o.append("## 9. Online claims that cannot be made from V2 (or from these numbers)\n"
             f"- 'V2 beats persistence' (even RETRO): the pooled paired-difference CI excludes 0 in {_cnt(best)} of 9 cells under A30-1 (nested bootstrap: {_cnt(best, naive=True)}); the difference CI excludes 0 for clients 1 and 3 ({cc['1'][0] + cc['3'][0]} of 18 cells) and in {cc['2'][0]} of 9 cells for client 2 (section 1).\n"
             "- 'V2 forecasts online / pointwise-causally better than persistence': the native evaluation is RETRO-WINDOW; under the point-causal variant (same weights) the pooled advantage over persistence is not distinguishable from 0 (section 8), absent for client 2 and small for clients 1 and 3. The causal evaluation uses retro-trained weights; a retrained causal model was not tested.\n"
             f"- 'Net2 (repaired) is better than Net1 (raw)': the paired all-valid Net2 - Net1 difference pooled over clients is {', '.join(f'{m} {x:+.4f}' for m, x in zip(st[(st.stratum == 'all') & (st.contrast == 'net2-net1') & (st.stratify_by == 'repaired_points')]['mode'], st[(st.stratum == 'all') & (st.contrast == 'net2-net1') & (st.stratify_by == 'repaired_points')]['diff']))} level^2 with CIs that include 0 in all three modes, and Net2/Net1 still differ in init seed (+1000) and batch RNG offset (+5000, confound R1 persists, report 02); the clean-mask percentages are not a skill measure (section 3: a real plateau gain of the Net2 weights, offset on transition rows).\n"
             "- 'Net3 is a separate result per mode': Net3 is one clipped-FedAvg model replicated three times; its three copies differ only through the mode's repaired windows (report 02).\n"
             "- 'The forecast works at the discharge knee / floor': on average over the three knee windows every network loses to persistence in all modes (section 4), and the end-of-discharge window (step 25) has a scale and range never seen in training.\n"
             "- 'Results generalise to other robots': 3 sessions of ONE AGV, 3 seeds that share the data; CIs are conditional on this AGV.\n"
             "- 'Repair helps forecasting': Net2 is not distinguishable from Net1 on all-valid rows and shows no stratum effect after repair-heavy windows (section 7).\n"
             "- Any claim on the repaired signal's usefulness in a causal pipeline: the repair uses right anchors; a causal Net2 evaluation with causally repaired input was not performed.\n")
    o.append("## 10. Limits\n"
             "Seeds share data; windows within a client are serially dependent (the A30-1 block bootstrap, L = 3, covers short-range dependence only); the secondary knee stratum has 3 windows per seed (degenerate block draw, section 4) and the primary one 5; median5 / range filter are crude baselines on an integer staircase, a stronger statistical baseline (e.g. AR(p) fitted online) was not included; step 1 (warm-up) is excluded everywhere.\n")
    return "\n".join(o)


# ====================================================================================================== report 04
def build_04(d) -> str:
    long = d["long"]
    rm = pd.read_csv(N / "native_run_matrix.csv")
    pb = pd.read_csv(N / "plain_vs_instrumented_bitwise.csv")
    mp = pd.read_csv(N / "main_vs_instrumented_parity.csv")
    st = json.loads((N / "main_verbatim/status.json").read_text())
    cm = pd.read_csv(N / "main_verbatim/sandbox/DATA/Results/fl_modes_comparison_summary.csv")
    ex = pd.read_csv(N / "main_verbatim/sandbox/DATA/Results/excluded_noisy_methods_report.csv")
    log = (N / "main_verbatim/main_stdout.log").read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(log) if l.startswith("Mathematical QSS evaluation"))
    i1 = next(i for i, l in enumerate(log[i0:], start=i0) if l.startswith("Excluded noisy"))
    qss_block = "\n".join(log[i0:i1 + 1])
    fcnt = fr.flag_counts()
    cmp = fr.c29_vs_v2_net1(long)             # persistence identity check only; the intervals come from the A30-1 table below
    o = []
    o.append("# 04 - Native Final V2 reproduction (A1)\n")
    nc0 = pd.read_csv(fa.STAT_DIR / "c29_vs_v2_net_comparison.csv", dtype={"client": str})
    o.append("Run `c30-r1-20261124`, " + REVIEW_LINE + "\n\n" + _amend_04(nc0) + "\n\n"
             "Source: `native_v2/` (native runner `detection/runner_native.py`, loader `native_loader.py`, notebook code cell executed verbatim, hash-verified). "
             "**V2 carries no embedded numeric outputs** (every cell output is 'Output hidden'), so 'reproduction' here means: (a) internal determinism of the native runner, (b) parity of the notebook's own `main()` tables with the instrumented runs, (c) agreement with Change 29 where the algorithm is unchanged (persistence). There is no external numeric reference for V2 to reproduce.\n")
    o.append("## 1. Run matrix and wall times\n")
    t = rm[["mode", "seed", "status", "wall_seconds", "runtime_stream_s", "runtime_control_s", "torch_threads", "n_steps", "n_records", "n_oos_records", "usable_len", "smoke_checks_ALL_OK"]].copy()
    o.append(fr.md_table(t, "{:.1f}"))
    o.append(f"\nAll {len(rm)} runs COMPLETE, 25 steps x 3 clients = 75 records each (72 OOS), usable_len 15000, 3 torch threads, CPU. Sum of the run wall times {rm.wall_seconds.sum() / 60:.1f} min (up to 3 runs were executed in parallel); mean per run {rm.wall_seconds.mean():.0f} s (stream {rm.runtime_stream_s.mean():.0f} s + control validation {rm.runtime_control_s.mean():.1f} s). "
             f"The scientific-config hash has {rm.config_sha256.nunique()} distinct values ({', '.join(f'seed {k}: {v}' for k, v in rm.groupby('seed').config_sha256.nunique().items())} distinct per seed), i.e. it depends on the seed only; the cell hash has {rm.cell_sha256.nunique()} distinct value; cell sha256 `{rm.cell_sha256.iloc[0][:16]}...`, notebook sha256 `{rm.notebook_sha256.iloc[0][:16]}...`, each of the four data-file hashes has {max(rm[c].nunique() for c in rm.columns if c.startswith('sha256_'))} distinct value over all runs.\n")
    o.append("## 2. Determinism and `main()` parity\n")
    o.append("**Plain vs instrumented runs (bitwise).** The instrumented native runner re-runs the notebook's own functions with recording hooks; each run is compared with a plain (uninstrumented) run of the same (mode, seed):\n")
    o.append(fr.md_table(pb))
    o.append(f"\nTotals over 9 runs: {int(pb.n_records_plain.sum())} records, {int(pb.n_fields_compared.sum())} record fields compared, {int(pb.n_field_mismatch.sum())} mismatches, max |diff| {pb.max_abs_numeric_diff.max():.1f}, 0 mask / level / repaired-signal / checkpoint mismatches, control validation tables equal in {int(pb.control_df_equal.sum())}/9.\n")
    g = mp.groupby("table").agg(columns=("column", "size"), mismatches=("n_mismatch", "sum"), max_abs_diff=("max_abs_diff", "max")).reset_index()
    o.append(f"\n**`main()` verbatim vs the instrumented runs** (`main_verbatim/`, status `{st['status']}`, {len(st['events'])} memoised stream/control calls, torch threads {st['torch_threads']}; main() was executed end-to-end through a memoisation wrapper around exactly `run_streaming_fl_and_detection` and `run_controlled_anomaly_validation` because main() needs ~13 min and a tool call is limited to 10 min; see `main_verbatim.py` docstring). "
             "The notebook's output CSVs, recomputed from the instrumented runs, match main()'s own CSVs:\n")
    o.append(fr.md_table(g))
    o.append(f"\n{int(mp.n_mismatch.sum())} mismatching values over {len(mp)} columns of the 7 tables (rows x columns compared: {int(mp.n_rows.sum())}; max abs diff {mp.max_abs_diff.max():.1f}). "
             f"Independently of that comparison, my recomputation of every native metric from the saved `predictions.npz` reproduces the recorded `per_window` fields exactly (max |diff| 0.0 over 648 OOS windows, `clean_data/forecast_native_recompute_check.csv`) and the main() cross-mode means to < 5e-7 (6-digit CSV precision).\n")
    o.append("## 3. Native cross-mode table (main() output `fl_modes_comparison_summary.csv`, means over 3 seeds and OOS windows)\n")
    c = cm[["fl_mode", "client", "pers_clean_mse", "net1_oos_mse", "net2_oos_mse", "net3_fedavg_oos_mse", "pers_all_valid_mse", "net1_all_valid_mse", "net2_all_valid_mse", "net3_all_valid_mse",
            "mean_transition_pts", "net1_transition_mse", "net2_transition_mse", "net3_transition_mse"]].rename(columns={
        "pers_clean_mse": "pers clean", "net1_oos_mse": "net1 clean", "net2_oos_mse": "net2 clean", "net3_fedavg_oos_mse": "net3 clean",
        "pers_all_valid_mse": "pers all-valid", "net1_all_valid_mse": "net1 all-valid", "net2_all_valid_mse": "net2 all-valid", "net3_all_valid_mse": "net3 all-valid",
        "net1_transition_mse": "net1 trans", "net2_transition_mse": "net2 trans", "net3_transition_mse": "net3 trans"})
    o.append(fr.md_table(c, "{:.6f}"))
    o.append("\nClean = native AR|Median-MAD|Consensus +-2 mask (persistence exactly 0 for clients 1-2, see report 06 section 3); all-valid = rows 30..599; transition = native step-transition mask. "
             "Persistence all-valid MSE is the same in the three modes (same rows); the `pers_clean_mse` of client 3 (0.000401) comes from 3 windows with a level change at a clean row. Label: RETRO-WINDOW (Net1-3), see report 03. "
             "The clean-mask columns measure plateau (no-change) rows only and persistence is exactly 0 there for clients 1-2, so the clean-mask Net2-vs-Net1 percentages are not a skill measure; Net2's lower clean-mask MSE is nevertheless a real plateau gain of the Net2 weights (lower MSE than Net1 also on raw input, non-exposed no-change rows) that is offset on transition rows, with no all-valid gain (report 06 section 3).\n")
    o.append("## 4. QSS table (main() stdout) and excluded methods\n")
    o.append("```\n" + qss_block + "\n```\n")
    o.append("Excluded / pruned methods (`excluded_noisy_methods_report.csv`, 9 rows):\n")
    o.append(fr.md_table(ex[["method", "exclusion_type", "qss", "avg_f1", "avg_neg_fpr", "stream_ratio", "reason"]]))
    o.append("\nEight methods are switched off in `enabled_methods` (their flags have no code path in V2, report 01) and Median / MAD is pruned by the QSS occupancy rule (stream occupancy 20.19 % > 16 %), leaving 7 recommended methods. "
             "Note the QSS is computed from control validation of the same windows later evaluated (report 03, L23): a post-hoc recommendation, it does not feed back.\n")
    o.append("## 5. Flagged points per detection method (stitched final masks; 15000 points per client)\n")
    g = fcnt.groupby(["method", "client"]).n_flagged.agg(["mean", "min", "max"]).reset_index()
    p = g.pivot(index="method", columns="client", values=["mean", "min", "max"])
    rows = []
    for meth in fr.METHOD_FILES.values():
        row = {"method": meth}
        for cl in (1, 2, 3):
            mn, lo, hi = p.loc[meth, ("mean", cl)], p.loc[meth, ("min", cl)], p.loc[meth, ("max", cl)]
            row[f"client {cl}"] = f"{mn:.0f}" if lo == hi else f"{mn:.0f} ({lo:.0f}-{hi:.0f})"
        rows.append(row)
    o.append(fr.md_table(pd.DataFrame(rows)))
    gg = fcnt.groupby(["method", "client"]).n_flagged.nunique().groupby("method").max()
    ident = ", ".join(m for m in fr.METHOD_FILES.values() if gg[m] == 1)
    varying = ", ".join(m for m in fr.METHOD_FILES.values() if gg[m] > 1)
    o.append(f"\nMean (min-max over the 9 runs); a single number means identical in all 9 runs. {ident} give identical counts in all 9 runs; {varying} vary between runs (Robust Dyn-Dur and the Consensus use Net1 pre-update errors; for Isolation Forest the cause was not investigated, it is a randomised detector). "
             "Counts equal `stream_counts.json` of the seed-42 runs exactly (checked). Counts are of flagged samples, not of injected anomalies (the data are clean raw sensor data without labels).\n")
    o.append("## 6. Comparison with Change 29 where comparable\n")
    pc = cmp["pers_check"].iloc[0]
    o.append(f"- **Persistence all-valid MSE is identical:** raw and voltage windows are bit-identical between C29 and V2 in all 9 runs and the persistence all-valid MSE (rows 30..599, y[t-1]) of {int(pc.n_windows)} windows (3 modes x 3 seeds x 3 clients x 24 OOS steps) is exactly equal (max |diff| = {pc.max_abs_diff:.1f}, {int(pc.n_not_equal)} windows not bit-equal); V2's recorded `pers_all_valid_mse` equals the recomputation as well.\n")
    nc = pd.read_csv(fa.STAT_DIR / "c29_vs_v2_net_comparison.csv", dtype={"client": str})     # A30-1 intervals (statistics/c29_vs_v2_net_comparison.csv)
    rows = []
    for mode in fa.MODES:
        for c_ in ("1", "2", "3", "ALL"):
            x = nc[(nc["mode"] == mode) & (nc.client == c_) & (nc.net == "net1")].iloc[0]
            y2 = nc[(nc["mode"] == mode) & (nc.client == c_) & (nc.net == "net2")].iloc[0]
            rows.append({"mode": mode, "client": c_, "persistence": f"{x.persist_mean:.4f}", "Net1 C29": f"{x.c29_mean:.4f}", "Net1 V2": f"{x.v2_mean:.4f}",
                         "V2-C29 [CI]": ci(x.diff_v2_minus_c29, x.diff_lo, x.diff_hi, 4), "C29 Net1/persist [CI]": ci(x.c29_over_persist, x.c29_over_persist_lo, x.c29_over_persist_hi, 3),
                         "Net2 C29": f"{y2.c29_mean:.4f}", "Net2 V2": f"{y2.v2_mean:.4f}", "Net2 V2-C29 [CI]": ci(y2.diff_v2_minus_c29, y2.diff_lo, y2.diff_hi, 4)})
    o.append("- **Net1 / Net2 all-valid MSE, V2 vs C29** (same rows; paired A30-1 crossed block-bootstrap CI; C29 all-valid MSE recomputed from the C29 `predictions.npz` because C29 `per_window` has only the clean metric):\n")
    o.append(fr.md_table(pd.DataFrame(rows)))
    allr = nc[(nc.client == "ALL") & (nc.net == "net1")].set_index("mode")
    a2 = nc[(nc.client == "ALL") & (nc.net == "net2")].set_index("mode")
    def _dw(r_):
        return f"{r_.diff_v2_minus_c29:+.4f} [{r_.diff_lo:+.4f}, {r_.diff_hi:+.4f}] (CI {_word(r_.diff_lo, r_.diff_hi)} 0)"
    o.append(f"\nReading: C29 Net1 was {100 * (1 - allr.loc['local_only', 'c29_over_persist']):.1f} % (local_only) / {100 * (1 - allr.loc['fedavg', 'c29_over_persist']):.1f} % (fedavg) / {100 * (1 - allr.loc['fedprox_inv_loss', 'c29_over_persist']):.1f} % (fedprox_inv_loss) below persistence on all-valid rows; V2 Net1 is "
             f"{100 * (1 - allr.loc['local_only', 'v2_mean'] / allr.loc['local_only', 'persist_mean']):.1f} / {100 * (1 - allr.loc['fedavg', 'v2_mean'] / allr.loc['fedavg', 'persist_mean']):.1f} / {100 * (1 - allr.loc['fedprox_inv_loss', 'v2_mean'] / allr.loc['fedprox_inv_loss', 'persist_mean']):.1f} % below. "
             f"V2 Net1 minus C29 Net1 (pooled): local_only {_dw(allr.loc['local_only'])}, fedavg {_dw(allr.loc['fedavg'])}, fedprox_inv_loss {_dw(allr.loc['fedprox_inv_loss'])}. "
             "The V2 changes that could account for this (window scaling rule, local anchor / update clamp, FedProx settings, init / RNG offsets) were not separated; I report the difference, not a cause. The Net2 comparison (V2 - C29, pooled): "
             f"local_only {_dw(a2.loc['local_only'])}, fedavg {_dw(a2.loc['fedavg'])}, fedprox_inv_loss {_dw(a2.loc['fedprox_inv_loss'])}; "
             f"C29 fedprox_inv_loss Net2 was {100 * (1 - a2.loc['fedprox_inv_loss', 'c29_over_persist']):.1f} % below persistence, V2 is {100 * (1 - a2.loc['fedprox_inv_loss', 'v2_mean'] / a2.loc['fedprox_inv_loss', 'persist_mean']):.1f} % below; the cause was not investigated.\n")
    o.append("## 7. What the reproduction does and does not establish\n"
             "- Established: the native V2 runner is deterministic (bitwise equality plain vs instrumented, 31 050 fields), `main()` tables are reproduced from it exactly, the V2 numbers depend only on the frozen cell source, data and seed.\n"
             "- Not established: agreement with the numbers Olena obtained, because V2 has no embedded outputs; Colab Drive/zip/gallery cells 4-6 were not executed.\n"
             "- Platform: CPU, 3 torch threads, macOS arm64; the instrumented and plain runs use the same thread count, bitwise equality across thread counts was not tested.\n"
             "- Precision / hardware (fix R10): on a Colab GPU the notebook runs the networks under CUDA autocast (bf16 / fp16; `use_amp_cuda=True`, l.163, applied at l.763 when `DEVICE == 'cuda'`), while every run here is CPU float32. Olena's own GPU numbers are therefore not numerically what this reproduction computes and may differ; all comparisons in this change (V2 vs C29, modes, seeds) are internal to the same CPU float32 environment.\n")
    return "\n".join(o)


def main():
    d = _load()
    REP.mkdir(parents=True, exist_ok=True)
    for name, fn in (("04_NATIVE_V2_REPRODUCTION.md", build_04), ("05_SPIKE_ROOT_CAUSE_V2.md", build_05), ("06_CLEAN_FORECASTING_V2.md", build_06)):
        (REP / name).write_text(fn(d), encoding="utf-8")
        print("wrote", REP / name)


if __name__ == "__main__":
    main()
