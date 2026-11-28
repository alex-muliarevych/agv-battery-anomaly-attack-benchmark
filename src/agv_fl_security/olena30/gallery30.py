"""Change 30 / C4: figure gallery (static, self-contained), figure index and link checker.

Scans ALL figures under ``C30/figures/**`` (the 12 paper figures F01-F12 of ``paper_figs`` and the figures made by the
phases), and writes

* ``C30/gallery/index.html``      one self-contained static page (inline CSS + JS, no CDN, relative links; works from file://)
* ``C30/gallery/manifest.json``   the same entries plus facet counts
* ``C30/gallery/thumbs/*.png``    thumbnails (PIL)
* ``C30/figure_index.json``       every image -> svg, data CSV(s), source artifact table(s), generating module/function,
                                  config/protocol reference, report section(s) that cite it
* ``--check``                     link checker (images, svg, data, sources, protocol/report references, gallery hrefs)

Metadata of the phase figures is the table ``WORKER_FIGS`` below (written from the generating modules).  Figures found under
``figures/**`` that are in neither table get a minimal automatic entry (``metadata: auto``) so nothing is silently dropped.

Run:  PYTHONPATH=src python -m agv_fl_security.olena30.gallery30 [--build] [--check] [--index-md]
"""
from __future__ import annotations

import argparse
import glob
import html
import itertools
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
C30 = REPO / "research_artifacts" / "olena-new-benchmark" / "change30-final-v2"
SRC_PKG = REPO / "src" / "agv_fl_security"
FIGS = C30 / "figures"
GALLERY = C30 / "gallery"
THUMBS = GALLERY / "thumbs"
REGISTRY = C30 / "figure_data" / "paper" / "_registry.json"
SECTIONS = ["paper", "forecasting", "detection", "repair", "fl", "our_methods", "confirm"]

FAMS = ["spike_a3", "spike_a8", "dropout_0", "stuck_60", "stuck_300", "missing_30", "missing_120", "noise_sd1", "noise_sd2", "step_p5",
        "offset_p2", "drift_p4", "osc_a2p20", "replay_l2w"]
FL_FAMS = ["spike_a8", "dropout_0", "noise_sd2", "stuck_300", "drift_p4"]
TV_SCEN = ["S1_spike1500", "S2_offset300", "S3_drift400", "S4_bump400", "S5_osc30_a300", "S6_osc30_a500", "S7_osc30_a500c", "S8_osc30_i500",
           "S9_osc30_vis", "SH2_dropout_heavy", "SH3_stuck_heavy", "H1_dropout0_5s", "H2_stuck_10s", "ADA_A", "ADA_B", "ADA_C", "ADA_D", "ADA_E"]
MODES3 = ["local_only", "fedavg", "fedprox_inv_loss"]
G3_ATTACKS = ["signflip", "scaling", "inradius_bias"]
V2 = ["Quantile", "Consensus", "Median/MAD", "AR", "NMS", "Robust Dyn-Dur", "Trend-Deriv-Var", "Isolation Forest"]

CANON = {"quant": "Quantile", "quantile": "Quantile", "quantile thresholding": "Quantile", "cons": "Consensus", "consensus": "Consensus",
         "local-vol corridor consensus": "Consensus", "consensus on v": "Consensus", "median / mad": "Median/MAD", "median/mad": "Median/MAD",
         "trend-deriv-var": "Trend-Deriv-Var", "adaptive trend-deriv-var": "Trend-Deriv-Var", "h5t": "H5T", "lvc": "LVC", "lvc on v": "LVC",
         "lvc-recon (exploratory)": "LVC-recon (exploratory)", "native": "native repair", "native repair": "native repair", "persistence": "persistence",
         "median5": "median5", "olena v2 on v": "Consensus", "rcx8": "RCX8", "vg8": "VG8", "atx48": "ATX48", "oracle cap": "oracle mask", "oracle no cap": "oracle mask",
         "olena v2 on v": "Olena V2 on V"}


def canon_method(m: str) -> str:
    return CANON.get(m.strip().lower(), m.strip())


def _r(p: Path) -> str:
    return str(Path(p).relative_to(C30)).replace("\\", "/")


def W(section: str, stem: str, title: str, message: str, *, data: Sequence[str], sources: Sequence[str], function: str, protocol: str, report: str,
      threat: str, split: str, causality: str, methods: Sequence[str] = (), families: Sequence[str] = (), clients: Sequence[str] = ("1", "2", "3"),
      modes: Sequence[str] = ()) -> Dict[str, Any]:
    return dict(section=section, stem=stem, title=title, message=message, data=list(data), sources=list(sources), function=function,
                protocol=protocol, report=report, threat=threat, split=split, causality=causality, methods=list(methods), families=list(families),
                clients=list(clients), modes=list(modes))


FD = "figure_data/"
WORKER_FIGS: List[Dict[str, Any]] = [
    W("forecasting", "fig_a_forecast_mse_all_valid", "All-valid MSE of Net1/Net2/Net3, persistence, median5 (per client and mode)",
      "No network beats persistence on all valid rows after A30-1; median5 is much worse.", data=[FD + "forecasting/fig_a_forecast_mse_all_valid.csv"],
      sources=["statistics/forecast_summary_vs_persistence.csv"], function="olena30/forecast_figs.py::fig_a", protocol="protocols/stats_amendment_A30-1.md",
      report="reports/06_CLEAN_FORECASTING_V2.md", threat="none (natural)", split="natural", causality="RETRO-WINDOW (networks); CAUSAL-POINT (baselines)",
      methods=["Net1", "Net2", "Net3", "persistence", "median5"], clients=["1", "2", "3", "ALL"], modes=MODES3),
    W("forecasting", "fig_b_historical_spike_cases_c29_vs_v2", "Historical spike cases: scale, loss and MSE, C29 vs V2",
      "V2 removes the C29 repaired-window scale collapse in 4/5 historical cases.", data=[FD + "forecasting/fig_b_historical_cases_scale_loss_mse.csv"],
      sources=["forecasting/historical_cases_history.csv", "forecasting/historical_cases_classification.csv"], function="olena30/forecast_figs.py::fig_b",
      protocol="forecasting/spike_predeclare.md", report="reports/05_SPIKE_ROOT_CAUSE_V2.md", threat="none (natural)", split="natural",
      causality="RETRO-WINDOW", methods=["Net2", "persistence"], clients=["2", "3"], modes=["local_only"]),
    W("forecasting", "fig_c_window_traces_knee_spike", "Window traces around the client-2 knee spike (fedavg, seed 1042)",
      "The only new-spike candidate is the natural knee window (step 25).", data=[FD + "forecasting/fig_c_trace_fedavg_s1042_c2_step24_rows30-600.csv",
                                                                                   FD + "forecasting/fig_c_trace_fedavg_s1042_c2_step25_rows30-600.csv",
                                                                                   FD + "forecasting/fig_c_trace_fedavg_s1042_c2_step25_rows480-600.csv"],
      sources=["native_v2/runs/fedavg/seed1042/predictions.npz", "forecasting/spikes_v2.csv"], function="olena30/forecast_figs.py::fig_c",
      protocol="forecasting/spike_predeclare.md", report="reports/05_SPIKE_ROOT_CAUSE_V2.md", threat="none (natural)", split="natural",
      causality="RETRO-WINDOW", methods=["Net1", "Net2", "Net3", "persistence"], clients=["2"], modes=["fedavg"]),
    W("detection", "heatmap_method_by_family_dev", "DEV heatmap: V2 detectors x family (lift, F1, ...)", "DEV selection set: Quantile strongest on spikes/dropout.",
      data=[FD + "detection/heatmap_method_by_family_dev.csv"], sources=["detection/dev_detection.csv"], function="olena30/detect_bench.py::fig_heatmaps('dev')",
      protocol="protocols/protocol-c30.md", report="reports/07_DETECTOR_COMPARISON_V2.md", threat="G1 + G2", split="DEV", causality="RETRO-WINDOW",
      methods=V2, families=FAMS, clients=["1", "3"]),
    W("detection", "heatmap_method_by_family_test", "TEST heatmap: V2 detectors x family", "Quantile effective for spikes/dropout/noise; nothing effective for step/offset/drift/replay/stuck/missing.",
      data=[FD + "detection/heatmap_method_by_family_test.csv"], sources=["detection/test_detection.csv"], function="olena30/detect_bench.py::fig_heatmaps('test')",
      protocol="protocols/protocol-c30.md", report="reports/07_DETECTOR_COMPARISON_V2.md", threat="G1 + G2", split="TEST", causality="RETRO-WINDOW",
      methods=V2, families=FAMS, clients=["1", "3"]),
    W("detection", "fpr_vs_event_lift_test", "TEST: false-positive rate vs event-recall lift per family and method", "High lift is not free for the dense detectors.",
      data=[FD + "detection/fpr_vs_event_lift_test.csv"], sources=["detection/test_detection.csv"], function="olena30/detect_bench.py::fig_fpr_lift('event_lift')",
      protocol="protocols/protocol-c30.md", report="reports/07_DETECTOR_COMPARISON_V2.md", threat="G1 + G2", split="TEST", causality="RETRO-WINDOW",
      methods=V2, families=FAMS, clients=["1", "3"]),
    W("detection", "fpr_vs_point_recall_lift_test", "TEST: false-positive rate vs point-recall lift", "Point-recall lift of the V2 detectors is small outside the abrupt families.",
      data=[FD + "detection/fpr_vs_point_recall_lift_test.csv"], sources=["detection/test_detection.csv"], function="olena30/detect_bench.py::fig_fpr_lift('point_recall_lift')",
      protocol="protocols/protocol-c30.md", report="reports/07_DETECTOR_COMPARISON_V2.md", threat="G1 + G2", split="TEST", causality="RETRO-WINDOW",
      methods=V2, families=FAMS, clients=["1", "3"]),
    W("detection", "natural_staircase_and_knee", "Natural staircase, flags on clean data and the client-2 knee", "Quantile and Consensus flag the knee; every flag on clean data is a false alarm.",
      data=[FD + "detection/natural_staircase_and_knee.csv"], sources=["detection/clean_replay/clean_replay.npz", "detection/natural_fp_v2.csv", "detection/knee_control_v2.csv"],
      function="olena30/detect_bench.py::fig_natural", protocol="protocols/protocol-c30.md (natural control)", report="reports/07_DETECTOR_COMPARISON_V2.md",
      threat="none (natural)", split="natural", causality="RETRO-WINDOW", methods=["Quantile", "Consensus"], clients=["1", "2", "3"]),
    W("repair", "repair_rmse_by_family_test", "TEST: repair RMSE on corrupted rows per family and false repair of untouched rows", "Native V2 repair no longer rewrites unflagged rows; it helps spikes, not level faults.",
      data=[FD + "repair/repair_rmse_by_family_test.csv"], sources=["repair/test_repair_by_family.csv", "repair/c29_vs_v2_repair_test.csv"],
      function="olena30/repair_bench.py::fig_repair_rmse", protocol="protocols/protocol-c30.md", report="reports/08_REPAIR_COMPARISON_V2.md",
      threat="G1 + G2", split="TEST", causality="RETRO-WINDOW", methods=["native repair", "Consensus", "Quantile", "oracle mask"], families=FAMS, clients=["1", "3"]),
    W("repair", "example_windows_test", "Three TEST example windows: clean, attacked, native repair, flags", "Qualitative check of the repair on one window per outcome class.",
      data=[FD + "repair/example_windows_test.csv"], sources=["detection/per_window/*.npz", "repair/test_repair_perwindow.csv"], function="olena30/repair_bench.py::fig_examples",
      protocol="protocols/protocol-c30.md", report="reports/08_REPAIR_COMPARISON_V2.md", threat="G1 + G2", split="TEST", causality="RETRO-WINDOW",
      methods=["native repair", "Quantile", "Robust Dyn-Dur", "Consensus"], families=["spike_a8", "dropout_0", "drift_p4"], clients=["1"]),
    W("fl", "fig1_fl_impact_ratio_heatmap", "FL impact of sensor faults: Net1/Net2/Net3 ratio to the clean run", "Damage is corrupted INPUT at evaluation; Net2/Net3 repair spikes but not level faults.",
      data=[FD + "fl/fig1_fl_ratio_heatmap.csv"], sources=["sensor_attacks/fl_impact_summary.csv"], function="olena30/fl_impact_stats.py::fig_heatmap",
      protocol="protocols/stats_amendment_A30-1.md", report="reports/10_FL_IMPACT_V2.md", threat="G1 + G2 (drift_p4 = G2)", split="TEST placements (FL-impact grid)",
      causality="RETRO-WINDOW", methods=["Net1", "Net2", "Net3", "native repair"], families=FL_FAMS, clients=["1", "2", "3"], modes=MODES3),
    W("fl", "fig2_forecast_traces_dropout_drift", "Forecast traces under dropout and drift (fedavg, step 5)", "Visual trace of the damage at one injected window.",
      data=[FD + "fl/fig2_forecast_traces.csv"], sources=["sensor_attacks/fl_impact/dropout_0", "sensor_attacks/fl_impact/drift_p4"], function="olena30/fl_impact_stats.py::fig_traces",
      protocol="protocols/stats_amendment_A30-1.md", report="reports/10_FL_IMPACT_V2.md", threat="G1 + G2", split="TEST placements (FL-impact grid)",
      causality="RETRO-WINDOW", methods=["Net1", "Net2", "Net3"], families=["dropout_0", "drift_p4"], clients=["1"], modes=["fedavg"]),
    W("fl", "fig3_g3_benign_damage", "G3 model-update attacks: benign damage per network", "In-radius update poisoning defeats V2 (x1e3) incl. the server-side clip.",
      data=[FD + "fl/fig3_g3_benign_damage.csv"], sources=["update_attacks/update_attack_summary.csv"], function="olena30/fl_impact_stats.py::fig_g3_bars",
      protocol="protocols/stats_amendment_A30-1.md", report="reports/13_UPDATE_ATTACK_V2.md", threat="G3", split="G3 runs", causality="RETRO-WINDOW (input repair)",
      methods=["Net1", "Net2", "Net3"], families=G3_ATTACKS, clients=["1", "2"], modes=MODES3),
    W("our_methods", "lvc_by_family", "LVC detection by family (DEV and TEST)", "LVC detects persistent level faults with 0 natural false alarms; not spikes.",
      data=[FD + "our_methods/fig_lvc_by_family.csv"], sources=["our_methods/lvc/lvc_detection_by_family.csv"], function="olena30/trackv_figs.py::fig_lvc",
      protocol="protocols/hybrid_predeclare.md (LVC)", report="reports/12_OUR_METHODS_INDEPENDENT.md", threat="G1 + G2", split="DEV + TEST", causality="CAUSAL-POINT",
      methods=["LVC"], families=FAMS + ["volt_5000", "volt_10000"], clients=["1", "3"]),
    W("our_methods", "natural_false_alarms", "Natural false alarms per method and client", "LVC 0/1000; RCX8 flags the knee of client 2; V2 detectors 30-110/1000.",
      data=[FD + "our_methods/fig_natural_clean_fp.csv"], sources=["our_methods/trackv/trackv_natural_clean.csv", "our_methods/lvc/natural_clean_summary.csv"],
      function="olena30/trackv_figs.py::fig_natural", protocol="protocols/protocol-c30.md", report="reports/12_OUR_METHODS_INDEPENDENT.md",
      threat="none (natural)", split="natural", causality="CAUSAL-POINT (gates, LVC); RETRO-WINDOW (V2)", methods=["RCX8", "VG8", "LVC", "Quantile", "Consensus"], clients=["1", "2", "3"]),
    W("our_methods", "trackv_detection_lift", "Track V detection lift per scenario (DEV, TEST)", "RCX8 gates detect V/I/speed tampering that V2 detectors on V cannot.",
      data=[FD + "our_methods/fig_trackv_detection_lift.csv"], sources=["our_methods/trackv/trackv_detection_pooled.csv"], function="olena30/trackv_figs.py::fig_detection",
      protocol="reports/11_OUR_METHODS_PORTABILITY_AUDIT.md", report="reports/12_OUR_METHODS_INDEPENDENT.md", threat="G1 honest / G2 oblivious / G2 adaptive (Track V)",
      split="DEV + TEST", causality="CAUSAL-POINT (gates); RETRO-WINDOW (V2 on V)", methods=["RCX8", "VG8", "Consensus", "Olena V2 on V"], families=TV_SCEN, clients=["1", "3"]),
    W("our_methods", "trackv_forecast_mae", "Track V forecasting dV MAE per scenario and arm", "RCX8 keeps dV MAE within +7 mV of clean on V-only attacks; adaptive attacks reach persistence.",
      data=[FD + "our_methods/fig_trackv_forecast_mae.csv"], sources=["our_methods/trackv/trackv_forecast_summary.csv"], function="olena30/trackv_figs.py::fig_forecast",
      protocol="reports/11_OUR_METHODS_PORTABILITY_AUDIT.md", report="reports/12_OUR_METHODS_INDEPENDENT.md", threat="G1 honest / G2 oblivious / G2 adaptive (Track V)",
      split="DEV + TEST", causality="CAUSAL-POINT", methods=["RCX8", "VG8", "ATX48", "persistence"], families=TV_SCEN, clients=["1", "3"]),
    W("confirm", "confirm_detection_event_lift_f1", "CONFIRM detection: event lift and point F1 per family", "Hypotheses (a), (b) SUPPORTED on CONFIRM.",
      data=[FD + "confirm/confirm_detection_event_lift_f1.csv"], sources=["hybrids/confirm/detection_by_family.csv"], function="olena30/confirm_eval.py::stage_figures",
      protocol="protocols/c1_freeze.md", report="reports/14_CONFIRM_RESULTS.md", threat="G1 + G2", split="CONFIRM", causality="RETRO-WINDOW (QUANT, CONS); CAUSAL-POINT (LVC)",
      methods=["Quantile", "Consensus", "LVC", "H5T"], families=FAMS, clients=["1", "3"]),
    W("confirm", "confirm_repair_mae_on_corrupted", "CONFIRM repair: MAE on corrupted rows per family and variant", "Only the exploratory LVC-recon restores level faults.",
      data=[FD + "confirm/confirm_repair_mae_on_corrupted.csv"], sources=["hybrids/confirm/repair_by_family.csv"], function="olena30/confirm_eval.py::stage_figures",
      protocol="protocols/c1_freeze.md", report="reports/14_CONFIRM_RESULTS.md", threat="G1 + G2", split="CONFIRM", causality="RETRO-WINDOW",
      methods=["native repair", "Quantile", "LVC", "LVC-recon (exploratory)", "H5T", "oracle mask"], families=FAMS, clients=["1", "3"]),
    W("confirm", "confirm_forecast_net2_ratio", "CONFIRM forecasting: Net2 MSE ratio to the clean run per policy", "Hypothesis (c): 13/30 cells beat same-input persistence without repair (NOT SUPPORTED); secondary SUPPORTED.",
      data=[FD + "confirm/confirm_forecast_net2_ratio.csv"], sources=["sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv"], function="olena30/confirm_eval.py::stage_figures",
      protocol="protocols/c1_freeze.md", report="reports/14_CONFIRM_RESULTS.md", threat="G1 + G2", split="CONFIRM", causality="RETRO-WINDOW",
      methods=["Consensus", "Quantile", "LVC", "H5T", "LVC-recon (exploratory)", "Net2"], families=["spike_a8", "dropout_0", "drift_p4", "offset_p2", "step_p5"], clients=["1", "2", "3"], modes=["fedavg"]),
]


# ------------------------------------------------------------------------------------------------ helpers
def expand_braces(s: str) -> List[str]:
    m = re.search(r"\{([^{}]+)\}", s)
    if not m:
        return [s]
    return list(itertools.chain.from_iterable(expand_braces(s[:m.start()] + alt + s[m.end():]) for alt in m.group(1).split(",")))


def resolve(ref: str) -> Tuple[bool, str]:
    """True if the reference (relative to C30, or a src module path) exists; supports <placeholders>, {a,b} and trailing '(note)'."""
    r = re.sub(r"\s+\(.*\)\s*$", "", ref.strip())
    r = r.split("::")[0]
    if r.startswith("olena30/") or r.startswith("src/"):
        cands = [SRC_PKG / r] if r.startswith("olena30/") else [REPO / r]
        return any(c.exists() for c in cands), str(cands[0])
    for alt in expand_braces(re.sub(r"<[^>]*>", "*", r)):
        if glob.glob(str(C30 / alt)):
            return True, alt
    return False, r


PATH_TOKEN = re.compile(r"((?:reports|protocols|hybrids|forecasting|olena30|detection|our_methods|figure_data|statistics|repair|sensor_attacks|update_attacks)/[\w./\-\*]+\.(?:md|json|csv|py|parquet|npz))")


def ref_tokens(text: str) -> List[str]:
    return PATH_TOKEN.findall(text or "")


def find_citations(stem: str, extra_tokens: Sequence[str] = ()) -> List[str]:
    """report / paper files that mention the image stem (or one of ``extra_tokens``) -> 'file#nearest heading'."""
    out: List[str] = []
    files = sorted((C30 / "reports").glob("*.md")) + sorted((C30 / "paper").glob("*.md"))
    for f in files:
        if f.name == "TABLES_AND_FIGURES_INDEX.md":
            continue
        try:
            lines = f.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        head = ""
        for ln in lines:
            if ln.startswith("#"):
                head = ln.lstrip("# ").strip()[:70]
            if stem in ln or any(t and t in ln for t in extra_tokens):
                out.append(f"{_r(f)}#{head}" if head else _r(f))
                break
    return out


def facet_tokens(text: str, vocab: Dict[str, Sequence[str]]) -> List[str]:
    t = text.lower()
    return [k for k, keys in vocab.items() if any(x in t for x in keys)]


THREAT_V = {"none": ["none", "natural"], "G1": ["g1"], "G2": ["g2"], "G3": ["g3"]}
SPLIT_V = {"DEV": ["dev"], "TEST": ["test"], "CONFIRM": ["confirm"], "natural": ["natural", "no split"], "G3 runs": ["g3 runs"]}
CAUS_V = {"RETRO-WINDOW": ["retro"], "CAUSAL-POINT": ["causal"]}


# ------------------------------------------------------------------------------------------------ collect
def collect() -> List[Dict[str, Any]]:
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
    byp = {w["section"] + "/" + w["stem"]: w for w in WORKER_FIGS}
    entries: List[Dict[str, Any]] = []
    for png in sorted(FIGS.rglob("*.png")):
        section = png.parent.name
        stem = png.stem
        svg = png.with_suffix(".svg")
        if section == "paper":
            fid = stem.split("_")[0]
            m = reg.get(fid)
            if m is None:
                e = _auto(section, stem)
            else:
                e = dict(section="paper", stem=stem, fid=fid, title=m["title"], message=m["message"], data=m["data"] + m["extra_data"], sources=m["sources"],
                         function=m["function"], protocol=m["protocol"], report=m["report"], threat=m["threat"], split=m["split"], causality=m["causality"],
                         methods=m["methods"], families=m["families"] or (TV_SCEN if fid in ("F09",) else []), clients=m["clients"], modes=m["modes"],
                         metadata="registry")
                e["main_data"] = m["data"][0] if m["data"] else ""
        else:
            w = byp.get(section + "/" + stem)
            if w is None:
                e = _auto(section, stem)
            else:
                e = dict(w)
                e["metadata"] = "table"
                e["main_data"] = w["data"][0]
        e["id"] = f"{section}__{stem}"
        e["png"] = _r(png)
        e["svg"] = _r(svg) if svg.exists() else ""
        e["thumb"] = f"gallery/thumbs/{section}__{stem}.png"
        e["threat_groups"] = facet_tokens(e["threat"], THREAT_V) or ["none"]
        e["splits"] = facet_tokens(e["split"], SPLIT_V)
        e["causalities"] = facet_tokens(e["causality"], CAUS_V)
        e["methods_c"] = sorted({canon_method(x) for x in e["methods"]})
        e["cites"] = find_citations(stem, [e.get("fid", "") + "_" + stem.split("_", 1)[-1]] if e.get("fid") else [])
        entries.append(e)
    order = {s: i for i, s in enumerate(SECTIONS)}
    entries.sort(key=lambda e: (order.get(e["section"], 99), e.get("fid", ""), e["stem"]))
    return entries


def _auto(section: str, stem: str) -> Dict[str, Any]:
    d = sorted((C30 / "figure_data" / section).glob(f"{stem}*.csv"))
    return dict(section=section, stem=stem, title=stem.replace("_", " "), message="(no curated metadata: figure added after the gallery table was written)",
                data=[_r(x) for x in d], sources=[], function="", protocol="", report="", threat="unspecified", split="unspecified", causality="unspecified",
                methods=[], families=[], clients=[], modes=[], metadata="auto", main_data=_r(d[0]) if d else "")


# ------------------------------------------------------------------------------------------------ thumbnails, manifest, html
def make_thumbs(entries: List[Dict[str, Any]], width: int = 560) -> None:
    from PIL import Image
    THUMBS.mkdir(parents=True, exist_ok=True)
    for e in entries:
        src, dst = C30 / e["png"], C30 / e["thumb"]
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        with Image.open(src) as im:
            im = im.convert("RGB")
            h = max(1, int(im.height * width / im.width))
            im.resize((width, h), Image.LANCZOS).save(dst, optimize=True)


def facets(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    def cnt(key: str, multi: bool = True) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for e in entries:
            vals = e[key] if multi else [e[key]]
            for v in vals:
                c[v] = c.get(v, 0) + 1
        return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
    f = {"section": {s: sum(1 for e in entries if e["section"] == s) for s in SECTIONS if any(e["section"] == s for e in entries)},
         "threat": cnt("threat_groups"), "split": cnt("splits"), "causality": cnt("causalities"), "method": cnt("methods_c"), "family": cnt("families"),
         "client": cnt("clients"), "mode": cnt("modes")}
    return f


def build_manifest(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    man = {"run": "c30-r1-20261124", "n_figures": len(entries), "sections": SECTIONS, "facets": facets(entries), "entries": entries}
    GALLERY.mkdir(parents=True, exist_ok=True)
    (GALLERY / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e6e5e1;--card:#ffffff;--acc:#2a78d6;--chip:#eef1f6;--warn:#c8501f}
@media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#34332f;--card:#222220;--acc:#3987e5;--chip:#2c2e33;--warn:#e66767}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line)}h1{margin:0 0 4px;font-size:20px}header p{margin:2px 0;color:var(--ink2);font-size:13px}
#bar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px 12px;align-items:end}
#bar label{display:flex;flex-direction:column;font-size:11px;color:var(--ink2);gap:2px}#bar select,#bar input{font:13px system-ui;padding:4px 6px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:4px;max-width:190px}
#bar button{padding:5px 10px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:4px;cursor:pointer}#count{margin-left:auto;font-size:13px;color:var(--ink2)}
main{padding:16px;display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;display:flex;flex-direction:column}
.card img{width:100%;display:block;border-bottom:1px solid var(--line);background:#fff}.body{padding:10px 12px 12px;display:flex;flex-direction:column;gap:6px}
.card h3{margin:0;font-size:14px;line-height:1.3}.msg{font-size:12.5px;color:var(--ink2)}.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{font-size:11px;padding:1px 7px;border-radius:10px;background:var(--chip);color:var(--ink2);white-space:nowrap}.chip.sec{background:var(--acc);color:#fff}
.links{font-size:12.5px;display:flex;flex-wrap:wrap;gap:3px 12px}.links a{color:var(--acc);text-decoration:none}.links a:hover{text-decoration:underline}
.meta{font-size:11.5px;color:var(--ink2)}.meta code{font-size:11px}.warn{color:var(--warn)}details summary{cursor:pointer;font-size:12px;color:var(--ink2)}
footer{padding:14px 16px;color:var(--ink2);font-size:12px;border-top:1px solid var(--line)}
@media (max-width:520px){main{grid-template-columns:1fr}#count{margin-left:0;width:100%}}
"""

JS = """
const M=window.MANIFEST,E=M.entries,F=M.facets;
const keys=[['section','section','section'],['threat','threat group','threat_groups'],['split','split','splits'],['causality','causality','causalities'],
 ['method','method','methods_c'],['family','family / scenario','families'],['client','client','clients'],['mode','mode','modes']];
const bar=document.getElementById('bar'),grid=document.getElementById('grid'),cnt=document.getElementById('count');
const sel={};
keys.forEach(([k,lab])=>{const l=document.createElement('label');l.textContent=lab;const s=document.createElement('select');s.id='f_'+k;
 const o=document.createElement('option');o.value='';o.textContent='all';s.appendChild(o);
 Object.keys(F[k]).forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v+' ('+F[k][v]+')';s.appendChild(o)});
 s.onchange=render;l.appendChild(s);bar.insertBefore(l,cnt);sel[k]=s;});
const q=document.getElementById('q');q.oninput=render;
document.getElementById('reset').onclick=()=>{keys.forEach(([k])=>sel[k].value='');q.value='';render();};
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function A(h,t){return '<a href="../'+esc(h)+'">'+esc(t)+'</a>'}
function card(e){
 const data=e.data.map((d,i)=>A(d,'data CSV'+(e.data.length>1?' '+(i+1):''))).join(' ');
 const src=e.sources.map(s=>'<code>'+esc(s)+'</code>').join('<br>');
 const cites=(e.cites&&e.cites.length)?e.cites.map(c=>{const f=c.split('#')[0];return A(f,c.replace('reports/',''))}).join('<br>'):'<span class="warn">not yet cited by a report</span>';
 const rep=(e.report||'').split(/;\\s*/).filter(Boolean).map(r=>{const m=r.match(/(reports|protocols|hybrids)\\/[\\w.\\-]+\\.md/);return m?A(m[0],r):esc(r)}).join('<br>');
 return '<div class="card"><a href="../'+esc(e.png)+'"><img loading="lazy" src="../'+esc(e.thumb)+'" alt="'+esc(e.title)+'"></a><div class="body">'+
 '<div class="chips"><span class="chip sec">'+esc(e.section)+'</span>'+(e.fid?'<span class="chip">'+esc(e.fid)+'</span>':'')+
 e.threat_groups.map(x=>'<span class="chip">'+esc(x)+'</span>').join('')+e.splits.map(x=>'<span class="chip">'+esc(x)+'</span>').join('')+
 e.causalities.map(x=>'<span class="chip">'+esc(x)+'</span>').join('')+'</div>'+
 '<h3>'+esc(e.title)+'</h3><div class="msg">'+esc(e.message)+'</div>'+
 '<div class="links">'+A(e.png,'PNG')+(e.svg?A(e.svg,'SVG'):'')+data+'</div>'+
 '<details><summary>sources, code, report</summary><div class="meta"><b>source table(s)</b><br>'+src+'<br><b>module</b> <code>'+esc(e.function)+'</code><br><b>protocol</b> '+esc(e.protocol)+
 '<br><b>report</b><br>'+rep+'<br><b>cited in</b><br>'+cites+'<br><b>methods</b> '+esc(e.methods_c.join(', '))+'<br><b>families / scenarios</b> '+esc(e.families.join(', '))+
 '<br><b>clients</b> '+esc(e.clients.join(', '))+' &middot; <b>modes</b> '+esc(e.modes.join(', '))+'</div></details></div></div>';}
function render(){
 const t=q.value.trim().toLowerCase();
 const r=E.filter(e=>keys.every(([k,,f])=>{const v=sel[k].value;if(!v)return true;return Array.isArray(e[f])?e[f].includes(v):e[f]===v})&&
  (!t||(e.title+' '+e.message+' '+e.stem+' '+e.function).toLowerCase().includes(t)));
 grid.innerHTML=r.map(card).join('');cnt.textContent=r.length+' of '+E.length+' figures';}
render();
"""


def build_html(man: Dict[str, Any]) -> None:
    n = man["n_figures"]
    head = (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>Change 30 Figure Gallery</title><style>{CSS}</style></head><body>"
            f"<header><h1>Change 30 figure gallery</h1><p>Olena Final V2 revalidation and cross-method benchmark (run c30-r1-20261124): {n} figures. "
            "Threat groups G1 / G2 / G3 are never pooled; every card names its split and causality label.</p>"
            "<p>One AGV, 3 sessions (clients 1-3): all intervals are conditional on these sessions. Open from the <code>gallery/</code> folder (relative links, no network).</p></header>"
            "<div id=\"bar\"><label>search<input id=\"q\" type=\"search\" placeholder=\"title, module...\"></label>"
            "<button id=\"reset\" type=\"button\">reset</button><span id=\"count\"></span></div><main id=\"grid\"></main>"
            "<footer>Source of truth for numbers: the CSV next to each figure (<code>figure_data/**</code>) and the tables cited in <code>figure_index.json</code>.</footer>")
    # entries are embedded; paths are relative to the C30 root and prefixed with ../ by the script
    payload = json.dumps(man, separators=(",", ":")).replace("</", "<\\/")
    (GALLERY / "index.html").write_text(head + f"<script>window.MANIFEST={payload};</script><script>{JS}</script></body></html>")


# ------------------------------------------------------------------------------------------------ figure index
def build_figure_index(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    for e in entries:
        items.append({"id": e["id"], "section": e["section"], "figure_id": e.get("fid", ""), "title": e["title"], "path": e["png"], "svg": e["svg"], "thumb": e["thumb"],
                      "data_csv": e["data"], "source_artifacts": e["sources"], "module_function": e["function"], "config_protocol_reference": e["protocol"],
                      "report_section_intended": e["report"], "report_cited_by": e["cites"], "threat_group": e["threat"], "split": e["split"], "causality": e["causality"],
                      "scientific_message": e["message"], "metadata": e.get("metadata", "")})
    idx = {"run": "c30-r1-20261124", "root": "research_artifacts/olena-new-benchmark/change30-final-v2", "n_images": len(items), "images": items}
    (C30 / "figure_index.json").write_text(json.dumps(idx, indent=1))
    return idx


# ------------------------------------------------------------------------------------------------ link checker
def check_links(verbose: bool = True) -> Dict[str, Any]:
    idx = json.loads((C30 / "figure_index.json").read_text())
    bad: List[str] = []
    n_ok = 0

    def chk(kind: str, who: str, ref: str, is_src: bool = False) -> None:
        nonlocal n_ok
        ok = resolve(ref)[0] if is_src else (C30 / ref).exists()
        if ok:
            n_ok += 1
        else:
            bad.append(f"{kind}: {who} -> {ref}")

    for it in idx["images"]:
        chk("png", it["id"], it["path"])
        if it["svg"]:
            chk("svg", it["id"], it["svg"])
        else:
            bad.append(f"svg missing: {it['id']}")
        chk("thumb", it["id"], it["thumb"])
        if not it["data_csv"]:
            bad.append(f"no data csv: {it['id']}")
        for d in it["data_csv"]:
            chk("data", it["id"], d)
            if d.endswith(".csv") and (C30 / d).exists() and (C30 / d).stat().st_size == 0:
                bad.append(f"empty data: {it['id']} -> {d}")
        for s in it["source_artifacts"]:
            chk("source", it["id"], s, True)
        for t in ref_tokens(it["config_protocol_reference"]) + ref_tokens(it["report_section_intended"]) + ref_tokens(it["module_function"]):
            chk("reference", it["id"], t, True)
        for c in it["report_cited_by"]:
            chk("cited-report", it["id"], c.split("#")[0])
    # gallery html: every relative href / src
    html_txt = (GALLERY / "index.html").read_text()
    man = json.loads((GALLERY / "manifest.json").read_text())
    n_html = 0
    for e in man["entries"]:
        for ref in [e["png"], e["svg"], e["thumb"]] + e["data"]:
            if ref:
                n_html += 1
                if not (C30 / ref).exists():
                    bad.append(f"gallery link broken: {e['id']} -> {ref}")
    if "window.MANIFEST=" not in html_txt:
        bad.append("gallery html has no embedded manifest")
    ext = re.findall(r"(?:src|href)=\"(https?://[^\"]+)\"", html_txt)
    if ext:
        bad.append(f"external references in gallery html: {ext[:3]}")
    res = {"images": idx["n_images"], "references_checked": n_ok + len(bad), "ok": n_ok, "gallery_links": n_html, "broken": bad}
    if verbose:
        print(json.dumps({k: v for k, v in res.items() if k != "broken"}), "BROKEN:", len(bad))
        for b in bad[:40]:
            print("  ", b)
    return res


# ------------------------------------------------------------------------------------------------ TABLES_AND_FIGURES_INDEX.md
# (path relative to C30, what it holds, split, label)
KEY_TABLES: List[Tuple[str, str, str, str, str]] = [
    ("A0-A1 native V2 and audits", "", "", "", ""),
    ("source_audit/method_registry.csv", "method registry / green-method map of the final V2 notebook", "n/a", "audit", "reports/01"),
    ("source_audit/config_diff.csv", "config differences Change 29 -> Final V2", "n/a", "audit", "reports/01"),
    ("native_v2/native_run_matrix.csv", "9 native V2 runs (3 modes x 3 seeds) and their status", "natural", "RETRO-WINDOW", "reports/04"),
    ("native_v2/net3_equivalence.csv", "Net3 vs Net2-fedavg algorithm equivalence (bit-exact)", "natural", "audit", "reports/02, 04"),
    ("native_v2/model_exchange_audit.csv", "what each mode exchanges (client clipping 1.5, early stopping)", "natural", "audit", "reports/02"),
    ("Forecasting (natural clean data)", "", "", "", ""),
    ("statistics/forecast_summary_vs_persistence.csv", "all-valid / plateau / transition / clean MSE per net, mode, client with A30-1 CIs and ratios to persistence", "natural", "RETRO-WINDOW (nets), CAUSAL-POINT (baselines)", "reports/06"),
    ("statistics/forecast_retro_vs_causal.csv", "retro / raw-input / causal evaluation vs persistence", "natural", "RETRO-WINDOW vs CAUSAL-POINT", "reports/06 sec. 8"),
    ("statistics/forecast_knee_windows.csv", "client-2 knee windows under both knee definitions", "natural", "RETRO-WINDOW", "reports/06 sec. 4"),
    ("statistics/forecast_persistence_zero_audit.csv", "persistence is exactly 0 on plateau rows (648/648 windows)", "natural", "audit", "reports/06 sec. 3"),
    ("statistics/forecast_spike_frequency.csv", "spike frequency (window MSE > 3 x median)", "natural", "RETRO-WINDOW", "reports/06 sec. 6"),
    ("statistics/c29_vs_v2_net_comparison.csv", "C29 vs V2 network MSE comparison with CIs", "natural", "RETRO-WINDOW", "reports/09"),
    ("statistics/repair_lookahead_exposure_summary.csv", "share of Net2/Net3 input rows carrying right-hand (look-ahead) information", "natural", "RETRO-WINDOW", "reports/06 sec. 8"),
    ("statistics/repair_lookahead_pooled_diff.csv", "paired MSE difference repaired vs raw input", "natural", "RETRO-WINDOW", "reports/06 sec. 8"),
    ("forecasting/historical_cases_classification.csv", "5 historical spike cases: RESOLVED / PARTIALLY RESOLVED", "natural", "RETRO-WINDOW", "reports/05"),
    ("forecasting/spikes_v2.csv", "new-spike search result (predeclared criteria)", "natural", "RETRO-WINDOW", "reports/05 sec. 4"),
    ("clean_data/forecast_cells_long.parquet", "per (mode, seed, client, window, predictor) MSE cells (source of the forecast statistics)", "natural", "RETRO-WINDOW", "reports/06"),
    ("Detection (synthetic G1/G2 overlays)", "", "", "", ""),
    ("detection/test_detection.csv", "V2 detectors x 14 families: point/event metrics, lift over the clean twin", "TEST", "RETRO-WINDOW", "reports/07 sec. 3"),
    ("detection/dev_detection.csv", "same on DEV", "DEV", "RETRO-WINDOW", "reports/07 sec. 5"),
    ("detection/test_detection_by_client.csv", "per-client detection (worst-family analysis)", "TEST", "RETRO-WINDOW", "reports/07"),
    ("detection/natural_fp_v2.csv", "natural false flags per 1000 rows per method, scope, client", "natural", "RETRO-WINDOW", "reports/07 sec. 7"),
    ("detection/knee_control_v2.csv", "flag rate at the client-2 knee (control)", "natural", "RETRO-WINDOW", "reports/07 sec. 7"),
    ("detection/old_vs_new_test.csv", "Change 29 vs Final V2 detector comparison", "TEST", "RETRO-WINDOW", "reports/07 sec. 8, reports/09"),
    ("detection/overlay_verification.csv", "overlay / mask verification vs the C29 freeze", "TEST + DEV", "audit", "reports/07 sec. 1"),
    ("Repair", "", "", "", ""),
    ("repair/test_repair_by_family.csv", "repair RMSE/MAE on corrupted rows, false repair, per family and variant", "TEST", "RETRO-WINDOW", "reports/08 sec. 2-4"),
    ("repair/test_repair_pooled_target_families.csv", "pooled over the 14 target families", "TEST", "RETRO-WINDOW", "reports/08"),
    ("repair/clean_twin_repair_summary.csv", "repair damage with no fault (clean twins)", "natural", "RETRO-WINDOW", "reports/08 sec. 5"),
    ("repair/c29_vs_v2_repair_test.csv", "C29 vs V2 repair comparison", "TEST", "RETRO-WINDOW", "reports/08 sec. 8, reports/09"),
    ("repair/repair_changed_outside_mask_check.csv", "rows changed outside the repair mask (V2: 0)", "TEST", "audit", "reports/08 sec. 1"),
    ("FL impact and G3", "", "", "", ""),
    ("sensor_attacks/fl_impact_summary.csv", "sensor-fault FL impact: MSE ratio to the clean run, A30-1 CIs (30 runs)", "TEST placements", "RETRO-WINDOW", "reports/10"),
    ("sensor_attacks/fl_impact_vs_c29.csv", "Change 29 vs V2 FL impact", "TEST placements", "RETRO-WINDOW", "reports/10, 09"),
    ("update_attacks/update_attack_summary.csv", "G3 update attacks: benign damage per network, mode, attack (18 runs + 6 diagnostic)", "G3 runs", "RETRO-WINDOW", "reports/13"),
    ("update_attacks/update_attack_vs_c29.csv", "Change 29 vs V2 update-attack damage", "G3 runs", "RETRO-WINDOW", "reports/13, 09"),
    ("Our methods (LVC, Track V)", "", "", "", ""),
    ("our_methods/lvc/lvc_detection_by_family.csv", "LVC per family on DEV / TEST (Track T)", "DEV + TEST", "CAUSAL-POINT", "reports/12 sec. 2"),
    ("our_methods/lvc/natural_clean_summary.csv", "LVC natural false alarms (0 / 45000 rows)", "natural", "CAUSAL-POINT", "reports/12 sec. 2"),
    ("our_methods/trackv/trackv_detection_pooled.csv", "RCX8 / VG8 / V2-on-V detection per scenario (Track V)", "DEV + TEST", "CAUSAL-POINT (gates)", "reports/12 sec. 3"),
    ("our_methods/trackv/trackv_forecast_summary.csv", "dV(t+60 s) MAE per arm and scenario", "DEV + TEST", "CAUSAL-POINT", "reports/12 sec. 3"),
    ("our_methods/trackv/trackv_runtime_end_to_end.json", "runtime of gates, V2-on-V, LVC (s per 1000 rows)", "n/a", "timing", "reports/12 sec. 4"),
    ("figure_data/paper/F12_runtime_vs_effectiveness__v2_detector_timing.csv", "V2 detector timing measured on 20 clean windows (not saved by the pipeline)", "natural", "timing", "this index (F12)"),
    ("Hybrids", "", "", "", ""),
    ("hybrids/rule_evaluation.csv", "frozen DEV rule evaluation of the 6 predeclared hybrids (all FAIL)", "DEV", "CONFIRMATORY NO-GO", "hybrids/DEV_SCREEN.md; reports/12"),
    ("hybrids/dev_screen_summary.csv", "DEV screen of components and hybrids", "DEV", "RETRO-WINDOW / CAUSAL-POINT", "hybrids/DEV_SCREEN.md"),
    ("protocols/hybrid_freeze.json", "DEV freeze (shortlists empty) and frozen rule", "DEV", "protocol", "protocols/hybrid_rule_interpretation.md"),
    ("CONFIRM (frozen final candidates)", "", "", "", ""),
    ("hybrids/confirm/detection_by_family.csv", "QUANT / CONS / LVC / H5T per family on CONFIRM", "CONFIRM", "RETRO-WINDOW / CAUSAL-POINT (H5T EXPLORATORY)", "reports/14 sec. 3"),
    ("hybrids/confirm/detection_macro.csv", "macro means over the 14 target families", "CONFIRM", "H5T EXPLORATORY", "reports/14 sec. 3"),
    ("hybrids/confirm/hypotheses_ab.json", "hypotheses (a), (b) verdicts and pooled CIs", "CONFIRM", "CONFIRMATORY", "reports/14 sec. 0, 3.1, 3.2"),
    ("hybrids/confirm/repair_by_family.csv", "repair per family and variant (incl. LVC-recon EXPLORATORY)", "CONFIRM", "RETRO-WINDOW", "reports/14 sec. 4"),
    ("hybrids/confirm/repair_paired_mae_ci.csv", "paired MAE differences with A30-1 CIs", "CONFIRM", "RETRO-WINDOW", "reports/14 sec. 4"),
    ("hybrids/confirm/repair_clean_twin_summary.csv", "repair damage on clean twins", "CONFIRM", "RETRO-WINDOW", "reports/14 sec. 4"),
    ("sensor_attacks/confirm_fl/confirm_fl_ratio_summary.csv", "Net MSE ratio to the clean run per scenario and policy (60 cells)", "CONFIRM", "RETRO-WINDOW", "reports/14 sec. 5"),
    ("sensor_attacks/confirm_fl/confirm_fl_clean_degradation.csv", "NO-FAULT degradation per policy", "CONFIRM", "RETRO-WINDOW", "reports/14 sec. 5.3"),
    ("sensor_attacks/confirm_fl/confirm_fl_persistence_test.csv", "hypothesis (c): network vs persistence of corrupted input / clean series", "CONFIRM", "CONFIRMATORY (H5T/LVC-recon EXPLORATORY)", "reports/14 sec. 5.5"),
    ("sensor_attacks/confirm_fl/hypothesis_c.json", "hypothesis (c) verdict", "CONFIRM", "CONFIRMATORY", "reports/14 sec. 0"),
    ("Statistics and ablations", "", "", "", ""),
    ("statistics/ablations_C3.csv", "ablation table A..J (this index)", "mixed", "see status per row", "this index"),
    ("protocols/stats_amendment_A30-1.md", "A30-1 block-bootstrap CI definition (used for every CI)", "n/a", "protocol", "reports/10, 14"),
]


def figure_index_markdown(entries: List[Dict[str, Any]], abl_md: str) -> str:
    L: List[str] = []
    L.append("# Change 30: tables and figures index\n")
    L.append("Generated by `python -m agv_fl_security.olena30.gallery30 --index-md` (figures: `paper_figs`; ablations: `ablations`). "
             "All paths are relative to `research_artifacts/olena-new-benchmark/change30-final-v2/` (C30). Labels: threat groups G1 (honest sensor fault), "
             "G2 (data attack, oblivious / adaptive), G3 (model-update attack) are never pooled; RETRO-WINDOW = decision uses the whole 600-row window, "
             "CAUSAL-POINT = decision at t uses samples <= t; splits DEV / TEST / CONFIRM; one AGV, 3 sessions, all intervals conditional on these sessions (A30-1). "
             "Gallery: `gallery/index.html` (open from file://), machine index: `figure_index.json`, link check: `python -m agv_fl_security.olena30.gallery30 --check`.\n")
    L.append("## 1. Key tables\n")
    L.append("| table (path) | what | split | label | report |\n|---|---|---|---|---|")
    for path, what, split, label, rep in KEY_TABLES:
        if not what:
            L.append(f"| **{path}** | | | | |")
        else:
            L.append(f"| `{path}` | {what} | {split} | {label} | {rep} |")
    paper = [e for e in entries if e["section"] == "paper"]
    L.append("\n## 2. Paper figures F01-F12\n")
    L.append("| id | figure | data (exactly the plotted numbers) | source artifacts | threat / split / causality | one-line scientific message |\n|---|---|---|---|---|---|")
    for e in paper:
        src = "<br>".join(f"`{x}`" for x in e["sources"])
        L.append(f"| {e.get('fid', '')} | `{e['png']}` (+ `.svg`) | `{e['main_data']}`" + ("".join(f"<br>`{d}`" for d in e["data"] if d != e["main_data"])) +
                 f" | {src} | {e['threat']} / {e['split']} / {e['causality']} | {e['message']} |")
    L.append("\nEvery figure is built only from saved artifacts by `src/agv_fl_security/olena30/paper_figs.py` (function named in `figure_index.json`); "
             "derived intermediates are saved next to the data: `F06_*__group_geo_mean.csv`, `F11_*__worst_case_windows.csv` (worst window per mode / client / network from `clean_data/forecast_cells_long.parquet`), "
             "`F12_*__v2_detector_timing.csv` (V2 detector timing measured on 20 clean windows because the pipeline did not save it).\n")
    work = [e for e in entries if e["section"] != "paper"]
    L.append("## 3. Phase figures\n")
    L.append("| section | figure | data | threat / split / causality | report |\n|---|---|---|---|---|")
    for e in work:
        L.append(f"| {e['section']} | `{e['png']}` | `{e['main_data']}` | {e['threat']} / {e['split']} / {e['causality']} | {e['report']} |")
    L.append("\n## 4. Ablations (C3): A-J\n")
    L.append("Table: `statistics/ablations_C3.csv` (numbers read from the cited artifacts by `ablations.py`; nothing typed by hand). "
             "Status: DONE / PARTIAL / NOT RUN / NOT APPLICABLE. Exploratory numbers are marked EXPLORATORY and carry no claim.\n")
    L.append(abl_md)
    L.append("\n## 5. Reproduction\n")
    L.append("```\nPY=python; export PYTHONPATH=$PWD/src\n$PY -m agv_fl_security.olena30.paper_figs      # F01-F12 (+ data CSVs)\n"
             "$PY -m agv_fl_security.olena30.ablations       # statistics/ablations_C3.csv\n$PY -m agv_fl_security.olena30.gallery30 --build --check --index-md\n```")
    return "\n".join(L) + "\n"


def write_index_md(entries: Optional[List[Dict[str, Any]]] = None) -> Path:
    from agv_fl_security.olena30 import ablations as AB
    entries = entries if entries is not None else collect()
    df = AB.build()
    out = C30 / "paper" / "TABLES_AND_FIGURES_INDEX.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(figure_index_markdown(entries, AB.markdown(df)))
    print(f"[gallery30] wrote {_r(out)}")
    return out


def build() -> Dict[str, Any]:
    entries = collect()
    make_thumbs(entries)
    man = build_manifest(entries)
    build_html(man)
    build_figure_index(entries)
    print(f"[gallery30] {len(entries)} figure cards; facets: " + ", ".join(f"{k}={len(v)}" for k, v in man["facets"].items()))
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--index-md", action="store_true")
    a = ap.parse_args(argv)
    if a.build or not (a.check or a.index_md):
        build()
    if a.index_md:
        write_index_md()
    if a.check or not (a.build or a.index_md):
        r = check_links()
        return 1 if r["broken"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
