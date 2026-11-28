"""Historical evidence inventory and registries for Article A (Changes 13, 15, 18, 22, 23, 24).

Everything is derived from the repository: file walkers hash and count what exists; scenario, seed, model and split registries are
built by importing the FROZEN protocol modules (so they cannot drift from the code that generated the results). Nothing here
runs a model except ``fold_fingerprints`` (deterministic ridge fits, seconds).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import sha256_file

CHANGES = {
    "c13": dict(name="AGV forecasting and physical-consistency pilot", openspec="13-regime-quality-aware-forecasting",
                generated=["docs/generated/c13"], code=["src/agv_fl_security/forecast13"]),
    "c15": dict(name="V20.9 offline security (training-data corruption / model-update effects)", openspec="15-v20-9-offline-security",
                generated=["docs/generated/c15"], code=["src/agv_fl_security/sec15"]),
    "c18": dict(name="Olena anomaly detection and reconstruction benchmark", openspec="18-olena-anomaly-benchmark",
                generated=["docs/generated/prior_benchmark"], code=["src/agv_fl_security/prior_benchmark"]),
    "c22": dict(name="RCX consistency routing", openspec="22-recovery-conditioned-agv-defense",
                generated=["docs/generated/c22"], code=["src/agv_fl_security/rcr22"]),
    "c23": dict(name="ATX attack-augmented training", openspec="23-adversarially-trained-consistency-routing",
                generated=["docs/generated/c23"], code=["src/agv_fl_security/rcr23"]),
    "c24": dict(name="Recovery/routing integration (Phases 1-3)", openspec="24-recovery-aware-consistency-routing",
                generated=["docs/generated/c24"], code=["src/agv_fl_security/rcr24"]),
}
REPORTS = {
    "c13": ["docs/research/agv-quality-multisensor-pilot.md", "docs/research/agv-quality-contribution-options.md"],
    "c15": [],
    "c18": ["docs/research/olena18-scientific-evaluation.md", "docs/research/olena18-method-audit.md", "docs/research/olena18-study-s2.md",
            "docs/research/olena18-README.md"],
    "c22": ["docs/research/change22-recovery-conditioned-defense.md"],
    "c23": ["docs/research/change23-adversarial-training-frontier.md"],
    "c24": ["docs/research/change24-recovery-aware-routing.md", "docs/research/change24-joint-recovery-routing-phase2.md",
            "docs/research/change24-adaptive-validation-phase3.md"],
}
RAW_DATA = ["data/My_Datasets_3client/out_client1.csv", "data/My_Datasets_3client/out_client2.csv", "data/My_Datasets_3client/out_client3.csv",
            "data/My_Datasets_3client/var_list.txt"]
ARCHIVE_DIR = "data/V20_3_3clients_20261107_191326"
EXTERNAL_ADVISORY = ["ARTICLE-A-ADVISORY.md", "CHANGE22-24-REVIEW-AND-FINISH-PLAN.md"]     # untracked user files in the primary checkout


def tracked_files(repo: Path) -> set[str]:
    import subprocess
    out = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True, check=True).stdout
    return set(out.splitlines())


def _records(path: Path) -> int | None:
    try:
        if path.suffix == ".jsonl":
            return sum(1 for _ in open(path, "rb"))
        if path.suffix == ".csv":
            return max(0, sum(1 for _ in open(path, "rb")) - 1)
    except OSError:
        return None
    return None


def file_row(repo: Path, rel: str, role: str, change: str = "", tracked: set | None = None, note: str = "") -> dict:
    p = repo / rel
    return dict(path=rel, change=change, role=role, sha256=sha256_file(p), bytes=p.stat().st_size, records=_records(p),
                git_tracked=(rel in tracked) if tracked is not None else None, note=note)


def evidence_level_of(rel: str) -> str:
    """File-level evidence class of a historical output (Level 5 of the preservation scheme). None holds per-window predictions."""
    n = rel.lower()
    if n.endswith(".prov.json"):
        return "provenance"
    if n.endswith(".png") or n.endswith(".svg"):
        return "figure"
    if n.endswith(".md"):
        return "table_or_report"
    if n.endswith(".jsonl"):
        return "per_run_aggregate"          # one record per (scenario run, arm): MAE/clean MAE/gate rates (+ 600 s block sums in P3 eval files)
    if n.endswith(".csv"):
        return "per_scenario_metrics"
    if n.endswith(".json"):
        return "summary_aggregate"
    return "other"


def historical_files(repo: Path, tracked: set | None = None) -> pd.DataFrame:
    tracked = tracked if tracked is not None else tracked_files(repo)
    rows = []
    for ch, spec in CHANGES.items():
        for g in spec["generated"]:
            for p in sorted((repo / g).rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(repo))
                    r = file_row(repo, rel, "historical_output", ch, tracked)
                    r["evidence_level"] = evidence_level_of(rel)
                    r["per_window_available"] = False
                    rows.append(r)
        for rel in REPORTS[ch]:
            if (repo / rel).exists():
                r = file_row(repo, rel, "report", ch, tracked)
                r.update(evidence_level="report", per_window_available=False)
                rows.append(r)
        d = repo / "openspec/changes" / spec["openspec"]
        for p in sorted(d.rglob("*")) if d.exists() else []:
            if p.is_file():
                rel = str(p.relative_to(repo))
                r = file_row(repo, rel, "openspec", ch, tracked)
                r.update(evidence_level="protocol_or_task", per_window_available=False)
                rows.append(r)
        for c in spec["code"]:
            for p in sorted((repo / c).rglob("*.py")):
                rel = str(p.relative_to(repo))
                r = file_row(repo, rel, "code", ch, tracked)
                r.update(evidence_level="code", per_window_available=False)
                rows.append(r)
    return pd.DataFrame(rows)


def source_manifest(repo: Path, external_root: Path | None = None) -> pd.DataFrame:
    tracked = tracked_files(repo)
    rows = [file_row(repo, rel, "raw_data", "", tracked) for rel in RAW_DATA]
    arch = repo / ARCHIVE_DIR
    for p in sorted(arch.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(repo))
            rows.append(file_row(repo, rel, "v209_archive", "c15", tracked,
                                 "original V20.9 archive file (frozen; read-only)"))
    for p in sorted((repo / "reference/olena").glob("*")):
        if p.is_file():
            rows.append(file_row(repo, str(p.relative_to(repo)), "reference_olena", "", tracked, "original Olena notebook, never modified"))
    rows.append(file_row(repo, "data/generated/prior_benchmark/index.json", "c18_scenario_index", "c18", tracked,
                         "SHA-256 of all 440 Change 18 scenario packages; the CSV packages themselves are untracked and regenerated"))
    h = pd.DataFrame(rows)
    ext = []
    if external_root is not None:
        for rel in EXTERNAL_ADVISORY:
            p = Path(external_root) / rel
            if p.exists():
                ext.append(dict(path=f"EXTERNAL:{rel}", change="", role="advisory_untracked_user_file", sha256=sha256_file(p),
                                bytes=p.stat().st_size, records=None, git_tracked=False,
                                note=f"read from {p}; untracked user file in the primary checkout, NOT committed by this run"))
    hist = historical_files(repo, tracked)
    cols = ["path", "change", "role", "sha256", "bytes", "records", "git_tracked", "note"]
    return pd.concat([h[cols], pd.DataFrame(ext, columns=cols) if ext else None, hist.reindex(columns=cols)], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------- scenario registry
SC_COLS = ["scenario_set", "scenario_id", "origin_change", "origin_experiment", "family", "attack_surface", "mechanism", "magnitude",
           "magnitude_unit", "duration_s", "exposure_frac", "data_source", "ground_truth_mask", "kind", "adaptive", "applicable_arms",
           "same_perturbation_all_defences", "seeds", "evidence_level", "spec_json", "note"]


def _row(**kw) -> dict:
    d = {c: None for c in SC_COLS}
    d.update(kw)
    for k in ("applicable_arms", "seeds", "spec_json"):
        if d[k] is not None and not isinstance(d[k], str):
            d[k] = json.dumps(d[k], sort_keys=True, default=str)
    return d


def scenario_registry(repo: Path) -> pd.DataFrame:
    from ..prior_benchmark import scenarios as S18
    from ..rcr22 import protocol as P22
    from ..rcr23 import protocol as P23
    from ..rcr24 import protocol as P1
    from ..rcr24 import protocol2 as P2
    from ..rcr24 import protocol3 as P3
    rows = []
    hist = "per_run_aggregate"
    sess = "session1|session2|session3 (LOSO; one AGV)"
    arms3 = list(P3.ARMS)
    # ---- Change 18: 440 packages on the client1 R08 TRAIN series (16168 rows), NOT the 3 forecasting sessions
    idx = json.loads((repo / "data/generated/prior_benchmark/index.json").read_text())
    for e in idx["scenarios"]:
        f = S18.FAMILIES[e["family"]]
        rows.append(_row(scenario_set="C18-packages", scenario_id=e["scenario_id"], origin_change="c18", origin_experiment="Exp A/B detection+reconstruction",
                         family=e["family"], attack_surface="V (cell voltage) only", mechanism=f.description, magnitude=e["magnitude"],
                         magnitude_unit=e["unit"], duration_s=None, exposure_frac=e["pct_unique_observations_of_eligible"] / 100.0,
                         data_source="client1 R08 train series (n=16168; distinct from session1 n=20466)", ground_truth_mask=True,
                         kind={"fault": "natural_fault", "attack": "synthetic_malicious", "control": "oracle_control"}[f.kind],
                         adaptive=False, applicable_arms=["olena_detectors", "olena_recovery"], same_perturbation_all_defences=True,
                         seeds=[e["placement_seed"]], evidence_level="per_scenario_metrics",
                         spec_json=dict(level=e["level"], family_class=f.klass, n_events=e["n_events"], sha256=e["scenario_csv_sha256"]),
                         note="F02 detection not applicable (NaN dropouts); one calibration identity client1/R08"))
    # ---- Change 22 fixed scenarios
    for k, c in P22.SCENARIOS.items():
        surf = "none" if c["kind"] == "null" else ("I+speed+V" if c.get("spd") else ("I only" if c.get("v") == 0 else
                "V+I (coupled)" if c.get("couple") else "V only"))
        rows.append(_row(scenario_set="C22-fixed", scenario_id=k, origin_change="c22", origin_experiment="eval S1-S9", family=c["kind"],
                         attack_surface=surf, mechanism=f"{c['kind']} amp={c.get('amp')} mV", magnitude=c.get("amp"), magnitude_unit="mV",
                         duration_s=c.get("block_s"), exposure_frac=c.get("frac"), data_source=sess, ground_truth_mask=True,
                         kind="clean_control" if c["kind"] == "null" else "synthetic_malicious", adaptive=False,
                         applicable_arms=["raw", "vfree", "med9", "olena", "E", "RC", "RCX8"], same_perturbation_all_defences=True,
                         seeds=list(P22.EVAL_SEEDS), evidence_level=hist, spec_json=c))
    rows.append(_row(scenario_set="C22-adaptive", scenario_id="C22-adaptive-grid", origin_change="c22", origin_experiment="adapt-dev/adapt-eval",
                     family="adaptive grid", attack_surface="V+I(+speed)", mechanism="grid of amp x period x coupling x speed-flag searched per defence on DEV",
                     magnitude=max(P22.ADAPT_AMP), magnitude_unit="mV", duration_s=600.0, exposure_frac=0.30, data_source=sess, ground_truth_mask=True,
                     kind="synthetic_malicious", adaptive=True, applicable_arms=["raw", "vfree", "E", "RC", "RCX8"], same_perturbation_all_defences=False,
                     seeds=list(P22.DEV_SEEDS) + list(P22.EVAL_SEEDS), evidence_level=hist,
                     spec_json=dict(amp=P22.ADAPT_AMP, period=P22.ADAPT_PERIOD, couple=P22.ADAPT_COUPLE, spd=P22.ADAPT_SPD),
                     note="per-defence best response; each defence faces a different attack (equal search budget)"))
    # ---- Change 23
    for k, c in {**P23.SEEN, **P23.UNSEEN}.items():
        rows.append(_row(scenario_set="C23-seen" if k in P23.SEEN else "C23-unseen", scenario_id=k, origin_change="c23", origin_experiment="eval",
                         family=c["kind"], attack_surface="I+speed+V" if c.get("spd") else ("I only" if c.get("v") == 0 else "V+I" if c.get("couple") else "V only"),
                         mechanism=f"{c['kind']} amp={c.get('amp')} period={c.get('period_s')}", magnitude=c.get("amp"), magnitude_unit="mV",
                         duration_s=c.get("block_s"), exposure_frac=c.get("frac"), data_source=sess, ground_truth_mask=True, kind="synthetic_malicious",
                         adaptive=False, applicable_arms=list(P23.ARMS), same_perturbation_all_defences=True, seeds=list(P23.EVAL_SEEDS),
                         evidence_level=hist, spec_json=c))
    rows.append(_row(scenario_set="C23-augmentation", scenario_id="C23-aug-grid", origin_change="c23", origin_experiment="AT training (TRAINING sessions only)",
                     family="attack augmentation", attack_surface="V+I(+speed)", mechanism="osc grid used to train ATX predictors", magnitude=max(P23.AUG_AMP),
                     magnitude_unit="mV", duration_s=600.0, exposure_frac=0.30, data_source="the two TRAINING sessions of each fold", ground_truth_mask=True,
                     kind="training_corruption", adaptive=False, applicable_arms=["AT4", "AT16", "AT48"], same_perturbation_all_defences=False,
                     seeds=[1000 + s for s in P23.AUG_SEEDS], evidence_level="not_applicable_as_evaluation",
                     spec_json=dict(amp=P23.AUG_AMP, period=P23.AUG_PERIOD, couple=P23.AUG_COUPLE),
                     note="augmentation data, not an evaluation scenario; held-out session never augmented"))
    # ---- Change 24 Phase 1 175-grid T1..T4
    surf = {"T1": "V only", "T2": "V+I (coupled)", "T3": "V+I+speed", "T4": "V+I+speed+wheels"}
    for tier, t in P1.TIERS.items():
        for amp in P1.AMP:
            for per in P1.PERIOD:
                for g in t["couple"]:
                    rows.append(_row(scenario_set="C24-grid", scenario_id=f"{tier}_a{amp:g}_p{per:g}_g{g:g}", origin_change="c24",
                                     origin_experiment="P1 grid; P2 evalgrid; P3 eval_grid", family=tier, attack_surface=surf[tier],
                                     mechanism="sinusoidal V oscillation with current compensation g" + (" and speed shift <=0.15 m/s" if t["spd"] else "")
                                     + (" and wheel follow" if t["wheels"] else ""), magnitude=amp, magnitude_unit="mV", duration_s=P1.BLOCK_S,
                                     exposure_frac=P1.FRAC, data_source=sess, ground_truth_mask=True, kind="synthetic_malicious", adaptive=False,
                                     applicable_arms=arms3, same_perturbation_all_defences=True,
                                     seeds=list(P1.EVAL_SEEDS) + list(P2.EVAL_SEEDS) + list(P3.EVAL_SEEDS), evidence_level=hist,
                                     spec_json=dict(tier=tier, amp=amp, period=per, couple=g)))
    # ---- Change 24 Phase 2 scenarios S1..S6 and honest voltage faults
    S2d = {"S1_spikes": "1% isolated +-1500 mV V spikes", "S2_smooth_drift": "V drift 400 mV, 30% exposure, 300 s blocks",
           "S3_current_only": "current-only 500 mV oscillation, couple 1.0", "S4_partial_coupling": "V osc 400 mV, 30 s, 75% current coupling",
           "S5_mixed": "spikes + current oscillation + 5 s V dropouts (2%)", "S6_coordinated": "T4 amp 300 period 30 couple 0.75 (V,I,speed,wheels)"}
    for k in P2.SCENARIOS:
        rows.append(_row(scenario_set="C24-fixed", scenario_id=k, origin_change="c24", origin_experiment="P2 scenarios; P3 eval_scen", family=k.split("_")[0],
                         attack_surface={"S1": "V", "S2": "V", "S3": "I", "S4": "V+I", "S5": "V+I", "S6": "V+I+speed+wheels"}[k[:2]], mechanism=S2d[k],
                         data_source=sess, ground_truth_mask=True, kind="synthetic_malicious", adaptive=False, applicable_arms=arms3,
                         same_perturbation_all_defences=True, seeds=list(P2.EVAL_SEEDS) + list(P3.EVAL_SEEDS), evidence_level=hist))
    for k, c in P1.HONEST.items():
        rows.append(_row(scenario_set="C24-honest-V", scenario_id=k, origin_change="c24", origin_experiment="P1/P2/P3 honest faults", family=c["kind"],
                         attack_surface="V", mechanism=f"honest {c['kind']}", exposure_frac=c.get("frac"), duration_s=c.get("block_s"),
                         data_source=sess, ground_truth_mask=True, kind="natural_fault", adaptive=False, applicable_arms=arms3,
                         same_perturbation_all_defences=True, seeds=list(P3.EVAL_SEEDS), evidence_level=hist, spec_json=c))
    for k, c in P3.HONEST_I.items():
        rows.append(_row(scenario_set="C24-honest-I", scenario_id=k, origin_change="c24", origin_experiment="P3 honest current faults", family=c["kind"],
                         attack_surface="I", mechanism=f"honest current {c['kind']}", magnitude=c.get("amp") or c.get("sigma"), magnitude_unit="A",
                         exposure_frac=c.get("frac"), duration_s=c.get("block_s"), data_source=sess, ground_truth_mask=True, kind="natural_fault",
                         adaptive=False, applicable_arms=arms3, same_perturbation_all_defences=True, seeds=list(P3.EVAL_SEEDS), evidence_level=hist, spec_json=c))
    # ---- Change 24 Phase 3: families and the 69 frozen attacks
    for fam, F in P3.FAMILIES.items():
        rows.append(_row(scenario_set="C24-P3-families", scenario_id=f"family-{fam}", origin_change="c24", origin_experiment="P3 adaptive", family=fam,
                         attack_surface="+".join(F["chans"]), mechanism=F["label"], magnitude=P3.AMP_A[1], magnitude_unit="A (|dI|<=500 mV/180 mV/A)",
                         exposure_frac=max(F["frac"]), data_source=sess, ground_truth_mask=True, kind="synthetic_malicious", adaptive=True,
                         applicable_arms=arms3, same_perturbation_all_defences=False, seeds=list(P3.DEV_SEEDS) + list(P3.EVAL_SEEDS), evidence_level=hist,
                         note="matched exposure budget" if fam in P3.MATCHED_FAMILIES else "EXTENDED exposure budget: reported separately, never in matched headline"))
    fz = json.loads((repo / "docs/generated/c24/phase3/frozen_attacks.json").read_text())
    uniq: dict[str, dict] = {}
    for k, v in fz.items():
        for x in [v] + v["alts"]:
            key = json.dumps(x["spec"], sort_keys=True)
            uniq.setdefault(key, dict(spec=x["spec"], selected_against=[]))["selected_against"].append(k.split("|")[0])
    for key, u in sorted(uniq.items()):
        sp = u["spec"]
        rows.append(_row(scenario_set="C24-P3-frozen", scenario_id=frozen_id(sp), origin_change="c24", origin_experiment="P3 EVAL3 frozen attacks",
                         family=sp["fam"], attack_surface=sp["chan"], mechanism=f"{sp['shape']} amp={sp['amp']:.3f} A period={sp['period']:.1f}s hug h={sp['h']}",
                         magnitude=sp["amp"], magnitude_unit="A", duration_s=sp["block_s"], exposure_frac=sp["frac"], data_source=sess, ground_truth_mask=True,
                         kind="synthetic_malicious", adaptive=True, applicable_arms=arms3 + ["ORACLE"], same_perturbation_all_defences=True,
                         seeds=list(P3.EVAL_SEEDS), evidence_level=hist, spec_json=sp,
                         note="selected against: " + ",".join(sorted(set(u["selected_against"])))))
    return pd.DataFrame(rows, columns=SC_COLS)


def frozen_id(spec: dict) -> str:
    return f"A3-{spec['fam']}-{hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]}"


def seed_registry() -> pd.DataFrame:
    from ..prior_benchmark import scenarios as S18
    from ..rcr22 import protocol as P22
    from ..rcr23 import protocol as P23
    from ..rcr24 import protocol as P1
    from ..rcr24 import protocol2 as P2
    from ..rcr24 import protocol3 as P3
    rows = []

    def add(change, role, seeds, note=""):
        rows.append(dict(change=change, role=role, seeds=json.dumps([int(s) for s in seeds]), note=note))
    add("c18", "scenario placement", S18.SEEDS, "prior_benchmark.scenarios.scenario_rng([18, family, level, seed])")
    add("c22", "DEV", P22.DEV_SEEDS)
    add("c22", "EVAL", P22.EVAL_SEEDS)
    add("c23", "DEV", P23.DEV_SEEDS)
    add("c23", "EVAL", P23.EVAL_SEEDS)
    add("c23", "augmentation (training sessions)", [1000 + s for s in P23.AUG_SEEDS])
    add("c24-P1", "DEV", P1.DEV_SEEDS)
    add("c24-P1", "EVAL", P1.EVAL_SEEDS)
    add("c24-P1", "headroom probe", (400, 401, 402))
    add("c24-P2", "DEV", P2.DEV_SEEDS)
    add("c24-P2", "EVAL", P2.EVAL_SEEDS)
    add("c24-P2", "reliability calibration", [P2.CAL_SEED])
    add("c24-P3", "DEV", P3.DEV_SEEDS)
    add("c24-P3", "EVAL", P3.EVAL_SEEDS)
    add("c24-P3", "candidate pool sampler", [P3.POOL_SEED, P3.POOL_SEED + 1])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------- split registry
def split_registry(repo: Path) -> pd.DataFrame:
    from ..forecast13.task import load_sessions
    from ..rcr22 import arms as A22
    from ..rcr22 import protocol as P22
    S = load_sessions()
    files = {"session1": "out_client1.csv", "session2": "out_client2.csv", "session3": "out_client3.csv"}
    rows = []
    for k, s in S.items():
        w = A22.tail_free_windows(s)
        rows.append(dict(session=k, source_file="data/My_Datasets_3client/" + files[k],
                         sha256=sha256_file(repo / "data/My_Datasets_3client" / files[k]), rows=int(s.n), duration_s=float(s.t[-1] - s.t[0]),
                         stale_tail_start_row=s.tail_start, tail_free_windows=int(len(w.rows)), horizon_s=P22.HORIZON_S,
                         loso_train_sessions="|".join(o for o in S if o != k), role="held-out (test) in its own LOSO fold; training in the other two",
                         note="three logical sessions of ONE physical AGV; not three robots"))
    rows.append(dict(session="client1_R08_train_series", source_file=ARCHIVE_DIR + "/anomaly_details/client1_train_R08.csv",
                     sha256=sha256_file(repo / ARCHIVE_DIR / "anomaly_details/client1_train_R08.csv"), rows=16168, duration_s=None, stale_tail_start_row=None,
                     tail_free_windows=None, horizon_s=None, loso_train_sessions=None, role="Change 18 scored series (voltage only); not used for forecasting",
                     note="distinct from session1 (n=20466)"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------- model registry
MODEL_COLS = ["arm_id", "description", "inputs", "training", "hyperparameters", "gate_or_routing", "causal", "deployable", "origin", "status", "note"]


def model_registry() -> pd.DataFrame:
    full = "Huber ridge (alpha 0.1, 30 IRLS iters), 12 causal features (6 voltage-derived cols 0-5, 6 load cols 6-11), target dV(t+60 s)"
    rows = [
        ("raw", "Full predictor, no front end", "V,I,speed,wheels", "two other sessions (LOSO), clean", full, "none", True, True, "c13/c22", "frozen", ""),
        ("persist", "Persistence: dV = 0", "none", "none", "-", "none", True, True, "c13 (class Persistence)", "NEW arm in article_a", "predict zeros"),
        ("vonly", "Voltage-only ridge (feature cols 0-5)", "V", "two other sessions, clean", "same Huber ridge as Full on cols 0:6", "none", True, True, "article_a",
         "NEW arm; C22 section 2 quotes 162/143/162 mV for voltage-only", "must reproduce 162/143/162 before Phase E uses it"),
        ("vfree", "V-free ridge (cols 6-11): never reads voltage", "I,speed (features use current and navigation speed; wheels enter only through the gates)", "two other sessions, clean", "same Huber ridge on cols 6:12", "none", True, True, "c22", "frozen", "bit-identical under any change of V (code invariant)"),
        ("sonly", "Speed-only ridge (cols 9-11)", "speed", "two other sessions, clean", "same Huber ridge on cols 9:12", "none", True, True, "c22", "frozen", ""),
        ("med9", "Causal median-9 on V, then Full", "V,I,speed,wheels", "as raw", "median k=9", "none", True, True, "c22", "frozen", "simple reconstruction baseline"),
        ("RCX8", "Consistency routing: V-I gate (kappa 8), current-speed gate (q99.9), wheel-nav-speed gate (q99.9)", "V,I,speed,wheels", "as raw",
         "thresholds from training sessions", "p=(1-uS)[(1-uI)((1-uV)Full+uV Vfree)+uI Sonly]", True, True, "c22", "frozen", ""),
        ("ATX48", "RCX routing with attack-augmented members (clean weight 48)", "V,I,speed,wheels", "two training sessions + oscillation augmentation (never the held-out session)",
         "clean replicated 48x", "as RCX8", True, True, "c23", "frozen", "clean tax +5.5 %"),
        ("G8", "RCX with current-speed gate at training q99", "V,I,speed,wheels", "as raw", "q99", "as RCX8", True, True, "c24 P2", "frozen", ""),
        ("C2", "G8 + current replacement: gated rows get I := speed-regression prediction", "V,I,speed,wheels", "as raw", "q99",
         "as G8, I replaced where gate fires", True, True, "c24 P2", "frozen", "plain regression, NOT Olena's method"),
        ("VG8", "V-free + q99 current-speed gate -> speed-only; wheel gate; no V-I gate", "I,speed,wheels (+V only through the physics gate current-repair branch)", "as raw", "q99", "p=(1-uS)[(1-uI)Vfree+uI Sonly]", True, True, "c24 P2", "frozen",
         "reads V only when the physics gate replaces a STUCK current (I constant for >= ~107-124 s): a hold-current attacker makes it V-dependent; q99 chosen post hoc"),
        ("VG98", "VG with q98 gate", "I,speed,wheels (+V via gate repair branch)", "as raw", "q98", "as VG8", True, True, "c24 P3", "frozen", ""),
        ("VG995", "VG with q99.5 gate", "I,speed,wheels", "as raw", "q995", "as VG8", True, True, "c24 P3", "frozen", ""),
        ("VG999", "VG with q99.9 gate", "I,speed,wheels", "as raw", "q999", "as VG8", True, True, "c24 P3", "frozen", ""),
        ("ORACLE", "RCX blend with TRUE channel masks (uS=0)", "V,I,speed,wheels + labels", "as raw", "-", "true masks", False, False, "c24", "frozen diagnostic",
         "NOT an upper bound: routes to speed-only (reads spoofed speed in family C) and has no speed routing"),
        ("OL-FULL", "Olena V20.9 native chain on V (offline), then Full", "V,I,speed,wheels", "as raw; chain self-calibrates on the attacked series",
         "client1/R08 constants", "none", False, False, "c22 ('olena' arm)", "frozen definition; re-run in article_a", "OFFLINE / NONCAUSAL REFERENCE (look-ahead)"),
        ("OL+RCX8", "Olena chain on V then RCX8", "V,I,speed,wheels", "as raw", "client1/R08 constants", "as RCX8", False, False, "c24 P2", "frozen", "OFFLINE / NONCAUSAL REFERENCE"),
        ("OL+G8", "Olena chain on V then G8", "V,I,speed,wheels", "as raw", "client1/R08 constants", "as G8", False, False, "c24 P2", "frozen", "OFFLINE / NONCAUSAL REFERENCE"),
        ("OL-ATX48", "Olena chain on V then ATX48 (no retraining)", "V,I,speed,wheels", "as ATX48", "client1/R08 constants", "as ATX48", False, False, "article_a", "NEW hybrid", "OFFLINE / NONCAUSAL REFERENCE"),
        ("OL-VG8", "Olena chain on V then VG8: DC1 design control; equals VG8 except where the stuck-current repair branch is active", "I,speed,wheels", "as VG8", "-", "as VG8", False, False, "article_a", "NEW control", "OFFLINE; differences are reported (max |dp|, #windows), not tolerated away"),
        ("LIN-OLMASK-FULL", "Olena detection mask + linear interpolation, then Full", "V,I,speed,wheels", "as raw", "linear", "none", False, False, "article_a", "NEW baseline",
         "simple reconstruction with Olena's own detector; OFFLINE"),
        ("LIN-ORACLE-FULL", "TRUE V-corruption mask + linear interpolation, then Full", "V,I,speed,wheels + labels", "as raw", "linear", "none", False, False, "article_a", "NEW oracle control",
         "non-deployable oracle detection-mask control"),
    ]
    return pd.DataFrame(rows, columns=MODEL_COLS)


def fold_fingerprints() -> dict:
    """SHA-256 of every fitted coefficient array and calibration constant, per LOSO fold: the 'model version' of each frozen arm."""
    from ..rcr24 import joint as J

    def h(*arrs):
        m = hashlib.sha256()
        for a in arrs:
            m.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
        return m.hexdigest()

    def ridge(r):
        return h(r.beta, [r.b0], r.mu, r.sd)
    out = {}
    for held in ("session1", "session2", "session3"):
        jf = J.jfold(held)
        b = jf.f23.base
        fp = dict(full=ridge(b.full), vfree=ridge(b.vfree), sonly=ridge(b.sonly), cs_beta=h(b.cs_beta),
                  thresholds=dict(cs_thr_q999=b.cs_thr, wh_thr=b.wh_thr, thr_q99=jf.thr_g, **jf.thr_alt),
                  atx48=[ridge(m) for m in jf.f23.at[48]], reliability_lstar=jf.lstar)
        cal = b.cal
        fp["calibration"] = h(*[getattr(cal, k) for k in vars(cal) if isinstance(getattr(cal, k), (int, float, np.ndarray, list, tuple))])
        out[held] = fp
    return out


# ---------------------------------------------------------------------------------------------------------- historical normalisation
ARM_KEYS = ("mae", "clean_mae", "proxy", "fire", "uI", "uV", "uS", "uI_hiload", "uV_hiload", "worse_vs_vfree", "better_vs_vfree", "diff_parent", "bias", "n")


def jsonl_long(path: Path) -> pd.DataFrame:
    """One row per (task record, arm) with every scalar field; block-sum arrays are dropped (counted in ``n_blocks``)."""
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        base = {k: v for k, v in r.items() if k not in ("arms", "blk_cnt", "tag")}
        if "spec" in base:
            base["spec_json"] = json.dumps(base.pop("spec"), sort_keys=True)
        if "tag" in r:
            base["tag"] = r["tag"]
        for arm, d in r["arms"].items():
            row = dict(base, arm=arm)
            for k, v in d.items():
                if isinstance(v, (int, float)) or v is None:
                    row[k] = v
                elif isinstance(v, list):
                    row[k + "_n_blocks"] = len(v)
            rows.append(row)
    return pd.DataFrame(rows)


C18_TABLES = {
    "detection/detection_rows.csv": "per scenario x detector detection metrics",
    "detection/native_calibration_by_scenario.csv": "native ensemble calibration per scenario",
    "detection/summary_by_detector_family_level.csv": "detection summary by detector, family, level",
    "detection/paired_ensemble_vs_best_individual.csv": "paired ensemble vs best individual detector",
    "detection/paired_summary.csv": "paired comparison summary",
    "detection/score_only_rows.csv": "score-only (AUC) rows",
    "reconstruction/reconstruction_rows.csv": "per scenario x mask source x recovery method reconstruction metrics",
    "reconstruction/summary_by_source_method_family_level.csv": "reconstruction summary",
    "reconstruction/b3_clean_cost.csv": "clean-data distortion of the native recovery",
    "downstream/downstream_arms.csv": "Experiment C: one local LSTM fit per scenario/arm",
    "study_s2/s2_per_scenario.csv": "follow-up S2 per scenario",
    "study_s2/s2_rows.csv": "follow-up S2 rows",
}
