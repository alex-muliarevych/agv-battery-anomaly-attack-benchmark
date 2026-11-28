"""Non-destructive bridge to Olena's V7 notebook (change 01, slice 2).

`reference/olena/` stays read-only: the notebook is SHA256-checked, the code cells
before the execution cell are exec'd into a fresh in-memory namespace, and nothing
is written back. The instrumented variant rebinds exactly one V7 name,
`average_weights`, so the server applies sample-weighted FedAvg of *deltas*
through `agv_fl_security.aggregation` instead of averaging absolute weights.

Requires the optional `v7` extra (TensorFlow, scikit-learn, scipy, matplotlib).
No attacks are injected here. Side effect: exec'ing V7 changes process-wide state
(`warnings.filterwarnings('ignore')`, `PYTHONHASHSEED`, TF seeds/op determinism).
"""
import contextlib
import hashlib
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..aggregation import AggregationConfig, aggregate
from ..attacks import AttackConfig
from ..bridge import apply_delta, compute_delta
from ..domain import ClientUpdate
from ..influence import aggregation_weights, leave_one_out_influence, summarize_by_label
from ..treatment import AttackBudget, TreatmentState, apply_treatment, treatment_metadata

ROOT = Path(__file__).resolve().parents[3]
V7_NOTEBOOK = ROOT / "reference/olena/V7_federated_lstm_battery_adaptive_cleaning_ledger.ipynb"
V7_SHA256 = "149df3b2cde4a45789959bb5ffcd37102b6f077bf612aa31128a5130914755e7"
EXECUTION_MARKER = "V7 EXECUTION"
# Same-start: both paths sum in float64 and round once to float32; the bound is
# ~1 ULP of the largest |weight|, i.e. <=1e-6 only while |w| < ~8 (recorded per run).
FLOAT32_TOLERANCE = 1e-6
# Trajectory thresholds are EMPIRICAL (one seed, CPU, TF 2.21): rounding differences
# propagate through later local training, so they are a regression guard, not a bound.
TRAJECTORY_WEIGHT_TOLERANCE = 2e-6
TRAJECTORY_MAE_TOLERANCE_MV = 0.001


def source_fingerprint() -> str:
    """SHA256 over the package sources that executed; runs are comparable only if equal."""
    h = hashlib.sha256()
    for f in sorted((ROOT / "src/agv_fl_security").rglob("*.py")):
        h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def load_v7(notebook: Path = V7_NOTEBOOK, expected_sha256: str = V7_SHA256) -> dict:
    """Execute V7 definition cells (V5 base + V6/V7 hardening patches) in a new namespace."""
    raw = Path(notebook).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{notebook}: SHA256 differs from the pinned V7 reference")
    cells = ["".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
    stop = next(i for i, src in enumerate(cells) if EXECUTION_MARKER in src)
    ns = {"__name__": "v7_reference"}
    with contextlib.redirect_stdout(io.StringIO()):
        for i, src in enumerate(cells[:stop]):
            exec(compile(src, f"{Path(notebook).name}#code{i}", "exec"), ns)
    if not ns.get("HAS_TF"):
        raise RuntimeError("TensorFlow is not importable; install the optional 'v7' extra")
    return ns


def _recording(base):
    class Recorded(base):
        """Snapshot the global model right after V7 `set_weights`, before evaluation."""

        def _evaluate(self, rnd, used, updates, alphas):
            self.global_snapshots = getattr(self, "global_snapshots", [])
            self.global_snapshots.append(self.global_model.get_weights())
            return super()._evaluate(rnd, used, updates, alphas)

    return Recorded


def reference_experiment(ns: dict):
    return _recording(ns["Experiment"])


def delta_experiment(ns: dict, agg: AggregationConfig = AggregationConfig("fedavg"),
                     treatment: TreatmentState | None = None):
    """Rebind `average_weights` in *this* namespace to the delta path; return the class.

    With `treatment`, model poisoning is applied to the honest deltas after local fit
    and before aggregation; ground-truth label rows are appended to `update_log`.
    """
    v7_average = ns["average_weights"]
    state = {}

    class DeltaExperiment(_recording(ns["Experiment"])):
        def _aggregation_weights(self, updates):
            alphas = super()._aggregation_weights(updates)
            state.update(exp=self, updates=updates)
            return alphas

    def delta_average_weights(weight_lists, alphas):
        exp, updates = state.pop("exp"), state.pop("updates")
        if len(updates) != len(weight_lists) or not all(
                u["weights"] is w for u, w in zip(updates, weight_lists)):
            raise RuntimeError("aggregation call does not match the recorded client updates")
        n = np.array([u["n"] for u in updates], dtype=np.float64)
        a = np.asarray(alphas, dtype=np.float64)
        if not np.allclose(a / a.sum(), n / n.sum(), rtol=0, atol=1e-12):
            raise NotImplementedError("only V7 sample-weighted FedAvg alphas are bridged")
        global_weights = exp.global_model.get_weights()  # same-start snapshot for all clients
        rnd = len(exp.history)
        client_updates, log = [], []
        for u in updates:
            delta, _ = compute_delta(global_weights, u["weights"])
            client_updates.append(ClientUpdate(u["client"], rnd, delta, int(u["n"])))
            files = exp.dm.client_files[u["client"]]
            log.append({"client": u["client"], "num_examples": int(u["n"]),
                        "source_file": Path(files[rnd % len(files)]).name,
                        "delta_l2": float(np.linalg.norm(delta)),
                        "honest_delta_sha256": sha256(delta.tobytes()).hexdigest()})
        submitted, labels = (apply_treatment(client_updates, treatment) if treatment
                             else (client_updates, None))
        new = apply_delta(global_weights, aggregate(submitted, agg))
        # Slice 4 descriptive diagnostics on SUBMITTED updates (no reject decision, no FPR).
        compromised = (set(treatment.budget.compromised_clients)
                       if treatment and treatment.attack.kind != "none" else set())
        influence = leave_one_out_influence(submitted, agg)
        diagnostics = {"influence": influence,
                       "influence_by_label": summarize_by_label(influence, compromised),
                       "weights_or_clip_factors": aggregation_weights(submitted, agg)}
        # V7's own average is FedAvg of the HONEST weights: comparable only for FedAvg with
        # nothing altered.
        diff = None
        if agg.name == "fedavg" and all(s is h for s, h in zip(submitted, client_updates)):
            old = v7_average(weight_lists, alphas)
            diff = max(float(np.max(np.abs(np.asarray(x, np.float32).astype(np.float64)
                                           - np.asarray(y, np.float32).astype(np.float64))))
                       for x, y in zip(new, old))
        exp.update_log = getattr(exp, "update_log", [])
        exp.update_log.append({"round": rnd + 1, "aggregator": agg.name, "clients": log,
                               "attack_labels": labels, "diagnostics": diagnostics,
                               "max_abs_diff_vs_v7_average_float32": diff})
        return new

    ns["average_weights"] = delta_average_weights
    return DeltaExperiment


def _max_diff(a: list, b: list) -> float:
    return max(float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))))
               for x, y in zip(a, b))


def _execute(data_dir: Path, out_dir: Path, experiment: str, seed: int, rounds: int,
             local_epochs: int, overrides: dict, make_cls, before_run=None) -> dict:
    """One V7 run in a fresh namespace; identical config construction for every arm.

    `before_run(exp)` validates the constructed experiment before any training starts.
    """
    ns = load_v7()
    ns["tf"].config.experimental.enable_op_determinism()
    cfg = ns["make_cfg"](**{**ns["EXPERIMENTS"][experiment], "datasets_path": str(data_dir),
                            "results_root": str(out_dir), "rounds": rounds,
                            "local_epochs": local_epochs, "seed": seed, **overrides})
    exp = make_cls(ns)(cfg, experiment)
    if before_run is not None:
        before_run(exp)
    summary = exp.run()
    return {"exp": exp, "summary": summary, "tf": ns["tf"].__version__}


def run_parity(data_dir: Path, out_root: Path, experiment: str = "F1_adaptive_fedavg",
               seed: int = 0, rounds: int = 5, local_epochs: int = 1, **overrides) -> dict:
    """Run reference V7 and delta-instrumented V7 with identical config/seed; compare."""
    runs = {mode: _execute(data_dir, Path(out_root) / mode, experiment, seed, rounds,
                           local_epochs, overrides, make)
            for mode, make in (("reference", reference_experiment), ("delta", delta_experiment))}
    ref, dlt = runs["reference"]["exp"], runs["delta"]["exp"]
    per_round = []
    for i, (hr, hd) in enumerate(zip(ref.history, dlt.history)):
        per_round.append({"round": i + 1,
                          "global_weights_max_abs_diff": _max_diff(ref.global_snapshots[i],
                                                                   dlt.global_snapshots[i]),
                          "mae_mean_reference_mv": hr["mae_mean"],
                          "mae_mean_delta_mv": hd["mae_mean"],
                          "mae_mean_abs_diff_mv": abs(hr["mae_mean"] - hd["mae_mean"])})
    agg_hashes = {m: [e["payload"]["global_model_hash"] for e in runs[m]["exp"].ledger.chain
                      if e["kind"] == "AGG"] for m in runs}
    in_run = [r["max_abs_diff_vs_v7_average_float32"] for r in dlt.update_log]
    max_w = max(r["global_weights_max_abs_diff"] for r in per_round)
    max_mae = max(r["mae_mean_abs_diff_mv"] for r in per_round)
    largest_weight = max(float(np.max(np.abs(w))) for s in ref.global_snapshots for w in s)
    return {"run_type": "V7_PARITY_NO_ATTACK", "experiment": experiment, "seed": seed,
            "rounds": rounds, "local_epochs": local_epochs, "overrides": overrides,
            "v7_notebook_sha256": V7_SHA256, "tensorflow": runs["reference"]["tf"],
            "op_determinism": True, "tolerance_float32_abs": FLOAT32_TOLERANCE,
            "largest_abs_global_weight": largest_weight,
            "float32_ulp_at_largest_weight": float(np.spacing(np.float32(largest_weight))),
            "trajectory_tolerances_empirical": {"weights_abs": TRAJECTORY_WEIGHT_TOLERANCE,
                                                "mae_mean_mv": TRAJECTORY_MAE_TOLERANCE_MV},
            "trajectory_weights_max_abs_diff": max_w,
            "trajectory_within_tolerance": max_w <= TRAJECTORY_WEIGHT_TOLERANCE,
            "mae_mean_max_abs_diff_mv": max_mae,
            "mae_within_tolerance": max_mae <= TRAJECTORY_MAE_TOLERANCE_MV,
            "client_files": {c: [Path(p).name for p in fs] for c, fs in ref.dm.client_files.items()},
            "same_start_aggregation_max_abs_diff": max(in_run),
            "same_start_within_tolerance": max(in_run) <= FLOAT32_TOLERANCE,
            "ledger_global_hash_equal_per_round": [a == b for a, b in
                                                   zip(agg_hashes["reference"], agg_hashes["delta"])],
            "per_round": per_round, "delta_update_log": dlt.update_log,
            "summaries": {m: runs[m]["summary"] for m in runs}}


def require_client(exp, client_id: str) -> None:
    if client_id not in exp.clients:
        raise ValueError(f"unknown attacker {client_id}; clients are {exp.clients}")


def run_treatment(data_dir: Path, out_root: Path, attack: AttackConfig,
                  experiment: str = "F1_adaptive_fedavg", seed: int = 0, rounds: int = 5,
                  local_epochs: int = 1, agg: AggregationConfig = AggregationConfig("fedavg"),
                  **overrides) -> dict:
    """Clean control and one poisoning treatment, both delta-bridged, identical config/seed."""
    if attack.kind == "none":
        raise ValueError("treatment needs an attack; the clean control is run automatically")
    if not 0 <= attack.start_round < rounds:
        raise ValueError(f"start_round must be in [0, {rounds}) (0-based); got {attack.start_round}")
    arms = {"control": TreatmentState(AttackConfig("none", attack.client_id), AttackBudget(())),
            "treatment": TreatmentState(attack, AttackBudget((attack.client_id,)))}
    runs = {name: _execute(data_dir, Path(out_root) / name, experiment, seed, rounds,
                           local_epochs, overrides,
                           lambda ns, st=state: delta_experiment(ns, agg, st),
                           before_run=lambda exp: require_client(exp, attack.client_id))
            for name, state in arms.items()}
    logs = {name: runs[name]["exp"].update_log for name in runs}
    per_round = []
    for i, (hc, ht) in enumerate(zip(runs["control"]["exp"].history,
                                     runs["treatment"]["exp"].history)):
        hashes = {name: {c["client"]: c["honest_delta_sha256"] for c in logs[name][i]["clients"]}
                  for name in logs}
        per_round.append({
            "round": i + 1,
            "honest_updates_identical_to_control": hashes["control"] == hashes["treatment"],
            "mae_mean_control_mv": hc["mae_mean"], "mae_mean_treatment_mv": ht["mae_mean"],
            "mae_worst_control_mv": hc["mae_worst"], "mae_worst_treatment_mv": ht["mae_worst"],
            "per_client_mae_control_mv": {c: m["mae"] for c, m in hc["clients"].items()},
            "per_client_mae_treatment_mv": {c: m["mae"] for c, m in ht["clients"].items()},
            "attack_labels": logs["treatment"][i]["attack_labels"]})
    start = attack.start_round  # 0-based: rounds before and including it share the same start
    return {"run_type": "V7_TREATMENT_ENGINEERING_NOT_SCIENTIFIC_EVIDENCE",
            "experiment": experiment, "seed": seed, "rounds": rounds,
            "local_epochs": local_epochs, "aggregator": agg.name, "overrides": overrides,
            "v7_notebook_sha256": V7_SHA256, "tensorflow": runs["control"]["tf"],
            "op_determinism": True, "source_fingerprint": source_fingerprint(),
            "treatment": treatment_metadata(arms["treatment"]),
            "client_files": {c: [Path(p).name for p in fs]
                             for c, fs in runs["control"]["exp"].dm.client_files.items()},
            "pre_attack_honest_updates_identical": all(
                r["honest_updates_identical_to_control"] for r in per_round[:start + 1]),
            "non_target_updates_untouched": all(
                not lab["update_changed"] for r in per_round for lab in r["attack_labels"]
                if lab["client"] != attack.client_id),
            "caveats": ["single seed and single attack setting",
                        "FedAvg only; robust comparators are slice 4",
                        "MAE differences are not a detection or robustness result"],
            "per_round": per_round,
            "summaries": {name: runs[name]["summary"] for name in runs}}
