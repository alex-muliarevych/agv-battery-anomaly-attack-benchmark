# Change 30 protocol — Olena Final V2 revalidation, cross-method benchmark, hybrid

Run id: `c30-r1-20261124`. Root: `research_artifacts/olena-new-benchmark/change30-final-v2/` (= C30).
Author: Oleksandr Muliarevych. Branch `research/olena-new-anomaly-benchmark`.
Code: `src/agv_fl_security/olena30/` (new package), tests `tests/test_olena30_*.py`.
Python 3.13, `PYTHONPATH=<worktree>/src`, CPU only.

## Frozen inputs (hash-verified)
- Final V2 notebook `.research-inputs/Anomaly&FL_Final_v2.ipynb` sha256 `a586c1591c23b407a45a82272939a66cb05c583b0877f1bea2a0c028e68944a3`
  (identical copy in `~/Downloads`); snapshot `C30/native_notebook_snapshot/` (read-only).
  Code cell 1 extracted verbatim -> `cell1_source.py` sha256 `cf4a3fde44b31b11f22cb33854073cd75c323ccea552772b6824a7009af85b29`.
  Cells 4-6 are Colab Drive/zip/gallery cells: NOT executed. Embedded outputs are all "Output hidden" -> there are NO
  embedded numeric references for V2; parity can only be internal (re-run determinism) and against Change 29 where
  the algorithm is unchanged.
- Old notebook (Change 29) sha256 `7c181f9c…7916`, cell0 `dc4056f3…3774`; Change 29 archive `r1-20261122/` is READ-ONLY.
- Data `data/My_Datasets_3client/` (hashes as in `olena29/native_loader.py`, unchanged).

## Threat model (kept separate in every table)
G1 honest sensor faults; G2 malicious sensor-data modification (oblivious and, separately, adaptive);
G3 model-update poisoning by at most 1 of 3 clients. Scope assumption: no attacker falsifies arbitrary telemetry AND
updates simultaneously. The 3 clients are 3 sessions of ONE AGV, not 3 independent robots.

## Evaluation splits
- DEV  = Change 29 `dev` placements (`r1-20261122/protocols/synthetic_freeze.json`), clients 1 and 3.
- TEST = Change 29 `test` placements (same file). Used for Phase A (Olena V2 vs C29) and Phase B independent results.
  NOTE: TEST was already observed for Olena's C29 detectors; it is therefore NOT used to select hybrids.
- CONFIRM = new placements generated once with a fresh seed (frozen in `protocols/confirm_freeze.json` BEFORE any
  method is evaluated on them). Used only for the frozen final candidates (Phase C1). Never re-tuned.
- Natural control: client-2 discharge knee (no injection) and clean raw data (false positives only).
- Hybrid / routing / threshold choices: DEV only, recorded in `protocols/hybrid_freeze.json` before TEST/CONFIRM.

## Causality labels
- `RETRO-WINDOW`: decisions for window k use all 600 points of window k (native: full-window median/MAD/IQR,
  centered rolling windows, right repair anchors, same-window clean mask). Available online only at window end
  (batch latency <= 600 samples); never called pointwise-causal.
- `CAUSAL-POINT`: every decision/prediction at t uses only samples <= t-1 (or <= t for a detector flagging t).
- Every table states its label.

## Statistics
Paired by (client, window, placement, seed). Unit of replication = window (block), never row.
Bootstrap: SUPERSEDED by amendment A30-1 (`stats_amendment_A30-1.md`: seeds with replacement + per-client circular block bootstrap of windows, L = 3, shared across seeds; 2000 draws, rng 30030). The original "seeds, then windows independently per seed" design was found over-narrow at Gate A. 3 seeds x 1 AGV -> CIs are optimistic;
no claims about other robots. Exploratory vs confirmatory kept separate.

## Stage gates
A0 audit -> A1 native V2 (smoke, then 3 modes x 3 seeds) -> A2 spikes -> A3 clean baselines -> A4 detection/repair
-> A5 FL impact -> Gate A review -> B0 portability -> B1 harness -> B2 our methods -> B3 DEV hybrid screen ->
freeze -> C1 CONFIRM -> C2/C3 stats & ablations -> C4 figures -> C5 claims -> C6 adversarial review -> D handoff.

## Amendment log (appended; the body above was edited in place once — disclosed here)
| # | UTC | change | sha256 before -> after |
|---|---|---|---|
| P1 | 2026-11-24 (after the DEV freeze and after the CONFIRM run; mtime 02:56:32 local) | "Statistics" paragraph: the original bootstrap sentence "Hierarchical bootstrap: seeds, then windows (2000 draws, rng 30030)." was replaced by a pointer to amendment A30-1 (`stats_amendment_A30-1.md`). No other text changed. The DEV freeze (`hybrid_freeze.json`) recorded the pre-edit hash; it is NOT edited. | 6390d8de1abdccace67f34be40d79462f1ea2cdd37b87b1086be35a7651a3fd9 -> 3dbc94e2d3c12accdce2fd7fb06837981b7ed9489ad04fb2c450e25e35b48ab2 |
| P2 | 2026-11-24 | this amendment log appended (hash of the file after appending is listed in `tests/test_olena30_hybrid.py::AMENDED_PROTOCOL_SHA256`) | 3dbc94e2d3c12accdce2fd7fb06837981b7ed9489ad04fb2c450e25e35b48ab2 -> (see test) |
Same session: `src/agv_fl_security/olena30/stats_blocks.py` was edited (ratio-column de-duplication bug fix, unit test added) after
an independent check found the bug; point estimates are unaffected (CONFIRM hypotheses (a)/(b) reproduced exactly by the C6 review with
the current file).
