#!/usr/bin/env bash
# Rebuild the evidence behind the article from the public inputs and compare it with the published files.
# Takes about five minutes on a laptop CPU. Run from the repository root after `pip install -r requirements.txt`.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
PY="${PYTHON:-python}"
C30=results/2-detection
C31=results/3-correction

step() { printf '\n== %s\n' "$*"; }

step "1/10 Download Olena Pavliuk's dataset and notebook and check their SHA-256"
$PY scripts/fetch_inputs.py

step "2/10 Check that the frozen code still matches the confirmation freeze"
$PY -c "from agv_fl_security.correction import freeze_guard as fg; r = fg.verify(); print('frozen files match:', r['ok'], '| fingerprint', r['code_fingerprint'])"

step "3/10 Regenerate every anomaly and attack overlay and check it against the frozen hashes"
$PY scripts/regenerate_overlays.py

step "4/10 Run the notebook pipeline (local_only, seed 42) that provides the LSTM checkpoint and the clean replay"
$PY -m agv_fl_security.detection.runner_native --mode local_only --seed 42 --threads 3 > /dev/null
$PY -m agv_fl_security.detection.detect_bench --stage clean --threads 2 > /dev/null

step "5/10 Voltage Cross-Check: calibration and detection on the development and test sets"
$PY -m agv_fl_security.detection.lvc --stage eval --threads 2 > /dev/null
git checkout -- $C30/our_methods/lvc/runtime.json  # timings only

step "6/10 Predeclared comparison on the confirmation set (recomputed from scratch)"
rm -rf $C30/hybrids/confirm/_parts
$PY -m agv_fl_security.detection.confirm_eval --stage eval --threads 2 > /dev/null
$PY -m agv_fl_security.detection.confirm_eval --stage assemble --threads 2 > /dev/null
git checkout -- $C30/hybrids/confirm/confirm_hash_check.json  # records the time of the check

step "7/10 Correction policies on the final confirmation set"
$PY -m agv_fl_security.correction.stage_a --set confirm31 --stage all --force --threads 2 > /dev/null
# the per-scenario files record the absolute output path and the run time; the results are compared below
git checkout -- $C31/stage_a/_parts $C31/stage_a/status_all.json

step "8/10 Exploratory, post hoc: reconstruction from the median-filtered voltage (Section 3.5)"
$PY -m agv_fl_security.correction.explore_vfilter > /dev/null

step "9/10 Statistics of the normal-behaviour model (Section 2.1.1)"
$PY article/normal_model_stats.py | tail -1

step "10/10 Tables, figures and the result dataset of the article"
$PY article/build_tables_figures.py > /dev/null
$PY article/make_tables_tex.py
$PY article/export_dataset.py > /dev/null

step "Published files that differ from the rebuilt ones (none expected)"
if git diff --quiet -- . ':!scripts' ':!README.md'; then
  echo "none: every regenerated registry, result table, figure and dataset file is identical"
else
  git diff --stat -- . ':!scripts' ':!README.md'
  exit 1
fi
