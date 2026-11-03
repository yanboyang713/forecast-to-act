#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python
fi
mkdir -p results
"$PYTHON" - <<'PY'
import mani_skill, gymnasium, sklearn
print('ManiSkill import: OK')
PY
"$PYTHON" experiment.py collect --out results/check.npz --episodes 5 --seed-base 900000
"$PYTHON" physics_report.py --datasets results/check.npz --out results/check_summary.json
"$PYTHON" experiment.py collect --out results/train.npz --episodes 200 --seed-base 0
"$PYTHON" experiment.py collect --out results/val.npz --episodes 60 --seed-base 100000
"$PYTHON" experiment.py collect --out results/test.npz --episodes 60 --seed-base 200000
"$PYTHON" physics_report.py --datasets results/train.npz results/val.npz results/test.npz --out results/physics_summary.json
"$PYTHON" experiment.py train --train results/train.npz --val results/val.npz --test results/test.npz --out results/models
"$PYTHON" experiment.py evaluate --models results/models --out results/val_rollout --episodes 30 --seed-base 300000 --thresholds 0.3 0.5 0.7
"$PYTHON" select_thresholds.py --validation results/val_rollout/decision_metrics.json --out results/selected_thresholds.json
# Evaluate the predeclared threshold grid on test as secondary comparisons; the
# primary policy remains the validation-selected no-intervention baseline.
"$PYTHON" experiment.py evaluate --models results/models --out results/test_rollout --episodes 60 --seed-base 400000 --thresholds 0.3 0.5 0.7
"$PYTHON" physics_report.py --datasets results/train.npz results/val.npz results/test.npz --prediction results/models/prediction_metrics.json --decision results/test_rollout/decision_metrics.json --selection results/selected_thresholds.json --out results/FINAL_REAL_PHYSICS_REPORT.json
"$PYTHON" plot_results.py --results results --out results/figures
printf '\nREAL-PHYSICS RESULTS: results/FINAL_REAL_PHYSICS_REPORT.json\n'
