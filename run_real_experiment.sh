#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
python - <<'PY'
import mani_skill, gymnasium, sklearn
print('ManiSkill import: OK')
PY
python experiment.py collect --out results/check.npz --episodes 5 --seed-base 900000
python physics_report.py --datasets results/check.npz --out results/check_summary.json
python experiment.py collect --out results/train.npz --episodes 200 --seed-base 0
python experiment.py collect --out results/val.npz --episodes 60 --seed-base 100000
python experiment.py collect --out results/test.npz --episodes 60 --seed-base 200000
python physics_report.py --datasets results/train.npz results/val.npz results/test.npz --out results/physics_summary.json
python experiment.py train --train results/train.npz --val results/val.npz --test results/test.npz --out results/models
python experiment.py evaluate --models results/models --out results/val_rollout --episodes 30 --seed-base 300000 --thresholds 0.3 0.5 0.7
python select_thresholds.py --validation results/val_rollout/decision_metrics.json --out results/selected_thresholds.json
python - <<'PY'
import json, subprocess
thresholds=json.load(open('results/selected_thresholds.json'))
cmd=['python','experiment.py','evaluate','--models','results/models','--out','results/test_rollout','--episodes','60','--seed-base','400000','--thresholds',*[str(x) for x in thresholds['thresholds']]]
print('Running held-out evaluation:', ' '.join(cmd),flush=True)
subprocess.run(cmd,check=True)
PY
python physics_report.py --datasets results/train.npz results/val.npz results/test.npz --prediction results/models/prediction_metrics.json --decision results/test_rollout/decision_metrics.json --out results/FINAL_REAL_PHYSICS_REPORT.json
printf '\nREAL-PHYSICS RESULTS: results/FINAL_REAL_PHYSICS_REPORT.json\n'
