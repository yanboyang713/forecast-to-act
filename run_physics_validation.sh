#!/usr/bin/env bash
# Forecast-to-Act: staged physics validation. Run from the repository root
# after placing forecast_extensions.py there and installing ManiSkill/SAPIEN.
set -euo pipefail

PY="${PYTHON:-python}"
STAGE="${1:-pilot}"
MODELS="${MODELS_DIR:-results/temporal_trial_new}"
RUNROOT="${RUNROOT:-results/extension_staged}"

if [[ ! -f experiment.py || ! -f forecast_extensions.py ]]; then
  echo 'ERROR: Run from the Forecast-to-Act repository root with forecast_extensions.py copied into it.' >&2
  exit 2
fi

for m in current temporal temporal_rich temporal_large; do
  if [[ ! -f "$MODELS/$m.joblib" ]]; then
    echo "ERROR: Missing model $MODELS/$m.joblib" >&2
    exit 2
  fi
done

"$PY" - <<'PY'
import importlib
for x in ('mani_skill','sapien','gymnasium','joblib','sklearn','numpy'):
    try: mod=importlib.import_module(x)
    except Exception as exc:
        raise SystemExit(f'MISSING {x}: {exc}; install dependencies on a ManiSkill-capable machine')
    print(x, getattr(mod, '__version__', 'installed'))
PY

# Run a few real-physics episodes under ALL FOUR predictors and a forced
# reapproach action. Pilot checks simulator/controller compatibility, not efficacy.
if [[ "$STAGE" == pilot || "$STAGE" == full ]]; then
  echo '=== Real ManiSkill compatibility rollout ==='
  "$PY" experiment.py collect \
    --out "$RUNROOT/physics_compatibility_3.npz" --episodes 3 --seed-base 910000
  echo '=== Small closed-loop test: all four predictors, reapproach forced ==='
  "$PY" forecast_extensions.py evaluate \
    --models "$MODELS" --out "$RUNROOT/pilot_reapproach" \
    --episodes 3 --seed-base 920000 --modes current temporal temporal_rich temporal_large \
    --thresholds 0.0 --intervention reapproach --variant raw
  "$PY" - "$RUNROOT/pilot_reapproach/decision_metrics.json" <<'PY'
import json, sys
p=sys.argv[1]; data=json.load(open(p))
for key, metric in data.items():
    print(key, 'successes=',metric['successes'], '/',metric['episodes'],
          'interventions/episode=',metric['mean_interventions'],
          'cost=',metric['illustrative_cost'])
assert all(v['episodes']==3 for v in data.values())
assert len(data) == 5, 'Expected 4 models plus no-intervention control'
print('PASS: 15 real-physics policy episodes executed; results are PILOT ONLY.')
PY
fi

if [[ "$STAGE" == full ]]; then
  echo '=== Offline equal-time evaluation of existing held-out physics trajectories ==='
  "$PY" forecast_extensions.py prediction \
    --models "$MODELS" --dataset results/test_new.npz \
    --out "$RUNROOT/prediction_equal_time.json" --anchors 5 10 15 --n-boot 1000
  echo '=== Fresh closed-loop validation, do not tune on test ==='
  "$PY" forecast_extensions.py evaluate \
    --models "$MODELS" --out "$RUNROOT/val_reapproach" \
    --episodes 30 --seed-base 800000 \
    --thresholds 0.2 0.35 0.5 0.65 --intervention reapproach --variant raw
  "$PY" forecast_extensions.py select \
    --validation-metrics "$RUNROOT/val_reapproach/decision_metrics.json" \
    --out "$RUNROOT/selected_reapproach.json"
  echo '=== Fresh matched-seed held-out test, using locked validation choices ==='
  "$PY" forecast_extensions.py test \
    --models "$MODELS" --selection "$RUNROOT/selected_reapproach.json" \
    --out "$RUNROOT/test_reapproach" \
    --episodes 100 --seed-base 900000
  echo 'Results are under' "$RUNROOT"
fi

if [[ "$STAGE" != pilot && "$STAGE" != full ]]; then
  echo 'Usage: bash run_physics_validation.sh [pilot|full]' >&2
  exit 2
fi
