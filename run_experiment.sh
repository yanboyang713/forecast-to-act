#!/usr/bin/env bash
# One entry point for collection, model fitting, and closed-loop evaluation.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-.venv/bin/python}"
ROOT="${RUNROOT:-results/closed_loop_$(date -u +%Y%m%dT%H%M%SZ)}"
MODELS="${MODELS_DIR:-$ROOT/models}"
RULE="${DECISION_RULE:-stage_stall_guard}"
OBJECTIVE="${SELECTION_OBJECTIVE:-success}"
ALL_MODES=(current temporal temporal_rich temporal_large logistic_current logistic_temporal random_forest_temporal random_forest_rich arma)
MODES=("${ALL_MODES[@]}")

usage() {
  cat <<'EOF'
Usage: bash run_experiment.sh <check|train|shadow|closed-loop|all> [options]

  check        Verify dependencies and collect two real simulator episodes.
  pilot        Run a small forced-trigger closed-loop plumbing pilot.
  train        Collect disjoint simulator train/validation episodes and fit all models.
  shadow       Compare online scores from all models in no-intervention closed-loop test episodes.
  closed-loop  Tune policies on validation rollouts, then test locked policies on fresh seeds.
  all          Run check, train, and closed-loop evaluation in sequence.

Environment overrides: PYTHON, MODELS_DIR, RUNROOT, TRAIN_EPISODES,
TRAIN_VAL_EPISODES, TRAIN_TEST_EPISODES, VAL_EPISODES, TEST_EPISODES,
TRAIN_SEED, TRAIN_VAL_SEED, TRAIN_TEST_SEED, VAL_SEED, TEST_SEED, THRESHOLDS,
DECISION_RULE (risk_only, progress_guard, stage_stall_guard; default: stage_stall_guard).
SELECTION_OBJECTIVE (success or cost; default: success, with cost/interventions as tie-breakers).
EOF
}

collect() {
  "$PY" experiment.py collect "$@"
}

resolve_models() {
  if [[ ! -d "$MODELS" && -d results/tuned_comparison_new ]]; then
    MODELS=results/tuned_comparison_new
  fi
  # Preserve compatibility with previously trained model bundles.
  if [[ -d "$MODELS" && ! -f "$MODELS/arma.joblib" ]]; then
    MODES=("${ALL_MODES[@]:0:8}")
    echo "Using legacy eight-model bundle; train a new bundle to include ARMA."
  fi
}

check() {
  "$PY" - <<'PY'
import mani_skill, sapien, gymnasium, sklearn, torch
for m in (mani_skill, sapien, gymnasium, sklearn, torch):
    print(m.__name__, getattr(m, '__version__', 'installed'))
PY
  collect --out "$ROOT/check/episodes.npz" --episodes 2 --seed-base 980000
  "$PY" physics_report.py --datasets "$ROOT/check/episodes.npz" --out "$ROOT/check/physics_summary.json"
}

train() {
  local ntrain="${TRAIN_EPISODES:-400}" nval="${TRAIN_VAL_EPISODES:-100}" ntest="${TRAIN_TEST_EPISODES:-100}"
  collect --out "$ROOT/data/train.npz" --episodes "$ntrain" --seed-base "${TRAIN_SEED:-500000}"
  collect --out "$ROOT/data/model_validation.npz" --episodes "$nval" --seed-base "${TRAIN_VAL_SEED:-600000}"
  collect --out "$ROOT/data/model_test.npz" --episodes "$ntest" --seed-base "${TRAIN_TEST_SEED:-700000}"
  "$PY" experiment.py train --train "$ROOT/data/train.npz" --val "$ROOT/data/model_validation.npz" \
    --test "$ROOT/data/model_test.npz" --out "$MODELS" --tune --cv-folds 3
  "$PY" physics_report.py --datasets "$ROOT/data/train.npz" "$ROOT/data/model_validation.npz" \
    "$ROOT/data/model_test.npz" --out "$ROOT/physics_summary.json"
}

closed_loop() {
  resolve_models
  local nval="${VAL_EPISODES:-30}" ntest="${TEST_EPISODES:-100}"
  local val_seed="${VAL_SEED:-960000}" test_seed="${TEST_SEED:-970000}"
  local thresholds=( ${THRESHOLDS:-0.35 0.5 0.65} )
  for mode in "${MODES[@]}"; do
    [[ -f "$MODELS/$mode.joblib" ]] || { echo "Missing model: $MODELS/$mode.joblib" >&2; exit 2; }
  done
  "$PY" forecast_extensions.py evaluate --models "$MODELS" --out "$ROOT/validation" \
    --episodes "$nval" --seed-base "$val_seed" --modes "${MODES[@]}" \
    --thresholds "${thresholds[@]}" --intervention reapproach --variant raw \
    --decision-rule "$RULE"
  "$PY" forecast_extensions.py select --validation-metrics "$ROOT/validation/decision_metrics.json" \
    --out "$ROOT/selected_policies.json" --objective "$OBJECTIVE"
  "$PY" forecast_extensions.py test --models "$MODELS" --selection "$ROOT/selected_policies.json" \
    --out "$ROOT/test" --episodes "$ntest" --seed-base "$test_seed"
  "$PY" scripts/closed_loop_prediction_metrics.py --run "$ROOT/test" \
    --selection "$ROOT/selected_policies.json" --out "$ROOT/test/online_prediction_metrics.json"
  "$PY" scripts/make_online_prediction_table.py \
    --metrics "$ROOT/test/online_prediction_metrics.json" --out "$ROOT/test/online_prediction_table.tex"
  "$PY" scripts/make_closed_loop_policy_table.py --decision-metrics "$ROOT/test/decision_metrics.json" \
    --paired-results "$ROOT/test/paired_results.json" --selection "$ROOT/selected_policies.json" \
    --out "$ROOT/test/closed_loop_policy_table.tex"
  "$PY" scripts/make_active_probe_selection.py --selection "$ROOT/selected_policies.json" \
    --out "$ROOT/active_candidate_policies.json"
  "$PY" forecast_extensions.py test --models "$MODELS" --selection "$ROOT/active_candidate_policies.json" \
    --out "$ROOT/test_active_candidates" --episodes "$ntest" --seed-base "$test_seed"
  "$PY" scripts/make_closed_loop_policy_table.py \
    --decision-metrics "$ROOT/test_active_candidates/decision_metrics.json" \
    --paired-results "$ROOT/test_active_candidates/paired_results.json" \
    --selection "$ROOT/active_candidate_policies.json" \
    --out "$ROOT/test_active_candidates/closed_loop_policy_table.tex"
  "$PY" scripts/closed_loop_prediction_metrics.py --run "$ROOT/test_active_candidates" \
    --selection "$ROOT/active_candidate_policies.json" \
    --out "$ROOT/test_active_candidates/online_prediction_metrics.json"
  "$PY" scripts/make_online_prediction_table.py \
    --metrics "$ROOT/test_active_candidates/online_prediction_metrics.json" \
    --out "$ROOT/test_active_candidates/online_prediction_table.tex"
  echo "Closed-loop results: $ROOT"
}

shadow() {
  resolve_models
  for mode in "${MODES[@]}"; do
    [[ -f "$MODELS/$mode.joblib" ]] || { echo "Missing model: $MODELS/$mode.joblib" >&2; exit 2; }
  done
  local ntest="${TEST_EPISODES:-100}" test_seed="${TEST_SEED:-990000}"
  "$PY" forecast_extensions.py shadow --models "$MODELS" --out "$ROOT/shadow_online" \
    --episodes "$ntest" --seed-base "$test_seed" --modes "${MODES[@]}"
  "$PY" scripts/closed_loop_prediction_metrics.py --run "$ROOT/shadow_online" \
    --out "$ROOT/shadow_online/online_prediction_metrics.json"
  "$PY" scripts/make_online_prediction_table.py \
    --metrics "$ROOT/shadow_online/online_prediction_metrics.json" \
    --out "$ROOT/shadow_online/online_prediction_table.tex"
  echo "Online shadow-score results: $ROOT/shadow_online"
}

pilot() {
  resolve_models
  for mode in "${MODES[@]}"; do
    [[ -f "$MODELS/$mode.joblib" ]] || { echo "Missing model: $MODELS/$mode.joblib" >&2; exit 2; }
  done
  "$PY" forecast_extensions.py evaluate --models "$MODELS" --out "$ROOT/pilot" \
    --episodes 3 --seed-base "${PILOT_SEED:-980100}" --modes "${MODES[@]}" \
    --thresholds 0.0 --intervention reapproach --variant raw --decision-rule "$RULE"
  echo "Pilot results are plumbing/effectiveness diagnostics only: $ROOT/pilot"
}

command="${1:-}"
[[ -n "$command" ]] && shift || { usage; exit 2; }
mkdir -p "$ROOT"
case "$command" in
  check) check ;;
  pilot) pilot ;;
  train) train ;;
  shadow) shadow ;;
  closed-loop|full) closed_loop ;;
  all) check; train; shadow; closed_loop ;;
  *) usage; exit 2 ;;
esac
