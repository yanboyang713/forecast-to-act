# Extended prediction and decision experiments

[`forecast_extensions.py`](../forecast_extensions.py) supplies the extended evaluator used by the unified [`run_experiment.sh`](../run_experiment.sh) workflow. It reuses the controller, observation parser, feature extractor, models, and `PushCube-v1` setup; it does not maintain a second simulator or training pipeline. The extension can keep trained models frozen during online policy evaluation.

The extension's eight unit tests use a fake environment and check code paths only. A two-seed real-physics compatibility pilot exercised `oracle_reapproach`; intervention and no-intervention both succeeded 2/2. This verifies execution, not recovery efficacy.

## Available analyses

- **Episode-equal prediction:** evaluate at fixed anchors (default examples: steps 5, 10, 15), report eligibility at each anchor, stratify by observation-noise level, and compute paired episode-bootstrap comparisons. Metrics undefined due to a single class are `null`.
- **Closed-loop evaluation:** compare the four MLPs and four traditional classifiers (`current`, `temporal`, `temporal_rich`, `temporal_large`, `logistic_current`, `logistic_temporal`, `random_forest_temporal`, `random_forest_rich`) under actual simulator rollouts. Use `--modes` to select a subset. Reset seeds and noise assignments are shared, but state trajectories can diverge after interventions.
- **Stage/stall guard:** after a risk threshold triggers, allow re-approach only during the push stage, after at least three push steps and three recent stalled-progress windows. A repeated recovery requires at least 15 mm observed improvement from the prior attempt. `DECISION_RULE=stage_stall_guard` is the unified runner default; `risk_only` and `progress_guard` are comparison rules. This guard reduced interventions 39 to 3 on a matched 100-episode test cohort, with 92/100 success in both guarded and no-intervention arms; none of its three interventions rescued a failure. See [measured closed-loop results](results.md#closed-loop-stage-stall-guard-ablation).
- **Online shadow scores:** run `bash run_experiment.sh shadow` to compare all predictor scores on the same live no-intervention controller trajectories. These are closed-loop simulator observations; offline replay metrics from `forecast_extensions.py prediction` are not used as report/slides results.
- **Policy selection:** evaluate candidate thresholds and interventions on validation seeds, select a policy, then test the locked choice on a fresh cohort. Never reselect using test results.
- **Calibration and risk perturbations:** fit sigmoid calibration on predictor-validation data or evaluate `bias_up`, `bias_down`, and `noise` risk variants. Use separate output paths and selection files for each analysis family.
- **Recovery diagnostics:** `reapproach` resets the controller's approach stage and retries using noisy pose estimates. `oracle_reapproach` supplies exact cube/TCP poses during recovery; `oracle` substitutes exact state without resetting the approach stage. Both oracle modes are privileged diagnostics, not deployable interventions.

## Prerequisites

Commands assume the new datasets and trained models exist:

- `results/train_new.npz`, `results/val_new.npz`, `results/test_new.npz`
- `results/tuned_comparison_new/*.joblib` (four MLPs plus four tuned traditional classifiers)

If absent, follow [the experiment guide](experiment.md) to collect and train. Check that suggested seed ranges do not overlap prior or planned runs. Each threshold-policy combination needs its own real-physics rollout; start with a small compatibility cohort before a larger evaluation.

## Fixed-time prediction comparison

```bash
python forecast_extensions.py prediction \
  --models results/tuned_comparison_new \
  --dataset results/test_new.npz \
  --out results/extension/prediction_equal_time.json \
  --anchors 5 10 15 --n-boot 1000
```

Later anchors include only episodes still active at that time, so report their eligible counts. First-alert-to-timeout is a timeout-warning diagnostic, not physical-failure lead time.

## Optional calibration

The sigmoid fit uses separate predictor-validation episodes with equal total sample weight per episode. Few failed validation episodes limit reliability; evaluate calibration on held-out data before describing it as validated.

```bash
python forecast_extensions.py calibrate \
  --models results/tuned_comparison_new \
  --validation results/val_new.npz \
  --out results/extension/calibrators
```

## Validation selection and locked test

```bash
python forecast_extensions.py evaluate \
  --models results/tuned_comparison_new \
  --out results/extension/val_reapproach \
  --episodes 30 --seed-base 800000 \
  --thresholds 0.2 0.35 0.5 0.65 \
  --intervention reapproach --variant raw

python forecast_extensions.py select \
  --validation-metrics results/extension/val_reapproach/decision_metrics.json \
  --out results/extension/selected_reapproach.json

python forecast_extensions.py test \
  --models results/tuned_comparison_new \
  --selection results/extension/selected_reapproach.json \
  --out results/extension/test_reapproach \
  --episodes 100 --seed-base 900000
```

The seed ranges are suggested examples, not measurements. Selecting no intervention on validation is valid; if that is selected for all models, only the reference rollout is needed. Keep different intervention modes and risk variants in separate experiment families. Paired outcome intervals are not causal estimates of an individual intervention's effect.

For a privileged oracle study, repeat validation and test separately with `--intervention oracle` or `--intervention oracle_reapproach`. For risk perturbations, use `--variant bias_up`, `--variant bias_down`, or `--variant noise` and a distinct output path and selection file. For calibration, add `--variant calibrated --calibrators results/extension/calibrators` to both `evaluate` and `test`.

## Outputs and validation

The extension writes prediction and decision metrics, per-step `decision_log.jsonl`, per-episode `episode_results.jsonl`, paired outcomes, shadow-decision disagreements, and run configuration/selection provenance.

Run logic tests with:

```bash
python -m unittest discover -s tests -v
```

These tests mock the simulator and are not physics validation. Use [`run_experiment.sh`](../run_experiment.sh) for actual physics checks, shadow scoring, validation selection, and locked testing. The old shell runners are compatibility aliases. See [`VALIDATION_STATUS.md`](../VALIDATION_STATUS.md) and the recorded closed-loop artifacts under `results/heldout_stage_stall/` and `results/closed_loop_primary_20261128/`.

## Validity notes

- The existing label is eventual episode non-success, not a specified future-H event.
- The rich and large temporal extractors each output 35 features; the large model changes hidden-layer size, not the input features.
- The common 0.5 threshold used for shadow disagreement is diagnostic, not necessarily optimal.
- The recorded reapproach candidate validation selected no intervention overall; paired test intervals for secondary candidates include zero.
- The `oracle_reapproach` two-seed pilot verified execution only and did not establish recovery efficacy.
- Fixed reset seeds and disturbance assignments do not make state trajectories identical after policies take different actions.
