# Forecast-to-Act — evaluation and decision experiments extension

**Status:** code prepared; eight non-simulator unit tests passed; a two-seed ManiSkill CPU-physics compatibility pilot exercised `oracle_reapproach`. Both the intervention and no-intervention arms succeeded 2/2, so the pilot verifies execution only and does not establish recovery efficacy. The project's primary reported results are unchanged.

This is a **drop-in companion module**, not a replacement for the upstream `experiment.py`. Copy `forecast_extensions.py` into the root of `yanboyang713/forecast-to-act` alongside `experiment.py`. It imports that file and uses its controller, observation parser, feature extractor, trained models, and `PushCube-v1` simulator configuration. The included `tests/` exercises logic with a deliberately fake environment and is **not a real-physics benchmark**.

## What it adds

1. **Episode-equal prediction evaluation:** choose decision steps 5, 10, 15; every eligible episode contributes one score at each specified step. Report counts of early-terminated episodes separately, because later anchors introduce selection bias. Includes groupwise results for the 0, 5, 12, and 25 mm observation-noise levels; class-undefined metrics become `null` rather than invented scores. Paired, episode-level bootstrap CIs compare model metric differences on the **same episodes**, not overlapping observation windows. Early-alert diagnostics include an always-alert baseline; do not call first-alert-to-timeout a physical-failure lead time.
2. **Closed-loop tests for all four existing models:** `current`, `temporal`, `temporal_rich`, `temporal_large`, without changing upstream models. Logs every risk and action at each candidate decision step; counts actual simulation successes, steps, intervention counts, and illustrative cost. All policies use identical reset seeds and noise assignment, but states may differ after policies intervene.
3. **Prediction-to-decision tests:** evaluate several threshold settings using *validation* seeds; choose thresholds with `select`; test only locked thresholds on a fresh seed cohort. Per-step logs include all model risk scores on each policy's visited states. On the no-intervention reference, compare all models' proposed actions on identical states. Experiment with `bias_up`, `bias_down`, `noise` (log-odds perturbations, 0.75 units), or sigmoid `calibrated` variants. Calibrators are trained on a separate prediction validation set. Outcome differences are assessed with matched-seed final costs and paired episode-bootstrap intervals—not as causal treatment effects of an individual intervention.
4. **Recovery diagnostics:** `reapproach` resets the geometric controller's approach stage; it moves toward its behind-cube waypoint using noisy state estimates, then pushes again. `oracle_reapproach` uses the same maneuver but supplies exact simulator cube/TCP poses during the recovery window. This directly tests whether better localization helps this recovery action, but it is privileged and is only an oracle-assisted diagnostic, not a deployable robot policy. `oracle` remains the original exact-state substitution without resetting the approach stage. The oracle mode has only a two-seed forced-intervention compatibility pilot; neither mode has a sufficient efficacy evaluation.

## Commands

Commands below assume the repository contains the saved `results/train_new.npz`, `results/val_new.npz`, `results/test_new.npz`, and `results/temporal_trial_new/*.joblib` files. If those files aren't available locally, first regenerate them using the original repository's documented `collect` and `train` commands.

### A. More rigorous prediction comparisons (no ManiSkill needed if models/data exist)

```bash
python forecast_extensions.py prediction \
  --models results/temporal_trial_new \
  --dataset results/test_new.npz \
  --out results/extension/prediction_equal_time.json \
  --anchors 5 10 15 --n-boot 1000
```

### B. Optionally fit calibration on *predictor validation* episodes

```bash
python forecast_extensions.py calibrate \
  --models results/temporal_trial_new \
  --validation results/val_new.npz \
  --out results/extension/calibrators
```

The calibration fit uses sigmoid logistic regression on model log-odds with equal **total** sample weight per episode. The low number of failed validation episodes limits reliability. Do not report calibration as validated without examining held-out scores.

### C. Tune interventions on fresh *closed-loop validation* episodes

```bash
python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/extension/val_reapproach \
  --episodes 30 --seed-base 800000 \
  --thresholds 0.2 0.35 0.5 0.65 \
  --intervention reapproach --variant raw

python forecast_extensions.py select \
  --validation-metrics results/extension/val_reapproach/decision_metrics.json \
  --out results/extension/selected_reapproach.json
```

These are new suggested seed ranges, not previously measured results. Before running, check that the chosen ranges do not overlap any existing or planned datasets. Each threshold-policy combination requires separate real-physics rollouts, so reduce `--episodes` for a compatibility pilot.

### D. Evaluate the *locked* policy on a fresh test cohort

```bash
python forecast_extensions.py test \
  --models results/temporal_trial_new \
  --selection results/extension/selected_reapproach.json \
  --out results/extension/test_reapproach \
  --episodes 100 --seed-base 900000
```

**Do not re-select the policy or thresholds using test outputs.** Selecting no intervention on validation is a valid result; when selected for all four models, only the reference rollout is required.

### E. Intervention comparison and risk perturbation studies

For an oracle reference, repeat the validation + test procedure with `--intervention oracle` in a **separate** experiment family. Never compare an oracle-selected threshold with a reapproach-selected threshold as though both interventions had the same feasibility or cost.

To isolate the benefit of localization for recovery, use `--intervention oracle_reapproach` in its own run family (for example, `--out results/extension/val_oracle_reapproach`). Keep the run labeled **privileged oracle diagnostic**. Compare it with `reapproach` using matched seeds and the same threshold-selection protocol; do not describe it as a feasible recovery policy or combine the arms' costs as if their sensing assumptions were equal.

For prediction-error sensitivity, repeat the validation/test procedure for, for example, `--variant bias_up` or `--variant noise`, **using a distinct output path and selection file**. For sigmoid calibration experiments, supply `--variant calibrated --calibrators results/extension/calibrators` to both `evaluate` and `test`.

Use distinct labeled analysis families to prevent accidental mixing of runs. The fixed seed and disturbance assignment help with paired comparisons, but they do not mean both policies experience identical state sequences after they start intervening.

## Outputs

- `prediction_equal_time.json`: fixed-time scores, noise-stratified results, paired difference CIs, and alert coverage at a fixed threshold.
- `decision_metrics.json`: mean task success, intervention counts, steps, illustrative cost per policy.
- `decision_log.jsonl`: prediction scores, alert decision, model, step, eligibility, and intervention type.
- `episode_results.jsonl`: per-policy, per-seed outcomes/costs.
- `paired_results.json`: rescued/harmed episodes relative to no intervention; paired episode-bootstrap intervals of cost and success differences.
- `shadow_decision_disagreements.json`: disagreements among model action *recommendations* on identical no-intervention reference states at a common threshold of 0.5.
- `configuration.json` and `locked_test_configuration.json`: experiment settings and policy selection provenance.

## Important validity notes

- The existing binary label is **eventual episode non-success**, not an H-step failure event. This extension does not silently redefine it.
- A fixed-time score at a later step conditions on episodes that have not yet terminated, so eligible counts must be reported.
- Threshold `0.5` for shadow-disagreement analysis is a common diagnostic, not necessarily optimal for each model.
- `reapproach` is a testable intervention prototype; a fresh 100-seed candidate run is recorded in `results/extension/groupmate_evaluation_improvements_20261128/`. Validation selected no intervention overall, and paired test intervals for the secondary candidates include zero.
- `oracle_reapproach` is a ground-truth-assisted diagnostic prototype. Its two-seed run only verified execution; it did not measure recovery efficacy. Report it separately from noisy-observation recovery.
- `oracle` continues to use exact simulator state and should always be labeled privileged.
- Mode `temporal_rich` and `temporal_large` in the upstream file actually output **35 features** (five concatenated 7-component groups), not 28. The earlier figure of 28 was incorrect; the extension uses the upstream extractor without forcing a wrong dimension.
- This extension intentionally keeps the original models frozen so prediction versus decision comparisons aren't confounded by retraining. A more rigorous final experiment could redesign near-future event labels and retrain.
- The `tests/` suite mocks `experiment` and the environment to check control flow. It does not substitute for simulator integration and trajectory validation.

## Test

```bash
python -m unittest discover -s tests -v
```

The eight tests exercise all feature shapes, risk perturbations, episode-paired intervals, per-step decision logs, policy selection, paired outcomes, and anchor-time inclusion logic.

### Staged physics verification

An additional `run_physics_validation.sh` script runs a 3-episode ManiSkill compatibility check followed by a forced-intervention pilot for all four predictors, then optionally a separate 30-episode validation / 100-episode test protocol. See `VALIDATION_STATUS.md` for staged runs and `results/extension/groupmate_evaluation_improvements_20261128/` for the fresh evaluation-branch results. The eight non-simulator unit tests pass; they do not substitute for simulator validation.
