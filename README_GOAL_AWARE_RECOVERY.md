# Goal-aware recovery: experimental branch

This change introduces a **candidate recovery controller**, not a measured improvement. It preserves the existing baseline controller, `reapproach`, `oracle`, `oracle_reapproach`, prediction models, and held-out results.

## Motivation

The previous `reapproach` merely resets `PushController.stage = 0`, which repeats a largely +X push that may already have failed. `GoalAwareRecovery` instead chooses a new behind-cube waypoint along the observed cube-to-goal direction and performs **retract → align → engage → goal-directed push**.

The controller uses only **noisy** cube and TCP estimates. The phases have pose tolerances and step caps; after engagement it continues pushing toward the goal. A single goal-aware recovery may be activated per episode. It never substitutes ground-truth simulator poses.

## Evaluation options

- `--intervention goal_aware` selects the new controller. Existing `reapproach` behavior remains unchanged.
- `--decision-rule stage_stall_guard` requires **both** a high predicted failure risk and a confirmed stall.
- `--decision-rule stall_only` triggers on confirmed stall alone. Predicted risk is logged but not used. Specify one placeholder `--thresholds 0.8` for this ablation.
- The standard no-intervention reference is automatically included, with a **fresh ManiSkill environment per rollout**.

When traces are enabled, `trajectory_log.jsonl` includes `recovery_phase_before`, `recovery_phase_after`, and `recovery_target_xyz_m`.

## First check: Rivanna GPU session

```bash
python -m py_compile forecast_extensions.py goal_aware_recovery.py
python -m unittest discover -s tests -v

python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/pilot \
  --episodes 3 --seed-base 940000 \
  --modes temporal --thresholds 0.8 \
  --intervention goal_aware \
  --decision-rule stage_stall_guard --trace-all
```

Examine `decision_metrics.json`, `paired_results.json`, `decision_log.jsonl`, and `trajectory_log.jsonl`. The pilot is only a compatibility check; it cannot establish a success improvement.

## Prospective comparison on NEW development seeds

```bash
python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/val_risk_plus_stall \
  --episodes 40 --seed-base 940100 \
  --modes temporal --thresholds 0.2 0.5 0.8 \
  --intervention goal_aware --decision-rule stage_stall_guard

python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/val_stall_only \
  --episodes 40 --seed-base 940100 \
  --modes temporal --thresholds 0.8 \
  --intervention goal_aware --decision-rule stall_only
```

Compare with original `reapproach` and the no-intervention baseline **on the same seeds**. Use validation for choosing parameters and a *new* held-out cohort for final evaluation. Do not tune against the previously inspected 900000–900099 held-out cohort.

## Limitations

- This branch was checked with local mock-simulator and geometry tests, **not a live ManiSkill physics run**.
- Geometric waypoint heights, phase timeouts, and contact geometry are experimental and may not generalize.
- Existing 50-step time limit and sensing noise remain in effect.
- `stall_only` is a critical ablation: if it matches the risk-plus-stall policy, learned forecasting may not provide additional decision value.
- Per-seed differences are useful diagnostics but do not establish causal effects of individual recovery actions without controlled state-restoration experiments.
