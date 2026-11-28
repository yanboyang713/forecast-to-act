# Evaluation-improvements branch run

This run executes `forecast_extensions.py` from merged branch commit `9d40a3a` on real ManiSkill PushCube CPU physics. The code implements risk-triggered `reapproach`; it does **not** contain the stuck-confirmation trigger described in the group message. These metrics therefore do not reproduce the reported 39-to-3 result.

## Protocol

- Runtime: Python 3.12.10, ManiSkill 3.0.1, SAPIEN 3.0.3, Gymnasium 1.4.0, NumPy 2.5.4, scikit-learn 1.9.1, CPU PyTorch 2.15.0. ManiSkill fell back to CPU rendering because CUDA was unavailable.
- Models: frozen current-state and temporal MLPs from `results/temporal_trial_new/`.
- Intervention: reset the geometric controller's approach stage; noisy cube/TCP state remains in use.
- Disturbance assignment: fixed per reset seed; policies share initial seeds and noise assignment, but their state trajectories may diverge after intervention.
- Cost: 10 per failure, 0.5 per intervention, 0.01 per control step.
- Validation: 30 episodes, seeds 940000–940029; thresholds 0.2, 0.35, 0.5, 0.65. `select` chose no intervention overall. Threshold 0.65 was the lowest-cost nontrivial candidate for each model.
- Candidate test: 100 fresh episodes, seeds 950000–950099, locked threshold 0.65. These candidates are secondary/exploratory; no intervention was the validation-selected policy.

## Reproduction

From the repository root with the recorded environment and models:

```bash
git show 9d40a3a:forecast_extensions.py > /tmp/forecast_extensions_groupmate_9d40a3a.py
PYTHONPATH="$PWD" .venv/bin/python /tmp/forecast_extensions_groupmate_9d40a3a.py evaluate \
  --models results/temporal_trial_new \
  --out results/extension/groupmate_evaluation_improvements_20261128/validation_reapproach \
  --episodes 30 --seed-base 940000 --modes current temporal \
  --thresholds 0.2 0.35 0.5 0.65 --intervention reapproach --variant raw
PYTHONPATH="$PWD" .venv/bin/python /tmp/forecast_extensions_groupmate_9d40a3a.py select \
  --validation-metrics results/extension/groupmate_evaluation_improvements_20261128/validation_reapproach/decision_metrics.json \
  --out results/extension/groupmate_evaluation_improvements_20261128/selected_reapproach.json
PYTHONPATH="$PWD" .venv/bin/python /tmp/forecast_extensions_groupmate_9d40a3a.py evaluate \
  --models results/temporal_trial_new \
  --out results/extension/groupmate_evaluation_improvements_20261128/test_candidate_tau065 \
  --episodes 100 --seed-base 950000 --modes current temporal \
  --thresholds 0.65 --intervention reapproach --variant raw
```

The test run includes the no-intervention reference and two matched-seed candidate arms. It is not a test of the groupmate's stuck-check trigger.

## Files

- `validation_reapproach/`: validation metrics, paired outcomes, decision and episode logs, and configuration.
- `selected_reapproach.json`: validation policy selection.
- `test_candidate_tau065/`: 100-episode metrics, paired outcomes, and logs.
- `generate_decision_table.py` and `decision_table.tex`: reproducible manuscript table from the test JSON.
