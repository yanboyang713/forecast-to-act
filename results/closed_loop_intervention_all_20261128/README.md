# All-model closed-loop intervention test

This run evaluates eight predictors as active, risk-triggered policies in fresh ManiSkill `PushCube-v1` CPU-physics rollouts. All task outcomes below come from the simulator.

## Protocol

- Models: four MLP variants, two logistic-regression models, and two Random Forest models from `results/tuned_comparison_new/`.
- Validation: 30 episodes, seeds 991000–991029. For the primary selector, success rate was the objective and no intervention remained eligible. All policies tied at 27/30, so it selected no intervention for every model. The active candidate per model was separately selected using validation success; validation cost and intervention count broke ties.
- Test: 100 fresh matched reset seeds, 992000–992099, with one no-intervention arm and one active arm for each model. No test outcomes were used to select thresholds.
- Active thresholds: 0.35 for seven models; 0.50 for temporal Random Forest. All use the noisy-observation `reapproach` intervention and `stage_stall_guard` (pushing stage, at least 3 push steps, 3 consecutive stall windows, 5 mm progress tolerance, and 15 mm improvement before repeating re-approach).
- Cost weights are illustrative: 10 per failure, 0.5 per intervention, 0.01 per step.

## Measured result

No intervention succeeded on 86/100 episodes. Every model's active policy succeeded on 89/100, with 0.09 interventions per episode. Each active arm rescued the same 3 matched episodes and harmed none. The paired success-rate difference was +0.030, with a 95% episode-bootstrap interval [0.000, +0.070]. The interval includes no improvement; this is encouraging evidence from one cohort, not proof that interventions reliably improve success or that the model families differ in policy value.

All eight arms have the same episode success outcomes and intervention frequency in this run. This does not establish that one predictor is better than another. The risk scores were logged online in the no-intervention trajectories for the prediction table; policy success was measured in the separate active simulator rollouts.

## Reproduce artifact generation

The simulator run itself was executed with:

```bash
.venv/bin/python forecast_extensions.py test \
  --models results/tuned_comparison_new \
  --selection results/closed_loop_intervention_all_20261128/active_candidate_policies.json \
  --out results/closed_loop_intervention_all_20261128/test_active_candidates \
  --episodes 100 --seed-base 992000
```

The selected thresholds and their validation provenance are in `active_candidate_policies.json`; the validation and locked test configurations, raw episode records, decision logs, and paired metrics are retained in this directory. Generated tables are derived from the JSON metrics, not hand-entered results.

## Files

- `validation/decision_metrics.json`: 30-episode validation outcomes.
- `active_candidate_policies.json`: validation-selected active policy for each model; the primary selection remains no intervention.
- `test_active_candidates/decision_metrics.json`: simulator outcomes and costs.
- `test_active_candidates/paired_results.json`: paired rescue/harm counts and episode-bootstrap intervals versus no intervention.
- `test_active_candidates/episode_results.jsonl`, `decision_log.jsonl`, `trajectory_log.jsonl`: per-episode and online records.
- `test_active_candidates/online_prediction_metrics.json`: prediction diagnostics from online scores on the no-intervention subset.
- `test_active_candidates/closed_loop_policy_table.tex`, `online_prediction_table.tex`: generated manuscript tables.
