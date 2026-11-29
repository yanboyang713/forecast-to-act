# ARMA closed-loop evaluation

This experiment evaluates a validation-selected ARMA risk policy in real ManiSkill `PushCube-v1` / SAPIEN CPU-physics rollouts.

## Model and protocol

- `results/arma_baseline_20261128/arma.joblib`: six-observation approximate ARMA(1,1) feature forecaster plus a logistic risk head, fit on training episodes only. Three-fold episode-grouped CV selected ARMA order (p=1, q=1) and logistic C=10. Estimates from six observations can be noisy.
- Validation: 30 fresh episodes, seeds 993000–993029. No intervention and the best active threshold candidate both had 25/30 successes. The primary success-based policy selection therefore chose no intervention; the best active candidate, tau=0.20, was evaluated separately.
- Test: 100 fresh episodes per arm, matched reset seeds 994000–994099. Threshold tau=0.20 was locked from validation. The intervention is noisy-observation controller re-approach with the stage/stall guard.

## Measured result

No intervention succeeded on 87/100 episodes (13 failures). The ARMA-triggered policy succeeded on 88/100 (12 failures), with 5 interventions total (0.05/episode). Matched analysis found 1 rescued failure and 0 harmed episodes. The paired success-rate difference was +0.010, with a 95% episode-bootstrap interval [0.000, +0.030]; the interval includes no improvement. This is a small, uncertain result from one cohort.

Online ARMA risk scores from the no-intervention simulator arm achieved AUROC 0.785 (episode-bootstrap 95% CI 0.661–0.886), AUPRC 0.749, and Brier score 0.238 over 724 scored steps from 13 failed and 87 successful episodes. The label is eventual episode non-success, not failure within a fixed horizon.

## Speed and guard diagnostic

A diagnostic replay of failed test seed 994005 showed a median TCP displacement of about 20 mm per 50 ms control step during its first 20 steps (20 Hz control), while cube-to-goal distance remained about 0.20 m through the 50-step timeout. At push-stage transition, the TCP was about 34 mm above and 15 mm to the side of the cube center; on the next step it passed the cube's x center while the cube did not advance. This points to approach/contact alignment or overshoot in this trace rather than evidence that nominal TCP translation is simply too slow. The controller reached its push stage only at step 31. The active predictor was eligible only through step 29 because its training windows stop there; its high-risk alerts, including 0.82 at step 27, were suppressed by the guard while the controller was outside the pushing stage. This is a diagnostic example, not a population-level causal analysis.

The earlier 39-to-3 stage/stall result belongs to a different cohort and rescued no failure. It measures alert filtering; this ARMA test rescued one failure.

## Artifacts

- `validation/decision_metrics.json` and `validation/trajectory_log.jsonl`: validation choices and selected diagnostic traces.
- `selected_policies.json`, `active_candidate_policies.json`: validation-only policy selection.
- `test_active_candidate/decision_metrics.json`, `paired_results.json`: closed-loop outcomes and matched uncertainty.
- `test_active_candidate/episode_results.jsonl`, `decision_log.jsonl`, `trajectory_log.jsonl`: raw episode and decision records.
- `test_active_candidate/online_prediction_metrics.json` and generated `.tex` tables: online score diagnostics and manuscript tables.
- `diagnostics/failure_seed_994005/`: one post-selection traced failure used to inspect controller motion; not included as an additional test episode in the aggregate.
