# All-model fixed-25-mm closed-loop evaluation

This run evaluates all nine predictors under the same high-noise condition requested for the model comparison. All task outcomes are from real ManiSkill/SAPIEN CPU-physics episodes.

## Protocol

- Observation noise: episode-fixed Gaussian noise, standard deviation fixed at 25 mm on perceived cube and TCP poses.
- Controller/intervention: unchanged geometric approach-and-push controller; active policies use noisy-observation re-approach with the stage/stall guard.
- Models: four MLP variants, two logistic-regression models, two Random Forest models, and ARMA(1,1)+logistic.
- Validation: 30 episodes, seeds 997000–997029; candidate thresholds 0.20 and 0.50. Validation's primary success selector chose no intervention for the current-state, rich-temporal, and large-temporal MLP. The best active candidate for each model was separately selected; threshold 0.20 was selected for all nine active candidates.
- Test: no-intervention reference plus nine locked active candidates, each evaluated on the same fresh 100 reset seeds, 998000–998099.
- Illustrative cost: 10 per failure, 0.5 per intervention, and 0.01 per control step.

## Measured test outcomes

The no-intervention arm succeeded on 69/100 episodes and failed on 31/100. Every active model arm also had 69 successes and 31 failures, with zero rescued and zero harmed matched episodes. Active intervention rates were 0.12–0.13 per episode and increased mean illustrative cost from 3.388 to 3.448–3.453. The tested predictor policies therefore did not improve task success under this intervention and decision rule.

No-intervention online prediction metrics cover 1,671 scored steps across the same cohort's 31 failed and 69 successful episodes. AUROC ranged from 0.664 to 0.734; Random Forest rich temporal had the highest point estimate (0.734, episode-bootstrap 95% CI 0.672–0.799). This predictive ranking did not translate into improved task success.

## Artifacts

- `validation/`: validation rollouts, configs, and threshold metrics.
- `selected_policies.json`: validation's primary selections; `active_candidate_policies.json`: separately locked active candidate for each predictor.
- `test_active_candidates/`: test config, aggregate decision and paired metrics, per-episode outcomes, raw decision logs, online prediction metrics, and generated report tables.
- `validation.log` and `test.log`: simulator run output. The earlier four-threshold validation attempt was interrupted; its console log is retained separately and is not used in these results.

## Reproduce

From the repository root, use the commands in [`docs/experiment.md`](../../docs/experiment.md#all-model-fixed-noise-policy-comparison). The model files are linked from the tuned comparison and ARMA training artifacts.
