# All-model fixed-25-mm closed-loop evaluation

This cohort is the earlier shared-threshold test on seeds 998000–998099. The newer primary policy result uses validation-F1 cutoffs on fresh matched seeds 999000–999099; see [`results/diagnostic_threshold_policy_test_20261128/`](../diagnostic_threshold_policy_test_20261128/). Both runs are preserved as distinct simulator cohorts.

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

## Why the model policies had identical outcomes

Their model votes differed, but the shared decision guard compressed them into nearly identical executed intervention sets. At a diagnostic shadow threshold of 0.50, positive votes ranged from 370 to 611 across models on the same 1,671 state-steps, with a 51.7% cross-model action-vote disagreement rate. After the stage/stall guard, the intersection of the nine trigger sets was 12 episodes and their union was 13 (pairwise Jaccard overlap 0.923–1.000). All triggers fell on baseline failures, and none of the treated episodes was rescued. See `test_active_candidates/intervention_overlap_analysis.json`.

This suggests that changing predictor training alone is unlikely to produce a success-rate separation while the shared recovery action fails on every treated episode. A follow-up should first diagnose and validate re-approach on separate failed fixed-25-mm simulator episodes, then fit/tune on fixed-noise training data, select thresholds on a larger validation set, and evaluate locked policies on fresh matched test seeds. This is a proposed experiment, not a measured result; model-specific effects are not guaranteed.

## Diagnostic threshold search

The fixed 0.50 cutoff in the overlap diagnostic was arbitrary. We searched a 0.01 grid on validation no-intervention trajectories, selecting each model's cutoff by episode-level F1 (episode score = maximum risk over eligible steps). This validation set contains 30 episodes and 8 failures. The resulting locked cutoffs ranged from 0.73 to 1.00. On held-out no-intervention simulator trajectories, every model's episode F1 exceeded its fixed-0.50 F1; model-specific cutoffs flagged 18–48 episodes per model, compared with 57–92 at 0.50. Model action votes differed on 17.6% of test state-steps at the selected cutoffs, compared with 51.7% at 0.50. Episode alert sets had 16 common episodes and 59 in their union. These are prediction diagnostics, not active intervention tests, and do not alter the reported policy outcomes. With just 8 validation failures, the selected thresholds need confirmation on a larger validation cohort. See `test_active_candidates/diagnostic_threshold_tuning.json` and `scripts/tune_diagnostic_thresholds.py`.

## Artifacts

- `validation/`: validation rollouts, configs, and threshold metrics.
- `selected_policies.json`: validation's primary selections; `active_candidate_policies.json`: separately locked active candidate for each predictor.
- `test_active_candidates/`: test config, aggregate decision and paired metrics, per-episode outcomes, raw decision logs, online prediction metrics, and generated report tables.
- `validation.log` and `test.log`: simulator run output. The earlier four-threshold validation attempt was interrupted; its console log is retained separately and is not used in these results.

## Reproduce

From the repository root, use the commands in [`docs/experiment.md`](../../docs/experiment.md#all-model-fixed-noise-policy-comparison). The model files are linked from the tuned comparison and ARMA training artifacts.
