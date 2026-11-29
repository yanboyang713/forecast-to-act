# Measured results

## All-model fixed-25-mm closed-loop comparison (newest)

All nine predictor families were evaluated at the same fixed 25 mm observation-noise standard deviation. Thresholds were compared on 30 fresh validation episodes (seeds 997000–997029) using the shared candidates 0.20 and 0.50; validation selected 0.20 for every model's active candidate. The locked test used fresh matched seeds 998000–998099.

| Policy | Success | Failures | Interventions/episode | Mean steps | Mean illustrative cost | Paired success change [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| No intervention | 69/100 | 31 | 0.00 | 28.83 | 3.388 | -- |
| Each of 8 active policies (MLP, logistic, Random Forest) | 69/100 | 31 | 0.12–0.13 | 28.83 | 3.448–3.453 | +0.000 [0.000, 0.000] |
| ARMA + logistic, tau=0.20 | 69/100 | 31 | 0.13 | 28.83 | 3.453 | +0.000 [0.000, 0.000] |

The nine active policies each had 0 rescued and 0 harmed matched episodes; every arm therefore had the same 31 failures as the baseline. The point estimate is no success change, not evidence of an intervention benefit. Interventions increased illustrative mean cost by 0.060–0.065. The active-policy and no-intervention arms share seed range 998000–998099 and fixed noise, with trajectories free to diverge after an intervention. The generated [policy table](../results/high_noise_all_models_20261128/test_active_candidates/closed_loop_policy_table.tex) and [raw episode records](../results/high_noise_all_models_20261128/test_active_candidates/episode_results.jsonl) preserve the measurements.

Online risk scores from the no-intervention arm cover 100 episodes (31 failed, 69 successful) and 1,671 scored steps. AUROC point estimates ranged from 0.664 to 0.734; Random Forest rich temporal was highest at 0.734 (episode-bootstrap 95% CI 0.672–0.799), with AUPRC 0.765 and Brier 0.203. The [online prediction table](../results/high_noise_all_models_20261128/test_active_candidates/online_prediction_table.tex) includes all nine models. These predictive metrics do not establish decision benefit; no model-triggered arm rescued a test failure.

## Previous mixed-noise all-model active intervention test

Each predictor's validation-selected active policy was run in fresh closed-loop ManiSkill/SAPIEN CPU-physics episodes on matched reset seeds 992000–992099. Thresholds were fixed using separate 30-episode validation seeds 991000–991029. Validation success was 27/30 both with and without intervention, so the primary success-based selector chose no intervention for every model; we separately locked each model's best active validation candidate to answer whether acting could help.

| Policy | Success | Change vs. no intervention (paired 95% CI) | Interventions/episode | Mean steps | Mean illustrative cost |
|---|---:|---:|---:|---:|---:|
| No intervention | 86/100 | -- | 0.00 | 15.70 | 1.557 |
| Each of the 8 active model policies | 89/100 | +0.030 [+0.000, +0.070] | 0.09 | 15.44–15.49 | 1.299–1.300 |

Every model arm rescued the same three matched baseline failures and harmed none. The 95% paired episode-bootstrap interval touches zero, so the observed +3 percentage-point difference is not conclusive. All eight arms produced the same success and intervention counts; this run does not show that one model family is better. There were 14 baseline failures and 86 successes, and the result comes from one 100-seed cohort. Cost weights (10 per failure, 0.5 per intervention, 0.01 per step) are illustrative.

The policy uses noisy-observation `reapproach` with the stage/stall guard, and each arm runs actual SAPIEN physics in a fresh environment. Thresholds are 0.35 for seven models and 0.50 for temporal Random Forest. The full validation/test provenance and raw episode records are in [the run directory](../results/closed_loop_intervention_all_20261128/); the generated outcome table is [here](../results/closed_loop_intervention_all_20261128/test_active_candidates/closed_loop_policy_table.tex).

The current report table for all models at fixed 25 mm noise is [here](../results/high_noise_all_models_20261128/test_active_candidates/closed_loop_policy_table.tex); its prediction table is [here](../results/high_noise_all_models_20261128/test_active_candidates/online_prediction_table.tex). The earlier cross-cohort summary is retained for provenance but is no longer the report's primary table.

The earlier `10 failed / 90 successful` count in the shadow-scoring section below belongs to a different cohort (seeds 990000–990099). The active-policy test uses new seeds 992000–992099 and measured 14 failures / 86 successes in its no-intervention arm. Episode outcomes vary by simulator seed; they are not made equal across predictor models.

## Separate no-predictor high-noise baseline cohort

To address the low failure count in the mixed-noise active-policy cohort, we ran a separate **no-predictor, no-intervention** cohort with fixed 25 mm standard-deviation observation noise. On fresh ManiSkill/SAPIEN CPU-physics episodes (seeds 996000–996099), the unchanged geometric controller succeeded in **70/100 episodes and failed in 30/100**. Mean episode length was 29.64 control steps. The condition is within the existing training noise range (0, 5, 12, 25 mm), but fixes the maximum level for all episodes; it is intentionally harder than the mixed-noise cohort above.

This independent no-predictor run is useful for seeing how outcomes vary by seed even at the same fixed noise. The matched all-model test uses fresh seeds 998000–998099 and its own baseline (69/100 successes, 31 failures); do not compare active arms against the separate 70/30 count. Artifacts: [configuration](../results/no_predictor_sigma25_20261128/configuration.json), [measured metrics](../results/no_predictor_sigma25_20261128/decision_metrics.json), and [episode-level outcomes](../results/no_predictor_sigma25_20261128/episode_results.jsonl).

The earlier standalone [challenge-only table](../results/no_predictor_sigma25_20261128/baseline_summary_table.tex) is retained as a run artifact. The final report's Table 2 now uses the matched all-model test at fixed 25 mm noise.

## Previous separate ARMA mixed-noise test

The ARMA model was fit on the 400-episode training split. Three-fold episode-grouped cross-validation selected a conditional ARMA(1,1) feature forecaster and logistic regularization `C=10`. ARMA forecasts the seven observation channels from the preceding six steps; the logistic head maps forecast values and innovation scales to failure risk. The held-out policy comparison uses its own seeds, so it is not a direct head-to-head with the eight-model cohort above.

| Arm | Success | Failures | Interventions/episode | Paired success difference vs. no intervention (95% CI) |
|---|---:|---:|---:|---:|
| No intervention | 87/100 | 13 | 0.00 | -- |
| ARMA(1,1) + logistic, tau=0.20 | 88/100 | 12 | 0.05 | +0.010 [0.000, +0.030] |

The ARMA policy rescued one matched episode (seed 994022) and harmed none. Its paired interval includes no improvement, so the result is a small, uncertain positive point estimate. Online risk scores on the no-intervention arm had AUROC 0.785 (episode-bootstrap 95% CI 0.661–0.886), AUPRC 0.749, and Brier 0.238 across 13 failed and 87 successful episodes. Sources: [model and training metrics](../results/arma_baseline_20261128/) and [closed-loop run, raw records, diagnostics, and generated tables](../results/arma_closed_loop_20261128/).

The ARMA test's no-intervention arm had 13 failures; the earlier 100-seed eight-model intervention cohort had 14. They use different seeds (994000–994099 vs. 992000–992099), so those counts are expected to differ.

### Controller timing diagnostic

A traced failed episode (seed 994005) moved the TCP a median of about 20 mm per 50 ms control step over its first 20 steps, but cube-to-goal distance stayed near 0.20 m through timeout. At push-stage transition, the TCP was about 34 mm above and 15 mm to the side of the cube center; it passed the cube's x center on the next step without moving the cube. This points to approach/contact alignment or overshoot in this trace, not a simple low nominal arm speed. It also exposes a coverage limitation: predictor scoring currently ends at step 29, so alerts after that are unavailable. The ARMA score reached 0.82 at step 27, but the stage/stall guard blocked intervention because the controller was not yet pushing. See the trace under [ARMA diagnostics](../results/arma_closed_loop_20261128/diagnostics/failure_seed_994005/).

The earlier 39-to-3 stage/stall comparison below remains a separate test cohort and answers whether the guard filters interventions. It does not establish rescue efficacy.

## Previous mixed-noise stage/stall guard ablation

This earlier experiment isolates the effect of stage/stall filtering. The current report and editable slides use the fixed-25-mm all-model test at the top of this page. Both the plain risk threshold and stage/stall guard execute inside real ManiSkill/SAPIEN CPU-physics rollouts. Threshold $\tau=0.8$ was selected on separate fresh validation episodes. Test policies use the same 100 reset seeds (900000--900099), fresh simulator environments per episode, and the same re-approach controller.

| Policy | Success | Interventions | Mean steps | Mean cost | Paired cost difference vs. no intervention (95% CI) |
|---|---:|---:|---:|---:|---:|
| No intervention | 92/100 | 0 | 13.56 | 0.936 | -- |
| Risk threshold only | 92/100 | 39 | 13.74 | 1.132 | +0.197 (0.122, 0.287) |
| Risk + stage/stall guard | 92/100 | 3 | 13.56 | 0.951 | +0.015 (0.000, 0.030) |

The guard cut interventions from 39 to 3 while leaving task success unchanged at 92/100. It only permits re-approach after the risk threshold fires while the controller is in its pushing stage, has pushed at least three steps, and has shown three consecutive stalled windows; it also blocks repeat recovery without 15 mm of observed improvement. That filtered many alerts outside active pushing or before sustained stall was confirmed. In this older cohort, all three permitted interventions were on episodes that failed in both arms, so this guard reduced intervention frequency but rescued no failure. The paired cost difference versus no intervention is slightly positive; the cost weights (10 per failure, 0.5 per intervention, 0.01 per step) are illustrative. The test was paired by reset seed; post-intervention trajectories are not identical counterfactuals.

Artifacts: [risk-only test](../results/heldout_risk_only/), [stage/stall test](../results/heldout_stage_stall/), [separately seeded validation](../results/validation_stage_stall_fresh/), and [generated table source](../results/guard_comparison_table.tex). The core implementation is `forecast_extensions.py`; the unified runner defaults to `stage_stall_guard` and records the choice in run configuration.

## Previous mixed-noise online predictor comparison in closed-loop rollouts

All eight predictors emitted shadow risk scores during the same 100 no-intervention ManiSkill controller rollouts (test seeds 990000--990099). This is a closed-loop trajectory because each robot action is applied to SAPIEN physics and the next observation is generated from the changed state; the risk scores were logged but did not alter these comparison trajectories. There were 10 failed and 90 successful episodes and 794 eligible scored steps. The binary outcome is eventual episode failure, not a future-horizon event.

| Model | AUROC (episode-bootstrap 95% CI) | AUPRC | Brier |
|---|---:|---:|---:|
| Current-state MLP | 0.858 (0.773–0.920) | 0.783 | 0.136 |
| Temporal MLP | 0.835 (0.745–0.903) | 0.740 | 0.183 |
| Rich temporal MLP | 0.831 (0.746–0.900) | 0.754 | 0.186 |
| Large temporal MLP | 0.857 (0.770–0.925) | 0.785 | 0.185 |
| Logistic regression, current | 0.839 (0.746–0.910) | 0.723 | 0.154 |
| Logistic regression, temporal | 0.853 (0.776–0.917) | 0.740 | 0.147 |
| Random Forest, temporal | **0.882 (0.802–0.937)** | **0.805** | **0.124** |
| Random Forest, rich temporal | 0.878 (0.803–0.931) | 0.802 | 0.125 |

Random Forest has the strongest point estimates in this cohort; episode-bootstrap AUROC intervals overlap. With 10 failures and one fitted model set, this is exploratory evidence of competitiveness, not proof of general superiority. These are prediction diagnostics from online shadow scores; policy success and intervention evidence are reported separately above. Source files: [runtime configuration](../results/closed_loop_primary_20261128/shadow_online/configuration.json), [online metrics JSON](../results/closed_loop_primary_20261128/shadow_online/online_prediction_metrics.json), [per-step scores and outcomes](../results/closed_loop_primary_20261128/shadow_online/).

## Historical offline prediction analyses

The tables below are offline scoring analyses on saved simulator trajectories, not closed-loop policy outcomes. They remain useful for model development but are excluded from the paper and slide claims per the current reporting protocol. The eight-model tuned comparison and earlier MLP/traditional comparisons are preserved for provenance under [`results/tuned_comparison_new/`](../results/tuned_comparison_new/), [`results/temporal_trial_new/`](../results/temporal_trial_new/), and [`results/traditional_trial_new/`](../results/traditional_trial_new/).

## Dataset and baseline task performance

The split contains 400 training, 100 validation, and 100 test episodes with disjoint seed ranges. Task success was 365/400 (91.2%) in training, 91/100 (91.0%) in validation, and 91/100 (91.0%) in testing. There were 35, 9, and 9 failures, respectively.

The held-out predictor evaluation contains 617 scored windows from 100 test episodes: 225 positive and 392 negative windows. Nine test episodes timed out. F1 thresholds were selected on validation data. AUROC confidence intervals use 500 bootstrap resamples of whole episodes. False alerts count successful episodes receiving one or more alerts.

## Predictor comparison

This is the original fixed-setting MLP-only comparison.

| Model | Role and inputs | AUROC (episode-bootstrap 95% CI) | AUPRC | F1 | Brier | ECE (10 bins) | False alerts |
|---|---|---:|---:|---:|---:|---:|---:|
| Current-state MLP | Baseline; 7 current-state features | 0.846 (0.775–0.908) | 0.806 | 0.670 | **0.153** | **0.099** | 31/91 |
| Temporal MLP | History comparison; 21 features | 0.842 (0.775–0.898) | 0.798 | 0.676 | 0.186 | 0.166 | 30/91 |
| Rich temporal MLP | History-feature comparison; 35 features | 0.845 (0.769–0.911) | 0.806 | **0.683** | 0.185 | 0.169 | 29/91 |
| Large temporal MLP | Capacity comparison; same 35 features as rich model | **0.858 (0.772–0.934)** | **0.815** | 0.667 | 0.190 | 0.182 | 50/91 |

The current-state MLP is the original baseline for the research question. The temporal MLP adds trend and variability over a six-observation window. The rich temporal MLP adds displacement and first- and second-difference summaries. The large model uses the rich model's same input features with larger hidden layers; it tests network capacity, not a new feature set.

## Traditional non-neural predictors

This is the initial fixed-default classifier comparison, retained for provenance. The current tuned comparison follows below.

Four conventional classifiers were trained on the same simulator trajectories and split, with F1 thresholds selected on validation data. Logistic regression is a linear probabilistic classifier; Random Forest is a tree-ensemble classifier. These perform time-series classification from past-observation features, rather than ARIMA-style forecasting of a continuous signal.

| Model | Inputs | AUROC (episode-bootstrap 95% CI) | AUPRC | F1 | Brier | ECE (10 bins) | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression, current | 7 | 0.856 (0.774–0.928) | 0.808 | 0.689 | 0.154 | 0.088 | 24/91 |
| Logistic regression, temporal | 21 | 0.868 (0.785–0.937) | 0.820 | 0.701 | 0.147 | 0.081 | 26/91 |
| Random Forest, temporal | 21 | **0.879 (0.810–0.938)** | 0.835 | 0.698 | 0.135 | 0.079 | 24/91 |
| Random Forest, rich temporal | 35 | 0.879 (0.812–0.936) | **0.835** | **0.717** | **0.134** | **0.070** | **20/91** |

The Random Forest models had the strongest point estimates in this run, and logistic regression was also competitive. Their AUROC intervals overlap with those of the MLPs. There are only nine failed test episodes, one model-training seed, and 617 correlated windows; treat these as preliminary comparisons, not evidence that a traditional method is generally superior. Settings were fixed (logistic regression `max_iter=2000`; Random Forest 300 trees, `min_samples_leaf=2`); no model hyperparameter search was performed. At least one MLP reached its 500-iteration limit without convergence; the warning is preserved in `training.log`. See the [model configuration](../results/traditional_trial_new/config.json) and [full metrics](../results/traditional_trial_new/prediction_metrics.json).

## Hyperparameter-tuned comparison

Each of the eight models received four candidate settings scored with three-fold `GroupKFold` on training episodes only, using AUROC to select settings. Windows from the same episode remain in one fold. The selected model is refit on the full training split; validation episodes select the F1 cutoff; test episodes are used once for the scores below. The MLP architectures are held fixed by model family while alpha is tuned. Logistic regression tunes `C`; Random Forest tunes maximum depth and minimum leaf size. The [run configuration](../results/tuned_comparison_new/config.json) and [metrics JSON](../results/tuned_comparison_new/prediction_metrics.json) record all selected settings and scores.

| Model | Selected setting | Train-CV AUROC | Test AUROC (episode-bootstrap 95% CI) | AUPRC | F1 | Brier | ECE (10 bins) | False alerts |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MLP current-state | alpha=1e-5 | 0.864 | 0.845 (0.773–0.907) | 0.807 | 0.658 | 0.153 | 0.100 | 48/91 |
| MLP temporal | alpha=0.001 | 0.829 | 0.849 (0.774–0.909) | 0.800 | 0.677 | 0.192 | 0.171 | 30/91 |
| MLP rich temporal | alpha=0.001 | 0.828 | 0.848 (0.775–0.915) | 0.806 | 0.672 | 0.186 | 0.174 | 25/91 |
| MLP large | alpha=0.0001 | 0.861 | 0.858 (0.772–0.934) | 0.815 | 0.667 | 0.190 | 0.182 | 50/91 |
| Logistic regression current | C=10 | 0.885 | 0.852 (0.768–0.927) | 0.805 | 0.673 | 0.156 | 0.094 | 32/91 |
| Logistic regression temporal | C=10 | 0.876 | 0.866 (0.784–0.936) | 0.819 | 0.709 | 0.149 | 0.082 | 25/91 |
| Random Forest temporal | depth=12, leaf=3 | 0.888 | **0.881 (0.815–0.937)** | **0.837** | **0.711** | 0.136 | 0.082 | 25/91 |
| Random Forest rich temporal | depth=12, leaf=1 | 0.887 | 0.880 (0.816–0.935) | 0.835 | 0.709 | **0.136** | **0.077** | **22/91** |

On this run, tuned logistic regression and Random Forest beat the MLP point estimates on several ranking and F1 metrics. Their AUROC intervals still overlap substantially. Only nine test episodes failed, the test cohort was already examined in earlier MLP and fixed-setting analyses, and only one simulator split/training seed is available. Treat this comparison as exploratory evidence that traditional classifiers can be competitive here—not as a confirmatory claim that they generally outperform deep learning. At least one tuned MLP reached its 500-iteration limit without convergence; details are in [`training.log`](../results/tuned_comparison_new/training.log).

## Interpretation and limitations

No model is best on every metric. In the tuned comparison, Random Forest led ranking and thresholded F1 point estimates, while false alerts remained common for all families. The MLPs did not dominate the traditional models, but the small number of failed episodes and overlapping episode-bootstrap intervals prevent a confident ranking.

The episode-level failure prevalence was 9%, while the scored-window positive prevalence was 36.5%; failed episodes contribute more windows because they generally last longer. F1 thresholds were selected on window-level validation data, while false alerts are summarized per episode. The label is eventual task non-success at termination or timeout, not failure within a defined future horizon. Warning lead is measured to the 50-step timeout. These results are simulated physics, not robot-hardware measurements.

Offline predictor comparisons remain exploratory because they reuse one training split. The newest closed-loop evaluation is the fixed-25-mm nine-model test at the top of this page: predictor-triggered policies did not improve success over the matched no-intervention arm. See [`report/Forecast_to_Act_Project_Milestone.tex`](../report/Forecast_to_Act_Project_Milestone.tex) for the complete report and [`results/high_noise_all_models_20261128/`](../results/high_noise_all_models_20261128/) for the fixed-noise run artifacts.
