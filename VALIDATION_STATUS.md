# Forecast-to-Act physics validation status

## Fresh closed-loop test of diagnostic-F1 cutoffs (2026-11-28)

- Selected each model's diagnostic threshold by maximizing episode-level F1 on 30 validation no-intervention episodes (seeds 997000–997029, 8 failures), using the maximum eligible risk score per episode and a 0.01 grid.
- Tested the nine locked thresholds plus no intervention in 100 fresh matched ManiSkill/SAPIEN CPU-physics episodes per arm at fixed 25 mm noise (seeds 999000–999099).
- No intervention: 66/100 success. Each active policy: 67/100 success, one rescued episode (999028), zero harmed episodes. Paired success change +0.010, 95% episode-bootstrap interval [0.000, 0.030]. The interval touches zero; all models rescued the same episode.
- Active arms averaged 0.13–0.15 interventions per episode. Mean illustrative cost was 3.671–3.681 versus 3.706 for no intervention; paired cost intervals include zero. The test shows a small shared effect, not model-family separation.
- Run configuration and raw source files: `results/diagnostic_threshold_policy_test_20261128/`.

## All predictor families under fixed 25 mm observation noise (2026-11-28)

- Completed validation on 30 fresh ManiSkill/SAPIEN CPU-physics episodes (seeds 997000–997029), comparing active thresholds 0.20 and 0.50 for all nine predictor families. The success-based primary selector chose no intervention for three models; the best active candidate selected threshold 0.20 for every model.
- Completed a locked, matched 100-episode test for the no-intervention controller and all nine active predictor policies (seeds 998000–998099), all at fixed 25 mm observation noise.
- No intervention: 69 successes, 31 failures. Every active model policy also had 69 successes and 31 failures; each had 0 rescued and 0 harmed episodes. Intervention frequency was 0.12–0.13 per episode, and mean illustrative cost increased by 0.060–0.065.
- The no-intervention arm produced 1,671 scored steps across 31 failed and 69 successful episodes. Online AUROC ranged 0.664–0.734; Random Forest rich temporal was highest at 0.734 (episode-bootstrap 95% CI 0.672–0.799). This ranking is exploratory and did not translate into higher task success under the tested recovery action.
- Results, validation selection, and raw records: `results/high_noise_all_models_20261128/`. Table sources are generated from saved JSON metrics.

## Fixed-noise no-predictor challenge baseline (2026-11-28)

- To increase the number of observed baseline failures, ran 100 fresh no-predictor, no-intervention ManiSkill/SAPIEN CPU-physics episodes with observation noise fixed at 25 mm (seeds 996000–996099).
- The unchanged geometric controller succeeded on 70/100 and failed on 30/100 episodes; mean length was 29.64 control steps. This is a separate higher-noise condition, not a re-labeling of the earlier mixed-noise 86-success/14-failure cohort.
- This independent-seed baseline alone does not show predictor improvement; see the matched all-model evaluation above.
- Raw records/configuration/metrics: `results/no_predictor_sigma25_20261128/`.
- An earlier nine-model, four-threshold sweep was interrupted before saving complete results. The completed two-threshold validation and matched test above supersede that incomplete attempt.

## Previous separate mixed-noise ARMA test (2026-11-28)

- Added a conditional ARMA(1,1) feature forecaster with a logistic failure-risk head. It forecasts the seven past-only observation channels using six-step windows; training-only three-fold episode-grouped CV selected ARMA order (1,1) and logistic `C=10` from 2,810 training windows.
- Fresh validation seeds 993000–993029: no intervention and active `tau=0.20` each succeeded 25/30. The primary validation selector therefore chose no intervention; the active candidate was separately locked for the efficacy comparison.
- Fresh matched test seeds 994000–994099: no intervention succeeded 87/100 (13 failures); ARMA policy succeeded 88/100 (12 failures), with 5 interventions. It rescued one episode (994022), harmed none; paired success difference +0.010, 95% episode-bootstrap CI [0.000, 0.030]. Evidence is uncertain and from one cohort.
- Online no-intervention scores had AUROC 0.785 (95% episode-bootstrap CI [0.661, 0.886]), AUPRC 0.749, and Brier 0.238 across 13 failed and 87 successful episodes.
- A traced failed test seed 994005 moved the TCP about 20 mm per 50 ms controller step over the first 20 steps, while cube-goal distance remained about 0.20 m and the controller reached push stage at step 31. Predictor scoring ends at step 29; earlier risk alerts were blocked by the stage/stall rule while not pushing. This individual diagnostic suggests approach/contact and coverage limitations, not that nominal translation speed is generally too slow.
- Artifacts: `results/arma_baseline_20261128/` and `results/arma_closed_loop_20261128/`. The separate eight-model cohort baseline had 14 failures; it used seeds 992000–992099, so the different 13-failure ARMA baseline is expected sampling variation.

## Previous mixed-noise all-model active intervention comparison (2026-11-28)

- Evaluated eight validation-selected active model policies plus no intervention in fresh ManiSkill/SAPIEN CPU-physics rollouts. Validation used 30 episodes (991000–991029); locked test used matched reset seeds 992000–992099 (100 episodes per arm).
- The primary validation success selector chose no intervention for every model because all candidates tied at 27/30. The best active candidate for each model was separately selected on validation, then tested without threshold changes.
- No intervention succeeded 86/100. Every active model arm succeeded 89/100 (0.09 interventions/episode), rescuing the same three episodes and harming none. Paired success difference was +0.030; 95% episode-bootstrap interval [0.000, 0.070]. This is a positive point estimate with substantial uncertainty; the interval includes no improvement.
- All eight arms had identical success/intervention counts. Do not claim a model-family advantage. There were 14 failures in the no-intervention cohort; additional independent cohorts are needed.
- Artifacts: `results/closed_loop_intervention_all_20261128/`, including validation configs, locked test artifacts, raw episode records, generated tables, and a run README.
- Updated the report and editable slides to use this experiment as the current intervention result. The separate 39-to-3 stage/stall ablation remains documented as an earlier filtering result.

## Actual execution in this environment

- 8/8 unit tests passed (`python -m unittest discover -s tests -v`).
- Source modules `numpy`, `sklearn`, `torch`, `pytest` are present.
- Executed a real ManiSkill `PushCube-v1` pilot for `oracle_reapproach` using seeds 930000–930001, current-state model, and forced threshold 0.0. Runtime: Python 3.12.10, ManiSkill 3.0.1, SAPIEN 3.0.3, Gymnasium 1.4.0, CPU Torch 2.15.0; ManiSkill fell back from unavailable CUDA rendering to CPU rendering.
- Both episodes succeeded in both arms (no intervention 2/2; oracle re-approach 2/2). Each triggered episode had one intervention. The no-intervention episodes took 7 and 13 steps; the intervention episodes took 9 and 11 steps. Neither reference episode failed, so this pilot cannot establish a rescue effect; the zero threshold was an execution stress setting, not a tuned policy.
- Raw pilot records and logs are saved in `results/extension/oracle_reapproach_pilot_20261128/`. This was a compatibility check only; no full validation/test policy comparison was run.
- Ran the exact `forecast_extensions.py` from merged branch commit `9d40a3a` for a 30-episode validation cohort (seeds 940000–940029) and a fresh 100-episode candidate cohort (950000–950099), using current-state and temporal models and the noisy-observation `reapproach` intervention. Validation chose no intervention overall; among intervention candidates, threshold 0.65 had the lowest validation cost for both models.
- On the test cohort, no intervention succeeded 91/100. The secondary current-state candidate succeeded 95/100 with 34 total interventions; the temporal candidate succeeded 94/100 with 61. Matched-seed bootstrap 95% intervals for success-rate differences were [-0.01, 0.10] and [-0.01, 0.08]; cost-difference intervals were [-0.793, 0.216] and [-0.495, 0.391]. Each interval includes zero. Paired episode analysis counted 5 rescued/1 harmed for current state and 4 rescued/1 harmed for temporal. These are exploratory candidates because validation selected no intervention overall.
- Run outputs, selected policies, generated table, and reproduction notes are in `results/extension/groupmate_evaluation_improvements_20261128/`. That earlier run tested risk-only re-approach, not the stage/stall guard. The current `forecast_extensions.py` includes the guard; its separate paired result is recorded below in **Current closed-loop evidence** and the 100-episode artifacts.
- The existing `run_physics_validation.sh` remains a separate staged protocol and has not been executed end-to-end.

## Current closed-loop evidence

- Recovery-filter test: fixed 25 mm observation noise, 100 validation episodes (1001000--1001099), then 100 fresh matched test seeds (1005000--1005099). Validation selected two stalled-window confirmations and a mean of the latest three noisy cube/TCP poses during re-approach. No intervention failed 37/100 on test; current MLP, temporal MLP, logistic temporal, temporal Random Forest, and rich Random Forest each failed 31/100 (6 rescued, 0 harmed; paired success change +0.06, 95% episode-bootstrap interval [+0.02, +0.11]). Other predictors failed 32--34/100. Intervention rates were 0.16--0.22 per episode. The raw-pose logistic-temporal comparator had 33 failures on the same seeds; filter versus raw improvement was +0.02 with interval [-0.03, +0.08]. See `results/recovery_filter_test_20261129/`.
- Validation selected logistic-temporal threshold 0.50 after a small candidate sweep; on validation it achieved 80/100 versus 75/100 with no intervention (5 rescued, 0 harmed; 0.14 interventions/episode). On test it achieved 69/100 versus 63/100 (6 rescued, 0 harmed; +0.06, 95% interval [+0.02, +0.11]). This is a promising repeated simulator effect, not evidence of physical-robot safety or cross-task generalization.
- Independent locked replication on seeds 1006000--1006099: no intervention succeeded 66/100; logistic temporal with the same threshold, gate, and filter succeeded 70/100 (4 rescued, 0 harmed; 0.22 interventions/episode; paired +0.04, 95% interval [+0.01, +0.08]).
- Model outcome sets differ under the two-confirmation guard: rescued-seed union 10, intersection 2. AUROC on 1,849 no-intervention test steps ranged 0.686--0.720 with overlapping episode-bootstrap intervals. Cross-model ranking remains exploratory because the logistic-temporal cutoff used a larger closed-loop success sweep, while other cutoffs came from the earlier F1 selection.
- Online shadow comparison: all eight tuned MLP/logistic-regression/Random-Forest models scored observations during 100 fresh no-intervention PushCube CPU-physics rollouts (seeds 990000--990099). The controller completed 90 successes and 10 failures; 794 eligible steps were scored. Scores are in `results/closed_loop_primary_20261128/shadow_online/`; they are not replayed offline scores.
- Stage/stall ablation: on matched test seeds 900000--900099, the risk-only temporal policy and stage/stall-guard temporal policy each had 92/100 success, against 92/100 no-intervention. The guard reduced interventions from 39 to 3. Those three occurred on episodes that failed in both arms, so none were rescued. Paired cost difference versus no intervention was +0.015 (95% episode-bootstrap interval [0.000, 0.030]); weights are illustrative. Detailed metrics and validation selection are in `results/heldout_stage_stall/`, `results/heldout_risk_only/`, `results/validation_stage_stall_fresh/`, and `results/selected_stage_stall.json`.
- Earlier guard tests found no rescues. The new two-confirmation filtered recovery improves outcomes on the current cohorts, but the test still has only 100 episodes and one model-training split. All results are simulation-only.

## Recommended unified execution

Use the one runner from the repository root:

```bash
bash run_experiment.sh check
bash run_experiment.sh train
bash run_experiment.sh shadow
bash run_experiment.sh closed-loop
```

`closed-loop` selects thresholds on fresh validation rollouts and uses locked policies on disjoint test seeds. It defaults to `stage_stall_guard`; set `DECISION_RULE=risk_only` or `progress_guard` to compare other rules. Set `RUNROOT=results/my_run` for a named output directory. The previous shell launchers remain compatibility aliases. Never tune thresholds on the held-out test cohort.

## Experiment provenance

This extension uses frozen pretrained models and a simulator-tested re-approach maneuver; the original repository baseline uses privileged oracle state correction. The filter uses only noisy observations, but it has **not been validated on physical robot hardware or for deployment safety**.

Added `oracle_reapproach`: the same stage-reset recovery maneuver receives ground-truth cube/TCP poses during its active window. This is a privileged localization upper-bound diagnostic, not a realistic sensing or recovery claim. The two-seed forced-trigger pilot confirms the code path executes but provides no evidence of efficacy.

Per-policy comparisons are matched by initial seed/noise assignment; robot states may diverge after interventions. Equal-time episode metrics condition on episodes surviving to a selected step. Samples may have very few failures; report the positive episode count and uncertainty, not just point metrics.

## Additional correctness fix in this package

Fixed a threshold-zero bug in `evaluate_rollouts`: `threshold or .5` silently turned an explicitly requested `0.0` threshold into `0.5`. This mattered for the forced-intervention physics pilot. Added an eighth regression test to ensure a zero threshold is preserved.
