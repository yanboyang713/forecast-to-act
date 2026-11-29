# Report changelog

## 2026-11-29 — research-paper revision

- Reframed the manuscript around the prediction-to-decision research questions; rewrote the abstract, introduction, related work, problem definition, methods, results, discussion, and conclusion in research-paper style.
- Grounded the results in the current closed-loop 25 mm test and fresh logistic-temporal replication. Clarified that the reported label is eventual episode non-success, not a fixed-horizon event, and that model-policy rankings are exploratory because validation objectives differ.
- Corrected the measurement-noise description to independent per-step Gaussian errors and specified the actual re-approach estimator, two-confirmation guard, model inputs, ARMA feature head, and test cohorts.
- Added a reproducible 10-bin equal-width, control-step ECE calculation from saved no-intervention simulator scores. ECE is labeled descriptive because scores within an episode are correlated.
- Regenerated the online-prediction and policy tables from measured JSON artifacts, clarified percentage-point intervals, corrected bibliographic author/title metadata against publisher proceedings, rebuilt the report PDF, and synchronized the final-report deliverable.

## 2026-11-29 — reconciled report cohort and policy details

- Replaced the stale abstract and methods description for the earlier 999000--999099 cohort with the primary 1005000--1005099 nine-policy comparison and fresh 1006000--1006099 logistic-temporal replication.
- Corrected the primary intervention description to two stall confirmations and three-sample noisy-pose averaging during re-approach.
- Kept exploratory filter-window and guard pilots summarized in the experiment README, clearly marked as validation pilots rather than independent test evidence.
- Rebuilt the PDF after checking the report's cohort, threshold-selection, and intervention details against saved result artifacts.

## 2026-11-29 — iterative recovery-policy improvement

- Added causal three-sample averaging of noisy cube/TCP poses during controller re-approach, bounded by approach completion or 25 steps. Kept the same recovery action and applied a two-confirmation stage/stall guard.
- Validation on seeds 1001000–1001099 selected logistic-temporal threshold 0.50 and two stall confirmations. Logistic temporal reached 80/100 success versus 75/100 without intervention (5 rescued, 0 harmed; 0.14 interventions/episode). A one-confirmation pilot increased interventions to 0.40/episode; three confirmations produced 79/100 at 0.14/episode.
- Fresh fixed-25-mm test on seeds 1005000–1005099: no intervention 63/100 success (37 failures). Five filtered policies reached 69/100 (6 rescued, 0 harmed; paired 95% interval +2 to +11 points); other models ranged from 66 to 68 successes. Rescued episode sets differed (union 10, intersection 2).
- Same-seed raw-pose logistic-temporal comparator reached 67/100 (4 rescued, 0 harmed); the filter's incremental +2-point effect had a paired interval [-3, +8], so filtering's extra contribution remains uncertain.
- Ran a second fresh 100-seed replication of locked logistic temporal at 25 mm noise (seeds 1006000–1006099): no intervention 66/100, filtered policy 70/100, four rescued and none harmed; paired difference +0.04, 95% interval [+0.01, +0.08].
- Updated the primary results table, online prediction table, README, results guide, validation status, and editable slides. Cross-model ranking is labeled exploratory because logistic-temporal threshold selection used a broader closed-loop success sweep while other cutoffs came from earlier F1 tuning.
- Tables and summary JSON were regenerated from measured simulator artifacts. Recompiled the LaTeX report successfully; the PDF remains six letter-size pages, and the final-report deliverable was synchronized.

## 2026-11-28 — fresh closed-loop test of validation-F1 cutoffs

- Used the existing 30-episode fixed-25-mm validation cohort (8 failures) to select nine model-specific episode-F1 cutoffs, then locked them for a fresh 100-seed-per-arm ManiSkill/SAPIEN test on seeds 999000–999099.
- No intervention succeeded 66/100; every active policy succeeded 67/100. All policies rescued the same matched failure (999028), harmed none, and had paired success difference +0.010 (95% episode-bootstrap interval [0.000, 0.030]). Interventions averaged 0.13–0.15 per episode; mean illustrative cost was 3.671–3.681 versus 3.706, with paired cost intervals including zero.
- Recomputed online prediction diagnostics, generated new prediction and policy tables, updated the README, results guide, validation status, editable slides, and report. The report uses the new cohort as its primary policy test; the prior fixed-0.20 test remains documented as a separate historical cohort.
- Rebuilt the report PDF and synchronized the final-report deliverable. The report remains six pages. The new policy test used actual closed-loop SAPIEN/ManiSkill CPU physics; no synthetic outcomes were added.

## 2026-11-28 — all nine models tested at fixed 25 mm noise

- Ran validation on 30 fresh episodes (seeds 997000–997029) with candidate thresholds 0.20 and 0.50; the selected active threshold was 0.20 for every model.
- Ran a locked, matched 100-episode ManiSkill/SAPIEN CPU-physics test on seeds 998000–998099 at fixed 25 mm noise for the no-intervention arm and all nine predictor policies, including ARMA.
- No intervention and every active policy had 69/100 successes and 31/100 failures. No active policy rescued or harmed a matched episode; interventions increased by 0.12–0.13 per episode and illustrative cost rose by 0.060–0.065.
- Regenerated online metrics and the policy table from saved simulator artifacts. Replaced the mixed-noise report results and Table 2 with this fixed-noise comparison, updated the editable slides and guides, rebuilt the report PDF, and synchronized the final-report deliverable. The compiled report is six pages.

## 2026-11-28 — diagnose identical all-model policy outcomes

- Analyzed the fixed-25-mm test's saved intervention and shadow-vote logs. At diagnostic threshold 0.50, models cast 370–611 positive votes on the same 1,671 state-steps and differed in action vote on 51.7% of steps; after the shared guard, intervention-set intersection/union was 12/13 episodes (pairwise Jaccard 0.923–1.000).
- All triggered episodes were baseline failures, and none was rescued. Added the diagnostic artifact and documented why predictor retraining alone is not the immediate next step; recommended validating the recovery maneuver first, then training/tuning on fixed-noise data and evaluating locked policies on a fresh test cohort.
- Updated the report discussion and results documentation. These are diagnostic measurements from the existing simulator test, not a new rollout or a claim of model-specific success effects.

## 2026-11-28 — tune diagnostic score cutoffs

- Searched a 0.01 threshold grid using episode-level F1 on the 30 validation no-intervention simulator episodes (8 failures); each episode's score is its maximum eligible online risk. Thresholds are selected on validation only and then evaluated once on the existing held-out no-intervention test rollouts.
- Selected model-specific cutoffs ranged 0.73–1.00. Test F1 improved over a common 0.50 diagnostic cutoff for all nine models (0.633–0.712 versus 0.504–0.636). Model-specific test action-vote disagreement was 17.6% of shared steps, and episode alert union/intersection were 59/16.
- This is offline threshold analysis of scores from real closed-loop simulator trajectories, not a new simulator run or policy threshold search. The fixed-25-mm closed-loop success table remains unchanged; the small validation failure count makes cutoffs provisional.

## 2026-11-28 — fixed-noise challenge baseline

- Added the measured 100-episode no-predictor/no-intervention cohort at fixed 25 mm observation noise: 70 successes, 30 failures, mean 29.64 steps (seeds 996000–996099).
- Clarified in the report, README, results guide, validation status, and editable slides that the 70/30 no-predictor challenge run is a separate fixed-noise seed cohort, not the matched all-model test baseline.
- The initial wide-grid validation sweep was interrupted and later superseded by the completed two-threshold validation and matched test documented above.
- Retained source evidence under `results/no_predictor_sigma25_20261128/` and a standalone challenge-only table as a run artifact.

## 2026-11-28 — All-model active intervention test

- Evaluated validation-selected active policies for all eight MLP, logistic-regression, and Random Forest predictors in fresh closed-loop ManiSkill/SAPIEN CPU-physics rollouts (100 matched test seeds, 992000–992099).
- No intervention succeeded 86/100; every active policy succeeded 89/100, with three rescued episodes, no harmed episodes, and 0.09 interventions per episode. Paired success difference was +0.030 (95% episode-bootstrap interval [0.000, 0.070]); the interval includes no improvement.
- Validation's primary success selector chose no intervention for all models (27/30 successes for all candidates); the active-policy test is a separately labeled candidate comparison selected using validation only.
- Added source JSON/JSONL artifacts and generated online-prediction and closed-loop policy tables under `results/closed_loop_intervention_all_20261128/`. Updated the report and editable Markdown slides with the result and uncertainty. Compiled successfully to five pages total; Sections 1–5 currently extend through page 4, with references on page 5, so the three-page target remains open.

## 2026-11-28 — ARMA risk predictor

- Added a conditional ARMA(1,1) time-series feature forecaster with a logistic failure-risk head. Training-only episode-grouped CV selected the ARMA order and logistic regularization using 400 simulator training episodes.
- Evaluated the active candidate in fresh closed-loop simulator episodes. No intervention: 87/100; ARMA policy: 88/100, one rescued failure, no harms, paired success difference +0.010 (95% interval [0.000, 0.030]). This interval includes zero.
- Added online prediction metrics from 100 no-intervention physics rollouts (13 failures), generated tables, raw traces, and a per-run README under `results/arma_closed_loop_20261128/`.
- A traced failed episode showed approach/contact failure despite substantial TCP displacement; the guard withheld alerts outside the push stage, and risk scoring stops at step 29. Documented this as a diagnostic limitation, not a population-level controller finding.
- Updated README, codebase and experiment guides, results guide, validation status, report, and editable slides. The report compiled successfully to six pages total; Sections 1–5 end on page 4, with author/AI appendix material on page 5 and references on page 6. One underfull-vbox layout warning remains; no unresolved or duplicate references remain. The three-page target for Sections 1–5 remains open.

## 2026-11-28 — Closed-loop-only paper and unified runner

- Consolidated the shell workflows behind `run_experiment.sh` (`check`, `train`, `shadow`, `closed-loop`, `all`) while retaining the former launchers as compatibility aliases. The unified runner exposes `stage_stall_guard` (default), `risk_only`, and `progress_guard`; `forecast_extensions.py` remains the implementation module and reuses the shared simulator/controller in `experiment.py`.
- Added online shadow scoring for all eight predictors during 100 actual no-intervention ManiSkill/SAPIEN CPU-physics episodes (seeds 990000--990099). The run had 10 failures, 90 successes, and 794 eligible scored steps. Random Forest temporal AUROC/AUPRC/Brier were 0.882/0.805/0.124; current-state MLP was 0.858/0.783/0.136. Whole-episode AUROC intervals overlap, so the family ranking is exploratory. Metrics and run configuration are preserved under `results/closed_loop_primary_20261128/shadow_online/`.
- Audited the groupmate's stage/stall-guard artifacts. On matched 100-episode test seeds 900000--900099, risk-only temporal policy had 39 interventions and stage/stall guard had 3; both and no intervention achieved 92/100 success. The three guarded interventions were on episodes that failed in both arms; no failure was rescued. The guard's cost difference versus no intervention was +0.015 (paired 95% episode-bootstrap interval [0.000, 0.030]) using illustrative weights. Generated `results/guard_comparison_table.tex` from source JSON.
- Replaced offline predictor-score tables and oracle-sensing claims in the report with closed-loop online scores and policy outcomes. Rewrote the presentation in editable Marp Markdown at `deliverables/Forecast_to_Act_Presentation.md`; moved the superseded PowerPoint to `deliverables/archive/` so it is not mistaken for the current deck.
- Recompiled the report successfully to five pages and synchronized `deliverables/Forecast_to_Act_Final_Report.pdf`. No unresolved citation/reference warnings were found; the shorter report now contains the methods, closed-loop predictor table, guard ablation, limitations, author section, AI disclosure, and references.
- Remaining research limitation: only 10 failures in the online shadow cohort and 8 failures in the guard test cohort; stage/stall reduced alert burden but did not demonstrate recovery. Repeat with more diverse failures and fresh cohorts before claiming reliable policy improvement.

## 2026-11-28 — Clarified baseline and temporal model roles

- README and report now identify the 7-input current-state MLP as the baseline, the 21-input temporal MLP and 35-input rich temporal MLP as history-feature comparisons, and `temporal_large` as a larger architecture using the same 35 inputs as `temporal_rich`.
- Corrected the report's prior 28-feature count for the rich temporal models; no model inputs or experiment results changed.
- Added the measured held-out results for all four models to the README and corrected model labels in the report results table and discussion. The JSON metrics remain the source of record.
- Recompiled the report after updating the model descriptions; the final report PDF is synchronized.

## 2026-11-28 — Split project documentation into focused guides

- Replaced the long root README with a concise project entry point linking to separate results, experiment/reproduction, and extended-evaluation Markdown guides.
- Preserved source-of-record links, measured results, model roles, run commands, deliverables, and scientific validity caveats across the new pages.

## 2026-11-28 — Added traditional predictor comparisons

- Added logistic regression on current-state and temporal features, plus Random Forest on temporal and rich temporal features. These are non-neural classifiers suited to the binary episode-outcome label; no continuous ARIMA target was introduced.
- Trained and evaluated the eight-model set on the existing real-physics, episode-disjoint 400/100/100 trajectories. Results, models, configuration, and logs are preserved under `results/traditional_trial_new/`; the original four-MLP run remains unchanged.
- Added four-setting hyperparameter searches for each of the eight models, scored with three-fold GroupKFold on training episodes grouped by trajectory. The selected models were refit on training episodes; F1 cutoffs were selected on validation episodes. Test results and selected settings are in `results/tuned_comparison_new/`.
- Added a JSON-driven LaTeX table generator, updated the README/results guides, and integrated the tuned comparison into the LaTeX report. Closed-loop extension modes accept all eight predictors.
- Results are exploratory because the same nine-failure test cohort was previously examined for the MLP and fixed-setting comparisons. Episode-bootstrap AUROC intervals overlap, and the new models have not been evaluated in locked closed-loop rollouts.
- Regenerated report figures with corrected 35-feature labels and a model-family pipeline, then recompiled the report. It is nine pages total; underfull-vbox warnings remain on pages 3 and 5. The final PDF in `deliverables/` was synchronized from this build.

## 2026-11-28 — Ground-truth-assisted recovery diagnostic

- Added an `oracle_reapproach` intervention mode to the evaluation extension. On a risk trigger it resets the geometric controller's approach stage and uses exact simulator cube/TCP positions during the active recovery window; the existing noisy-observation `reapproach` and oracle state-substitution modes remain separate.
- Updated the extension guide and validation status to label this as a privileged localization diagnostic, not a deployable robot policy.
- Ran a two-seed real ManiSkill CPU-physics compatibility pilot (seeds 930000--930001, forced threshold 0.0): oracle re-approach and no-intervention each succeeded 2/2. Neither baseline episode failed, so the pilot provides no rescue-efficacy evidence. Per-episode logs, decision logs, configuration, and metrics are preserved in `results/extension/oracle_reapproach_pilot_20261128/`.
- Executed the merged evaluation-improvements branch code (`9d40a3a`) using 30 validation episodes (940000--940029) and a fresh 100-episode candidate cohort (950000--950099). Validation selected no intervention overall. Threshold-0.65 candidates achieved 95/100 (current) and 94/100 (temporal) successes versus 91/100 no-intervention; paired intervals included zero. Generated the RQ2 table from JSON source in the run directory. The groupmate's separate stuck-confirmation method is not present in this branch.
- Updated the abstract and RQ2 discussion and recompiled the LaTeX report successfully to eight pages total. The generated decision table fits the page width; one underfull-vbox warning remains on page 6, with no unresolved citation warnings.
- Open issue: obtain the actual stuck-check implementation and its original run provenance; evaluate it on validation-selected logic and a separate fresh seed cohort. The current branch results do not reproduce the reported 39-to-3 intervention test.

## 2026-11-27 — Final course package

- Updated the CoRL-style report to use the new 400/100/100 predictor split as the primary result, added verified temporal-risk references, protocol/metric definitions, noise-stratified performance, model/risk figures, historical decision results, discussion, and conclusion.
- Compiled `report/Forecast_to_Act_Project_Milestone.tex` to eight pages total: seven pages of paper content and one references page. Sections and figures were checked by extracting page text; the final compile has no unresolved citation warnings.
- Produced `deliverables/Forecast_to_Act_Demo.mp4`, a 57.5-second 1280×720 H.264 real-physics demo; `deliverables/Forecast_to_Act_Presentation.pptx`, an 11-slide deck with embedded demo and speaker notes; and `deliverables/Forecast_to_Act_Final_Report.pdf`.
- The contribution section remains marked for author confirmation because person-by-person roles were not documented in the project files at build time.

## 2026-11-27 — New held-out temporal comparison

- Collected actual CPU PhysX trajectories on disjoint seeds: train 400 episodes (365 successes, 35 failures; 500000–500399), validation 100 (91/9; 600000–600099), test 100 (91/9; 700000–700099). Runtime succeeded after installing `vulkan-swrast` and setting `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`.
- Trained current-state, original temporal, rich 28-feature temporal, and larger 28-feature temporal MLP variants. `physics_report.py` generated `results/temporal_trial_new/physics_summary.json` from the raw `.npz` episodes and prediction JSON; `results_tables.tex` is generated from those measured summaries.
- New held-out scores: current AUROC/AUPRC/F1 = .846/.806/.670; temporal = .842/.798/.676; rich temporal = .845/.806/.683; larger temporal = .858/.815/.667. Current model has best Brier/ECE (.153/.099). Temporal calibration is worse; false alerts are 30/91, 29/91, and 50/91 for the temporal variants. Episode-bootstrap AUROC intervals overlap.
- Updated the manuscript to make the fresh split the primary prediction result and moved the earlier pilot/closed-loop table to supplementary historical results. No new closed-loop intervention comparison was run. Conclusions explicitly reject a uniform temporal winner.
- Open issue: only nine test episodes failed and model training used one initialization. Next valid improvement is episode-aware training and validation-level decision tuning, then a new untouched physics test set after all choices are fixed. Do not use the current new test set for further tuning.

## 2026-11-27 — Exploratory temporal model trial

- Added past-only temporal features (net displacement, mean first/second differences, variability) and a larger MLP option; `train` retains the original baseline models and saves all outputs in a separate run directory.
- Retrained four model variants on the existing 200/60/60 episode splits. The larger temporal MLP scored AUROC 0.863, AUPRC 0.813, F1 0.724, Brier 0.133, ECE 0.126 on the reused test trajectories. The richer same-size temporal model underperformed the original temporal-feature model.
- Marked the trial as exploratory in the report because the existing test set informed model development, only five test episodes failed, and only one training seed was used. No claim that temporal modeling is consistently superior.
- Planned collection of 400 new training, 100 validation, and 100 test episodes was blocked while starting the first, 400-episode training batch. SAPIEN failed at startup (`vk::Instance::enumeratePhysicalDevices: ErrorInitializationFailed`); the previously documented Lavapipe ICD is absent from this host. Validation/test batches were not attempted, and no new episodes were collected.
- Recompiled with `latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/Forecast_to_Act_Project_Milestone.tex`; output is five pages, with Sections 1–5 ending on page 3. The final LaTeX pass completed without unresolved citation warnings.
- Open issue: restore a working Vulkan CPU ICD, collect new disjoint physics splits with sufficient failure episodes, then compare model variants on an untouched test set and multiple training seeds.

## 2026-11-03 — Verified simulation milestone

- Replaced proposal-only descriptions with the executed ManiSkill `PushCube-v1` setup, implemented current-state and temporal feature vectors, actual split seeds, evaluation metrics, and caveats.
- Preserved the two research questions and corrected the target description: this pilot labels eventual episode failure, not a fixed future horizon.
- Added baseline task outcomes, prediction scores, episode-bootstrap and Wilson intervals, timeout-warning measures, closed-loop oracle-sensing comparisons, and explicit illustrative-cost caveats.
- Synchronized the Markdown milestone with the CoRL-style LaTeX paper, bibliography, generated tables, and plots.
- Added an AI usage disclosure and clarified that results are simulated physics, not hardware experiments.

### Reproduction and validation

- Runtime: Arch Linux, Python 3.12.10, ManiSkill 3.0.1, SAPIEN 3.0.3, CPU PhysX. On this host, rendering required the downloaded Arch `vulkan-swrast`/lavapipe ICD under `/tmp/lavapipe`; the report JSON records runtime details.
- Experiment artifacts: `results/FINAL_REAL_PHYSICS_REPORT.json`, `results/models/prediction_metrics.json`, `results/models/config.json`, `results/results_tables.tex`, and per-split `.npz` files.
- Figures regenerated with `MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python plot_results.py`.
- Re-ran a fresh two-episode controller/API validation with ManiSkill/SAPIEN CPU physics and the lavapipe ICD: 2/2 successes. These validation episodes are kept separate from the fixed research splits and reported metrics.
- LaTeX compiled with `latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/Forecast_to_Act_Project_Milestone.tex`; the complete PDF is five pages, with Sections 1–5 ending on page 3 and figures/disclosure/references afterward. Extracted text and page images were inspected.
- Verified Python syntax and experiment shell syntax; no synthetic smoke output is included in the report.

### Limitations and next steps

- Only five of 60 held-out prediction episodes failed, so episode-bootstrap intervals are wide.
- The prediction target is eventual task failure by timeout, with warning lead measured to the timeout; a prospective fixed-horizon target needs a new labeling protocol and new evaluation.
- Inputs are simulator state poses with injected noise; the intervention uses exact simulator poses. Neither vision nor a real recovery maneuver is evaluated.
- The validation-selected decision was no intervention for both predictors. Threshold-only test improvements are exploratory and should not be interpreted as evidence of general benefit.
- Expand independent trajectory counts and failure diversity, calibrate a deployable observation source and intervention cost, and evaluate a genuine recovery action before making deployment claims.
