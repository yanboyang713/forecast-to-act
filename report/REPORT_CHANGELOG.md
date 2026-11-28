# Report changelog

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
