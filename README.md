# Forecast-to-Act

**Risk-aware decisions for interactive robot tasks.** This research project asks whether recent execution history improves failure prediction and whether predictions can improve closed-loop decisions. The primary task is ManiSkill `PushCube-v1`, evaluated with SAPIEN and CPU PhysX.

**Authors:** Boyang Yan and Austin Song · University of Virginia

## Start here

- [Measured results](docs/results.md): predictor comparison, sample sizes, interpretation, and links to source metrics.
- [Experiment and reproduction guide](docs/experiment.md): task/controller details, environment setup, and commands for data collection and training.
- [Extended decision experiments](docs/extended-evaluation.md): episode-equal prediction analysis, calibration, policy selection, interventions, and staged validation.
- [Codebase guide](docs/codebase-guide.md): what each script, folder, and output is for, with a recommended run order.
- [Editable slide deck](deliverables/Forecast_to_Act_Presentation.md): Marp-compatible Markdown source.

Use one entry point for project runs: `bash run_experiment.sh check`, `train`, `shadow`, or `closed-loop`; `all` runs the full workflow. New report and slide claims are based on logged closed-loop simulator runs. Historical offline prediction tables remain analysis artifacts and are not presented as closed-loop policy results.

## Current status

The report and editable deck distinguish online predictions observed during closed-loop simulator rollouts from offline replay analyses. Task and policy outcomes come from actual ManiSkill/SAPIEN CPU-physics episodes. The `smoke` command is an internal code check only: its fabricated arrays are never results. See the [unified workflow guide](docs/codebase-guide.md#one-runner-workflow).

The current-state MLP (7 inputs) is the original baseline. The predictor set also includes temporal MLPs, logistic regression, Random Forest, and an ARMA(1,1)-plus-logistic risk model. In the new matched 100-seed test at fixed 25 mm observation noise, the no-intervention arm and all nine predictor-triggered policies each had 69 successes and 31 failures; no active policy rescued or harmed a matched episode. The active policies triggered 12–13 interventions each and increased illustrative cost. This is direct evidence that the tested predictor policies did not improve success under this condition. See the [closed-loop results and reliability caveats](docs/results.md) and the [fixed-25-mm validation/test artifacts](results/high_noise_all_models_20261128/).

To measure a more challenging no-predictor baseline, a separate run fixed observation noise at 25 mm: the controller had **30 failures and 70 successes in 100 simulator episodes**. This is a distinct challenge condition, not a direct comparison against the mixed-noise predictor test. See its [run artifacts](results/no_predictor_sigma25_20261128/) and the matched-comparison caveat in [measured results](docs/results.md#higher-failure-no-predictor-challenge-cohort).

## Project documents and deliverables

- [Project proposal](deliverables/Forecast_to_Act-project-proposal.pdf)
- [Milestone report](deliverables/Forecast_to_Act__Project_milestone.pdf)
- [Final report](deliverables/Forecast_to_Act_Final_Report.pdf) — six pages; empirical tables use closed-loop simulator runs. Source: [`report/Forecast_to_Act_Project_Milestone.tex`](report/Forecast_to_Act_Project_Milestone.tex).
- [Editable presentation source](deliverables/Forecast_to_Act_Presentation.md) (Markdown; update this source when changing slides)
- [Physics demo video](deliverables/Forecast_to_Act_Demo.mp4) — rendered from held-out ManiSkill test seeds.

## Main code and evidence

- [`experiment.py`](experiment.py): collection, training, and baseline evaluation.
- [`forecast_extensions.py`](forecast_extensions.py): additional prediction and decision experiments.
- [`results/temporal_trial_new/`](results/temporal_trial_new/): original four-MLP predictor comparison and its metrics.
- [`results/traditional_trial_new/`](results/traditional_trial_new/): eight-model comparison, including logistic regression and Random Forest, with model files and metrics.
- [`results/tuned_comparison_new/`](results/tuned_comparison_new/): current eight-model comparison with training-only grouped hyperparameter search.
- [`results/closed_loop_primary_20261128/shadow_online/`](results/closed_loop_primary_20261128/shadow_online/): online scores for all eight predictors during fresh closed-loop simulator trajectories.
- [`results/closed_loop_intervention_all_20261128/`](results/closed_loop_intervention_all_20261128/): validation-selected active policies for all eight predictors and their matched 100-episode closed-loop test.
- [`results/arma_baseline_20261128/`](results/arma_baseline_20261128/): tuned ARMA(1,1)-logistic model; [`ARMA closed-loop evaluation`](results/arma_closed_loop_20261128/) has its separate validation/test cohorts and traced diagnostic.
- [`results/no_predictor_sigma25_20261128/`](results/no_predictor_sigma25_20261128/): 100-episode, fixed-25-mm-noise no-predictor challenge cohort (30 failures, 70 successes).
- [`results/high_noise_all_models_20261128/`](results/high_noise_all_models_20261128/): validation and matched fixed-25-mm closed-loop test for all nine predictor families.
- [`results/heldout_stage_stall/`](results/heldout_stage_stall/): groupmate's locked 100-episode stage/stall-guard policy test.
- [`report/REPORT_CHANGELOG.md`](report/REPORT_CHANGELOG.md): report updates and open issues.

All reported task outcomes are from simulation, not physical robot hardware. The current label is eventual episode non-success, not failure within a specified future horizon. The oracle sensing intervention uses exact simulator poses and is not a deployable robot recovery action.

## References

- [ManiSkill quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html)
- [PushCube task source](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_cube.py)
- [ManiSkill observations](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
