# Forecast-to-Act

**From temporal failure prediction to autonomous recovery decisions.** Forecast-to-Act studies whether recent execution history improves robot failure prediction and whether predictions can guide effective recovery. Experiments use ManiSkill 3 PushCube with SAPIEN CPU physics and noisy pose observations.

**Authors:** Boyang Yan and Austin Song · University of Virginia

## Final report

The [final report PDF](final_report_source_code/final_report.pdf) presents three related studies:

1. **Failure prediction:** Matched current-state and temporal MLPs achieve similar discrimination on 100 held-out episodes (AUROC 0.846 and 0.842).
2. **Risk-triggered recovery:** In a fixed 25 mm observation-noise study, five of nine predictor policies with a stall-gated filtered re-approach improve success from 63/100 to 69/100 without harming baseline successes. An independent cohort replicates the locked temporal logistic policy improvement from 66/100 to 70/100.
3. **Recovery timing and benefit:** In a distinct mixed-noise study, 178 of 182 nominal failures are recoverable at one or more of eight tested times, though recovery can also disrupt successful episodes. On 500 held-out seeds, learned recovery-benefit policies improve over nominal execution but do not beat the validation-selected fixed-time rule.

These studies use different controllers and conditions; their results are not a direct head-to-head comparison. All task outcomes are from simulation, not physical robot hardware. The report describes its label as eventual episode failure, rather than failure within a fixed future horizon.

## Report source

- [`final_report_source_code/`](final_report_source_code/): LaTeX source and supporting files for the final report, including `main.tex`, section files, bibliography, figures, and the CoRL style file.
- [Final report PDF](final_report_source_code/final_report.pdf)

The separate [`report/`](report/) directory contains the project milestone draft and its changelog.

## Start here

- [Measured results](docs/results.md): predictor comparisons, sample sizes, interpretation, and source metrics.
- [Experiment and reproduction guide](docs/experiment.md): task and controller details, environment setup, and commands for data collection and training.
- [Extended decision experiments](docs/extended-evaluation.md): episode-equal prediction analysis, calibration, policy selection, interventions, and staged validation.
- [Codebase guide](docs/codebase-guide.md): scripts, folders, outputs, and recommended run order.
- [Editable slide deck](deliverables/Forecast_to_Act_Presentation.md): Marp-compatible Markdown source.

The main experiment entry point is `bash run_experiment.sh` with `check`, `train`, `shadow`, or `closed-loop`; `all` runs the full workflow. See the [workflow guide](docs/codebase-guide.md#one-runner-workflow). The `smoke` command checks code plumbing with fabricated arrays; it is not a physics result.

## Project documents and demos

- [Project proposal](deliverables/Forecast_to_Act-project-proposal.pdf)
- [Milestone report](deliverables/Forecast_to_Act__Project_milestone.pdf)
- [Physics demo video](deliverables/Forecast_to_Act_Demo.mp4), rendered from held-out ManiSkill test seeds.
- [Editable presentation source](deliverables/Forecast_to_Act_Presentation.md)

## Code and experiment artifacts

- [`experiment.py`](experiment.py): trajectory collection, training, and baseline evaluation.
- [`forecast_extensions.py`](forecast_extensions.py): additional prediction and decision experiments.
- [`results/temporal_trial_new/`](results/temporal_trial_new/): original four-MLP predictor comparison and metrics.
- [`results/traditional_trial_new/`](results/traditional_trial_new/): eight-model comparison, including logistic regression and Random Forest.
- [`results/tuned_comparison_new/`](results/tuned_comparison_new/): grouped hyperparameter search and model comparison.
- [`results/closed_loop_primary_20261128/shadow_online/`](results/closed_loop_primary_20261128/shadow_online/): online scores for eight predictors during fresh closed-loop trajectories.
- [`results/closed_loop_intervention_all_20261128/`](results/closed_loop_intervention_all_20261128/): validation-selected policies and matched closed-loop evaluation.
- [`results/recovery_filter_test_20261129/`](results/recovery_filter_test_20261129/): recovery-filter validation, matched raw-pose comparison, and a fresh all-model test.
- [`results/heldout_stage_stall/`](results/heldout_stage_stall/): held-out stage/stall-guard policy evaluation.
- [`results/`](results/): additional cohort-specific prediction, intervention, and recovery-timing artifacts.

## Scope and interpretation

The project evaluates a scripted geometric controller and prescribed recovery actions in ManiSkill PushCube. Results should be interpreted within the reported simulator task, observation-noise conditions, and episode cohorts. The report's recovery-benefit timing study uses a goal-aware controller and is separate from the fixed-noise filtered re-approach study. Consult the report and linked result artifacts for cohort definitions and provenance.

## References

- [ManiSkill quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html)
- [PushCube task source](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_cube.py)
- [ManiSkill observations](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
