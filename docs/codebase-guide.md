# Codebase guide

This page maps the repository and gives a safe order for running the project. For details, see the [experiment guide](experiment.md), [measured results](results.md), and [extended evaluation guide](extended-evaluation.md).

## One runner workflow

Use [`run_experiment.sh`](../run_experiment.sh) as the single project entry point. It integrates the core experiment and the extended evaluator (including the groupmate's stage/stall guard) under one run directory:

```bash
bash run_experiment.sh check         # dependency check + two real physics episodes
bash run_experiment.sh train         # collect train/validation/test data and fit predictors
bash run_experiment.sh shadow        # compare online risk scores on closed-loop trajectories
bash run_experiment.sh closed-loop   # validation selection + locked fresh-seed test (stage/stall guard by default)
bash run_experiment.sh all           # run the stages in sequence
```

The implementation remains modular: `experiment.py` owns the simulator, controller, and model fitting; `arma_model.py` maps short observation histories to conditional ARMA forecasts and innovation scales; `forecast_extensions.py` adds online scoring, policy selection, and the optional stage/stall decision guard while reusing the core environment and controller. The `closed-loop` stage tests both the validation-selected policy per model and each model's best active threshold candidate on the locked cohort, against no intervention. The previous shell runners are compatibility aliases to the unified runner, not separate experiment pipelines. Set `RUNROOT=results/my_run`, `MODELS_DIR=...`, `DECISION_RULE=risk_only|progress_guard|stage_stall_guard`, or `SELECTION_OBJECTIVE=success|cost` to control a run. Each run gets its own output directory by default.

For manuscript and slide claims, use the closed-loop stage outputs. `online_prediction_metrics.json` is built from risk scores emitted during no-intervention closed-loop test episodes; policy success, interventions, and steps come from locked closed-loop test policies. Older offline replay tables remain exploratory analysis artifacts and must not be described as closed-loop policy evidence.

The original MLP-only prediction result is under `results/temporal_trial_new/`. The first fixed-default eight-model comparison is under `results/traditional_trial_new/`; the current hyperparameter-tuned eight-model comparison is under `results/tuned_comparison_new/`. The extension policy runs under `results/extension/` and related run directories are separate analyses. These runs do not all share the same labels, intervention, or seed cohorts; use each run's configuration and the [results guide](results.md) when comparing them.

## Source files

| File | Purpose | Typical use |
|---|---|---|
| [`experiment.py`](../experiment.py) | Core PushCube environment setup, geometric controller, observation features, episode collection, MLP/logistic-regression/Random-Forest training, baseline evaluation, and synthetic plumbing smoke command. | `python experiment.py collect ...`, `train ...`, `evaluate ...`, or `smoke` |
| [`forecast_extensions.py`](../forecast_extensions.py) | Extended prediction analysis, calibration, closed-loop rollouts, policy selection, locked testing, recovery diagnostics, and detailed logs. Imports and reuses `experiment.py`. | `python forecast_extensions.py --help` |
| [`physics_report.py`](../physics_report.py) | Summarizes real episode datasets and optionally combines predictor, decision, and selected-policy JSON into a provenance-rich report. | `python physics_report.py --datasets ... --out ...` |
| [`plot_results.py`](../plot_results.py) | Makes plots for the original baseline result layout (`results/models`, `results/val_rollout`, `results/FINAL_REAL_PHYSICS_REPORT.json`, and related files). | `python plot_results.py --results results --out results/figures` |
| [`select_thresholds.py`](../select_thresholds.py) | Legacy selector for `experiment.py` baseline rollouts. Compares current/temporal threshold candidates with no intervention using validation cost. | `python select_thresholds.py --validation ... --out ...` |
| [`scripts/make_traditional_table.py`](../scripts/make_traditional_table.py) | Generates a LaTeX table for the traditional classifier results directly from `prediction_metrics.json`. | `.venv/bin/python scripts/make_traditional_table.py --metrics ... --out ...` |
| [`scripts/make_tuned_comparison_table.py`](../scripts/make_tuned_comparison_table.py) | Generates the current all-model table from measured results and recorded grouped-CV hyperparameters. | `.venv/bin/python scripts/make_tuned_comparison_table.py --metrics ... --out ...` |
| [`run_experiment.sh`](../run_experiment.sh) | Unified dispatcher for real-physics checks, model fitting, validation selection, and locked closed-loop evaluation. | `bash run_experiment.sh all` |
| [`run_real_experiment.sh`](../run_real_experiment.sh), [`run_physics_validation.sh`](../run_physics_validation.sh) | Backward-compatible aliases to the unified runner. | Prefer `run_experiment.sh`. |
| [`scripts/closed_loop_prediction_metrics.py`](../scripts/closed_loop_prediction_metrics.py) | Computes prediction diagnostics from online shadow scores logged during no-intervention closed-loop test rollouts. | Called by `run_experiment.sh closed-loop`. |
| [`scripts/make_closed_loop_table.py`](../scripts/make_closed_loop_table.py) | Generates the paper table from locked closed-loop test decisions, online risk metrics, and validation selection. | Called by `run_experiment.sh closed-loop`. |
| [`scripts/make_guard_comparison_table.py`](../scripts/make_guard_comparison_table.py) | Generates the risk-only versus stage/stall-guard table from paired simulator rollout artifacts. | `python scripts/make_guard_comparison_table.py --help` |

The shell workflows write to fixed paths and can overwrite files under `results/`. Keep a copy or choose a separate output directory before rerunning a workflow if its existing outputs matter.

## Supporting folders

| Path | Contents |
|---|---|
| `docs/` | Human-facing guides: results, experimental setup/reproduction, extended evaluation, and this code map. |
| `tests/` | Unit tests for extension logic. `FakeEnv` and fake models are used, so these tests do not establish simulator behavior. |
| `scripts/make_final_figures.py` | Builds the final report's predictor figure and method diagram from `results/temporal_trial_new/` metrics/data. |
| `scripts/make_demo_video.py` | Renders selected success/timeout test episodes from the saved `results/test_new.npz` dataset and encodes the demo with `ffmpeg`. Requires a working ManiSkill renderer. |
| `scripts/make_presentation.py` | Legacy generator for the superseded PowerPoint. The editable presentation source is the closed-loop-focused Markdown deck. |
| `report/` | LaTeX report source, bibliography, CoRL style, generated build files, compiled report PDF, and `REPORT_CHANGELOG.md`. |
| `deliverables/` | Proposal, milestone and final report PDFs, editable Markdown presentation, and demo video; the superseded PPTX is under `deliverables/archive/`. |
| `results/` | Collected `.npz` trajectories, model `.joblib` files, metrics/configuration `.json`, per-step `.jsonl` logs, plots, and generated tables. Treat saved JSON and dataset files as empirical artifacts; `.png`/`.pdf` plots and `.tex` tables are derived outputs. |
| `AGENTS.md`, `CODEX_HANDOFF.md` | Project-specific research and agent guidance, not scripts to run. |

Python bytecode (`*.pyc`, `__pycache__/`) is generated automatically and is not source code or an experiment result.

## Recommended run order

### 1. Read the current evidence

Start with the [results guide](results.md), then inspect:

- `results/temporal_trial_new/config.json` — model architecture, feature definitions, seeds, versions, and settings.
- `results/temporal_trial_new/prediction_metrics.json` — predictor metrics and episode-bootstrap intervals.
- `results/temporal_trial_new/physics_summary.json` — task outcomes and runtime provenance.
- `results/tuned_comparison_new/config.json` and `training.log` — selected hyperparameters, training environment, and warnings.
- `results/tuned_comparison_new/prediction_metrics.json` — tuned eight-model metrics on the same held-out physics trajectories.
- The run-specific `configuration.json` or `locked_test_configuration.json` for extension rollouts.

### 2. Set up and verify ManiSkill

Follow [environment setup](experiment.md#environment-setup). First run a real two-episode compatibility check:

```bash
python experiment.py collect --out results/check.npz --episodes 2 --seed-base 900000
python physics_report.py --datasets results/check.npz --out results/check_summary.json
```

This creates real simulator data. All reported task, predictor, and decision results must come from such real simulator rollouts. The separate `python experiment.py smoke` command uses fabricated arrays only to check code plumbing; its output is not experiment evidence and must never be reported as a result.

### 3. Collect and train predictors

For a reproducible new cohort, use the disjoint seed ranges and commands in [Collect and train](experiment.md#collect-and-train-the-newer-predictor-split). It produces:

- `results/train_new.npz`, `val_new.npz`, `test_new.npz` — episode records from actual ManiSkill/SAPIEN CPU physics.
- `results/tuned_comparison_new/*.joblib` — tuned pipelines for four MLPs, two logistic-regression models, and two Random Forests.
- `prediction_metrics.json`, `config.json`, and `physics_summary.json` — measured scores and run settings.

Do not mix train, validation, and test seed cohorts. Keep generated data for each run in a unique directory if you need to preserve previous results.

### 4. Run validation and locked closed-loop evaluation

Use the unified runner. With existing models, a short pilot is:

```bash
MODELS_DIR=results/tuned_comparison_new RUNROOT=results/closed_loop_pilot bash run_experiment.sh pilot
```

For a complete evaluation, run `MODELS_DIR=results/tuned_comparison_new RUNROOT=results/closed_loop_run bash run_experiment.sh closed-loop`. It selects thresholds on validation rollouts and applies only the selected policies to disjoint test seeds. The pilot verifies execution, not intervention efficacy.

### 5. Build plots, reports, or presentation assets

- For original baseline plots, use `plot_results.py` only when its expected baseline output files exist.
- For final report figures, run `python scripts/make_final_figures.py` after `results/temporal_trial_new/` data and metrics are available.
- For the demo, run `python scripts/make_demo_video.py` after the held-out test dataset exists and rendering plus `ffmpeg` work.
- Edit [`deliverables/Forecast_to_Act_Presentation.md`](../deliverables/Forecast_to_Act_Presentation.md) directly; it is the editable slide source and uses Marp Markdown conventions.
- To compile the LaTeX report, run `latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/Forecast_to_Act_Project_Milestone.tex` from the repository root.

## How to read the outputs

- **`.npz`** — collected episode records. These are the primary raw simulator trajectories used for analysis.
- **`.joblib`** — serialized sklearn preprocessing/model pipelines.
- **`prediction_metrics.json`** — held-out predictor scores, thresholds, and bootstrap results.
- **`decision_metrics.json`** — aggregate closed-loop outcomes by policy and model.
- **`episode_results.jsonl`** — one record per policy/episode; useful for paired comparisons.
- **`decision_log.jsonl`** — risk scores and decisions at individual eligible steps.
- **`configuration.json`** — cohort, model, intervention, threshold, and protocol settings. For test runs, the locked test config records which validation selection was applied.
- **`physics_summary.json`** — task success/failure counts, runtime versions, seeds, and provenance assembled from real `.npz` episodes.
- **`.tex`, `.png`, `.pdf` in result folders** — derived tables and figures; check their JSON source before reporting values.

## Important distinctions

- All empirical results in reports/tables must be traceable to real ManiSkill/SAPIEN rollout files and their configuration. `experiment.py smoke` and `tests/` validate code paths only and do not generate reportable experiment results.
- The project uses simulator state poses with injected noise, not camera-based perception.
- The primary predictor label is eventual episode non-success, not a specified future-H failure event.
- Original `oracle` sensing and extension `oracle_reapproach` use privileged state. They are diagnostics, not deployable robot recovery policies.
- The newer 400/100/100 prediction results have no closed-loop intervention test on that same test cohort. Extension decision results come from separate cohorts and must be interpreted using their own run configuration.
