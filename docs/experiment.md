# Experiment and reproduction guide

## Experimental setup

Use [`run_experiment.sh`](../run_experiment.sh) for the canonical workflow:

```bash
bash run_experiment.sh check
bash run_experiment.sh train
bash run_experiment.sh shadow
bash run_experiment.sh closed-loop
```

Set `RUNROOT=results/my_run` to name an output directory. Set `MODELS_DIR` to reuse saved models; otherwise models are stored inside the run directory. `shadow` logs every predictor's scores online on fresh no-intervention trajectories. `closed-loop` selects each model's primary policy on validation rollouts, evaluates those locked policies on fresh test seeds, and also evaluates each model's best validation-scoring active threshold candidate on that test cohort. The paired test includes a no-intervention reference and uses actual ManiSkill physics. The paper and editable slides use these outputs, not older offline replay metrics.

The unified runner defaults to `DECISION_RULE=stage_stall_guard`, which suppresses risk-triggered re-approach unless recent observed progress indicates a sustained stall. Set `DECISION_RULE=risk_only` for plain risk thresholds or `progress_guard` for the progress-only filter. Threshold selection defaults to `SELECTION_OBJECTIVE=success`, maximizing validation success with validation cost and intervention frequency as tie-breakers; set it to `cost` for cost-first selection. The chosen rule/objective are saved with the run. The earlier 100-episode guard ablation is documented in [`docs/results.md`](results.md#closed-loop-stage-stall-guard-ablation).

- **Environment:** ManiSkill `PushCube-v1`, Panda, `state_dict`, `pd_ee_delta_pos`, one CPU simulator environment.
- **Controller:** a simple geometric approach-and-push controller. It moves behind the cube, then pushes with the Panda gripper closed. It is not a pretrained expert; the open-gripper version failed to contact the cube in the initial real-physics run.
- **Disturbances:** episode-fixed Gaussian noise on perceived cube and tool-center-point positions, with standard deviation selected from 0, 5, 12, or 25 mm. Physics remains unmodified.
- **Models:** current-state MLP baseline (7 inputs), temporal MLP (21 inputs), rich temporal MLP (35 inputs), larger MLP (same 35 inputs), logistic regression, Random Forest, and an ARMA(1,1)-plus-logistic predictor. The ARMA component forecasts each observation channel from a past-only six-step window; a logistic head maps forecast values and innovation scales to episode-failure risk. ARMA order and logistic regularization are selected with training-only episode-grouped cross-validation. See [model methods and results](results.md).
- **Label:** eventual episode non-success at success termination or timeout. It is not a future-H-step failure label. Current predictor windows are scored at steps 5–29; this cutoff prevents unvalidated late-episode scoring but can miss failures that emerge after step 29.
- **Intervention:** the original baseline evaluates an eight-step switch to exact simulator cube/TCP poses. This is a privileged oracle-sensing simulation ablation, not a deployable sensor or recovery action.
- **Splits:** episode-level train/validation/test splits use disjoint seeds. The newer predictor split uses 400/100/100 episodes; the historical pilot uses 200/60/60.

The fixed-25-mm no-predictor challenge baseline is reproduced with:

```bash
.venv/bin/python forecast_extensions.py baseline \
  --noise-mm 25 --episodes 100 --seed-base 996000 \
  --out results/no_predictor_sigma25_20261128
```

It measured 70/100 successes and 30/100 failures. This is an independent fixed-noise seed cohort, not the baseline arm for the newest matched policy test (66 successes and 34 failures on seeds 999000–999099). See [the challenge run record](../results/no_predictor_sigma25_20261128/README.md) and [latest matched all-model results](results.md#new-all-model-closed-loop-test-with-validation-tuned-cutoffs-latest).

## Latest: diagnostic-F1 cutoffs in closed-loop policies

The diagnostic cutoff search uses 30 validation no-intervention simulator episodes (seeds 997000–997029) and selects per-model thresholds by episode-level F1, where each episode score is its maximum online risk over eligible steps. The resulting thresholds are locked in `results/diagnostic_threshold_policy_test_20261128/selected_policies.json`; the fresh matched test uses seeds 999000–999099 at fixed 25 mm noise.

Regenerate the selection and run the test with:

```bash
.venv/bin/python scripts/tune_diagnostic_thresholds.py \
  --validation results/high_noise_all_models_20261128/validation \\
  --test results/high_noise_all_models_20261128/test_active_candidates \\
  --out results/high_noise_all_models_20261128/test_active_candidates/diagnostic_threshold_tuning.json

.venv/bin/python scripts/make_diagnostic_policy_selection.py \
  --diagnostics results/high_noise_all_models_20261128/test_active_candidates/diagnostic_threshold_tuning.json \\
  --out results/diagnostic_threshold_policy_test_20261128/selected_policies.json

.venv/bin/python forecast_extensions.py test \
  --models results/no_predictor_sigma25_20261128/models \\
  --selection results/diagnostic_threshold_policy_test_20261128/selected_policies.json \\
  --out results/diagnostic_threshold_policy_test_20261128/test \\
  --episodes 100 --seed-base 999000 --noise-mm 25
```

The cohort had 66/100 no-intervention successes; all nine active policies had 67/100 successes, each rescuing the same episode and harming none. The paired interval [0.000, 0.030] touches no improvement. See the [run README](../results/diagnostic_threshold_policy_test_20261128/).

## Earlier shared-threshold fixed-noise policy comparison

This original shared-threshold comparison evaluated all nine active candidates and the no-intervention reference at fixed 25 mm noise. Validation candidates were $τ=0.20$ and $0.50$ on seeds 997000–997029; the locked test used seeds 998000–998099. The active candidates were separately selected on validation for efficacy analysis.

Reproduce the fixed-noise validation, selection, and test with:

```bash
.venv/bin/python forecast_extensions.py evaluate \
  --models results/no_predictor_sigma25_20261128/models \
  --out results/high_noise_all_models_20261128/validation \
  --episodes 30 --seed-base 997000 \
  --modes current temporal temporal_rich temporal_large logistic_current logistic_temporal random_forest_temporal random_forest_rich arma \
  --thresholds 0.2 0.5 --intervention reapproach --variant raw \
  --decision-rule stage_stall_guard --noise-mm 25

.venv/bin/python forecast_extensions.py select \
  --validation-metrics results/high_noise_all_models_20261128/validation/decision_metrics.json \
  --out results/high_noise_all_models_20261128/selected_policies.json \
  --objective success

.venv/bin/python scripts/make_active_probe_selection.py \
  --selection results/high_noise_all_models_20261128/selected_policies.json \
  --out results/high_noise_all_models_20261128/active_candidate_policies.json

.venv/bin/python forecast_extensions.py test \
  --models results/no_predictor_sigma25_20261128/models \
  --selection results/high_noise_all_models_20261128/active_candidate_policies.json \
  --out results/high_noise_all_models_20261128/test_active_candidates \
  --episodes 100 --seed-base 998000 --noise-mm 25
```

Measured outcome: no intervention and all nine model-triggered policies each had 69 successes and 31 failures; no active policy rescued or harmed an episode. See the [run README and source artifacts](../results/high_noise_all_models_20261128/).

## Environment setup

The recorded experiments used Python 3.12.10, ManiSkill 3.0.1, and SAPIEN 3.0.3 on Arch Linux. SAPIEN needs a Vulkan device even with CPU PhysX. On a headless Arch Linux machine, the experiment used Lavapipe; other systems need an appropriate Vulkan driver. See [ManiSkill installation](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html) for system requirements.

```bash
sudo pacman -S --needed vulkan-icd-loader vulkan-swrast
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python mani_skill gymnasium numpy scikit-learn joblib matplotlib
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python experiment.py smoke
```

All reported experimental outcomes must be collected from actual ManiSkill/SAPIEN CPU-physics rollouts. The `smoke` command uses fabricated arrays only to check code plumbing; it does not create or qualify as an experiment result. Before bulk collection, run a real ManiSkill compatibility rollout:

```bash
python experiment.py collect --out results/check.npz --episodes 2 --seed-base 900000
```

## Collect and train the newer predictor split

The following commands show the underlying data and fitting steps. `--tune` gives each model four candidate settings, assessed with three-fold `GroupKFold` on training episodes only. Every window from one trajectory stays in one fold. These fitting outputs include offline replay metrics; use online scores from `run_experiment.sh shadow` (or a closed-loop policy test) for predictor claims in the report or slides.

```bash
python experiment.py collect --out results/train_new.npz --episodes 400 --seed-base 500000
python experiment.py collect --out results/val_new.npz --episodes 100 --seed-base 600000
python experiment.py collect --out results/test_new.npz --episodes 100 --seed-base 700000

# Save physics runtime and split provenance before offline model fitting.
python physics_report.py \
  --datasets results/train_new.npz results/val_new.npz results/test_new.npz \
  --out results/traditional_trial_new/physics_summary.json

python experiment.py train \
  --train results/train_new.npz \
  --val results/val_new.npz \
  --test results/test_new.npz \
  --out results/tuned_comparison_new \
  --tune --cv-folds 3

python physics_report.py \
  --datasets results/train_new.npz results/val_new.npz results/test_new.npz \
  --prediction results/tuned_comparison_new/prediction_metrics.json \
  --physics-provenance results/traditional_trial_new/physics_summary.json \
  --out results/tuned_comparison_new/physics_summary.json

python scripts/make_tuned_comparison_table.py \
  --metrics results/tuned_comparison_new/prediction_metrics.json \
  --out results/tuned_comparison_new/model_comparison.tex
```

This reuses the existing held-out cohort, which was already examined in the earlier MLP analysis. Treat the tuned comparison as exploratory and collect a fresh episode-disjoint test cohort for confirmatory claims.

The earlier 200/60/60 pilot commands and baseline closed-loop evaluation are preserved in the repository history and prior run artifacts. For new decision experiments, tune thresholds on validation seeds and lock them before testing on fresh seeds. The separate [extended evaluation guide](extended-evaluation.md) documents the newer workflow.

## Evidence and reporting

- Tuned predictor metrics: [`results/tuned_comparison_new/prediction_metrics.json`](../results/tuned_comparison_new/prediction_metrics.json).
- Physics summary: [`results/tuned_comparison_new/physics_summary.json`](../results/tuned_comparison_new/physics_summary.json).
- Report source: [`report/Forecast_to_Act_Project_Milestone.tex`](../report/Forecast_to_Act_Project_Milestone.tex).
- Report changelog: [`report/REPORT_CHANGELOG.md`](../report/REPORT_CHANGELOG.md).

Do not describe the current label as a calibrated future-H failure forecast. Do not present oracle state substitution as a real robot intervention or simulated physics as hardware results. Keep synthetic smoke outputs separate from empirical results.
