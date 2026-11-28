# Experiment and reproduction guide

## Experimental setup

Use [`run_experiment.sh`](../run_experiment.sh) for the canonical workflow:

```bash
bash run_experiment.sh check
bash run_experiment.sh train
bash run_experiment.sh shadow
bash run_experiment.sh closed-loop
```

Set `RUNROOT=results/my_run` to name an output directory. Set `MODELS_DIR` to reuse saved models; otherwise models are stored inside the run directory. `shadow` logs every predictor's scores online on fresh no-intervention trajectories; `closed-loop` selects policies on validation rollouts and evaluates locked selections on fresh test seeds. Both use actual ManiSkill physics. The paper and editable slides use these outputs, not older offline replay metrics.

The unified runner defaults to `DECISION_RULE=stage_stall_guard`, which suppresses risk-triggered re-approach unless recent observed progress indicates a sustained stall. Set `DECISION_RULE=risk_only` to evaluate the plain risk threshold, or `progress_guard` for the progress-only filter. The chosen rule is saved in every rollout configuration. The measured 100-episode guard comparison is documented in [`docs/results.md`](results.md#closed-loop-stage-stall-guard-ablation).

- **Environment:** ManiSkill `PushCube-v1`, Panda, `state_dict`, `pd_ee_delta_pos`, one CPU simulator environment.
- **Controller:** a simple geometric approach-and-push controller. It moves behind the cube, then pushes with the Panda gripper closed. It is not a pretrained expert; the open-gripper version failed to contact the cube in the initial real-physics run.
- **Disturbances:** episode-fixed Gaussian noise on perceived cube and tool-center-point positions, with standard deviation selected from 0, 5, 12, or 25 mm. Physics remains unmodified.
- **Models:** current-state MLP baseline (7 inputs), temporal MLP (21 inputs), rich temporal MLP (35 inputs), and a larger MLP using the same 35 rich temporal inputs. The training pipeline also includes logistic regression on current and temporal features, plus Random Forest on temporal and rich temporal features. This compares linear and tree-ensemble classifiers with the neural models on the same episode splits and outcome labels. Features use only the current and preceding five observations. See [model methods and results](results.md).
- **Label:** eventual episode non-success at success termination or timeout. It is not a future-H-step failure label. Prediction windows use steps 5–29; warning lead is measured to the 50-step timeout.
- **Intervention:** the original baseline evaluates an eight-step switch to exact simulator cube/TCP poses. This is a privileged oracle-sensing simulation ablation, not a deployable sensor or recovery action.
- **Splits:** episode-level train/validation/test splits use disjoint seeds. The newer predictor split uses 400/100/100 episodes; the historical pilot uses 200/60/60.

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
