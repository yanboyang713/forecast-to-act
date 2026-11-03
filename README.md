# Forecast-to-Act: ManiSkill PushCube pilot

**Status:** Real ManiSkill 3.0.1 / SAPIEN 3.0.3 CPU-physics experiments have run. The initial geometric controller commanded the Panda gripper open and never contacted the cube; closing the gripper fixed contact. The measured pilot is summarized in [`results/FINAL_REAL_PHYSICS_REPORT.json`](results/FINAL_REAL_PHYSICS_REPORT.json), with raw trajectories, model files, configuration, plots, and LaTeX tables under `results/`. `smoke` still uses fabricated arrays and is only a code-plumbing check.

**Measured snapshot:** baseline data success was 182/200 (91.0%) in train, 55/60 (91.7%) in validation, and 55/60 (91.7%) in test. On held-out windows, current-state vs. temporal scores were AUROC 0.774/0.826, AUPRC 0.704/0.773, F1 0.608/0.667, Brier 0.144/0.148, and ECE 0.077/0.129. At validation-selected F1 cutoffs, first alerts occurred in 4/5 vs. 5/5 failed test episodes, with median lead to timeout 41.5 vs. 44 steps; successful-episode false-alert rates were 12.7% vs. 23.6%. Validation selected **no intervention** for either model under the illustrative cost. These are small simulator results, not physical robot hardware results.

## Experimental design

- **Task:** `PushCube-v1`, Panda, `state_dict`, `pd_ee_delta_pos`, one CPU simulator environment.
- **Controller:** deliberately simple geometric controller, moves behind cube then pushes forward with the Panda gripper closed. **Not** a pretrained expert. The gripper command is important: an open gripper straddled the cube and produced no contact in real physics.
- **Disturbance:** noisy estimates of cube and tool-center-point positions, sampled at 0, 5, 12, or 25 mm per episode. Physics is unmodified; noise acts on the controller's perceived state. Ground-truth state is used only for benchmarking and for the hypothetical correction intervention.
- **Labels:** **eventual episode non-success by termination/timeout**, NOT a failure within a future H-step horizon. PushCube doesn't naturally emit a generic near-future failure event. Prediction windows are scored from steps 5–29 to limit terminal-time shortcuts. The early-warning measure is first threshold crossing in steps 5–29 and lead time to the 50-step timeout; it is not a general future-horizon forecast. For a future-H study, define an explicit event and censoring protocol.
- **Models:** current observation MLP vs. same architecture receiving current state + slope + variability over 6 observations.
- **Intervention:** switch to exact simulator cube/TCP poses for eight control steps whenever predicted failure risk exceeds threshold. This is an oracle-sensing simulation ablation, not a physically implemented sensor, robot recovery maneuver, or deployable intervention. Predictions still use noisy measurements.
- **Evaluation:** trajectory-level train/validation/test separation (disjoint seeds); AUROC, AUPRC, F1 (cutoff selected on validation), Brier, 10-bin ECE; true rollout success, interventions/episode, steps, and illustrative cost. Compare on matched seeds and noise regimes.
- **Main scientific caveat:** Training labels come from uncorrected baseline trajectories. Closed-loop interventions alter the state distribution, making validation through actual simulator rollouts essential.
- **Prediction-target caveat:** the available label is eventual episode non-success by timeout/success termination, not failure in a specified future horizon. Warning lead is measured only to the 50-step timeout. Prediction scores use 439 correlated test windows from 60 episodes, only five of which failed; uncertainty is substantial.

## Install on a ManiSkill-capable workstation

Use an isolated Python environment compatible with your ManiSkill version. This project was run with Python 3.12.10 on Arch Linux. SAPIEN needs a Vulkan device even with CPU PhysX; for a headless CPU-only Arch host, install `vulkan-swrast` and select Lavapipe. Follow [ManiSkill's installation guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html) for system dependencies and rendering requirements.

```bash
sudo pacman -S --needed vulkan-icd-loader vulkan-swrast
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python mani_skill gymnasium numpy scikit-learn joblib matplotlib
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python experiment.py smoke
```

Run a real compatibility rollout before bulk collection. On other distributions, install a compatible Vulkan driver rather than copying the Arch package used for this experiment.

## Run

```bash
# Quick compatibility check using REAL ManiSkill (not smoke)
python experiment.py collect --out results/check.npz --episodes 2 --seed-base 900000

# Pilot dataset (disjoint seed ranges)
python experiment.py collect --out results/train.npz --episodes 200 --seed-base 0
python experiment.py collect --out results/val.npz --episodes 60 --seed-base 100000
python experiment.py collect --out results/test.npz --episodes 60 --seed-base 200000

python experiment.py train --train results/train.npz --val results/val.npz \
  --test results/test.npz --out results/models

# Tune intervention threshold ONLY on separate validation rollout seeds.
python experiment.py evaluate --models results/models --out results/val_rollout \
  --episodes 30 --seed-base 300000 --thresholds 0.3 0.5 0.7

# Pick threshold(s) based on validation cost, record choices BEFORE test.
# Example only: --thresholds 0.5 (replace with your selected threshold)
python experiment.py evaluate --models results/models --out results/test_rollout \
  --episodes 60 --seed-base 400000 --thresholds 0.5

python plot_results.py --results results --out results/figures
```

### Expected outputs

- `train.npz`, `val.npz`, `test.npz`: real simulator episodes with observations and outcomes.
- `models/prediction_metrics.json`: window-level predictive performance on held-out episodes. Windows are correlated; for uncertainty intervals, bootstrap **episodes**, not windows.
- `test_rollout/decision_metrics.json`: closed-loop episode success, intervention rate, steps, cost.
- `figures/*.png` and `figures/*.pdf`: summary figures from **real output files**, generated only after data exists.
- `results_tables.tex`: actual prediction and closed-loop tables generated from JSON results.

## Checks before including results in the milestone

1. State clearly that `state_dict` includes **privileged simulator poses**; this is not camera-based perception.
2. The current failure label is episode non-success by termination/timeout. Do not describe these scores as calibrated H-step failure forecasts. Define the reported lead measure specifically as time to this task's timeout.
3. Compare intervention and no-intervention under identical reset seeds, and select thresholds using validation outcomes only. The current selector includes the no-intervention baseline.
4. Treat the assigned intervention cost `0.5` and failure penalty `10` as illustrative weights, not measured physical values.
5. Report the small number of failed test episodes and the window clustering. A trajectory-level bootstrap should be added before drawing strong statistical conclusions.
6. Do not describe oracle state substitution as a real robot intervention or the simulator rollouts as physical robot experiments.

## Source references

- [ManiSkill quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html)
- [PushCube task source](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_cube.py)
- [ManiSkill observations](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
