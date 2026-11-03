# Forecast-to-Act: ManiSkill PushCube pilot

**Status:** Code prepared. Real ManiSkill physics rollouts have **not** been run in the authoring environment because `mani_skill` and `gymnasium` are not installed there. `smoke` checks only Python feature/training logic on fabricated arrays. No physics success rates or robot-prediction scores are claimed.

## Experimental design

- **Task:** `PushCube-v1`, Panda, `state_dict`, `pd_ee_delta_pos`, one CPU simulator environment.
- **Controller:** deliberately simple geometric controller, moves behind cube then pushes forward. **Not** a pretrained expert. It must achieve a useful, mixed success/failure distribution to support the classification study.
- **Disturbance:** noisy estimates of cube and tool-center-point positions, sampled at 0, 5, 12, or 25 mm per episode. Physics is unmodified; noise acts on the controller's perceived state. Ground-truth state is used only for benchmarking and for the hypothetical correction intervention.
- **Labels:** **eventual episode non-success by termination/timeout**, NOT a failure within a future H-step horizon. PushCube doesn't naturally emit a generic near-future failure event. Samples are restricted to the first 30 steps to limit terminal-time shortcuts. For an actual H-step failure prediction study, add an explicit meaningful failure condition or revise the task.
- **Models:** current observation MLP vs. same architecture receiving current state + slope + variability over 6 observations.
- **Intervention:** switch to accurate state estimates for eight control steps whenever predicted failure risk exceeds threshold. This approximates a corrective sensing/relocalization intervention with an assigned overhead; it is NOT a physically implemented recalibration sensor. Prediction remains on noisy measurements.
- **Evaluation:** trajectory-level train/validation/test separation (disjoint seeds); AUROC, AUPRC, Brier; true rollout success, interventions/episode, steps, and illustrative cost. Compare on matched seeds and noise regimes.
- **Main scientific caveat:** Training labels come from uncorrected baseline trajectories. Closed-loop interventions alter the state distribution, making validation through actual simulator rollouts essential.

## Install on a ManiSkill-capable workstation

Use an isolated Python environment compatible with your ManiSkill version (Python 3.10 or 3.11 recommended, although current package support may change). Follow [ManiSkill's installation guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html) for system dependencies and rendering requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install mani_skill gymnasium numpy scikit-learn joblib matplotlib
python experiment.py smoke
```

ManiSkill's underlying physics engine may require OS-specific libraries; test a single episode first.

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

python plot_results.py --models results/models --rollout results/test_rollout --out results/figures
```

### Expected outputs

- `train.npz`, `val.npz`, `test.npz`: real simulator episodes with observations and outcomes.
- `models/prediction_metrics.json`: window-level predictive performance on held-out episodes. Windows are correlated; for uncertainty intervals, bootstrap **episodes**, not windows.
- `test_rollout/decision_metrics.json`: closed-loop episode success, intervention rate, steps, cost.
- `figures/*.png`: summary figures from **real output files**, generated only after data exists.

## Checks before including results in the milestone

1. Check total baseline success/failure class balance, per noise level. If all episodes succeed or all fail, **do not** report prediction AUROC; fix the controller or disturbance regimen first.
2. Visualize several trajectories to confirm the controller actually moves toward and pushes the cube; random/ineffective controller failures are not informative early-warning events.
3. Compare intervention and no-intervention under identical reset seeds, and avoid selecting threshold based on test outcomes.
4. State clearly that `state_dict` includes **privileged simulator poses**; it is not realistic raw camera perception.
5. Treat the assigned intervention cost `0.5` and failure penalty `10` as illustrative weights, not measured physical values.
6. If the experiment is unstable, start with the real-data *prediction-only* comparison and describe closed-loop intervention as future work.

## Source references

- [ManiSkill quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html)
- [PushCube task source](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_cube.py)
- [ManiSkill observations](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
