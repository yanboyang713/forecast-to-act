---
marp: true
theme: default
paginate: true
title: Forecast-to-Act
author: Boyang Yan and Austin Song
---

# Forecast-to-Act
## Risk-aware decisions in interactive robot tasks

**Boyang Yan · Austin Song**  
University of Virginia · ManiSkill PushCube-v1

<!-- Presenter note: State that all empirical results shown here are from closed-loop ManiSkill/SAPIEN CPU-physics rollouts. -->

---

# Why look at history?

- A single observation describes where the robot and cube are now.
- A short history also describes whether the cube is moving toward the goal, whether motion has stalled, and how noisy the interaction has been.
- A useful risk signal must change decisions in a way that improves task outcomes or cost.

**RQ1:** How do temporal models rank eventual episode outcomes against current-state models?  
**RQ2:** Do risk-triggered interventions improve closed-loop task success?

---

# What counts as closed loop?

```text
observe → estimate risk → choose action → simulate physics → observe again
```

- The controller and predictor run at each eligible step.
- An intervention changes subsequent robot actions and simulator states.
- Outcomes are measured from complete ManiSkill episodes, not inferred by replaying a saved label table.

---

# Simulator and controller

- ManiSkill 3.0.1 `PushCube-v1`; SAPIEN 3.0.3 CPU PhysX.
- Panda robot, `state_dict` observations, `pd_ee_delta_pos` control.
- Geometric approach-and-push controller; 20 Hz control, 100 Hz physics, 50-step limit.
- Episode-fixed pose-estimation noise: 0, 5, 12, or 25 mm.
- Outcome: simulator success condition reached before termination or timeout.

---

# Predictors in the control loop

| Family | Inputs | Role |
|---|---:|---|
| Current-state MLP | 7 | Deep-learning baseline |
| Temporal MLP | 21 | History-feature comparison |
| Rich / large temporal MLP | 35 | Feature richness / network capacity |
| Logistic regression | 7 or 21 | Traditional linear baseline |
| Random Forest | 21 or 35 | Traditional tree-ensemble baseline |
| ARMA(1,1) + logistic | 6-step history | Time-series forecast mapped to failure risk |

Every predictor generates online scores from observations during its simulator rollout. Thresholds are selected on separate validation rollouts.

---

# Closed-loop experiment design

1. Compare thresholds 0.20 and 0.50 on fresh validation episodes at fixed 25 mm observation noise (seeds 997000–997029).
2. Lock each model's best active candidate; the selected threshold was 0.20 for all nine models.
3. Evaluate the no-intervention arm and nine active policies on matched test seeds 998000–998099, also at fixed 25 mm noise.
4. Record success, failures, online risk scores, interventions, and paired rescue/harm outcomes.

The test rollout is not used to select thresholds. Shared reset seeds do not imply identical later trajectories once policies intervene.

---

# All-model test at fixed 25 mm noise

Fresh ManiSkill/SAPIEN rollouts on matched seeds 998000–998099. Each model uses the same noisy-observation re-approach intervention with the stage/stall guard. Thresholds were selected on separate fixed-noise validation episodes.

| Policy | Success | Failures | Interventions | Mean cost |
|---|---:|---:|---:|---:|
| No intervention | 69/100 | 31 | 0 | 3.388 |
| Each of 8 MLP/logistic/Random Forest policies | 69/100 | 31 | 12–13 | 3.448–3.453 |
| ARMA + logistic | 69/100 | 31 | 13 | 3.453 |

No active policy rescued or harmed a matched episode. Each model-triggered arm had the same 31 failures as the baseline and added interventions, increasing illustrative cost. This test shows no success improvement from the current trigger and re-approach maneuver.

Illustrative costs use 10 per failure, 0.5 per intervention, and 0.01 per control step.

---

# Online prediction scores at fixed 25 mm noise

All nine predictors emitted online scores on the no-intervention arm (100 episodes: 31 failed, 69 successful; 1,671 eligible steps).

| Predictor | AUROC (episode-bootstrap 95% CI) | AUPRC | Brier |
|---|---:|---:|---:|
| Current-state MLP | 0.698 (0.627–0.765) | 0.730 | 0.230 |
| Temporal / rich / large MLP | 0.664 / 0.679 / 0.693 | 0.703 / 0.712 / 0.718 | 0.298 / 0.307 / 0.309 |
| Logistic current / temporal | 0.714 / 0.723 | 0.754 / 0.759 | 0.217 / 0.214 |
| Random Forest temporal / rich | 0.729 / **0.734** | 0.762 / **0.765** | 0.204 / **0.203** |
| ARMA + logistic | 0.702 (0.634–0.771) | 0.736 | 0.223 |

Random Forest rich temporal has the highest point estimates; episode-bootstrap intervals overlap. This is exploratory evidence from 31 failures in one cohort, not proof that traditional methods generally outperform MLPs.

---

# ARMA closed-loop result

ARMA(1,1) forecasts the seven observed channels from the past six observations. A logistic head maps forecast values and innovation scales to failure risk. Order and regularization were selected using training-only, episode-grouped cross-validation.

| Policy | Success | Failures | Interventions |
|---|---:|---:|---:|
| No intervention | 69/100 | 31 | 0 |
| ARMA + logistic, $\tau=0.20$ | 69/100 | 31 | 13 |

The ARMA policy rescued or harmed no matched episode in the fixed-noise test; its paired success difference was zero.

On the no-intervention arm, online ARMA scores had AUROC 0.702 (95% episode-bootstrap CI 0.634–0.771), AUPRC 0.736, and Brier 0.223.

---

# How to interpret the results

- A predictor can rank risk well and still trigger too often.
- All nine active policies had no change in success and increased intervention count in the fixed-noise test.
- Report paired uncertainty intervals, intervention counts, and execution cost beside success rate.
- The current intervention is controller re-approach using noisy observations; privileged oracle sensing is a separate diagnostic, not a deployable recovery method.

---

# Takeaway and next steps

- The experiment tests predictors as part of a live simulator control loop.
- Traditional methods are included as tuned baselines against the MLP family.
- Conclusions must follow the locked closed-loop test results, including null or adverse outcomes.
- Next: improve the recovery action and test it on fresh high-noise cohorts; repeat training across seeds before drawing model-family conclusions.

---

# Questions?

**Boyang Yan · Austin Song**  
University of Virginia
