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
**RQ2:** Does a stage/stall guard reduce interventions without lowering closed-loop success?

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

Every predictor generates online scores from observations during its simulator rollout. Thresholds are selected on separate validation rollouts.

---

# Closed-loop experiment design

1. Run validation policies under fresh simulator episodes.
2. Select each model's policy by validation cost; no intervention remains eligible.
3. Lock model thresholds and evaluate on disjoint test seeds.
4. Record episode success, steps, interventions, risk scores, and paired outcomes.

The test rollout is not used to select thresholds. Shared reset seeds do not imply identical later trajectories once policies intervene.

---

# Closed-loop intervention result

Matched test seeds 900000–900099; temporal MLP threshold was selected on separate validation rollouts.

| Policy | Success | Interventions | Mean steps | Mean cost |
|---|---:|---:|---:|---:|
| No intervention | 92/100 | 0 | 13.56 | 0.936 |
| Risk threshold only | 92/100 | 39 | 13.74 | 1.132 |
| Risk + stage/stall guard | 92/100 | 3 | 13.56 | 0.951 |

The guard reduced intervention count from 39 to 3 without changing success. **It did not rescue any episode**: all three guarded interventions occurred on episodes that failed in both policy arms. Paired cost difference versus no intervention: +0.015 (95% episode-bootstrap interval 0.000 to 0.030). Cost weights are illustrative.

---

# Online model comparison

The eight predictors are scored online on the same 100 no-intervention closed-loop test episodes (10 failed; 794 eligible steps).

| Predictor | AUROC (episode-bootstrap 95% CI) | AUPRC | Brier |
|---|---:|---:|---:|
| Current-state MLP | 0.858 (0.773–0.920) | 0.783 | 0.136 |
| Temporal MLP | 0.835 (0.745–0.903) | 0.740 | 0.183 |
| Rich / large temporal MLP | 0.831 / 0.857 | 0.754 / 0.785 | 0.186 / 0.185 |
| Logistic regression, current / temporal | 0.839 / 0.853 | 0.723 / 0.740 | 0.154 / 0.147 |
| Random Forest, temporal / rich | **0.882 / 0.878** | **0.805 / 0.802** | **0.124 / 0.125** |

Traditional Random Forests lead these point estimates, but episode-bootstrap intervals overlap and only 10 test episodes failed. Treat the ranking as exploratory, not as evidence that traditional methods generally outperform MLPs.

---

# How to interpret the results

- A predictor can rank risk well and still trigger too often.
- A higher success rate on one test cohort is uncertain when few failures occur.
- Report paired uncertainty intervals, intervention counts, and execution cost beside success rate.
- The current intervention is controller re-approach using noisy observations; privileged oracle sensing is a separate diagnostic, not a deployable recovery method.

---

# Takeaway and next steps

- The experiment tests predictors as part of a live simulator control loop.
- Traditional methods are included as tuned baselines against the MLP family.
- Conclusions must follow the locked closed-loop test results, including null or adverse outcomes.
- Next: repeat across fresh seed cohorts and validate recovery effectiveness with enough baseline failures.

---

# Questions?

**Boyang Yan · Austin Song**  
University of Virginia
