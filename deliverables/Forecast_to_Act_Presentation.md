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

1. Validate recovery using actual simulator episodes at fixed 25 mm observation noise.
2. Use two stalled-window confirmations and average the latest three noisy cube/TCP pose samples during the reset approach.
3. Select logistic-temporal threshold 0.50 on 100 validation episodes; lock all model cutoffs before test.
4. Evaluate no intervention and all nine predictor policies on fresh matched test seeds 1005000–1005099.

The test outcomes are not used to tune policies. Shared reset seeds do not imply identical later trajectories after intervention.

---

# Recovery-filter test: closed-loop outcomes

The re-approach intervention resets the geometric controller and averages the latest three **noisy** cube/TCP pose samples until push stage, up to 25 approach steps. The stage/stall guard requires two stalled-window confirmations.

| Predictor policy | Success | Failures | Rescued / harmed | Interventions/episode |
|---|---:|---:|---:|---:|
| No intervention | 63/100 | 37 | -- | 0.00 |
| Current-state MLP, τ=0.89 | 69/100 | 31 | 6 / 0 | 0.19 |
| Temporal MLP, τ=0.99 | 69/100 | 31 | 6 / 0 | 0.21 |
| Rich temporal MLP, τ=1.00 | 68/100 | 32 | 5 / 0 | 0.17 |
| Large temporal MLP, τ=1.00 | 66/100 | 34 | 3 / 0 | 0.18 |
| Logistic current, τ=0.95 | 68/100 | 32 | 5 / 0 | 0.19 |
| Logistic temporal, τ=0.50 | 69/100 | 31 | 6 / 0 | 0.22 |
| Random Forest temporal, τ=0.83 | 69/100 | 31 | 6 / 0 | 0.18 |
| Random Forest rich, τ=0.73 | 69/100 | 31 | 6 / 0 | 0.20 |
| ARMA + logistic, τ=0.84 | 68/100 | 32 | 5 / 0 | 0.16 |

Five policies improved success by 6 points (paired 95% CI +2 to +11); three improved by 5 points (+1 to +10); large temporal improved by 3 points (0 to +7). None harmed a baseline success. Policies rescued different seeds: the union was 10 episodes, with 2 rescued by all nine.

On the same seeds, raw-pose logistic temporal succeeded on 67/100 (4 rescued, 0 harmed). Filtered recovery reached 69/100 at the same intervention rate. The filter's +2-point advantage over raw re-approach has a paired 95% interval of −3 to +8, so that incremental effect is uncertain.

---

# Online prediction scores

The no-intervention arm had 37 failures, 63 successes, and 1,849 scored steps. AUROC intervals resample episodes.

| Predictor | AUROC (95% CI) | AUPRC | Brier |
|---|---:|---:|---:|
| Current-state MLP | 0.710 (0.652–0.765) | 0.767 | 0.232 |
| Temporal / rich / large MLP | 0.686 / 0.705 / **0.720** | 0.749 / 0.764 / 0.776 | 0.297 / 0.300 / 0.301 |
| Logistic current / temporal | 0.709 / 0.715 | 0.765 / 0.772 | 0.233 / 0.227 |
| Random Forest temporal / rich | **0.720** / 0.715 | 0.778 / 0.777 | **0.211** / 0.211 |
| ARMA + logistic | 0.699 (0.641–0.761) | 0.761 | 0.233 |

Prediction ranking does not establish which policy will rescue a failure. The episode-bootstrap intervals overlap.

---

# Validation and limitations

Logistic temporal succeeded on 80/100 validation episodes versus 75/100 without intervention (five rescues, no harms; 0.14 interventions per episode). It succeeded on 69/100 versus 63/100 in the first test (+6 points; 95% CI +2 to +11), then 70/100 versus 66/100 in a second fresh test (+4 points; 95% CI +1 to +8). This is a repeated result from one simulator task and one model-training split, not a physical-robot safety claim.

The logistic-temporal threshold was selected on a larger closed-loop success sweep; other model cutoffs came from an earlier episode-F1 search. Cross-model rankings are therefore exploratory. Illustrative cost weights are 10 per failure, 0.5 per intervention, and 0.01 per control step.

---

# Earlier standalone ARMA result

On a separate mixed-noise test cohort (seeds 994000–994099), no intervention succeeded on 87/100 episodes and ARMA(1,1)+logistic at τ=0.20 succeeded on 88/100. It rescued one failure; the paired interval included no change. This older result uses different seeds and noise conditions, so do not compare its success rate directly with the fixed-25-mm test above.

---

# How to interpret the results

- The fixed-25-mm filtered policies reduced test failures from 37 to 31–34 per 100 episodes.
- Intervention rates were 0.16–0.22 per episode; no policy harmed a baseline success in this test.
- Model policies rescued different seeds, but model-ranking uncertainty and threshold-selection differences remain.
- The recovery is simulator-tested only; it has not been validated on physical robot hardware.

---

# Takeaway and next steps

- A risk-triggered, filtered re-approach improved success on both validation and fresh test cohorts.
- The best tested policies rescued six of 37 baseline failures, with no observed harms.
- Repeat on larger independent cohorts and align each model's threshold-selection objective before making model-family claims.
- Keep the fixed-horizon failure label, censoring rules, and deployment costs explicit in future experiments.

---

# Questions?

**Boyang Yan · Austin Song**  
University of Virginia
