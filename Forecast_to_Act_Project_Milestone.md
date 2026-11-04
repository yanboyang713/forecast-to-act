# Forecast-to-Act: Time-Series-Based Risk-Aware Decision Making for Interactive Robot Tasks

**Boyang Yan and Austin Song**  \
University of Virginia

> **Status.** This milestone reports completed ManiSkill/SAPIEN CPU-physics experiments. It is an editable Markdown companion to `report/Forecast_to_Act_Project_Milestone.tex`; the compiled PDF is the CoRL-style layout. Values below are generated from the checked-in experiment artifacts, not hardware trials.

## 1. Introduction

Interactive manipulation can fail after a sequence of small deviations, making risk estimation from a single observation potentially inadequate. Yet a more discriminative predictor is useful only if it gives sufficiently early, calibrated warnings to improve decisions without excessive intervention. This project studies that prediction-to-decision link in a controlled physics simulation.

**RQ1 — Temporal Prediction:** Does incorporating historical observations improve early failure prediction compared with using only the current robot state?

**RQ2 — Prediction-to-Decision:** How do prediction accuracy, calibration, and early-warning lead time affect robot intervention decisions, task success, and overall execution cost?

We compare matched MLP classifiers with current-state and engineered temporal features, then evaluate threshold-triggered oracle sensing in closed-loop PushCube episodes. The current milestone is deliberately narrow: one task, one geometric controller, and two lightweight predictors.

## 2. Related Work

Risk-aware prediction and planning include rare-event-sensitive prediction (RAP) [1] and model-predictive control that penalizes tail risk through Conditional Value-at-Risk [2]. Proactive intervention work studies when an agent should request assistance before autonomous recovery becomes unlikely [3]. Conformal uncertainty alignment has also been used to decide when robot planners should seek human help [4]. ManiSkill3 provides GPU-parallelized simulation and rendering for embodied AI [5].

This project isolates an empirical link that these approaches motivate: whether temporal signals improve failure prediction over the current state, and whether prediction quality yields better intervention outcomes. The present oracle-sensing intervention is only a simulation ablation; it does not establish an effective physical recovery strategy.

## 3. Problem Definition

At each controller step, let $x_t$ be a seven-dimensional feature vector formed from relative cube-goal position, TCP-cube displacement, and distances. Episodes run under a fixed controller for at most 50 control steps. We label all eligible feature windows in a trajectory positive when that episode ultimately fails to reach the task success condition before termination or timeout. This is an **eventual episode-outcome** label; the pilot does not define a fixed future-$H$ label.

The current-state model estimates $p_t=f_c(x_t)$. The temporal model estimates $p_t=f_h(x_t,\Delta_t,\sigma_t)$, where $\Delta_t$ is a first-to-last trend and $\sigma_t$ is the population standard deviation over the current and preceding five observations. Both are MLPs with the same hidden-layer sizes. We evaluate ranking (AUROC, AUPRC), thresholded classification (F1), probability error (Brier score and 10-bin equal-width ECE), and first alert before timeout. Thresholds for F1 are selected using validation data only. Trajectory seeds, rather than time windows, define disjoint train, validation, and test splits.

For decisions, an alert at risk threshold $\tau$ invokes an eight-step sensing intervention that replaces noisy cube/TCP pose estimates with exact simulator poses. We compare it with continuing without intervention and account for task outcome, steps, intervention count, and an explicitly illustrative scalar cost. Because the intervention exposes simulator state, this experiment tests the risk-trigger mechanism under oracle sensing, not robot recovery or deployable perception.

## 4. Technical Approach

We used ManiSkill 3.0.1 `PushCube-v1`, SAPIEN 3.0.3 CPU PhysX, Panda, `state_dict` observations, and `pd_ee_delta_pos` control. The controller runs at 20 Hz with 100 Hz physics and a 50-step episode limit. Gaussian noise with per-episode standard deviations of 0, 5, 12, or 25 mm is added to perceived cube/TCP positions. The geometric controller approaches behind the cube and pushes with the gripper closed. Closing the gripper corrected an initial controller defect that produced no cube contact.

We collected 200 training episodes (seeds 0–199), 60 validation episodes (100000–100059), and 60 held-out test episodes (200000–200059). Model selection and intervention thresholds use separate validation rollouts (seeds 300000–300029); closed-loop test comparisons use seeds 400000–400059. Feature scaling is fit on training windows. The two MLPs use hidden sizes (32, 16), 300 maximum iterations, and fixed random state 42. No sequence architecture is included in this milestone.

Prediction intervals are 95% episode-bootstrap intervals (500 resamples; 498 valid for each reported test metric); this resampling respects within-trajectory correlation. We report binary task-success intervals using Wilson intervals. Early warning is the first threshold crossing during steps 5–29, with lead computed to the 50-step timeout (0.05 s per control step). Decision costs assign 10 per failed episode, 0.5 per intervention, and 0.01 per control step; these weights are illustrative rather than empirically calibrated.

## 5. Preliminary Results

All results in this section come from actual ManiSkill/SAPIEN CPU physics trajectories. Baseline success was 182/200 (91.0%) on training, 55/60 (91.7%) on validation, and 55/60 (91.7%; Wilson 95% CI 81.9–96.4%) on held-out test. All five unsuccessful test episodes ended at the 50-step timeout. Test failure prevalence is 8.3% at episode level, while the 439 scored windows have 28.5% positive labels; window-level metrics should therefore not be interpreted as independent episode samples.

On held-out windows, the temporal MLP increased AUROC from 0.774 to 0.826, AUPRC from 0.704 to 0.773, and F1 from 0.608 to 0.667. Its Brier score (0.148 vs. 0.144) and ECE (0.129 vs. 0.077) were worse. Episode-bootstrap AUROC intervals were broad and overlapping: [0.542, 0.943] for current state and [0.652, 0.950] for temporal features. At validation-selected F1 thresholds, current-state predictions alerted in 4/5 failed episodes (median 41.5 steps, 2.08 s, before timeout) and 7/55 successful episodes; temporal predictions alerted in 5/5 (44 steps, 2.20 s) and 13/55 successful episodes. The temporal model therefore showed a favorable detection trade-off in this small test set, alongside worse calibration and more false-alert episodes. Five failures are insufficient for a precise estimate.

| Split | Episodes | Successes | Failures | Success rate | Mean / median steps |
|---|---:|---:|---:|---:|---:|
| Train | 200 | 182 | 18 | 91.0% | 14.0 / 9 |
| Validation | 60 | 55 | 5 | 91.7% | 14.1 / 9 |
| Test | 60 | 55 | 5 | 91.7% | 14.4 / 8 |

| Held-out predictor | AUROC | AUPRC | F1 | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|---:|
| Current-state MLP | 0.774 | 0.704 | 0.608 | 0.144 | 0.077 |
| Temporal-feature MLP | 0.826 | 0.773 | 0.667 | 0.148 | 0.129 |

Validation cost comparison selected **no intervention** for both predictors. On held-out closed-loop seeds, no intervention achieved 52/60 successes (86.7%). The lowest-cost intervention-only validation candidates—current-state $\tau=0.50$ and temporal $\tau=0.30$—each achieved 54/60 (90.0%) in test, with 0.60 and 0.82 interventions per episode, respectively. Their illustrative test costs were 1.439 and 1.540 versus 1.495 for no intervention. These are secondary test comparisons, not evidence for a selected policy; the validation decision rule preferred no intervention. The results do not establish that better prediction improves decisions.

The simulation uses privileged simulator pose fields with injected noise, not camera observations; the intervention accesses exact simulator poses. Thus the measured results are physics-simulation outcomes, not physical robot experiments. The eventual-outcome label and timeout-based lead-time definition limit claims about forecasting arbitrary future failures. See the PDF for generated metric and decision figures and tables. All numerical values are also preserved in `results/FINAL_REAL_PHYSICS_REPORT.json` and model metadata.

| Test policy | Successes / episodes | Success rate | Interventions / episode | Mean steps | Illustrative cost |
|---|---:|---:|---:|---:|---:|
| No intervention | 52 / 60 | 86.7% | 0.00 | 16.13 | 1.495 |
| Current-state, $\tau=0.50$ | 54 / 60 | 90.0% | 0.60 | 13.95 | 1.439 |
| Temporal, $\tau=0.30$ | 54 / 60 | 90.0% | 0.82 | 13.20 | 1.540 |

![Held-out prediction scores with episode-bootstrap uncertainty](results/figures/prediction_metrics.png)

![Timeout warning coverage, lead time, and false-alert rates](results/figures/early_warning.png)

![Closed-loop success and intervention frequencies](results/figures/closed_loop_outcomes.png)

![Test success by observation-noise level](results/figures/test_success_by_noise.png)

## 6. AI Usage Disclosure

OpenAI Codex/ChatGPT assisted with repository inspection, ManiSkill API debugging, experiment scripting, plotting, and editing this report. The authors ran the simulation and training pipeline and are responsible for checking the code, interpretation, and cited work. All values labeled as experimental results were generated by executed ManiSkill/SAPIEN physics simulations; no synthetic data were presented as physical-robot measurements. No hardware experiments were conducted.

## References

[1] H. Nishimura, J. Mercat, B. Wulfe, R. T. McAllister, and A. Gaidon. “RAP: Risk-Aware Prediction for Robust Planning.” *Proceedings of the 6th Conference on Robot Learning*, PMLR 205:381–392, 2023. https://proceedings.mlr.press/v205/nishimura23a.html

[2] J. Yin, Z. Zhang, and P. Tsiotras. “Risk-Aware Model Predictive Path Integral Control Using Conditional Value-at-Risk.” *2023 IEEE International Conference on Robotics and Automation*, 7937–7943, 2023. DOI: 10.1109/ICRA48891.2023.10161100.

[3] A. Xie, F. Tajwar, A. Sharma, and C. Finn. “When to Ask for Help: Proactive Interventions in Autonomous Reinforcement Learning.” *Advances in Neural Information Processing Systems* 35, 2022.

[4] A. Z. Ren et al. “Robots That Ask for Help: Uncertainty Alignment for Large Language Model Planners.” *Proceedings of the 7th Conference on Robot Learning*, PMLR 229:661–682, 2023.

[5] J. Tao et al. “ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI.” RSS, 2025. arXiv:2410.00425.
