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

Risk-aware prediction and planning include rare-event-sensitive prediction (RAP) [1] and model-predictive control that penalizes tail risk through Conditional Value-at-Risk [2]. Recent runtime failure-prediction work uses temporal aggregation, out-of-distribution signals, and action uncertainty [6], while distance-aware temporal modeling has been applied to manipulation failure detection [7]. Proactive intervention work studies when an agent should request assistance before autonomous recovery becomes unlikely [3]; uncertainty alignment has guided help-seeking by robot planners [4]. ManiSkill3 provides simulation infrastructure for embodied AI [5].

This project isolates an empirical link that these approaches motivate: whether temporal signals improve failure prediction over the current state, and whether prediction quality yields better intervention outcomes. The present oracle-sensing intervention is only a simulation ablation; it does not establish an effective physical recovery strategy.

## 3. Problem Definition

At each controller step, let $x_t$ be a seven-dimensional feature vector formed from relative cube-goal position, TCP-cube displacement, and distances. Episodes run under a fixed controller for at most 50 control steps. We label all eligible feature windows in a trajectory positive when that episode ultimately fails to reach the task success condition before termination or timeout. This is an **eventual episode-outcome** label; the pilot does not define a fixed future-$H$ label.

The current-state model estimates $p_t=f_c(x_t)$. The original temporal model adds first-to-last trend and population standard deviation over the current and preceding five observations (21 inputs total). The new comparison also tests 28-input features: current values, net displacement, mean first and second differences, and population variability. The rich-feature variant keeps the original MLP size; the larger variant uses hidden layers (128, 64, 32). All history features use only current and past observations. We evaluate AUROC, AUPRC, F1, Brier score, 10-bin ECE, and first alert before timeout. F1 thresholds are selected on validation data only. Splits are disjoint by trajectory seed.

For decisions, an alert at risk threshold $\tau$ invokes an eight-step sensing intervention that replaces noisy cube/TCP pose estimates with exact simulator poses. We compare it with continuing without intervention and account for task outcome, steps, intervention count, and an explicitly illustrative scalar cost. Because the intervention exposes simulator state, this experiment tests the risk-trigger mechanism under oracle sensing, not robot recovery or deployable perception.

## 4. Technical Approach

We used ManiSkill 3.0.1 `PushCube-v1`, SAPIEN 3.0.3 CPU PhysX, Panda, `state_dict` observations, and `pd_ee_delta_pos` control. The controller runs at 20 Hz with 100 Hz physics and a 50-step episode limit. Gaussian noise with per-episode standard deviations of 0, 5, 12, or 25 mm is added to perceived cube/TCP positions. The geometric controller approaches behind the cube and pushes with the gripper closed. Closing the gripper corrected an initial controller defect that produced no cube contact.

The initial pilot used 200/60/60 train/validation/test episodes (seed ranges 0–199, 100000–100059, 200000–200059) and separate closed-loop seeds. The new predictor comparison uses 400 training episodes (500000–500399), 100 validation (600000–600099), and 100 test episodes (700000–700099); these splits had 35, 9, and 9 failures. Scaling is fit on training windows. The new model run uses random state 42 and up to 500 iterations. No sequence model is included.

Prediction intervals are 95% episode-bootstrap intervals (500 resamples; 498 valid for each reported test metric); this resampling respects within-trajectory correlation. We report binary task-success intervals using Wilson intervals. Early warning is the first threshold crossing during steps 5–29, with lead computed to the 50-step timeout (0.05 s per control step). Decision costs assign 10 per failed episode, 0.5 per intervention, and 0.01 per control step; these weights are illustrative rather than empirically calibrated.

## 5. Preliminary Results

The new baseline success rates were 365/400 (91.2%) train and 91/100 (91.0%) in both validation and test. Nine of 100 test episodes failed. The 617 scored test windows contain 225 positive and 392 negative labels (36.5% positive windows), so uncertainty must be estimated at the episode level.

On this new held-out set, the larger temporal model had the highest AUROC/AUPRC (0.858/0.815), while the rich temporal model had the highest F1 (0.683). Differences from the current-state model were small and episode-bootstrap AUROC intervals overlapped. The current-state model had better Brier score (0.153) and ECE (0.099); temporal variants had worse calibration (ECE 0.166–0.182). All models alerted in 9/9 failed episodes at validation-selected F1 thresholds, with 45-step median lead, but false alerts ranged from 29/91 successful episodes (rich temporal) to 50/91 (larger temporal). These thresholds therefore do not establish a useful intervention policy. The evidence shows metric trade-offs, not that the temporal model is uniformly best.

| New physics split | Episodes | Successes | Failures | Success rate (Wilson 95% CI) | Mean / median steps |
|---|---:|---:|---:|---:|---:|
| Train | 400 | 365 | 35 | 91.2% (88.1–93.6%) | 14.1 / 8 |
| Validation | 100 | 91 | 9 | 91.0% (83.8–95.2%) | 13.9 / 8 |
| Test | 100 | 91 | 9 | 91.0% (83.8–95.2%) | 13.0 / 8 |

| New held-out model | AUROC (episode bootstrap 95% CI) | AUPRC | F1 | Brier | ECE (10 bins) | False alerts |
|---|---:|---:|---:|---:|---:|---:|
| Current-state MLP | 0.846 (0.775–0.908) | 0.806 | 0.670 | **0.153** | **0.099** | 31/91 |
| Temporal, 21 features | 0.842 (0.775–0.898) | 0.798 | 0.676 | 0.186 | 0.166 | 30/91 |
| Temporal-rich, 28 features | 0.845 (0.769–0.911) | 0.806 | **0.683** | 0.185 | 0.169 | **29/91** |
| Temporal-large, 28 features | **0.858 (0.772–0.934)** | **0.815** | 0.667 | 0.190 | 0.182 | 50/91 |

On the new test split, success was 21/21 at 0 mm, 29/29 at 5 mm, 22/24 at 12 mm, and 19/26 at 25 mm noise. Seven of nine failures occurred at the largest noise. This is a controlled known-noise evaluation, not evidence of generalization to unseen perturbations.

The new predictor split has no closed-loop intervention evaluation. Historical pilot results from 200/60/60 episodes are retained separately: validation selected no intervention; the lowest-cost intervention-only candidates had 54/60 success for both models, with illustrative costs 1.439 current-state and 1.540 temporal versus 1.495 for no intervention. The intervention used exact simulator state and is not a physical recovery method. Its results do not establish that better prediction improves decisions.

| Earlier pilot test policy | Successes / episodes | Success rate | Interventions / episode | Mean steps | Illustrative cost |
|---|---:|---:|---:|---:|---:|
| No intervention | 52 / 60 | 86.7% | 0.00 | 16.13 | 1.495 |
| Current-state, $\tau=0.50$ | 54 / 60 | 90.0% | 0.60 | 13.95 | 1.439 |
| Temporal, $\tau=0.30$ | 54 / 60 | 90.0% | 0.82 | 13.20 | 1.540 |

The temporal model’s validation scores were higher than current state on AUROC (0.796 vs. 0.742), AUPRC (0.676 vs. 0.617), and F1 (0.628 vs. 0.579), but the held-out test did not reproduce all of those gains. On the new test, no temporal model dominated all metrics. These results are simulated physics, not physical-robot experiments. Labels are eventual task outcomes rather than fixed-horizon failure events; there were nine held-out failures, correlated windows, and one training initialization.

![Held-out results from the new 100-episode test split](results/temporal_trial_new/model_comparison.png)

![Example failure and false-alert risk traces from new held-out seeds](results/temporal_trial_new/risk_trace_examples.png)

![Experiment pipeline](results/temporal_trial_new/method_pipeline.png)

## 6. AI Usage Disclosure

OpenAI Codex/ChatGPT assisted with repository and literature inspection, ManiSkill API debugging, feature/evaluation scripting, plotting, video overlays, presentation preparation, and report drafting and editing. The authors ran the ManiSkill/SAPIEN simulator and model-training commands and are responsible for verifying code, citations, interpretation, and final submitted content. No generative-AI tool is claimed to have run the simulator. All reported physics results come from saved ManiSkill/SAPIEN CPU-physics episodes; no synthetic results are presented as robot measurements. No hardware experiments were conducted.

## References

[1] H. Nishimura, J. Mercat, B. Wulfe, R. T. McAllister, and A. Gaidon. “RAP: Risk-Aware Prediction for Robust Planning.” *Proceedings of the 6th Conference on Robot Learning*, PMLR 205:381–392, 2023. https://proceedings.mlr.press/v205/nishimura23a.html

[2] J. Yin, Z. Zhang, and P. Tsiotras. “Risk-Aware Model Predictive Path Integral Control Using Conditional Value-at-Risk.” *2023 IEEE International Conference on Robotics and Automation*, 7937–7943, 2023. DOI: 10.1109/ICRA48891.2023.10161100.

[3] A. Xie, F. Tajwar, A. Sharma, and C. Finn. “When to Ask for Help: Proactive Interventions in Autonomous Reinforcement Learning.” *Advances in Neural Information Processing Systems* 35, 2022.

[4] A. Z. Ren et al. “Robots That Ask for Help: Uncertainty Alignment for Large Language Model Planners.” *Proceedings of the 7th Conference on Robot Learning*, PMLR 229:661–682, 2023.

[5] J. Tao et al. “ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI.” RSS, 2025. arXiv:2410.00425.

[6] R. Römer, A. Kobras, L. Worbis, and A. P. Schoellig. “Failure Prediction at Runtime for Generative Robot Policies.” *Advances in Neural Information Processing Systems* 38, 2025, 8509–8548.

[7] H. Choi. “Detecting Failures in Robot Manipulation via Distance-Aware Temporal Modelling.” *Electronics Letters* 62(1), e70629, 2026. DOI: 10.1049/ell2.70629.
