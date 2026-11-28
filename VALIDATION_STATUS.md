# Forecast-to-Act physics validation status

## Actual execution in this environment

- 8/8 unit tests passed (`python -m unittest discover -s tests -v`).
- Source modules `numpy`, `sklearn`, `torch`, `pytest` are present.
- Executed a real ManiSkill `PushCube-v1` pilot for `oracle_reapproach` using seeds 930000–930001, current-state model, and forced threshold 0.0. Runtime: Python 3.12.10, ManiSkill 3.0.1, SAPIEN 3.0.3, Gymnasium 1.4.0, CPU Torch 2.15.0; ManiSkill fell back from unavailable CUDA rendering to CPU rendering.
- Both episodes succeeded in both arms (no intervention 2/2; oracle re-approach 2/2). Each triggered episode had one intervention. The no-intervention episodes took 7 and 13 steps; the intervention episodes took 9 and 11 steps. Neither reference episode failed, so this pilot cannot establish a rescue effect; the zero threshold was an execution stress setting, not a tuned policy.
- Raw pilot records and logs are saved in `results/extension/oracle_reapproach_pilot_20261128/`. This was a compatibility check only; no full validation/test policy comparison was run.
- Ran the exact `forecast_extensions.py` from merged branch commit `9d40a3a` for a 30-episode validation cohort (seeds 940000–940029) and a fresh 100-episode candidate cohort (950000–950099), using current-state and temporal models and the noisy-observation `reapproach` intervention. Validation chose no intervention overall; among intervention candidates, threshold 0.65 had the lowest validation cost for both models.
- On the test cohort, no intervention succeeded 91/100. The secondary current-state candidate succeeded 95/100 with 34 total interventions; the temporal candidate succeeded 94/100 with 61. Matched-seed bootstrap 95% intervals for success-rate differences were [-0.01, 0.10] and [-0.01, 0.08]; cost-difference intervals were [-0.793, 0.216] and [-0.495, 0.391]. Each interval includes zero. Paired episode analysis counted 5 rescued/1 harmed for current state and 4 rescued/1 harmed for temporal. These are exploratory candidates because validation selected no intervention overall.
- Run outputs, selected policies, generated table, and reproduction notes are in `results/extension/groupmate_evaluation_improvements_20261128/`. That earlier run tested risk-only re-approach, not the stage/stall guard. The current `forecast_extensions.py` includes the guard; its separate paired result is recorded below in **Current closed-loop evidence** and the 100-episode artifacts.
- The existing `run_physics_validation.sh` remains a separate staged protocol and has not been executed end-to-end.

## Current closed-loop evidence

- Online shadow comparison: all eight tuned MLP/logistic-regression/Random-Forest models scored observations during 100 fresh no-intervention PushCube CPU-physics rollouts (seeds 990000--990099). The controller completed 90 successes and 10 failures; 794 eligible steps were scored. Scores are in `results/closed_loop_primary_20261128/shadow_online/`; they are not replayed offline scores.
- Stage/stall ablation: on matched test seeds 900000--900099, the risk-only temporal policy and stage/stall-guard temporal policy each had 92/100 success, against 92/100 no-intervention. The guard reduced interventions from 39 to 3. Those three occurred on episodes that failed in both arms, so none were rescued. Paired cost difference versus no intervention was +0.015 (95% episode-bootstrap interval [0.000, 0.030]); weights are illustrative. Detailed metrics and validation selection are in `results/heldout_stage_stall/`, `results/heldout_risk_only/`, `results/validation_stage_stall_fresh/`, and `results/selected_stage_stall.json`.
- This validates the guard as a selective trigger in this cohort, not as an effective recovery maneuver. All tests remain simulation-only, with few failures and one model training seed.

## Recommended unified execution

Use the one runner from the repository root:

```bash
bash run_experiment.sh check
bash run_experiment.sh train
bash run_experiment.sh shadow
bash run_experiment.sh closed-loop
```

`closed-loop` selects thresholds on fresh validation rollouts and uses locked policies on disjoint test seeds. It defaults to `stage_stall_guard`; set `DECISION_RULE=risk_only` or `progress_guard` to compare other rules. Set `RUNROOT=results/my_run` for a named output directory. The previous shell launchers remain compatibility aliases. Never tune thresholds on the held-out test cohort.

## Experiment provenance

This extension uses frozen pretrained models and a **novel proposed** reapproach maneuver; the original repository baseline uses privileged oracle state correction. The extension's reapproach action resets the geometric controller's approach stage, but it has **not been validated for robustness or physical safety**.

Added `oracle_reapproach`: the same stage-reset recovery maneuver receives ground-truth cube/TCP poses during its active window. This is a privileged localization upper-bound diagnostic, not a realistic sensing or recovery claim. The two-seed forced-trigger pilot confirms the code path executes but provides no evidence of efficacy.

Per-policy comparisons are matched by initial seed/noise assignment; robot states may diverge after interventions. Equal-time episode metrics condition on episodes surviving to a selected step. Samples may have very few failures; report the positive episode count and uncertainty, not just point metrics.

## Additional correctness fix in this package

Fixed a threshold-zero bug in `evaluate_rollouts`: `threshold or .5` silently turned an explicitly requested `0.0` threshold into `0.5`. This mattered for the forced-intervention physics pilot. Added an eighth regression test to ensure a zero threshold is preserved.
