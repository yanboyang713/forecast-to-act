# Closed-loop recovery and predictor comparison

This run series tests whether a prediction-triggered re-approach can recover PushCube failures more reliably when the controller filters its noisy pose estimates during the reset approach. All task outcomes are from actual ManiSkill `PushCube-v1` / SAPIEN CPU PhysX episodes.

## Hypothesis and intervention

The existing re-approach reset the controller to its approach stage but continued to use a new 25 mm-noisy cube and TCP measurement on every step. A trace showed that the eight-step cooldown expired before the controller reached the push stage. The updated estimator averages the latest three **noisy, policy-available** cube and TCP observations during the reset approach, until the controller enters push stage or 25 approach steps elapse. It does not use simulator ground truth. The predictor and stage/stall guard still use noisy observations.

The guard requires the robot to be in push stage, at least three push steps, and two stalled-window confirmations. The model threshold must also be crossed. One recovery maneuver is used throughout: reset the geometric controller's approach stage and re-approach.

## Validation and threshold selection

- Fixed observation noise: 25 mm; 50-step episode limit; fresh ManiSkill environment per episode.
- A 100-episode validation cohort (seeds 1001000–1001099) had 75/100 no-intervention successes. With logistic temporal at threshold 0.50, filtered re-approach and two stall confirmations succeeded on 80/100 (5 rescues, 0 harms; 0.14 interventions/episode; paired 95% bootstrap interval +1 to +9 percentage points).
- On that same validation cohort, three stall confirmations gave 79/100 at 0.14 interventions/episode. A 30-episode pilot with one confirmation produced 23/30 successes at 0.40 interventions/episode, so the two-confirmation rule was retained as the better observed intervention/success tradeoff.
- Logistic temporal threshold 0.50 was selected from validation candidates 0.20, 0.35, 0.50, 0.65, 0.85, and 0.95. Thresholds 0.20–0.65 tied on validation outcomes and interventions; 0.50 was the prespecified tie-break closest to the conventional 0.50 cutoff.
- Other models use their previously validation-selected F1 cutoffs (0.73–1.00) from `results/diagnostic_threshold_policy_test_20261128/selected_policies.json`. Their cross-model ranking is exploratory because their thresholds were selected with a different objective and smaller validation sample.

## Locked test

The test used fresh matched seeds 1005000–1005099. The no-intervention controller succeeded on **63/100** episodes and failed on **37/100**. With filtered re-approach and two stall confirmations:

| Predictor | Successes | Failures | Rescued / harmed | Interventions per episode |
|---|---:|---:|---:|---:|
| Current-state MLP | 69/100 | 31 | 6 / 0 | 0.19 |
| Temporal MLP | 69/100 | 31 | 6 / 0 | 0.21 |
| Rich temporal MLP | 68/100 | 32 | 5 / 0 | 0.17 |
| Large temporal MLP | 66/100 | 34 | 3 / 0 | 0.18 |
| Logistic current | 68/100 | 32 | 5 / 0 | 0.19 |
| Logistic temporal | 69/100 | 31 | 6 / 0 | 0.22 |
| Random Forest temporal | 69/100 | 31 | 6 / 0 | 0.18 |
| Random Forest rich | 69/100 | 31 | 6 / 0 | 0.20 |
| ARMA + logistic | 68/100 | 32 | 5 / 0 | 0.16 |

The paired success-rate difference versus no intervention was +5 to +6 percentage points for eight policies (95% episode-bootstrap intervals +1 to +11 points for the +5-point policies and +2 to +11 for +6-point policies); large temporal was +3 points [0, +7]. No model harmed a baseline success. Their rescued-seed sets differed: the union was 10 episodes, with 2 common to all nine. Intervention seed-set overlap was lower than in the previous three-confirmation run (intersection 14, union 23; pairwise Jaccard 0.70–0.95).

The no-intervention online risk scores covered 1,849 steps from 37 failed and 63 successful episodes. AUROC ranged 0.686–0.720 with overlapping episode-bootstrap intervals. The large temporal MLP had the best AUROC point estimate (0.720), while logistic temporal had the best F1 at its selected cutoff (0.585). Prediction ranking does not establish why a policy rescued a specific episode.

On the same test seeds, the raw-pose logistic-temporal re-approach succeeded on 67/100 (4 rescued, 0 harmed) at the same 0.22 interventions/episode. Filtering improved the paired success rate over raw re-approach by +2 points (5 seeds favored filtered, 3 favored raw; 95% bootstrap interval -3 to +8 points). The filter's extra contribution is therefore promising but uncertain.

An independent, locked replication of logistic temporal (threshold 0.50, the same two-confirmation gate and pose filter) used seeds 1006000–1006099. No intervention succeeded on 66/100; the predictor policy succeeded on 70/100 (4 rescues, 0 harms; 0.22 interventions/episode). The paired success change was +4 points (95% episode-bootstrap interval +1 to +8). This provides a second fresh test cohort for the primary predictor policy.

Overall, the two-confirmation filtered policies reduced failures from 37 to 31–34 per 100 test episodes (8%–16% relative reduction). The repeated +5-point logistic-temporal validation/test effect and the positive paired intervals support a real improvement in this simulator cohort, but it remains a modest single-task result with 100 test seeds. More seeds and an independent replication are needed before describing it as a robust general improvement. Illustrative cost weights are not deployment-calibrated.

## Artifacts

- `locked_selection_stall2.json`: locked test policies and thresholds.
- `all_models_stall2/`: simulator metrics, paired bootstrap results, episode and decision JSONL, online prediction metrics, generated LaTeX tables, locked configuration, and trigger overlap analysis.
- `raw_recovery_stall2/`: matched raw-pose logistic temporal comparator.
- `logistic_temporal_replication/`: matched 100-episode independent replication of the locked filtered policy.
- `recovery_policy_summary.json`: summary generated from the measured test JSON files, including matched raw-versus-filtered bootstrap comparison.
- `../recovery_filter_validation_20261129/`: validation threshold sweeps and guard pilots.
- `../recovery_filter_pilot_20261128/`: initial moving-average pilot and trace used to identify the cooldown/approach-duration mismatch.

## Reproduce

From the repository root (expect a long CPU run):

```bash
.venv/bin/python forecast_extensions.py test \
  --models results/no_predictor_sigma25_20261128/models \
  --selection results/recovery_filter_test_20261129/locked_selection_stall2.json \
  --out results/recovery_filter_test_20261129/all_models_stall2 \
  --seed-base 1005000 --episodes 100 --noise-mm 25

.venv/bin/python forecast_extensions.py test \
  --models results/no_predictor_sigma25_20261128/models \
  --selection results/recovery_filter_test_20261129/locked_logistic_replication.json \
  --out results/recovery_filter_test_20261129/logistic_temporal_replication \
  --seed-base 1006000 --episodes 100 --noise-mm 25

.venv/bin/python forecast_extensions.py evaluate \
  --models results/no_predictor_sigma25_20261128/models \
  --modes logistic_temporal \
  --out results/recovery_filter_test_20261129/raw_recovery_stall2 \
  --seed-base 1005000 --episodes 100 --thresholds 0.5 --noise-mm 25 \
  --decision-rule stage_stall_guard --stall-confirmations 2 --recovery-estimator raw

.venv/bin/python scripts/summarize_recovery_experiment.py \
  --filtered-run results/recovery_filter_test_20261129/all_models_stall2 \
  --raw-run results/recovery_filter_test_20261129/raw_recovery_stall2 \
  --replication-run results/recovery_filter_test_20261129/logistic_temporal_replication \
  --out results/recovery_filter_test_20261129/recovery_policy_summary.json
```

The reported held-out results come from these saved simulator artifacts; no synthetic or smoke-test outcomes are used.
