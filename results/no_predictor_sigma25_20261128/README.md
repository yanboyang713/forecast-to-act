# Fixed-25-mm-noise no-predictor challenge baseline

This run measures the baseline controller in real ManiSkill/SAPIEN CPU physics under a fixed, challenging observation-noise condition.

- Policy: geometric approach-and-push controller; no predictor and no intervention.
- Task: ManiSkill `PushCube-v1`.
- Episodes: 100 fresh environments, seeds 996000–996099.
- Observation perturbation: episode-fixed Gaussian noise with 25 mm standard deviation on perceived cube and TCP positions.
- Measured outcomes: 70 successes, 30 failures; mean episode length 29.64 control steps.

`configuration.json` records the run settings, `decision_metrics.json` records the aggregate, and `episode_results.jsonl` plus `trajectory_log.jsonl` preserve episode-level evidence.

The report table is generated from the recorded metrics and configuration with:

```bash
.venv/bin/python scripts/make_challenge_baseline_table.py \
  --metrics results/no_predictor_sigma25_20261128/decision_metrics.json \
  --configuration results/no_predictor_sigma25_20261128/configuration.json \
  --out results/no_predictor_sigma25_20261128/baseline_summary_table.tex
```

The earlier mixed-noise no-intervention cohort had 86 successes and 14 failures. The matched all-model fixed-noise test is now complete under `results/high_noise_all_models_20261128/`: its own no-intervention arm had 69 successes and 31 failures on test seeds 998000–998099. This run's 70/30 count is a separate seed cohort and is not the paired test baseline.

Reproduce the baseline with:

```bash
.venv/bin/python forecast_extensions.py baseline \
  --noise-mm 25 --episodes 100 --seed-base 996000 \
  --out results/no_predictor_sigma25_20261128
```
