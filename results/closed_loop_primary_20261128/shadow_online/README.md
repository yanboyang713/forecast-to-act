# Online shadow prediction run

This run measures model scores on observations produced online during actual closed-loop ManiSkill/SAPIEN physics episodes. The baseline geometric controller acted on every episode; predictor scores were logged as shadow outputs and did not alter actions in this scoring cohort.

## Provenance

- Task/runtime: ManiSkill 3.0.1 `PushCube-v1`, SAPIEN 3.0.3 CPU PhysX, Panda, Gymnasium `state_dict`, `pd_ee_delta_pos`.
- Python: 3.12.10; Gymnasium 1.4.0; scikit-learn 1.9.1; NumPy 2.5.4; PyTorch 2.15.0+cpu.
- Episodes: 100 fresh simulator environments; reset seeds 990000--990099.
- Outcome: 90 successes, 10 failures; 794 eligible logged steps.
- Predictors: eight frozen models from `results/tuned_comparison_new/`, trained on the earlier episode-grouped simulator cohort with grouped hyperparameter tuning.
- Label: eventual non-success in the same episode; this is not a fixed-horizon failure event.
- Prediction metrics: AUROC episode bootstrap uses 500 deterministic resamples (`20261128`); all models score the same no-intervention trajectories.

## Reproduction

From the repository root with the recorded model files and simulator environment:

```bash
MODELS_DIR=results/tuned_comparison_new \
RUNROOT=results/closed_loop_primary_20261128 \
TEST_EPISODES=100 TEST_SEED=990000 \
bash run_experiment.sh shadow
```

The primary data are `episode_results.jsonl` (episode outcomes) and `decision_log.jsonl` (online scores and simulator decisions). `online_prediction_metrics.json` and `online_prediction_table.tex` are derived from those logs.
