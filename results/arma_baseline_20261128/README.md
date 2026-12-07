# ARMA risk model

This directory contains a tuned, traditional time-series baseline trained from the project's saved ManiSkill trajectories.

- Training data: 400 simulator episodes in `results/train_new.npz` (2,810 eligible windows); validation and reused offline test splits are recorded in `config.json`.
- Model: an approximate two-stage least-squares ARMA forecaster applied independently to each of the seven past-only observation channels in a six-step window. Its one-step forecast values and innovation scales feed a logistic classifier, because ARMA forecasts continuous series and does not itself produce a probability of episode failure. Estimates from six observations are noisy and exploratory.
- Tuning: three-fold `GroupKFold` by episode seed, using training episodes only. The selected order was ARMA(1,1), with logistic `C=10.0`; candidates were `p={1,2}`, `q=1`, and `C={0.1,1,10}`. The grouped-CV AUROC was 0.863.
- `arma.joblib` is loaded by `forecast_extensions.py` when `arma` is selected. `arma_model.py` contains the serializable feature transformer.

The `prediction_metrics.json` metrics on the old fixed test split are exploratory because that cohort has been examined during earlier model development. The new closed-loop result is in [`results/arma_closed_loop_20261128/`](../arma_closed_loop_20261128/).
