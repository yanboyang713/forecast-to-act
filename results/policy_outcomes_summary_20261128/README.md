# Combined closed-loop policy table

`combined_policy_outcomes_table.tex` is a historical descriptive table that brings together separate mixed-noise predictor cohorts and a separate fixed-noise baseline. It is retained for provenance but has been superseded in the final report by the matched all-model fixed-25-mm test at `results/high_noise_all_models_20261128/`. Use the latter for current model comparisons.

The table is generated from the recorded decision metrics, paired results, validation-selected policies, and challenge-run configuration:

```bash
.venv/bin/python scripts/make_combined_policy_table.py \
  --models-decisions results/closed_loop_intervention_all_20261128/test_active_candidates/decision_metrics.json \
  --models-paired results/closed_loop_intervention_all_20261128/test_active_candidates/paired_results.json \
  --models-selection results/closed_loop_intervention_all_20261128/active_candidate_policies.json \
  --arma-decisions results/arma_closed_loop_20261128/test_active_candidate/decision_metrics.json \
  --arma-paired results/arma_closed_loop_20261128/test_active_candidate/paired_results.json \
  --arma-selection results/arma_closed_loop_20261128/active_candidate_policies.json \
  --challenge-decisions results/no_predictor_sigma25_20261128/decision_metrics.json \
  --challenge-configuration results/no_predictor_sigma25_20261128/configuration.json \
  --out results/policy_outcomes_summary_20261128/combined_policy_outcomes_table.tex
```
