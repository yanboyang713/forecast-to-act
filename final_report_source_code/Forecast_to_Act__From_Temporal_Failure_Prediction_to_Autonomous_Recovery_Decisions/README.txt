FORECAST-TO-ACT — OVERLEAF SOURCE

Import this ZIP into a NEW Overleaf project (or copy main.tex, references.bib,
corl_2024.sty, corlabbrvnat.bst, and the figures folder into the existing project).
Set Main document to main.tex and compiler to pdfLaTeX. The file uses the CoRL
2024 style supplied in the user's original project, not a separately downloaded
2023 style. The PDF compiles to 9 main-text pages + 1 references page + 1 appendix
page. All figures are reproducible vector graphics.

BEFORE SUBMITTING
1. Replace the two bracketed contribution prompts in main.tex with the authors'
   agreed factual contribution descriptions. They are deliberately not invented.
2. Confirm that the instructor accepts the supplied 2024 CoRL style, or provide
   the required 2023 style if the year-specific template is mandatory.
3. Verify the final goal-aware timing and recovery-benefit numbers against your
   local run artifacts, and preserve those outputs for reproducibility. They are
   reported from the run summaries supplied in the conversation, not downloaded
   raw logs. Final test per-seed JSONL was not accessible in the repository at
   review time, so no new paired confidence intervals are claimed.
4. The supplied source abstract mentioned a separate exploratory 30-seed guard
   pilot (25/30 vs 24/30). That pilot is not included in the rewritten main text
   because the exact underlying run records were not verified. The independently
   documented 100-seed guard ablation is included instead. If desired, provide
   the 30-seed pilot's configuration and result files to add it with provenance.
5. Confirm the GenAI disclosure reflects both authors' actual use.

EVIDENCE AND SCOPE
- Main branch (22f4cc721a50414bbbbe8d8304ea0137251304f9): docs/results.md,
  results/FINAL_REAL_PHYSICS_REPORT.json, results/guard_comparison_table.tex,
  results/recovery_filter_test_20261129/all_models_stall2/online_prediction_table.tex,
  report/Forecast_to_Act_Project_Milestone.tex, report/references.bib.
- feature/proactive-forecast (5703ab08ab4fdee910870fb557d241bf5ba84f67):
  experiment.py, goal_aware_recovery.py, recovery_benefit.py,
  results/temporal_trial_new/prediction_metrics.json. Goal-aware development,
  training/validation/test timing summaries and replay metrics are from the
  user-provided run outputs; no test policy configurations were altered.
- The earlier oracle-sensing pilot is contextualized, not conflated with physical
  recovery. The main branch's direct fixed-25-mm closed-loop results and the
  mixed-noise branch's single-switch matched replay results are reported separately.
- Grouped cross-validation was used for model tuning in the expanded nine-model
  study, whereas the recovery-benefit models used a fixed episode-disjoint holdout.
- Additional references on runtime failure detection were checked against publisher
  or paper records. The bibliography retains the original project references.
