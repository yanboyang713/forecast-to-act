# Report changelog

## 2026-11-03 — Verified simulation milestone

- Replaced proposal-only descriptions with the executed ManiSkill `PushCube-v1` setup, implemented current-state and temporal feature vectors, actual split seeds, evaluation metrics, and caveats.
- Preserved the two research questions and corrected the target description: this pilot labels eventual episode failure, not a fixed future horizon.
- Added baseline task outcomes, prediction scores, episode-bootstrap and Wilson intervals, timeout-warning measures, closed-loop oracle-sensing comparisons, and explicit illustrative-cost caveats.
- Synchronized the Markdown milestone with the CoRL-style LaTeX paper, bibliography, generated tables, and plots.
- Added an AI usage disclosure and clarified that results are simulated physics, not hardware experiments.

### Reproduction and validation

- Runtime: Arch Linux, Python 3.12.10, ManiSkill 3.0.1, SAPIEN 3.0.3, CPU PhysX. On this host, rendering required the downloaded Arch `vulkan-swrast`/lavapipe ICD under `/tmp/lavapipe`; the report JSON records runtime details.
- Experiment artifacts: `results/FINAL_REAL_PHYSICS_REPORT.json`, `results/models/prediction_metrics.json`, `results/models/config.json`, `results/results_tables.tex`, and per-split `.npz` files.
- Figures regenerated with `MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python plot_results.py`.
- Re-ran a fresh two-episode controller/API validation with ManiSkill/SAPIEN CPU physics and the lavapipe ICD: 2/2 successes. These validation episodes are kept separate from the fixed research splits and reported metrics.
- LaTeX compiled with `latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/Forecast_to_Act_Project_Milestone.tex`; the complete PDF is five pages, with Sections 1–5 ending on page 3 and figures/disclosure/references afterward. Extracted text and page images were inspected.
- Verified Python syntax and experiment shell syntax; no synthetic smoke output is included in the report.

### Limitations and next steps

- Only five of 60 held-out prediction episodes failed, so episode-bootstrap intervals are wide.
- The prediction target is eventual task failure by timeout, with warning lead measured to the timeout; a prospective fixed-horizon target needs a new labeling protocol and new evaluation.
- Inputs are simulator state poses with injected noise; the intervention uses exact simulator poses. Neither vision nor a real recovery maneuver is evaluated.
- The validation-selected decision was no intervention for both predictors. Threshold-only test improvements are exploratory and should not be interpreted as evidence of general benefit.
- Expand independent trajectory counts and failure diversity, calibrate a deployable observation source and intervention cost, and evaluate a genuine recovery action before making deployment claims.
