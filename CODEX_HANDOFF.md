# Forecast-to-Act — Codex Project Handoff

## Purpose

Continue both **ManiSkill-based research experiments** and **LaTeX milestone-report writing** for *Forecast-to-Act: Time-Series-Based Risk-Aware Decision Making for Interactive Robot Tasks* (Boyang Yan and Austin Song, University of Virginia).

**First instruction to Codex:** Read `AGENTS.md` completely. Inspect the repository, the attached milestone report, and all prior scripts/results. Work on experiment verification **and manuscript improvement in parallel**. Do not assume any previous smoke test establishes actual robot results.

## Research goal

Study whether historical robot execution signals improve early failure prediction and whether better risk forecasts lead to more effective, lower-cost interventions.

- **RQ1:** Does incorporating temporal history improve failure prediction versus current-state-only observations?
- **RQ2:** How do accuracy, calibration, and warning lead time affect closed-loop task success, intervention rate, and execution cost?
- **Explicit scope restriction:** Do **not** introduce Pandora's Box or costly sequential inspection.

## Background and current project approach

The project uses a temporal observation window `X_t = [x_(t-L+1), ..., x_t]` to estimate near-future failure risk under a fixed behavior policy. The simple decision baseline is to intervene when predicted risk exceeds a validation-tuned threshold. Initial experiments focus on **one tested corrective action** so model comparisons remain interpretable.

Planned predictor comparisons:

1. **Current-state MLP:** latest observation only.
2. **Temporal-feature MLP:** current observation plus strictly historical trends, variability, and action-history summaries.
3. **Optional:** GRU/LSTM/TCN if time and data permit.

The preferred environment is **ManiSkill PushCube**. Verify actual installed task ID and APIs before running; collect trajectory-level train/validation/test splits and avoid leakage.

## What exists so far

- The uploaded original milestone PDF has Sections 1–5: Introduction, Related Work, Problem Definition, Technical Approach, and an **empty** Preliminary Results section. It also has an AI Appendix and references. Its first four sections occupy four pages, so it needs condensing.
- An earlier compact LaTeX draft may exist at `forecast_milestone/Forecast_to_Act_Condensed.tex` (and a companion PDF). It includes a **synthetic toy proof-of-concept**. Never relabel its synthetic figures as ManiSkill measurements.
- The earlier experiment kit has `experiment.py`, `README.md`, `run_real_experiment.sh`, `select_thresholds.py`, `physics_report.py`, and a LaTeX results template. Inspect and debug these rather than assuming they work against the local installed ManiSkill version.
- Past `smoke` tests exercised fabricated arrays. **Actual ManiSkill physics task success rates, AUROC, AUPRC, and closed-loop robot decisions remain unverified** until generated on the user's machine.

## Immediate experiment work

1. Detect runtime, dependency versions, ManiSkill/SAPIEN availability, and compute device.
2. Run 2–5 real PushCube physics episodes; verify action dimensions and robot/cube movement via pose logs or renders.
3. Fix and document the baseline controller; collect both successes and failures with disclosed disturbances.
4. Collect independent physics trajectories with fixed seed splits and explicit positive/negative counts.
5. Define and test the prediction target carefully: **eventual episode non-success is not automatically near-future failure within horizon `H`**.
6. Train current-state and temporal-feature MLPs. Report held-out AUROC, AUPRC, F1, Brier, calibration, sample sizes, and early warning if properly defined.
7. Validate an actual intervention in physics, tune decision thresholds on validation episodes, and run new closed-loop test episodes to obtain success, intervention counts, steps/time, and costs.
8. Generate reproducible JSON/CSV, plots, configs, logs, and tables. Explicitly mark undefined metrics if a split contains only one class.

## Ongoing milestone-report work (required)

Codex should **actively add to and polish the report while implementing the experiment**, not wait until all code is finished.

- Create or maintain a compilable LaTeX manuscript and PDF in `report/` (prefer an existing legitimate CoRL-style template if present).
- Target **three pages for the first five sections** without omitting essential technical details. Confirm course rules regarding whether citations or the AI Appendix count separately.
- Condense the Introduction and Related Work; retain accurate citations and the two research questions.
- Align Problem Definition and Technical Approach with the **implemented** labeling, observation features, controller, intervention, and evaluation. Distinguish proposed methods from completed runs.
- Prioritize an evidence-based **Preliminary Results** section. Automatically make tables and figures from verified result files; include seeds, sample sizes, experimental settings, and limitations.
- If physics results are not yet available, clearly state implementation status and what is missing. Keep toy simulation results labeled **synthetic** if retained.
- Maintain an accurate AI-use disclosure and a `report/REPORT_CHANGELOG.md` of manuscript revisions.
- Compile and check page count, citations, tables, figure placement, math, and layout; never claim a build or run that did not happen.

## Evidence standards and guardrails

- Do not invent robot physics performance, prediction scores, or experiment plots.
- Do not leak future observations, task-success flags, or privileged simulator information into predictors.
- Keep episode-level partitions; fit scalers and tune thresholds on training/validation only.
- Use comparable splits, costs, and interventions across model comparisons.
- A more accurate predictor is **not necessarily** a better closed-loop policy; report negative results honestly.
- Keep the experiment modest and feasible before adding architecture or intervention complexity.

## Deliverables requested from Codex

1. Working, reproducible ManiSkill PushCube experiment pipeline, or documented blocker.
2. Controller physics-success summary and held-out robot-prediction scores when available.
3. Verified closed-loop intervention evaluation when feasible.
4. Clean figures, CSV/JSON artifacts, and generated LaTeX tables.
5. Polished `report/` LaTeX source and PDF with an updated Preliminary Results section.
6. Brief changelog with tests executed, verified outcomes, manuscript edits, and remaining tasks.

## Suggested initial Codex prompt

> Read `AGENTS.md` and `CODEX_HANDOFF.md`. Inspect the existing ManiSkill code, the original milestone PDF, and any condensed LaTeX draft. First verify and debug a real PushCube physics rollout and controller. In parallel, establish a three-page LaTeX milestone report (Sections 1–5) based on the original manuscript, polishing the writing without inventing evidence. After successful physics runs, collect held-out trajectories, train baseline MLPs, evaluate predictions, then run a physically meaningful closed-loop intervention test. Programmatically incorporate verified results into Preliminary Results, compile the PDF, and document all methods, limitations, and AI assistance. Do not introduce Pandora's Box.
