# AGENTS.md — Forecast-to-Act

## Project mission

Develop and evaluate **Forecast-to-Act: Time-Series-Based Risk-Aware Decision Making for Interactive Robot Tasks**, a course research project. The central goal is not just to predict robot failures, but to test whether using temporal information improves **closed-loop decisions** in a real physics simulator.

Treat this file as standing guidance for coding agents working in this repository. Read the existing code, README, reports, and configuration before making changes. Do not assume the existing experiment is correct or that prior smoke tests establish physics results.

## Research questions

- **RQ1 — Temporal prediction:** Does execution history improve early failure prediction over current-state observations?
- **RQ2 — Prediction to decision:** How do predictive discrimination, calibration, and warning lead time affect task success, unnecessary interventions, and execution cost?

**Out of scope:** Do not add a Pandora's Box framework or costly-box inspection formulation. Do not expand to multiple intervention types until a single effective intervention is validated.

## Research design and equations

At step `t`, let `x_t` be the observation and `X_t = [x_(t-L+1), ..., x_t]` the preceding `L` observations. Predict near-future failure under a specified, fixed behavior policy:

`r_hat_t = P(F_(t:t+H) = 1 | X_t)`.

Define `F_(t:t+H)` operationally using simulator events and/or a documented deadline. **Do not silently equate eventual episode non-success with failure within horizon `H`.** Document censoring (e.g., episode termination before the horizon), timing, and whether labels come from the original non-intervening policy.

A simple decision baseline is `intervene if r_hat_t >= tau`, otherwise continue. Fit `tau` on validation data only. Keep intervention logic and cost assumptions identical when comparing predictors. Measure decisions in new closed-loop simulator rollouts, not by applying the intervention to stored offline labels.

## Simulator and experimental scope

- Primary environment: **ManiSkill PushCube** (verify the installed task ID, observation schema, control mode, and API against the installed ManiSkill version; do not hard-code assumptions without checking).
- Use real **SAPIEN/ManiSkill physics** for all claimed robot task success and failure measurements. `smoke` tests using fabricated arrays test code plumbing only.
- Begin with a CPU-compatible smoke rollout and inspect rendered frames or logged object/goal/robot poses to verify that the baseline controller actually moves the cube toward the goal.
- Use one reproducible controller and one clearly specified, physically meaningful intervention (e.g., replan/recover with a tested controller). Do not claim that a simulated oracle, perfect state access, or arbitrary probabilistic reset constitutes a real robot recovery maneuver.
- Collect both successful and failed trajectories by using controlled, disclosed perturbations (e.g., action noise, object pose variation, observation noise) without leaking future information to predictors.
- Record environment version, control mode, observation type, simulator step rate, random seeds, success criterion, timeout, perturbation parameters, and controller/intervention details.

## Prediction baselines

Use at minimum these models:

1. **Current-state MLP:** input only `x_t`.
2. **Temporal-feature MLP:** input `x_t` plus features computed strictly from past observations, such as trend/slope, variance, recent action outcomes, and retries (only when actually observable).
3. **Optional sequence model:** GRU, LSTM, or TCN on `X_t`, if time and data permit.

For a fair comparison, keep the training split, prediction horizon, tuning budget, and evaluation dataset aligned. Use episode-level rather than frame-level train/validation/test splits. Fit preprocessing on training episodes only. Avoid leakage from duplicated seeds, episode-level outcome fields, time-to-end proxies that reveal labels, or privileged simulation state not available to the intended predictor.

## Required measured outputs

**Physics/controller metrics** (actual ManiSkill rollouts):
- Number of episodes, task success and failure counts, success rate, mean/median episode length, and ideally confidence intervals.
- Breakdown by perturbation condition and seed, when sample size permits.

**Prediction metrics** (held-out physics trajectories):
- AUROC, AUPRC, F1 (threshold selected using validation), Brier score, and a calibration measure (such as ECE) with explicit binning.
- Class prevalence and number of positive/negative samples and episodes; report lead time with a precise definition.
- If only one class is observed, stop or mark classification metrics **undefined**; do not invent scores or rely on misleading library fallback numbers.

**Decision metrics** (fresh closed-loop physics rollouts):
- Task success rate, intervention frequency (per episode), execution steps/time, cumulative cost under explicitly stated cost weights, and baseline comparisons.
- At minimum compare no intervention and prediction-triggered policies using the current-state and temporal-feature models; an always-intervene control is useful if feasible.
- Use common episode seeds/initial conditions where supported and clearly distinguish shared random seeds from exactly identical disturbances under divergent policies.

**Ablations if feasible:** window length `L`, horizon `H`, feature groups (trend/variance/history), risk threshold `tau`, and calibration. Prioritize meaningful completed experiments over breadth.

## Execution workflow for Codex

1. **Inspect** the repository and read existing `README.md`, `experiment.py`, scripts, configs, and milestone LaTeX/PDF before modifying anything.
2. **Audit dependencies** and note Python, ManiSkill, SAPIEN, Gymnasium, PyTorch/scikit-learn versions; favor a clean virtual environment. Do not claim successful installation or execution unless observed.
3. **Run a small real rollout** (e.g., 2–5 seeded episodes). Check environment creation, reset/step API, action shape and bounds, termination/truncation handling, and achieved cube motion.
4. **Fix the baseline controller** before bulk data collection. If its success rate is near 0% or 100%, diagnose and adjust legitimate difficulty/perturbations; never alter labels to force class balance.
5. **Collect distinct seeded splits** of physics trajectories and document counts, provenance, and outcome distributions.
6. **Train** the current-state and temporal-feature models with reproducible configurations. Validate input features for leakage and evaluate held-out trajectories.
7. **Validate the intervention** with real physics and quantify its behavior before asserting it is beneficial.
8. **Run closed-loop policy comparisons** on separately seeded evaluation episodes, using thresholds tuned only on validation data.
9. **Generate outputs** (JSON/CSV metrics, figures, logs, configs, and a concise LaTeX results table) from measured data; include sample sizes and provenance.
10. **Summarize results and limitations** succinctly. Explain failures, fixes, and what remains unverified.

## Reproducibility and artifact expectations

Prefer a documented one-command workflow once the simulator works. Keep raw episode-level data and model outputs separate from derived plots and reports. Write deterministic seeds and configuration snapshots to each run directory. Avoid overwriting prior results; distinguish validation, test, and closed-loop results. Record hardware and whether CPU/GPU physics was used. Use relative paths where practical.

Suggested outputs (adapt to the existing repository layout rather than restructuring without need):

- `results/<run_id>/config.json`
- `results/<run_id>/physics_summary.json`
- `results/<run_id>/prediction_metrics.json`
- `results/<run_id>/decision_metrics.json`
- `results/<run_id>/figures/`
- `results/<run_id>/preliminary_results.tex`

## Scientific integrity and reporting

- **Never fabricate physics success rates, prediction scores, trajectories, or figures.** Clearly label synthetic demonstrations as **synthetic**, and do not put them in a table labeled ManiSkill results.
- Keep empirical claims tied to an actual executable command, run log, measured file, and experiment configuration. No fabricated confidence intervals or unexplained missing metrics.
- Distinguish **planned**, **implemented but not executed**, **smoke-tested**, and **measured on real physics** stages.
- Investigate unexpected outcomes rather than assuming temporal models must outperform current-state baselines. Better AUROC does not imply better policy success.
- If dependencies, hardware, or time prevent physics execution, report the blocker and provide reproducible commands; do not substitute synthetic data.
- The course milestone targets roughly **three pages for Sections 1–5**, with compact related work and enough space for genuine preliminary results. Keep generative-AI disclosures accurate and consistent with course rules.

## Initial Codex priority

**Produce measured ManiSkill PushCube task success rates and held-out failure-prediction scores.** First prove the physics rollout and controller work; then collect data, train baselines, and report actual numbers. If physics cannot run, provide the exact diagnosis and command needed to reproduce or resolve it.

## Report authoring and ongoing polish (required)

Codex is responsible for **continuously updating the research report alongside the code and experiments**, not merely producing experiment outputs. Treat manuscript maintenance as a first-class project deliverable.

### Report sources and canonical format

- The user-provided `Forecast_to_Act__Project_milestone_ (1)(1).pdf` is the original milestone reference. Its Sections 1–5 are Introduction, Related Work, Problem Definition, Technical Approach, and Preliminary Results, followed by an AI Appendix and references. In the uploaded version, Sections 1–4 span four pages and Preliminary Results is empty.
- The separate `forecast_milestone/Forecast_to_Act_Condensed.tex`, if present in the workspace, is a **working condensed LaTeX draft**, not proof of robot experiments. It includes illustrative synthetic results. Compare it with the user-provided report and preserve the intended project scope; do not silently treat either draft as the final authoritative manuscript.
- Prefer a compilable **LaTeX source** in `report/` with a corresponding generated PDF. If a valid CoRL-style template already exists, keep it. If no source exists, create one using the source PDF as reference and state what has been reconstructed; do not pretend to have recovered unavailable original LaTeX.
- Maintain a concise **three-page target for Sections 1–5** in the course's requested layout, subject to the instructor's exact counting rules. References and generative-AI appendix should be handled per course instructions rather than automatically counted or excluded. Do not achieve the limit by removing essential methods, settings, or honest limitations. Check the compiled PDF page count and layout.

### What Codex should improve

1. **Introduction:** State the motivating problem and two RQs plainly, without repetitive motivation.
2. **Related Work:** Keep the four cited lines of work accurately characterized. Verify bibliographic details before changing references. Distinguish the contribution from existing research without unsupported novelty claims.
3. **Problem Definition:** Align the failure-label definition and policy notation with the actual experiment. Distinguish next-`H`-step failure under a fixed non-intervening policy from eventual episode non-success, and explain truncation/censoring. Use only actions/interventions implemented in code when describing completed work.
4. **Technical Approach:** Precisely describe ManiSkill task/version, controller, disturbances, observable features, temporal windows, episode split, models, tuning, held-out metrics, real corrective action, and closed-loop evaluation. Move unnecessary detail to an appendix if appropriate.
5. **Preliminary Results:** This is a priority. Add genuine physics-success, prediction, and decision tables/figures **only after** producing traceable real ManiSkill result files. Give denominators, seeds, uncertainty estimates where valid, and limitations. If physics is not yet working, provide a truthful status table or experimental setup and label any existing synthetic feasibility numbers as synthetic; never make up or quietly relabel results.
6. **AI Appendix:** Clearly disclose generative-AI assistance with literature discovery, explanations, code, debugging, and report polishing when actually used. Preserve compliance with instructor's requirements, and never falsely claim that an AI tool ran the simulator if it did not.

### Report update workflow

- At the start of a Codex session, inspect the manuscript, source PDF, codebase, existing outputs, and course instructions. Create a short task plan that covers **both** simulator work **and** report improvement.
- Keep code/results/report consistent: when code changes definitions, intervention, experimental setup, or metrics, update the corresponding Methods text and tables; when new verified results arrive, update Preliminary Results, abstract-like summary if any, and conclusions or limitations.
- Generate LaTeX tables and plots programmatically from measured result JSON/CSV; avoid manually copying unstable or unchecked numbers. Use stable figure paths and labels. Do not compare figures from incompatible runs without stating differences.
- Compile the paper and check warnings, references, equation labels, figure readability, overflow, and page limits. If LaTeX compilation is unavailable, say so and provide the exact compilation command; do not claim the PDF was built.
- Write clear, concise academic English suitable for a robotics conference course milestone. Keep all authorship and citations intact; do not overclaim causal identification or generalization from one task.
- Preserve a changelog in `report/REPORT_CHANGELOG.md` describing text edits, new evidence, changed metrics, and open issues. Keep copies of the source data supporting every empirical table/figure.
- Provide in each progress summary: (a) code/experiment changes, (b) measured vs. still unverified findings, (c) report sections edited, (d) compilation/page count, and (e) next research tasks.

### Acceptance criteria for the next milestone

- A runnable, documented command produces **actual ManiSkill PushCube** controller success and failure counts, or a precise blocker with logs.
- Both predictor baselines are evaluated on held-out physics trajectories **if there are sufficient positive and negative labels**.
- Closed-loop results are reported only after a real intervention has been implemented and validated.
- `report/` contains the polished LaTeX source and compiled PDF if tooling permits, with a scientifically accurate Preliminary Results section and a checked page limit.
- No Pandora's Box content and no synthetic scores presented as real-physics evidence.
