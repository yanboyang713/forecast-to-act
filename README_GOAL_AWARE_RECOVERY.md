# Goal-aware recovery: experimental branch

This change introduces a **candidate recovery controller**, not a measured improvement. It preserves the existing baseline controller, `reapproach`, `oracle`, `oracle_reapproach`, prediction models, and held-out results.

## Motivation

The previous `reapproach` merely resets `PushController.stage = 0`, which repeats a largely +X push that may already have failed. `GoalAwareRecovery` instead chooses a new behind-cube waypoint along the observed cube-to-goal direction and performs **retract → align → engage → goal-directed push**.

The controller uses only **noisy** cube and TCP estimates. The phases have pose tolerances and step caps; after engagement it continues pushing toward the goal. A single goal-aware recovery may be activated per episode. It never substitutes ground-truth simulator poses.

## Evaluation options

- `--intervention goal_aware` selects the new controller. Existing `reapproach` behavior remains unchanged.
- `--decision-rule stage_stall_guard` requires **both** a high predicted failure risk and a confirmed stall.
- `--decision-rule stall_only` triggers on confirmed stall alone. Predicted risk is logged but not used. Specify one placeholder `--thresholds 0.8` for this ablation.
- The standard no-intervention reference is automatically included, with a **fresh ManiSkill environment per rollout**.

When traces are enabled, `trajectory_log.jsonl` includes `recovery_phase_before`, `recovery_phase_after`, and `recovery_target_xyz_m`.

## First check: Rivanna GPU session

```bash
python -m py_compile forecast_extensions.py goal_aware_recovery.py
python -m unittest discover -s tests -v

python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/pilot \
  --episodes 3 --seed-base 940000 \
  --modes temporal --thresholds 0.8 \
  --intervention goal_aware \
  --decision-rule stage_stall_guard --trace-all
```

Examine `decision_metrics.json`, `paired_results.json`, `decision_log.jsonl`, and `trajectory_log.jsonl`. The pilot is only a compatibility check; it cannot establish a success improvement.

## Prospective comparison on NEW development seeds

```bash
python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/val_risk_plus_stall \
  --episodes 40 --seed-base 940100 \
  --modes temporal --thresholds 0.2 0.5 0.8 \
  --intervention goal_aware --decision-rule stage_stall_guard

python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware/val_stall_only \
  --episodes 40 --seed-base 940100 \
  --modes temporal --thresholds 0.8 \
  --intervention goal_aware --decision-rule stall_only
```

Compare with original `reapproach` and the no-intervention baseline **on the same seeds**. Use validation for choosing parameters and a *new* held-out cohort for final evaluation. Do not tune against the previously inspected 900000–900099 held-out cohort.

## Limitations

- This branch was checked with local mock-simulator and geometry tests, **not a live ManiSkill physics run**.
- Geometric waypoint heights, phase timeouts, and contact geometry are experimental and may not generalize.
- Existing 50-step time limit and sensing noise remain in effect.
- `stall_only` is a critical ablation: if it matches the risk-plus-stall policy, learned forecasting may not provide additional decision value.
- Per-seed differences are useful diagnostics but do not establish causal effects of individual recovery actions without controlled state-restoration experiments.

## V2: verified recovery (experimental, Nov 28)

V1 (`--intervention goal_aware`) is unchanged. V2 is **separately
selectable** with `--intervention goal_aware_v2`; no existing results have
been overwritten.

V1 uses fixed phase timeouts that permit entering `engage` or `push` even
if the gripper has not reached the waypoint. In the 940116 and 940133
*development diagnostic* rollouts, the TCP was still approximately 7–8 cm
from its target at the end of alignment. V2 addresses this mechanism:

- Exponentially smooths only the available **noisy** cube and TCP estimates.
- Requires two successive pose confirmations for retract, align, and engage.
- Retracts vertically before any lateral realignment.
- Uses a short, goal-directed push lookahead instead of aiming at the far goal.
- On alignment/engagement timeouts, retries from retract **at most once**;
  it never advances to push because a phase timed out.
- Detects prolonged lack of pushing progress from filtered cube-to-goal
  distance and allows one bounded realignment.
- On repeated failure or unsafe retract timeout, enters `aborted`
  and outputs a zero-position command. This is a conservative failure
  mode, not evidence of successful recovery.

Trace rows include `recovery_transition` (phase, transition reason),
`recovery_retries`, `recovery_abort_reason`,
`recovery_target_error_m_estimated`, and existing phase/target fields.
The recorded ground-truth simulator poses remain **diagnostics only**.

### V2 smoke test (fresh development seed)

```bash
git pull
python -m py_compile goal_aware_recovery_v2.py forecast_extensions.py
python -m unittest discover -s tests -v
python forecast_extensions.py evaluate \
  --models results/temporal_trial_new \
  --out results/goal_aware_v2/pilot_950000 \
  --episodes 5 --seed-base 950000 \
  --modes temporal --thresholds 0.5 \
  --intervention goal_aware_v2 \
  --decision-rule stage_stall_guard --trace-all
```

For targeted **debugging only**, compare V1 and V2 on the previously
inspected seeds 900018, 940116, and 940133; these cannot establish
independent generalization. A prospective validation cohort must use
**new** seeds, followed by an untouched test cohort.

**Important:** No live ManiSkill physics run or success improvement is
claimed for V2. The new geometry constants and retry conditions are
design hypotheses and should be changed only using development data.

## V2.1: sensor-noise-aware clearance (experimental)

V2.1 is **opt-in**: `--intervention goal_aware_v21`. V1 and V2
remain unchanged. This revision addresses two diagnostic findings:
on seed 900018, observed clearance jitter prevented confirming a
physically adequate retract; on 940116, an abnormally high first
noisy measurement likely permitted lateral alignment before actual
clearance, and the cube was displaced away from its goal.

Design changes relative to V2:

- Use a rolling median over three noisy cube/TCP samples and a
  median of three observed relative heights to avoid trusting an
  isolated initial spike.
- Extend retraction verification from 6 to 11 control steps; still
  abort if safe clearance cannot be established.
- In align, suppress lateral control while clearance remains
  unconfirmed.
- If estimated cube-to-goal distance increases by at least 8 cm during
  alignment, stop lateral alignment and perform a bounded retract retry.
- Record `recovery_clearance_estimate_m` in optional per-step traces.
  The controller receives only noisy observations, not privileged poses.

These are **untuned engineering hypotheses**. No physics improvement has
been established. The three previously studied seeds are for debugging
only, never new held-out performance claims.

### Unit and diagnostic run

```bash
git pull origin feature/goal-aware-recovery
python -m py_compile goal_aware_recovery_v21.py forecast_extensions.py
python -m unittest discover -s tests -v

for seed in 900018 940116 940133; do
  python forecast_extensions.py evaluate \
    --models results/temporal_trial_new \
    --out results/goal_aware_v21/debug_$seed \
    --episodes 1 --seed-base $seed \
    --modes temporal --thresholds 0.5 \
    --intervention goal_aware_v21 \
    --decision-rule stage_stall_guard --trace-all
done
```

Inspect `decision_metrics.json` and `trajectory_log.jsonl` in each
output. Check abort reasons and phase transitions before drawing
conclusions about success. If diagnostics work, use a newly chosen
development seed cohort and then an untouched test cohort.

## V3: Stable-target, budget-aware recovery (experimental)

V3 is opt-in (`--intervention goal_aware_v3`); V1, V2 and V2.1 are
unchanged. Unlike V2.1, V3 uses *one* recovery attempt with no full
retract/align restart. Retract has a 9-step limit, align a 10-step limit,
and engage an 8-step limit. The goal is to leave time to actually push
under the existing 50-step episode cap.

The controller uses rolling 3-sample medians for noisy cube and TCP
observations and observed relative height. It requires two consecutive
clearance/waypoint confirmations; after retract, it freezes the
goal-relative behind-cube X/Y alignment target instead of chasing each
noisy object measurement. It stops lateral alignment if clearance is
lost and aborts on sustained large apparent cube displacement. Push
uses a short, continuously updated goal-directed lookahead, without
restarting the entire setup on noisy progress reports.

For every intervention, the harness passes the remaining episode
steps to V3. The controller reserves at least six *potential* steps
for push; if setup cannot complete before that budget, it aborts
rather than bypassing safety checks. A timeout can therefore still
produce a failed episode; this is a design hypothesis, not a
demonstrated improvement in success rate or safety.

V3 trace fields include `recovery_budget_steps`,
`recovery_steps_elapsed`, `recovery_frozen_behind_xyz_m`,
`recovery_clearance_estimate_m`, and existing phase-transition and
abort fields. No ground-truth simulator state is used in the policy.

### V3 smoke tests and diagnostic episodes

```bash
git pull origin feature/goal-aware-recovery
python -m py_compile goal_aware_recovery_v3.py forecast_extensions.py
python -m unittest discover -s tests -v

for seed in 900018 940116 940133; do
  python forecast_extensions.py evaluate \
    --models results/temporal_trial_new \
    --out results/goal_aware_v3/debug_$seed \
    --episodes 1 --seed-base $seed \
    --modes temporal --thresholds 0.5 \
    --intervention goal_aware_v3 \
    --decision-rule stage_stall_guard --trace-all
done
```

The three seeds have already been inspected and are **development-only**.
Evaluate the selected implementation on fresh seeds before making any
generalization claim; compare V1/V2/V2.1/V3 with identical triggering
and seeds. The proposed controller has not yet been tested in live
ManiSkill physics.
