#!/usr/bin/env python3
"""Supplementary experiments for yanboyang713/forecast-to-act.

Uses the models and feature extraction in experiment.py without changing
historical run artifacts. Needs numpy, scikit-learn, joblib; ManiSkill is
required only by the `evaluate` and `test` commands.

Run `python forecast_extensions.py --help` for commands.
"""
from __future__ import annotations
import argparse
import json
import math
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, f1_score)

import experiment as core
from goal_aware_recovery import GoalAwareRecovery
from goal_aware_recovery_v2 import GoalAwareRecoveryV2
from goal_aware_recovery_v21 import GoalAwareRecoveryV21
from goal_aware_recovery_v3 import GoalAwareRecoveryV3
from proactive_policy import proactive_decision, update_risk_streak

MODES = ('current', 'temporal', 'temporal_rich', 'temporal_large',
         'logistic_current', 'logistic_temporal',
         'random_forest_temporal', 'random_forest_rich', 'arma')
SCORING_END = 29  # Upstream model training uses steps 5..29 inclusive.
FAIL_COST = 10.0
INTERVENTION_COST = 0.5
STEP_COST = 0.01

# Progress guard is an experimental ablation, not a validated safety mechanism.
# Hyperparameters must be chosen on validation seeds, not on diagnostic seed 930007.
DECISION_RULES = ('risk_only', 'progress_guard', 'stage_stall_guard', 'stall_only', 'proactive_risk_guard')
DEFAULT_NEAR_GOAL_M = 0.08
DEFAULT_MIN_PROGRESS_M = 0.003
# Conservative starting values, for prospective validation (not tuned to seed 930007).
DEFAULT_STALL_EPSILON_M = 0.005
DEFAULT_MIN_PUSH_STEPS = 3
DEFAULT_STALL_CONFIRMATIONS = 3
DEFAULT_RETRY_IMPROVEMENT_M = 0.015


def progress_diagnostic(history, near_goal_m=DEFAULT_NEAR_GOAL_M,
                        min_progress_m=DEFAULT_MIN_PROGRESS_M,
                        window=core.WINDOW):
    """Estimate near-goal progress from *noisy*, policy-available observations.

    Core observation feature 5 is the planar cube-to-goal distance, measured
    using the controller's noisy cube position. Compare the mean distance in
    the first and last halves of a six-step observation window to reduce noise.
    A block requires BOTH proximity and an estimated decrease in distance.
    This only suppresses an intervention; it never directly commands motion.
    """
    if near_goal_m <= 0 or min_progress_m < 0:
        raise ValueError('near_goal_m must be positive and min_progress_m nonnegative')
    if len(history) < window or window < 4:
        return None
    w = np.asarray(list(history)[-window:], dtype=float)
    if w.ndim != 2 or w.shape[1] <= 5:
        raise ValueError('Expected noisy feature vectors with cube-to-goal distance at index 5')
    distances = w[:, 5]
    split = window // 2
    earlier = float(np.mean(distances[:split]))
    recent = float(np.mean(distances[-split:]))
    progress = earlier - recent  # positive means estimated movement toward goal
    near = recent <= near_goal_m
    advancing = progress >= min_progress_m
    return {'earlier_distance_m': earlier, 'recent_distance_m': recent,
            'estimated_progress_m': progress, 'near_goal': bool(near),
            'progressing': bool(advancing),
            'suppress_intervention': bool(near and advancing)}


def stall_diagnostic(history, stall_epsilon_m=DEFAULT_STALL_EPSILON_M,
                     window=core.WINDOW):
    """Noise-robust, causal distance trend used by the stage/stall guard.

    Use median distance over the earlier and later halves of a six-step window
    (feature 5 is noisy planar cube-to-goal distance). We also require multiple
    consecutive *overlapping* window confirmations in one_rollout, rather than
    interpreting any individual noisy distance sample as reliable evidence.
    This is an exploratory heuristic and not a calibrated statistical detector.
    """
    if stall_epsilon_m < 0:
        raise ValueError('stall_epsilon_m must be nonnegative')
    if window < 4:
        raise ValueError('stall window must have at least four observations')
    if len(history) < window:
        return None
    w = np.asarray(list(history)[-window:], dtype=float)
    if w.ndim != 2 or w.shape[1] <= 5:
        raise ValueError('Expected noisy feature vectors with distance at index 5')
    distances = w[:, 5]
    half = window // 2
    early_med = float(np.median(distances[:half]))
    late_med = float(np.median(distances[-half:]))
    progress_m = early_med - late_med
    return {'early_median_distance_m': early_med,
            'recent_median_distance_m': late_med,
            'estimated_progress_m': progress_m,
            'stalled_this_window': bool(progress_m <= stall_epsilon_m)}


def stage_stall_decision(stage, push_steps, stalled_windows,
                         min_push_steps, required_stall_windows,
                         previous_reapproach_distance, best_distance_after_reapproach,
                         retry_improvement_m):
    """Return whether a high-risk re-approach is allowed, and a reason.

    Policy-available inputs only: controller stage and observation-derived
    distance diagnostics. This rule is evaluated *after* the risk threshold.
    """
    if stage != 1:
        return False, 'not_pushing'
    if push_steps < min_push_steps:
        return False, 'push_warmup'
    if stalled_windows < required_stall_windows:
        return False, 'progress_or_unconfirmed_stall'
    if previous_reapproach_distance is not None:
        gain = previous_reapproach_distance - best_distance_after_reapproach
        if gain < retry_improvement_m:
            return False, 'unproductive_prior_recovery'
    return True, 'confirmed_stall'


def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_records(path):
    return np.load(path, allow_pickle=True)['records'].tolist()


def load_models(path, requested=None):
    path = Path(path)
    models = {}
    if requested is None:
        # Older saved model sets remain usable after new model families are added.
        requested = [mode for mode in MODES if (path / f'{mode}.joblib').exists()]
        if not requested:
            raise FileNotFoundError(f'No recognized trained models found in {path}')
    for mode in requested:
        f = path / f'{mode}.joblib'
        if not f.exists():
            raise FileNotFoundError(f'Missing trained model: {f}')
        models[mode] = joblib.load(f)
    return models


def positive_prob(model, feature):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError('Expected positive class 1 for non-success')
    return float(model.predict_proba(np.asarray(feature)[None, :])[0, classes.index(1)])


def sigmoid(x):
    return float(1 / (1 + np.exp(-np.clip(x, -50, 50))))


def logit(p):
    p = float(np.clip(p, 1e-7, 1 - 1e-7))
    return math.log(p / (1 - p))


def calibrate_risk(p, calibrator):
    if calibrator is None:
        return float(p)
    return float(calibrator.predict_proba([[logit(p)]])[0, 1])


def transformed_risk(raw, calibrator=None, variant='raw', noise_rng=None):
    """Logit perturbations have interpretable, reproducible effect sizes.

    These are *stress tests*, not assumed empirical sensor-noise models.
    """
    p = calibrate_risk(raw, calibrator) if variant.startswith('calibrated') else raw
    if variant in ('raw', 'calibrated'):
        return float(p)
    if variant == 'bias_up':
        return sigmoid(logit(p) + 0.75)
    if variant == 'bias_down':
        return sigmoid(logit(p) - 0.75)
    if variant == 'noise':
        if noise_rng is None:
            raise ValueError('noise variant requires per-episode RNG')
        return sigmoid(logit(p) + float(noise_rng.normal(0, 0.75)))
    raise ValueError(f'Unknown risk variant: {variant}')


def safe_scores(y, p, cutoff=0.5):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if len(y) == 0:
        return {'n': 0, 'positive': 0, 'auroc': None, 'auprc': None,
                'brier': None, 'f1': None, 'ece_10': None}
    out = {'n': int(len(y)), 'positive': int(y.sum()),
           'auroc': float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
           'auprc': float(average_precision_score(y, p)) if len(set(y)) == 2 else None,
           'brier': float(brier_score_loss(y, p)),
           'f1': float(f1_score(y, p >= cutoff, zero_division=0)),
           'ece_10': float(core.calibration_error(y, p, bins=10))}
    return out


def score_at_step(rec, models, step, window=core.WINDOW):
    obs = rec['observations']
    # Episode must still be running at the selected decision time. Report
    # eligibility counts, since later steps introduce survival selection.
    if obs is None or len(obs) <= step or step < window - 1:
        return None
    history = obs[step - window + 1:step + 1]
    return {mode: positive_prob(model, core.input_for_model(history, mode, window))
            for mode, model in models.items()}


def paired_bootstrap_difference(y, p1, p2, metric='auroc', n_boot=1000, seed=2026):
    """Paired resampling of independent *episodes* at the same time point.

    `p1` and `p2` must be predictions for exactly the same episode ordering.
    """
    y = np.asarray(y, dtype=int)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    if not (len(y) == len(p1) == len(p2)):
        raise ValueError('Paired arrays have different lengths')
    scores = []
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        if metric in ('auroc', 'auprc') and len(np.unique(y[ix])) != 2:
            continue
        a = safe_scores(y[ix], p1[ix])[metric]
        b = safe_scores(y[ix], p2[ix])[metric]
        if a is not None and b is not None:
            scores.append(b - a)
    return {'metric': metric, 'difference': 'candidate_minus_reference',
            'lower_95': float(np.quantile(scores, .025)) if scores else None,
            'upper_95': float(np.quantile(scores, .975)) if scores else None,
            'valid_resamples': len(scores)}


def analyze_prediction(records, models, anchors, reference='current',
                       threshold=.5, n_boot=1000):
    if reference not in models:
        raise ValueError('Reference model was not loaded')
    result = {'label': 'eventual episode non-success, not H-step failure',
              'warnings': ['Later anchor-time samples exclude episodes that already ended',
                           'Sparse per-noise groups can lack both outcome classes'],
              'anchors': {}, 'false_alert_diagnostic': {}}
    for step in anchors:
        entries = []
        for rec in records:
            risks = score_at_step(rec, models, step)
            if risks is not None:
                entries.append((rec, risks))
        y = np.array([int(not rec['success']) for rec, _ in entries], dtype=int)
        recs_by_seed = [int(rec['seed']) for rec, _ in entries]
        scores = {m: np.array([risk[m] for _, risk in entries], float)
                  for m in models}
        anchor = {'step': int(step), 'eligible_episodes': len(entries),
                  'excluded_early_terminated': len(records) - len(entries),
                  'eligible_seeds': recs_by_seed,
                  'models': {m: safe_scores(y, p, threshold) for m, p in scores.items()},
                  'by_noise_mm': {}, 'paired_vs_reference': {}}
        for noise in sorted({float(rec['noise']) for rec, _ in entries}):
            subset = np.array([i for i, (rec, _) in enumerate(entries)
                               if abs(float(rec['noise']) - noise) < 1e-9], dtype=int)
            anchor['by_noise_mm'][str(round(noise * 1000, 3))] = {
                m: safe_scores(y[subset], p[subset], threshold)
                for m, p in scores.items()}
        for mode, p in scores.items():
            if mode != reference and len(y):
                anchor['paired_vs_reference'][mode] = {
                    metric: paired_bootstrap_difference(y, scores[reference], p,
                                                        metric, n_boot=n_boot)
                    for metric in ['auroc', 'auprc', 'brier']}
        result['anchors'][str(step)] = anchor

    # Early-warning analysis records alert coverage and false alerts at a
    # common fixed threshold, NOT as evidence of future-event lead time.
    always_alert = {'failed_alerted': 0, 'success_alerted': 0}
    by_model = {m: {'failed_alerted': 0, 'success_alerted': 0,
                     'failed_eligible': 0, 'success_eligible': 0,
                     'first_alert_steps': []} for m in models}
    for rec in records:
        max_step = min(len(rec['observations']) - 1, SCORING_END)
        if max_step < core.WINDOW - 1:
            continue
        outcome = 'success' if rec['success'] else 'failed'
        always_alert['success_alerted' if rec['success'] else 'failed_alerted'] += 1
        for mode, model in models.items():
            d = by_model[mode]
            d[f'{outcome}_eligible'] += 1
            first = None
            for step in range(core.WINDOW-1, max_step+1):
                f = core.input_for_model(rec['observations'][:step+1], mode)
                if positive_prob(model, f) >= threshold:
                    first = step
                    break
            if first is not None:
                d[f'{outcome}_alerted'] += 1
                d['first_alert_steps'].append(first)
    result['false_alert_diagnostic'] = {
        'threshold': threshold, 'always_alert_baseline': always_alert,
        'models': by_model,
        'note': 'First alert is not a physical-failure lead time; report coverage and false-alert burden.'}
    return result


def fit_calibrators(models, records, window=core.WINDOW):
    """Fit sigmoid calibration using independent validation trajectories.

    Each episode contributes equal *total* weight across its eligible windows.
    Never fit calibration on prediction test or closed-loop evaluation seeds.
    """
    out = {}
    for mode, model in models.items():
        xx, yy, weights = [], [], []
        for rec in records:
            if len(rec['observations']) < window:
                continue
            stop = min(len(rec['observations']), SCORING_END + 1)
            ps = [positive_prob(model, core.input_for_model(
                rec['observations'][:step + 1], mode, window))
                  for step in range(window - 1, stop)]
            n = len(ps)
            xx.extend([[logit(p)] for p in ps])
            yy.extend([int(not rec['success'])] * n)
            weights.extend([1.0 / n] * n)
        if len(set(yy)) < 2:
            raise ValueError('Calibration validation set needs both outcome classes')
        calibrator = LogisticRegression(max_iter=500)
        calibrator.fit(np.asarray(xx), np.asarray(yy), sample_weight=np.asarray(weights))
        out[mode] = calibrator
    return out


def load_calibrators(path, modes):
    if path is None:
        return {m: None for m in modes}
    return {m: joblib.load(Path(path) / f'{m}_calibration.joblib') for m in modes}


def one_rollout(env, seed, models, mode=None, threshold=.5,
                intervention='reapproach', variant='raw', calibrators=None,
                cooldown_steps=8, window=core.WINDOW, log_shadow=True,
                decision_rule='risk_only', near_goal_m=DEFAULT_NEAR_GOAL_M,
                min_progress_m=DEFAULT_MIN_PROGRESS_M, trace=False,
                stall_epsilon_m=DEFAULT_STALL_EPSILON_M,
                min_push_steps=DEFAULT_MIN_PUSH_STEPS,
                stall_confirmations=DEFAULT_STALL_CONFIRMATIONS,
                retry_improvement_m=DEFAULT_RETRY_IMPROVEMENT_M,
                forced_step=None):
    """Run actual simulator trajectory using upstream controller and pose features.

    reapproach: reset controller's geometric approach stage, so it physically
    moves behind the cube before attempting the push again using *noisy* state.
    oracle: original privileged eight-step noiseless state substitution.
    oracle_reapproach: reset approach and use exact cube/TCP poses during
    recovery. This is a privileged diagnostic, not a deployable policy.

    No interventions are triggered after step 29 because the predictors were
    trained/evaluated exclusively on windows ending at steps 5..29.

    progress_guard suppresses a would-be risk intervention only when smoothed
    *noisy-observation* distance is near the goal and improving. True simulator
    poses are logged for diagnostics only, never consulted by the guard.

    stage_stall_guard suppresses re-approach unless the robot is already in
    pushing stage 1, has remained there for several steps, and multiple recent
    noisy windows indicate stalled/regressing cube progress. A new re-approach
    is withheld if the previous one has not produced sufficient observed
    improvement. The estimator cannot access ground-truth poses.
    """
    if decision_rule not in DECISION_RULES:
        raise ValueError(f'Unknown decision rule: {decision_rule}')
    if near_goal_m <= 0 or min_progress_m < 0:
        raise ValueError('near_goal_m must be positive and min_progress_m nonnegative')
    if stall_epsilon_m < 0 or min_push_steps < 1 or stall_confirmations < 1 or retry_improvement_m < 0:
        raise ValueError('Invalid stage/stall guard hyperparameters')
    if decision_rule in ('stage_stall_guard', 'stall_only') and intervention not in ('reapproach', 'goal_aware', 'goal_aware_v2', 'goal_aware_v21', 'goal_aware_v3'):
        raise ValueError('Stall-gated decisions require reapproach or goal_aware intervention')
    if decision_rule == 'proactive_risk_guard' and intervention != 'goal_aware':
        raise ValueError('Proactive comparison freezes the V1 goal_aware recovery action')
    if forced_step is not None:
        if mode is not None or intervention != 'goal_aware' or decision_rule != 'risk_only':
            raise ValueError('Forced timing requires mode=None, V1 recovery, and risk_only')
        if not isinstance(forced_step, int) or not window - 1 <= forced_step <= min(SCORING_END, core.MAX_STEPS - 1):
            raise ValueError('Forced step must be in the predictor scoring window')
    noise = core.sample_noise(seed)
    sensing_rng = np.random.default_rng(seed + 9173)
    corruption_rng = np.random.default_rng(seed + 177131)
    obs, _ = env.reset(seed=int(seed))
    controller = core.PushController()
    recovery_controller = None  # Goal-aware recovery takes control until episode end.
    hist = deque(maxlen=window)
    recent_poses = deque(maxlen=recovery_windows[recovery_estimator])
    active = 0
    recovery_steps_remaining = 0
    recovery_push_steps_remaining = 0
    n_interventions = 0
    decisions = []
    trajectory = []  # Only populated for requested diagnostic seeds.
    suppressed_alerts = 0
    guard_reasons = {}
    push_stage_steps = 0
    stalled_windows = 0
    risk_streak = 0
    last_reapproach_distance = None
    best_distance_since_reapproach = None
    success = False
    steps = 0
    for t in range(core.MAX_STEPS):
        cube, goal, tcp = core.poses(obs)
        measurement_error = sensing_rng.normal(0, noise, (2, 3))
        noisy_cube, noisy_tcp = cube + measurement_error[0], tcp + measurement_error[1]
        recent_poses.append((noisy_cube.copy(), noisy_tcp.copy()))
        hist.append(core.features(noisy_cube, goal, noisy_tcp))
        stage_before = int(controller.stage)
        active_before = int(active)
        progress = progress_diagnostic(hist, near_goal_m, min_progress_m, window)
        stall = stall_diagnostic(hist, stall_epsilon_m, window)
        push_stage_steps = push_stage_steps + 1 if stage_before == 1 else 0
        if (stage_before == 1 and push_stage_steps >= min_push_steps
                and stall is not None and stall['stalled_this_window']):
            stalled_windows += 1
        else:
            stalled_windows = 0
        # Track the best *filtered noisy* distance attained after the previous
        # reset; do not peek at ground truth or use future observations.
        if last_reapproach_distance is not None and stall is not None:
            recent = stall['recent_median_distance_m']
            if best_distance_since_reapproach is None:
                best_distance_since_reapproach = recent
            else:
                best_distance_since_reapproach = min(best_distance_since_reapproach, recent)
        can_score = t >= window - 1 and t <= SCORING_END
        eligible = can_score and active == 0 and recovery_controller is None
        scores = {}
        if can_score and (log_shadow or mode is not None):
            targets = models if log_shadow else {mode: models[mode]}
            for other, model in targets.items():
                f = core.input_for_model(hist, other, window)
                scores[other] = positive_prob(model, f)
        raw_risk = scores.get(mode) if mode is not None else None
        risk = None
        if raw_risk is not None and eligible:
            cal = None if calibrators is None else calibrators.get(mode)
            risk = transformed_risk(raw_risk, cal, variant, corruption_rng)
        risk_trigger = bool(mode is not None and eligible and risk is not None
                            and risk >= threshold)
        if decision_rule == 'proactive_risk_guard':
            risk_streak = update_risk_streak(risk_streak, risk, threshold)
        guard_block = False
        guard_reason = None
        if decision_rule == 'stall_only' and mode is not None and eligible:
            allowed, guard_reason = stage_stall_decision(
                stage_before, push_stage_steps, stalled_windows,
                min_push_steps, stall_confirmations, last_reapproach_distance,
                best_distance_since_reapproach, retry_improvement_m)
            # Record the risk score but do NOT gate this ablation on its threshold.
            action_trigger = bool(allowed)
        else:
            action_trigger = risk_trigger
        if risk_trigger and decision_rule == 'progress_guard' and progress is not None:
            guard_block = bool(progress['suppress_intervention'])
            guard_reason = 'near_goal_and_progressing' if guard_block else 'allowed'
        elif risk_trigger and decision_rule == 'stage_stall_guard':
            allowed, guard_reason = stage_stall_decision(
                stage_before, push_stage_steps, stalled_windows,
                min_push_steps, stall_confirmations, last_reapproach_distance,
                best_distance_since_reapproach, retry_improvement_m)
            guard_block = not allowed
        elif risk_trigger and decision_rule == 'proactive_risk_guard':
            allowed, guard_reason = proactive_decision(
                t, core.MAX_STEPS, stage_before, push_stage_steps, stall, progress,
                risk_streak, near_goal_m, min_progress_m)
            guard_block = not allowed
        if guard_block:
            suppressed_alerts += 1
            guard_reasons[guard_reason] = guard_reasons.get(guard_reason, 0) + 1
        if decision_rule != 'stall_only':
            action_trigger = risk_trigger and not guard_block
        if forced_step is not None and t == forced_step:
            # Experimental intervention: no model, threshold, or guard selection.
            action_trigger = True
            guard_reason = 'forced_timing_experiment'
        # Capture diagnostic state that justified the decision *before* any
        # re-approach resets the per-stage counters.
        push_steps_for_decision = push_stage_steps
        stalled_windows_for_decision = stalled_windows
        action = 'continue'
        if action_trigger:
            n_interventions += 1
            active = cooldown_steps
            if intervention == 'reapproach':
                # Re-approach uses noisy state via the unchanged controller.
                # A reset is NOT guaranteed to rescue the episode.
                if decision_rule == 'stage_stall_guard':
                    last_reapproach_distance = stall['recent_median_distance_m']
                    best_distance_since_reapproach = last_reapproach_distance
                    push_stage_steps = 0
                    stalled_windows = 0
                controller.stage = 0
                if recovery_until_push:
                    recovery_steps_remaining = 25
                action = 'reapproach'
            elif intervention == 'goal_aware':
                # V1 is retained unchanged for experimental comparisons.
                recovery_controller = GoalAwareRecovery()
                action = 'goal_aware_recovery'
            elif intervention == 'goal_aware_v2':
                recovery_controller = GoalAwareRecoveryV2()
                action = 'goal_aware_recovery_v2'
            elif intervention == 'goal_aware_v21':
                recovery_controller = GoalAwareRecoveryV21()
                action = 'goal_aware_recovery_v21'
            elif intervention == 'goal_aware_v3':
                # Trigger-relative budget; no changes to older controllers.
                recovery_controller = GoalAwareRecoveryV3(
                    steps_available=core.MAX_STEPS - t)
                action = 'goal_aware_recovery_v3'
            elif intervention == 'oracle_reapproach':
                # Diagnostic upper bound: use ground-truth pose inputs while
                # the same controller re-approaches and pushes again.
                controller.stage = 0
                action = 'oracle_reapproach'
            elif intervention == 'oracle':
                action = 'oracle_state_correction'
            else:
                raise ValueError(intervention)
        stage_after_decision = int(controller.stage)
        if can_score:
            decisions.append({'seed': int(seed), 't': int(t), 'noise_mm': noise*1000,
                              'policy_model': mode, 'threshold': threshold if mode else None,
                              'risk_variant': variant, 'recovery': intervention,
                              'decision_rule': decision_rule,
                              'eligible': bool(eligible), 'raw_risk': raw_risk,
                              'decision_risk': risk, 'shadow_raw_risks': scores,
                              'progress': progress, 'stall': stall,
                              'push_stage_steps': push_steps_for_decision,
                              'stalled_windows': stalled_windows_for_decision,
                              'guard_reason': guard_reason,
                              'last_reapproach_distance_m': last_reapproach_distance,
                              'best_distance_since_reapproach_m': best_distance_since_reapproach,
                              'risk_trigger': risk_trigger, 'action_trigger': action_trigger,
                              'proactive_risk_streak': risk_streak if decision_rule == 'proactive_risk_guard' else None,
                              'guard_blocked': guard_block,
                              'stage_before_decision': stage_before,
                              'counterfactual_votes_at_0_5': {
                                  k: ('intervene' if v >= .5 else 'continue')
                                  for k, v in scores.items()},
                              'action': action, 'stage_after_decision': stage_after_decision})
        # Crucial: reapproach uses noisy positions; oracle only in reference arm.
        use_cube, use_tcp = (cube, tcp) if intervention == 'oracle' and active > 0 else (noisy_cube, noisy_tcp)
        recovery_phase_before = recovery_controller.phase if recovery_controller else None
        if recovery_controller is not None:
            # Uses NOISY observations even though simulator truth is logged for debugging.
            cmd = recovery_controller.act(noisy_cube, goal, noisy_tcp).reshape(1, -1)
        else:
            cmd = controller.act(use_cube, goal, use_tcp).reshape(1, -1)
        recovery_phase_after = recovery_controller.phase if recovery_controller else None
        recovery_transition = (getattr(recovery_controller, 'last_transition', None)
                               if recovery_controller is not None else None)
        recovery_retries = (getattr(recovery_controller, 'retry_count', 0)
                            if recovery_controller is not None else 0)
        recovery_abort_reason = (getattr(recovery_controller, 'abort_reason', None)
                                 if recovery_controller is not None else None)
        recovery_target_error = (getattr(recovery_controller, 'last_target_error_m', None)
                                 if recovery_controller is not None else None)
        recovery_clearance = (getattr(recovery_controller, 'last_clearance_estimate_m', None)
                              if recovery_controller is not None else None)
        recovery_budget = (getattr(recovery_controller, 'steps_available', None)
                           if recovery_controller is not None else None)
        recovery_step_count = (getattr(recovery_controller, 'total_steps', None)
                               if recovery_controller is not None else None)
        frozen_behind = (getattr(recovery_controller, 'frozen_behind_xyz_m', None)
                          if recovery_controller is not None else None)
        recovery_target = (getattr(recovery_controller, 'last_target', None)
                           if recovery_controller is not None else None)
        stage_after_action = int(controller.stage)
        obs, _, terminated, truncated, info = env.step(cmd)
        if recovery_steps_remaining > 0:
            if stage_after_action == 1:
                recovery_steps_remaining = 0
                recovery_push_steps_remaining = recovery_push_steps
            else:
                recovery_steps_remaining -= 1
        elif recovery_push_steps_remaining > 0:
            recovery_push_steps_remaining -= 1
        steps = t + 1
        success = core.scalar(info.get('success', False))
        if trace:
            # Raw simulator poses are privileged DEBUG-ONLY observations.
            # Neither risk prediction nor progress guarding uses these poses.
            next_cube, next_goal, next_tcp = core.poses(obs)
            before_dist = float(np.linalg.norm((cube - goal)[:2]))
            after_dist = float(np.linalg.norm((next_cube - next_goal)[:2]))
            trajectory.append({
                'seed': int(seed), 't': int(t), 'noise_mm': noise*1000,
                'policy_model': mode, 'threshold': threshold if mode else None,
                'decision_rule': decision_rule, 'intervention': intervention,
                'estimated_cube_xyz_m': noisy_cube.tolist(),
                'estimated_tcp_xyz_m': noisy_tcp.tolist(),
                'true_cube_xyz_m': cube.tolist(),
                'true_tcp_xyz_m': tcp.tolist(),
                'goal_xyz_m': goal.tolist(),
                'true_cube_goal_distance_m_before': before_dist,
                'true_cube_goal_distance_m_after': after_dist,
                'true_progress_m_this_step': before_dist - after_dist,
                'progress_diagnostic_noisy': progress,
                'stall_diagnostic_noisy': stall,
                'push_stage_steps': push_steps_for_decision,
                'stalled_windows': stalled_windows_for_decision,
                'last_reapproach_distance_m': last_reapproach_distance,
                'best_distance_since_reapproach_m': best_distance_since_reapproach,
                'risk_trigger': risk_trigger, 'action_trigger': action_trigger,
                'guard_blocked': guard_block,
                'recovery_phase_before': recovery_phase_before,
                'recovery_phase_after': recovery_phase_after,
                'recovery_transition': recovery_transition,
                'recovery_retries': recovery_retries,
                'recovery_abort_reason': recovery_abort_reason,
                'recovery_target_error_m_estimated': recovery_target_error,
                'recovery_clearance_estimate_m': recovery_clearance,
                'recovery_budget_steps': recovery_budget,
                'recovery_steps_elapsed': recovery_step_count,
                'recovery_frozen_behind_xyz_m': (frozen_behind.tolist()
                                                 if frozen_behind is not None else None),
                'recovery_target_xyz_m': (recovery_target.tolist()
                                          if recovery_target is not None else None),
                'guard_reason': guard_reason,
                'raw_risk': raw_risk, 'decision_risk': risk,
                'eligible': bool(eligible), 'action': action,
                'controller_stage_before': stage_before,
                'controller_stage_after_decision': stage_after_decision,
                'controller_stage_after_command': stage_after_action,
                'cooldown_before': active_before,
                'cooldown_after_trigger': int(active),
                'control_command': np.asarray(cmd[0], dtype=float).tolist(),
                'success_after_step': bool(success),
                'terminated_after_step': bool(core.scalar(terminated)),
                'truncated_after_step': bool(core.scalar(truncated)),
            })
        if active:
            active -= 1
        if success or core.scalar(terminated) or core.scalar(truncated):
            break
    cost = FAIL_COST * int(not success) + INTERVENTION_COST*n_interventions + STEP_COST*steps
    return {'seed': int(seed), 'noise_mm': noise*1000, 'success': bool(success),
            'steps': int(steps), 'interventions': int(n_interventions),
            'suppressed_alerts': int(suppressed_alerts),
            'guard_reasons': guard_reasons,
            'cost': float(cost), 'decisions': decisions, 'trajectory': trajectory}


def evaluate_rollouts(models, episodes, seed_base, thresholds, intervention='reapproach',
                      variant='raw', calibrators=None, only_selected=None, env=None,
                      decision_rule='risk_only', near_goal_m=DEFAULT_NEAR_GOAL_M,
                      min_progress_m=DEFAULT_MIN_PROGRESS_M,
                      trace_seeds=None, trace_all=False,
                      stall_epsilon_m=DEFAULT_STALL_EPSILON_M,
                      min_push_steps=DEFAULT_MIN_PUSH_STEPS,
                      stall_confirmations=DEFAULT_STALL_CONFIRMATIONS,
                      retry_improvement_m=DEFAULT_RETRY_IMPROVEMENT_M,
                      recovery_estimator='raw',
                      fixed_noise_mm=None):
    """Use same seeds/noise assignment for every policy; no claims of state-wise
    counterfactual effect once policies diverge in physical state.
    """
    if decision_rule not in DECISION_RULES:
        raise ValueError(f'Unknown decision rule: {decision_rule}')
    trace_seeds = set(trace_seeds or [])
    # A reused ManiSkill environment can carry contact/solver state through
    # reset(seed=...), changing outcomes even when the controller takes the
    # same actions. The default path creates a NEW environment per rollout.
    # An explicitly supplied env is for unit tests / deliberate diagnostics.
    env_lifecycle = 'fresh_per_rollout' if env is None else 'externally_supplied'
    policies = [('no_intervention', None, None)]
    if only_selected is None:
        for mode in models:
            for threshold in thresholds:
                policies.append((f'{mode}_tau_{threshold:g}', mode, float(threshold)))
    else:
        for mode, threshold in only_selected.items():
            if threshold is not None:
                policies.append((f'{mode}_tau_{float(threshold):g}', mode, float(threshold)))
    summaries = {}
    all_records = []
    all_decisions = []
    for name, mode, threshold in policies:
        recs = []
        for idx in range(episodes):
            seed = seed_base + idx
            rollout_env = core.env_factory() if env is None else env
            try:
                row = one_rollout(rollout_env, seed, models, mode,
                                  threshold if threshold is not None else .5,
                                  intervention=intervention, variant=variant,
                                  calibrators=calibrators,
                                  decision_rule=decision_rule, near_goal_m=near_goal_m,
                                  min_progress_m=min_progress_m,
                                  stall_epsilon_m=stall_epsilon_m,
                                  min_push_steps=min_push_steps,
                                  stall_confirmations=stall_confirmations,
                                  retry_improvement_m=retry_improvement_m,
                                  recovery_estimator=recovery_estimator,
                                  fixed_noise_mm=fixed_noise_mm,
                                  trace=(trace_all or seed in trace_seeds))
            finally:
                # Never close an environment injected by a caller.
                if env is None:
                    rollout_env.close()
            recs.append({k:v for k,v in row.items() if k != 'decisions'})
            for dec in row['decisions']:
                dec['policy'] = name
                all_decisions.append(dec)
        all_records.extend([dict(policy=name, **r) for r in recs])
        summaries[name] = {
                'env_lifecycle': env_lifecycle, 'episodes': len(recs), 'successes': sum(x['success'] for x in recs),
                'success_rate': float(np.mean([x['success'] for x in recs])),
                'mean_interventions': float(np.mean([x['interventions'] for x in recs])),
                'mean_suppressed_alerts': float(np.mean([x['suppressed_alerts'] for x in recs])),
                'guard_reason_counts': {
                    reason: sum(r['guard_reasons'].get(reason, 0) for r in recs)
                    for reason in sorted({reason for r in recs for reason in r['guard_reasons']})},
                'mean_steps': float(np.mean([x['steps'] for x in recs])),
                'illustrative_cost': float(np.mean([x['cost'] for x in recs])),
                'failure_cost': FAIL_COST, 'intervention_cost': INTERVENTION_COST,
                'step_cost': STEP_COST, 'recovery': intervention, 'risk_variant': variant,
                'decision_rule': decision_rule, 'near_goal_m': near_goal_m,
                'min_progress_m': min_progress_m, 'stall_epsilon_m': stall_epsilon_m,
                'min_push_steps': min_push_steps, 'stall_confirmations': stall_confirmations,
                'retry_improvement_m': retry_improvement_m,
                'recovery_estimator': recovery_estimator}
        summaries[name]['fixed_observation_noise_mm'] = fixed_noise_mm
        print(name, summaries[name], flush=True)
    return summaries, all_records, all_decisions


def selection_from_validation(metrics, modes, objective='cost'):
    """Policies chosen on validation rollouts only, with no-intervention allowed."""
    if objective not in ('cost', 'success'):
        raise ValueError(f'Unknown selection objective: {objective}')
    baseline = metrics['no_intervention']
    result = {}
    for mode in modes:
        candidates = [('no_intervention', baseline)]
        candidates.extend((key,val) for key,val in metrics.items()
                          if key.startswith(f'{mode}_tau_'))
        if objective == 'success':
            best_key, best = min(candidates, key=lambda x:
                                 (-x[1]['success_rate'], x[1]['illustrative_cost'],
                                  x[1]['mean_interventions']))
        else:
            best_key, best = min(candidates, key=lambda x:
                                 (x[1]['illustrative_cost'], -x[1]['success_rate']))
        active = [(key, val) for key, val in candidates if key != 'no_intervention']
        active_key, active_best = min(active, key=lambda x:
                                      (-x[1]['success_rate'], x[1]['illustrative_cost'],
                                       x[1]['mean_interventions']))
        result[mode] = {'policy': best_key,
                        'threshold': None if best_key == 'no_intervention'
                        else float(best_key.split('_tau_')[-1]),
                        'validation_success_rate': best['success_rate'],
                        'validation_cost': best['illustrative_cost'],
                        'selection_objective': objective,
                        'best_active_policy': active_key,
                        'best_active_threshold': float(active_key.split('_tau_')[-1]),
                        'validation_active_success_rate': active_best['success_rate'],
                        'validation_active_cost': active_best['illustrative_cost'],
                        'validation_active_interventions': active_best['mean_interventions']}
    return result


def paired_rollout_analysis(records, reference='no_intervention'):
    """Episode-level paired outcomes and same-state shadow decision disagreements.

    Different policy trajectories diverge after intervention; comparisons of
    final cost by common seed are paired scenarios, not action causal effects.
    """
    by_policy = {}
    for r in records:
        by_policy.setdefault(r['policy'], {})[r['seed']] = r
    baseline = by_policy[reference]
    out = {}
    for name, cases in by_policy.items():
        if name == reference: continue
        shared = sorted(set(baseline) & set(cases))
        differences = np.array([cases[s]['cost'] - baseline[s]['cost'] for s in shared])
        helped = sum(not baseline[s]['success'] and cases[s]['success'] for s in shared)
        harmed = sum(baseline[s]['success'] and not cases[s]['success'] for s in shared)
        success_diff = np.array([int(cases[s]['success']) - int(baseline[s]['success'])
                                 for s in shared], dtype=float)
        rng = np.random.default_rng(2026)
        boot_cost, boot_success = [], []
        for _ in range(1000):
            if not shared: break
            ix = rng.integers(0, len(shared), len(shared))
            boot_cost.append(float(np.mean(differences[ix])))
            boot_success.append(float(np.mean(success_diff[ix])))
        out[name] = {'matched_seeds':len(shared), 'rescued':helped, 'harmed':harmed,
                     'mean_cost_difference_vs_none':float(np.mean(differences)) if len(shared) else None,
                     'mean_success_rate_difference_vs_none':float(np.mean(success_diff)) if len(shared) else None,
                     'paired_95_ci_cost_difference':
                         [float(np.quantile(boot_cost, .025)), float(np.quantile(boot_cost, .975))]
                         if boot_cost else None,
                     'paired_95_ci_success_rate_difference':
                         [float(np.quantile(boot_success, .025)), float(np.quantile(boot_success, .975))]
                         if boot_success else None,
                     'n_policy_wins_on_cost':int(np.sum(differences < -1e-9)),
                     'n_policy_loses_on_cost':int(np.sum(differences > 1e-9))}
    return out


def disagreement_analysis(decisions):
    """Compare all model scores on IDENTICAL no-intervention trajectory states."""
    ds = [d for d in decisions if d['policy']=='no_intervention' and d['eligible']]
    counts = {}
    by_seed = {}
    for d in ds:
        votes = d['counterfactual_votes_at_0_5']
        if not votes: continue
        values = set(votes.values())
        disagree = len(values) > 1
        by_seed.setdefault(d['seed'], []).append(disagree)
        for mode, action in votes.items():
            counts.setdefault(mode, {'intervene_votes': 0, 'observations': 0})
            counts[mode]['observations'] += 1
            counts[mode]['intervene_votes'] += int(action == 'intervene')
    n = len([d for d in ds if d['counterfactual_votes_at_0_5']])
    return {'shared_states': n, 'threshold':0.5,
            'different_action_rate': (sum(sum(v) for v in by_seed.values())/n if n else None),
            'episodes_with_disagreement':sum(any(v) for v in by_seed.values()),
            'eligible_episodes':len(by_seed), 'by_model':counts,
            'note':'Shadow actions are predictions on the same states, not executed outcomes.'}


def save_rollouts(out, summaries, records, decisions):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / 'decision_metrics.json', summaries)
    dump_json(out / 'paired_results.json', paired_rollout_analysis(records))
    dump_json(out / 'shadow_decision_disagreements.json', disagreement_analysis(decisions))
    # Do not duplicate high-volume trajectory traces in episode_results.jsonl.
    with (out / 'episode_results.jsonl').open('w') as f:
        for rec in records:
            f.write(json.dumps({k:v for k,v in rec.items() if k != 'trajectory'}) + '\n')
    with (out / 'decision_log.jsonl').open('w') as f:
        for dec in decisions: f.write(json.dumps(dec) + '\n')
    with (out / 'trajectory_log.jsonl').open('w') as f:
        for rec in records:
            for step in rec.get('trajectory', []):
                f.write(json.dumps(dict(policy=rec['policy'], **step)) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    pr = subs.add_parser('prediction', help='Equal-time prediction metrics and paired bootstrap intervals')
    pr.add_argument('--models', required=True)
    pr.add_argument('--dataset', required=True)
    pr.add_argument('--out', required=True)
    pr.add_argument('--anchors', type=int, nargs='+', default=[5,10,15])
    pr.add_argument('--n-boot', type=int, default=1000)
    ca = subs.add_parser('calibrate', help='Fit sigmoid recalibrators on predictor validation episodes')
    ca.add_argument('--models', required=True)
    ca.add_argument('--validation', required=True)
    ca.add_argument('--out', required=True)
    ev = subs.add_parser('evaluate', help='Evaluate all models using fresh ManiSkill rollouts')
    ev.add_argument('--models', required=True)
    ev.add_argument('--out', required=True)
    ev.add_argument('--seed-base', type=int, required=True)
    ev.add_argument('--episodes', type=int, required=True)
    ev.add_argument('--thresholds', type=float, nargs='+', default=[.2,.35,.5,.65])
    ev.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    ev.add_argument('--intervention', choices=['oracle','reapproach','oracle_reapproach','goal_aware','goal_aware_v2','goal_aware_v21','goal_aware_v3'], default='reapproach')
    ev.add_argument('--variant', choices=['raw','calibrated','bias_up','bias_down','noise'], default='raw')
    ev.add_argument('--calibrators')
    ev.add_argument('--decision-rule', choices=DECISION_RULES, default='risk_only')
    ev.add_argument('--near-goal-m', type=float, default=DEFAULT_NEAR_GOAL_M)
    ev.add_argument('--min-progress-m', type=float, default=DEFAULT_MIN_PROGRESS_M)
    ev.add_argument('--stall-epsilon-m', type=float, default=DEFAULT_STALL_EPSILON_M)
    ev.add_argument('--min-push-steps', type=int, default=DEFAULT_MIN_PUSH_STEPS)
    ev.add_argument('--stall-confirmations', type=int, default=DEFAULT_STALL_CONFIRMATIONS)
    ev.add_argument('--retry-improvement-m', type=float, default=DEFAULT_RETRY_IMPROVEMENT_M)
    ev.add_argument('--recovery-estimator',
                    choices=['raw', 'mean3', 'mean5', 'mean3_until_push', 'mean5_until_push',
                             'mean3_until_push_plus5', 'mean3_until_push_plus10'],
                    default='raw',
                    help='Past-noisy-pose mean used during recovery; until_push lasts until the controller reaches push stage')
    ev.add_argument('--noise-mm', type=float,
                    help='Use a fixed episode observation-noise standard deviation (mm) instead of the seed-sampled mix')
    ev.add_argument('--trace-seeds', type=int, nargs='*', default=[])
    ev.add_argument('--trace-all', action='store_true')
    bl = subs.add_parser('baseline', help='Run a no-predictor, no-intervention simulator cohort')
    bl.add_argument('--out', required=True)
    bl.add_argument('--seed-base', type=int, required=True)
    bl.add_argument('--episodes', type=int, required=True)
    bl.add_argument('--noise-mm', type=float, required=True,
                    help='Fixed episode observation-noise standard deviation (mm)')
    bl.add_argument('--trace-seeds', type=int, nargs='*', default=[])
    bl.add_argument('--trace-all', action='store_true')
    sh = subs.add_parser('shadow', help='Score all models online during no-intervention closed-loop rollouts')
    sh.add_argument('--models', required=True)
    sh.add_argument('--out', required=True)
    sh.add_argument('--seed-base', type=int, required=True)
    sh.add_argument('--episodes', type=int, required=True)
    sh.add_argument('--modes', nargs='+', choices=MODES)
    sh.add_argument('--intervention', choices=['oracle','reapproach','oracle_reapproach'], default='reapproach')
    se = subs.add_parser('select', help='Select best policy per model on ONLY the validation output')
    se.add_argument('--validation-metrics', required=True)
    se.add_argument('--out', required=True)
    se.add_argument('--objective', choices=['cost', 'success'], default='cost',
                    help='Validation selection objective; ties use cost and intervention count.')
    te = subs.add_parser('test', help='Run locked, validation-selected policies on fresh seeds')
    te.add_argument('--models', required=True)
    te.add_argument('--selection', required=True)
    te.add_argument('--out', required=True)
    te.add_argument('--seed-base', type=int, required=True)
    te.add_argument('--episodes', type=int, required=True)
    te.add_argument('--noise-mm', type=float,
                    help='Must match the validation-selected observation-noise condition')
    te.add_argument('--calibrators')
    te.add_argument('--trace-seeds', type=int, nargs='*', default=[])
    te.add_argument('--trace-all', action='store_true')
    args = parser.parse_args()
    if args.command == 'prediction':
        models = load_models(args.models)
        d = analyze_prediction(load_records(args.dataset), models, args.anchors, n_boot=args.n_boot)
        dump_json(args.out, d)
    elif args.command == 'calibrate':
        models = load_models(args.models)
        calibrators = fit_calibrators(models, load_records(args.validation))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        for mode, model in calibrators.items():
            joblib.dump(model, Path(args.out)/f'{mode}_calibration.joblib')
        dump_json(Path(args.out)/'README_calibration.json', {
            'trained_on': args.validation,
            'method':'sigmoid logistic on model log-odds, inverse-window-count episode weights',
            'warning':'Only a few failed validation episodes; calibration estimates are uncertain.'})
    elif args.command == 'evaluate':
        models = load_models(args.models, args.modes)
        calibrators = load_calibrators(args.calibrators, models)
        if args.variant == 'calibrated' and not args.calibrators:
            parser.error('--variant calibrated requires --calibrators')
        summaries, records, decisions = evaluate_rollouts(
            models, args.episodes, args.seed_base, args.thresholds,
            intervention=args.intervention, variant=args.variant,
            calibrators=calibrators, decision_rule=args.decision_rule,
            near_goal_m=args.near_goal_m, min_progress_m=args.min_progress_m,
            stall_epsilon_m=args.stall_epsilon_m, min_push_steps=args.min_push_steps,
            stall_confirmations=args.stall_confirmations,
            retry_improvement_m=args.retry_improvement_m,
            recovery_estimator=args.recovery_estimator,
            fixed_noise_mm=args.noise_mm,
            trace_seeds=args.trace_seeds, trace_all=args.trace_all)
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'configuration.json', {
            'models':args.models, 'seed_base':args.seed_base, 'episodes':args.episodes,
            'env_lifecycle':'fresh_per_rollout',
            'intervention':args.intervention, 'risk_variant':args.variant,
            'decision_rule':args.decision_rule, 'near_goal_m':args.near_goal_m,
            'min_progress_m':args.min_progress_m,
            'stall_epsilon_m':args.stall_epsilon_m,
            'min_push_steps':args.min_push_steps,
            'stall_confirmations':args.stall_confirmations,
            'retry_improvement_m':args.retry_improvement_m,
            'recovery_estimator':args.recovery_estimator,
            'fixed_observation_noise_mm':args.noise_mm,
            'trace_seeds':args.trace_seeds, 'trace_all':args.trace_all,
            'calibrators':args.calibrators, 'thresholds':args.thresholds,
            'note':'For validation selection, run `select` on these saved metrics.'})
    elif args.command == 'baseline':
        if args.noise_mm < 0:
            parser.error('--noise-mm must be nonnegative')
        summaries, records, decisions = evaluate_rollouts(
            {}, args.episodes, args.seed_base, [], only_selected={},
            fixed_noise_mm=args.noise_mm, trace_seeds=args.trace_seeds,
            trace_all=args.trace_all)
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'configuration.json', {
            'policy':'no predictor; no intervention',
            'models':[], 'seed_base':args.seed_base, 'episodes':args.episodes,
            'env_lifecycle':'fresh_per_rollout',
            'fixed_observation_noise_mm':args.noise_mm,
            'controller':'geometric approach-and-push, unchanged',
            'note':'Each episode uses an independent fresh ManiSkill environment and the stated fixed observation-noise condition.'})
    elif args.command == 'shadow':
        models = load_models(args.models, args.modes)
        summaries, records, decisions = evaluate_rollouts(
            models, args.episodes, args.seed_base, [], intervention=args.intervention,
            variant='raw', only_selected={mode: None for mode in models})
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'configuration.json', {
            'models':args.models, 'modes':list(models), 'seed_base':args.seed_base,
            'episodes':args.episodes, 'env_lifecycle':'fresh_per_rollout',
            'intervention':args.intervention, 'risk_variant':'raw',
            'policy':'no_intervention',
            'note':'All risk scores are online shadow predictions emitted during real closed-loop simulator episodes.'})
    elif args.command == 'select':
        metrics = json.loads(Path(args.validation_metrics).read_text())
        available_modes = [m for m in MODES if any(k.startswith(m + '_tau_') for k in metrics)]
        if not available_modes:
            raise ValueError('No model threshold candidates found in validation results')
        if any(v.get('env_lifecycle') != 'fresh_per_rollout'
               for v in metrics.values()):
            raise ValueError(
                'Validation metrics do not certify fresh_per_rollout environments. '
                'The shared-environment runs are not reproducible; rerun validation '
                'with this updated evaluation harness before selecting policies.')
        chosen = selection_from_validation(metrics, available_modes, args.objective)
        configs = {(x['recovery'], x['risk_variant'],
                    x.get('decision_rule', 'risk_only'),
                    x.get('near_goal_m', DEFAULT_NEAR_GOAL_M),
                    x.get('min_progress_m', DEFAULT_MIN_PROGRESS_M),
                    x.get('stall_epsilon_m', DEFAULT_STALL_EPSILON_M),
                    x.get('min_push_steps', DEFAULT_MIN_PUSH_STEPS),
                    x.get('stall_confirmations', DEFAULT_STALL_CONFIRMATIONS),
                    x.get('retry_improvement_m', DEFAULT_RETRY_IMPROVEMENT_M),
                    x.get('recovery_estimator', 'raw'),
                    x.get('fixed_observation_noise_mm'))
                   for x in metrics.values()}
        if len(configs) != 1:
            raise ValueError('Expected identical intervention/variant/decision rule and guard parameters')
        (intervention, variant, rule, near_goal_m, min_progress_m, stall_epsilon_m,
         min_push_steps, stall_confirmations, retry_improvement_m,
         recovery_estimator, fixed_noise_mm) = next(iter(configs))
        dump_json(args.out, {'selected':chosen,'models':available_modes,
                             'env_lifecycle':'fresh_per_rollout',
                             'intervention':intervention,'variant':variant,
                             'decision_rule':rule, 'near_goal_m':near_goal_m,
                             'min_progress_m':min_progress_m,
                             'stall_epsilon_m':stall_epsilon_m,
                             'min_push_steps':min_push_steps,
                             'stall_confirmations':stall_confirmations,
                             'retry_improvement_m':retry_improvement_m,
                             'recovery_estimator':recovery_estimator,
                             'fixed_observation_noise_mm':fixed_noise_mm,
                             'validation_metrics':args.validation_metrics,
                             'selection_objective':args.objective,
                             'selection':f'validation {args.objective}; no intervention is eligible'})
    elif args.command == 'test':
        selection = json.loads(Path(args.selection).read_text())
        if selection.get('env_lifecycle') != 'fresh_per_rollout':
            raise ValueError('Selection file predates fresh-per-rollout validation; rerun validation and selection.')
        models = load_models(args.models, selection['models'])
        calibrators = load_calibrators(args.calibrators, models)
        if selection['variant'] == 'calibrated' and not args.calibrators:
            parser.error('Selected calibrated policy requires --calibrators')
        selected_noise = selection.get('fixed_observation_noise_mm')
        if args.noise_mm is not None and args.noise_mm != selected_noise:
            raise ValueError('Test noise must match the fixed observation-noise level selected on validation')
        fixed_noise_mm = args.noise_mm if args.noise_mm is not None else selected_noise
        # All selected thresholds are fixed by the validation-selection file.
        chosen = {m:v['threshold'] for m,v in selection['selected'].items()}
        summaries, records, decisions = evaluate_rollouts(
            models, args.episodes, args.seed_base, [], intervention=selection['intervention'],
            variant=selection['variant'],calibrators=calibrators, only_selected=chosen,
            decision_rule=selection.get('decision_rule', 'risk_only'),
            near_goal_m=selection.get('near_goal_m', DEFAULT_NEAR_GOAL_M),
            min_progress_m=selection.get('min_progress_m', DEFAULT_MIN_PROGRESS_M),
            stall_epsilon_m=selection.get('stall_epsilon_m', DEFAULT_STALL_EPSILON_M),
            min_push_steps=selection.get('min_push_steps', DEFAULT_MIN_PUSH_STEPS),
            stall_confirmations=selection.get('stall_confirmations', DEFAULT_STALL_CONFIRMATIONS),
            retry_improvement_m=selection.get('retry_improvement_m', DEFAULT_RETRY_IMPROVEMENT_M),
            recovery_estimator=selection.get('recovery_estimator', 'raw'),
            fixed_noise_mm=fixed_noise_mm,
            trace_seeds=args.trace_seeds, trace_all=args.trace_all)
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'locked_test_configuration.json', {
            'selection':args.selection,'seed_base':args.seed_base,'episodes':args.episodes,
            'env_lifecycle':'fresh_per_rollout',
            'decision_rule':selection.get('decision_rule', 'risk_only'),
            'near_goal_m':selection.get('near_goal_m', DEFAULT_NEAR_GOAL_M),
            'min_progress_m':selection.get('min_progress_m', DEFAULT_MIN_PROGRESS_M),
            'stall_epsilon_m':selection.get('stall_epsilon_m', DEFAULT_STALL_EPSILON_M),
            'min_push_steps':selection.get('min_push_steps', DEFAULT_MIN_PUSH_STEPS),
            'stall_confirmations':selection.get('stall_confirmations', DEFAULT_STALL_CONFIRMATIONS),
            'retry_improvement_m':selection.get('retry_improvement_m', DEFAULT_RETRY_IMPROVEMENT_M),
            'recovery_estimator':selection.get('recovery_estimator', 'raw'),
            'fixed_observation_noise_mm':fixed_noise_mm,
            'trace_seeds':args.trace_seeds, 'trace_all':args.trace_all,
            'note':'Do not re-tune thresholds on held-out test metrics.'})

if __name__ == '__main__':
    main()
