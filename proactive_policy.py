"""Shared causal trigger for proactive risk gating and offline shadow replay.

Fixed initial parameters; use development data for any changes. Both the
current-state and temporal models use this exact same guard and V1 action.
A trigger is a hypothetical action opportunity, not a demonstrated rescue.
"""
import math

MIN_DECISION_STEP = 7
MIN_REMAINING_STEPS = 20
RISK_CONFIRMATIONS = 2
STRONG_PROGRESS_M = .015


def update_risk_streak(previous, risk, threshold):
    """Consecutive scored windows above threshold (overlapping, not independent)."""
    return previous + 1 if risk is not None and math.isfinite(risk) and risk >= threshold else 0


def proactive_decision(t, max_steps, stage, push_steps, stall, progress,
                       risk_streak, near_goal_m=.08, min_progress_m=.003):
    """Return eligibility using only state available before the action.

    Approach is eligible as well as push: a failed approach may never enter
    stage 1. Strong observed progress or near-goal positive progress blocks
    the maneuver. A confirmed stall is deliberately NOT required.
    """
    if t < MIN_DECISION_STEP:
        return False, 'early_warmup'
    if max_steps - t < MIN_REMAINING_STEPS:
        return False, 'insufficient_recovery_budget'
    if stage not in (0, 1):
        return False, 'invalid_stage'
    if stage == 1 and push_steps < 1:
        return False, 'push_warmup'
    if risk_streak < RISK_CONFIRMATIONS:
        return False, 'risk_not_persistent'
    if stall is None or progress is None:
        return False, 'missing_progress'
    gain = float(stall['estimated_progress_m'])
    distance = float(stall['recent_median_distance_m'])
    if not math.isfinite(gain) or not math.isfinite(distance):
        return False, 'invalid_progress'
    if gain >= STRONG_PROGRESS_M:
        return False, 'strong_progress'
    if (distance <= near_goal_m and gain >= min_progress_m
            or progress['suppress_intervention']):
        return False, 'near_goal_and_progressing'
    return True, 'persistent_risk'
