"""Non-privileged goal-directed PushCube recovery action.

This controller is activated only after a policy requests recovery. It never
reads simulator ground truth: the caller supplies the same noisy cube and TCP
estimates that the normal controller receives. It performs a phased maneuver:
retract vertically, align above a behind-cube waypoint (defined relative to
the goal direction), descend, then push along the cube-to-goal direction.

It is a *candidate* recovery policy, not a demonstrated successful method.
"""
from __future__ import annotations

import numpy as np


class GoalAwareRecovery:
    """A bounded retraction/alignment followed by goal-directed pushing.

    The first three phases have step limits to avoid hanging forever when
    noisy sensing prevents satisfying the pose tolerance. After engagement,
    push remains active for the rest of the episode. Only one recovery is
    permitted per episode by the rollout harness.
    """

    PHASE_LIMITS = {"retract": 4, "align": 7, "engage": 7}
    NEXT_PHASE = {"retract": "align", "align": "engage", "engage": "push"}

    def __init__(self, behind_m=0.065, lift_m=0.085, contact_z_m=0.015,
                 target_tolerance_m=0.025, gain=10.0):
        if behind_m <= 0 or lift_m <= 0 or target_tolerance_m <= 0 or gain <= 0:
            raise ValueError("Recovery geometry and gain must be positive")
        self.behind_m = float(behind_m)
        self.lift_m = float(lift_m)
        self.contact_z_m = float(contact_z_m)
        self.target_tolerance_m = float(target_tolerance_m)
        self.gain = float(gain)
        self.phase = "retract"
        self.phase_steps = 0
        self.last_target = None

    @staticmethod
    def _direction(cube, goal):
        delta = np.asarray(goal, float)[:2] - np.asarray(cube, float)[:2]
        length = np.linalg.norm(delta)
        return delta / length if length > 1e-6 else np.array([1.0, 0.0])

    def _target(self, cube, goal, tcp):
        direction = self._direction(cube, goal)
        behind = cube.copy()
        behind[:2] -= self.behind_m * direction
        behind[2] += self.contact_z_m
        if self.phase == "retract":
            return np.array([tcp[0], tcp[1], max(tcp[2], cube[2] + self.lift_m)])
        if self.phase == "align":
            return np.array([behind[0], behind[1], cube[2] + self.lift_m])
        if self.phase == "engage":
            return behind
        # Recompute the goal direction on every step as the cube moves.
        target = goal.copy()
        target[:2] += 0.02 * direction
        target[2] = cube[2] + self.contact_z_m
        return target

    def act(self, cube, goal, tcp):
        cube = np.asarray(cube, dtype=float).reshape(3)
        goal = np.asarray(goal, dtype=float).reshape(3)
        tcp = np.asarray(tcp, dtype=float).reshape(3)
        # Advance at most one phase per step so a recovery cannot skip the
        # required retract/align/engage sequence in a single action.
        target = self._target(cube, goal, tcp)
        if self.phase in self.NEXT_PHASE:
            if (np.linalg.norm(target - tcp) <= self.target_tolerance_m
                    or self.phase_steps >= self.PHASE_LIMITS[self.phase]):
                self.phase = self.NEXT_PHASE[self.phase]
                self.phase_steps = 0
                target = self._target(cube, goal, tcp)
        self.phase_steps += 1
        self.last_target = target.copy()
        delta = np.clip((target - tcp) * self.gain, -1., 1.)
        return np.asarray([*delta, -1.0], dtype=np.float32)
