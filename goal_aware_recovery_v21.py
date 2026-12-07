"""V2.1 exploratory recovery: robust clearance and displacement-aware alignment.

Extends V2 without altering existing V1/V2 experiments. Uses only noisy
position observations. Median-of-three prevents an isolated initial noisy
height estimate from immediately authorizing lateral motion.
"""
from collections import deque

import numpy as np
from goal_aware_recovery_v2 import GoalAwareRecoveryV2


class GoalAwareRecoveryV21(GoalAwareRecoveryV2):
    """V2 with multi-sample clearance verification and alignment drift checks."""

    PHASE_LIMITS = {"retract": 11, "align": 12, "engage": 12}

    def __init__(self, *args, clearance_samples=3,
                 alignment_drift_limit_m=0.08, **kwargs):
        super().__init__(*args, **kwargs)
        if clearance_samples < 3 or alignment_drift_limit_m <= 0:
            raise ValueError("Need >=3 clearance samples and positive drift limit")
        self.clearance_samples = int(clearance_samples)
        self.alignment_drift_limit_m = float(alignment_drift_limit_m)
        self._recent_cube = deque(maxlen=self.clearance_samples)
        self._recent_tcp = deque(maxlen=self.clearance_samples)
        self._recent_clearance = deque(maxlen=self.clearance_samples)
        self._align_start_distance = None
        self._goal_for_transition = None
        self._align_drift_alarm = False
        self.last_clearance_estimate_m = None

    def _filtered_poses(self, cube, tcp):
        cube = np.asarray(cube, dtype=float).reshape(3)
        tcp = np.asarray(tcp, dtype=float).reshape(3)
        self._recent_cube.append(cube.copy())
        self._recent_tcp.append(tcp.copy())
        self._recent_clearance.append(float(tcp[2] - cube[2]))
        self.estimated_cube = np.median(np.stack(self._recent_cube), axis=0)
        self.estimated_tcp = np.median(np.stack(self._recent_tcp), axis=0)
        self.last_clearance_estimate_m = float(np.median(self._recent_clearance))
        return self.estimated_cube, self.estimated_tcp

    def _clearance_confirmed(self):
        if len(self._recent_clearance) < self.clearance_samples:
            return False
        return bool(self.last_clearance_estimate_m >=
                    self.lift_m - self.height_tolerance_m)

    def _transition(self, new_phase, reason):
        super()._transition(new_phase, reason)
        if new_phase == "align":
            self._align_start_distance = float(np.linalg.norm(
                (self._goal_for_transition - self.estimated_cube)[:2]))
        else:
            self._align_start_distance = None

    def _alignment_displaced_cube(self, cube, goal):
        if self._align_start_distance is None:
            return False
        distance = float(np.linalg.norm((goal - cube)[:2]))
        return bool(distance - self._align_start_distance >=
                    self.alignment_drift_limit_m)

    def _target(self, cube, goal, tcp):
        if self.phase == "align":
            self._align_drift_alarm = self._alignment_displaced_cube(cube, goal)
            # No horizontal alignment movement until clearance is supported
            # by a FULL observation window, even midway through alignment.
            if not self._clearance_confirmed() or self._align_drift_alarm:
                return np.array([tcp[0], tcp[1],
                                 max(tcp[2], cube[2] + self.lift_m)])
        return super()._target(cube, goal, tcp)

    def _waypoint_satisfied(self, cube, goal, tcp, target):
        if self.phase in ("retract", "align"):
            if not self._clearance_confirmed():
                return False
        if self.phase == "align" and self._align_drift_alarm:
            return False
        return super()._waypoint_satisfied(cube, goal, tcp, target)

    def act(self, cube, goal, tcp):
        self._goal_for_transition = np.asarray(goal, dtype=float).reshape(3).copy()
        self._align_drift_alarm = False
        cmd = super().act(cube, goal, tcp)

        if self._align_drift_alarm and self.phase == "align":
            # The observed cube is moving significantly away from the goal
            # during alignment: stop lateral motion and retry a safe retract.
            self._retry_or_abort("alignment_cube_drift")
            if self.phase == "aborted":
                self.last_target = None
                self.last_target_error_m = None
                return np.array([0., 0., 0., -1.], dtype=np.float32)

            cube_est = self.estimated_cube
            tcp_est = self.estimated_tcp
            target = super()._target(cube_est, self._goal_for_transition, tcp_est)
            self.last_target = target.copy()
            self.last_target_error_m = float(np.linalg.norm(target - tcp_est))
            delta = np.clip((target - tcp_est) * self.gain, -1., 1.)
            return np.array([*delta, -1.], dtype=np.float32)

        return cmd
