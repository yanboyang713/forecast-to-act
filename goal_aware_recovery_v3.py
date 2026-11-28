"""V3 goal-aware recovery for noisy PushCube observations.

This module deliberately receives *noisy* pose estimates only. It does not
read simulator ground truth or change prior recovery variants.
"""
from collections import deque
import numpy as np


class GoalAwareRecoveryV3:
    """Time-budgeted retract/align/engage/push with a stable approach target.

    V3 is a candidate experiment, not a demonstrated improvement. A timed-out
    or unsafe phase aborts rather than pretending that it was completed.
    """

    PHASE_LIMITS = {"retract": 9, "align": 10, "engage": 8}

    def __init__(self, steps_available=35, behind_m=.06, clearance_m=.075,
                 contact_z_m=.015, align_tolerance_m=.045,
                 engage_xy_tolerance_m=.045, engage_z_tolerance_m=.04,
                 push_lookahead_m=.09, min_push_steps=6, gain=10.0):
        if steps_available < 1 or min_push_steps < 1:
            raise ValueError("Step budgets must be positive")
        if not all(v > 0 for v in (behind_m, clearance_m, align_tolerance_m,
                                   engage_xy_tolerance_m, engage_z_tolerance_m,
                                   push_lookahead_m, gain)):
            raise ValueError("Recovery geometry must be positive")
        self.steps_available = int(steps_available)
        self.min_push_steps = int(min_push_steps)
        self.behind_m = float(behind_m)
        self.clearance_m = float(clearance_m)
        self.contact_z_m = float(contact_z_m)
        self.align_tolerance_m = float(align_tolerance_m)
        self.engage_xy_tolerance_m = float(engage_xy_tolerance_m)
        self.engage_z_tolerance_m = float(engage_z_tolerance_m)
        self.push_lookahead_m = float(push_lookahead_m)
        self.gain = float(gain)
        self.phase = "retract"
        self.phase_steps = 0
        self.total_steps = 0
        self.confirmed_steps = 0
        self.retry_count = 0  # No full resets in V3; preserve for trace schema.
        self.abort_reason = None
        self.last_transition = None
        self.last_target = None
        self.last_target_error_m = None
        self.last_clearance_estimate_m = None
        self.estimated_cube = None
        self.estimated_tcp = None
        self.frozen_behind_xyz_m = None
        self.align_start_distance_m = None
        self._cube_history = deque(maxlen=3)
        self._tcp_history = deque(maxlen=3)
        self._clearance_history = deque(maxlen=3)
        self._drift_hits = 0
        self._push_distances = deque(maxlen=6)

    @staticmethod
    def _direction(cube, goal):
        d = np.asarray(goal, float)[:2] - np.asarray(cube, float)[:2]
        size = float(np.linalg.norm(d))
        return d / size if size > 1e-6 else np.array([1., 0.])

    def _observe(self, cube, tcp):
        cube = np.asarray(cube, float).reshape(3)
        tcp = np.asarray(tcp, float).reshape(3)
        self._cube_history.append(cube.copy())
        self._tcp_history.append(tcp.copy())
        self._clearance_history.append(float(tcp[2] - cube[2]))
        self.estimated_cube = np.median(np.stack(self._cube_history), axis=0)
        self.estimated_tcp = np.median(np.stack(self._tcp_history), axis=0)
        self.last_clearance_estimate_m = float(np.median(self._clearance_history))

    def _clearance_ok(self):
        return (len(self._clearance_history) == 3 and
                self.last_clearance_estimate_m >= self.clearance_m)

    def _transition(self, new, reason, goal):
        old = self.phase
        self.phase = new
        self.phase_steps = 0
        self.confirmed_steps = 0
        self.last_transition = {"from_phase": old, "to_phase": new,
                                "reason": reason, "step": self.total_steps}
        if new == "align":
            d = self._direction(self.estimated_cube, goal)
            self.frozen_behind_xyz_m = self.estimated_cube.copy()
            self.frozen_behind_xyz_m[:2] -= self.behind_m * d
            self.align_start_distance_m = float(np.linalg.norm(
                (goal - self.estimated_cube)[:2]))
        if new == "push":
            self._push_distances.clear()
        if new == "aborted":
            self.abort_reason = reason

    def _target(self, goal):
        cube, tcp = self.estimated_cube, self.estimated_tcp
        if self.phase == "retract":
            return np.array([tcp[0], tcp[1],
                             max(tcp[2], cube[2] + self.clearance_m + .02)])
        if self.phase == "align":
            # Frozen X/Y avoids chasing fresh noisy cube measurements.
            return np.array([self.frozen_behind_xyz_m[0],
                             self.frozen_behind_xyz_m[1],
                             cube[2] + self.clearance_m + .02])
        if self.phase == "engage":
            return np.array([self.frozen_behind_xyz_m[0],
                             self.frozen_behind_xyz_m[1],
                             cube[2] + self.contact_z_m])
        if self.phase == "push":
            target = cube.copy()
            target[:2] += self.push_lookahead_m * self._direction(cube, goal)
            target[2] += self.contact_z_m
            return target
        return tcp.copy()

    def _confirmed(self, goal):
        cube, tcp = self.estimated_cube, self.estimated_tcp
        if self.phase == "retract":
            return self._clearance_ok()
        if self.phase == "align":
            target = self._target(goal)
            xy_err = float(np.linalg.norm((tcp - target)[:2]))
            return self._clearance_ok() and xy_err <= self.align_tolerance_m
        if self.phase == "engage":
            target = self._target(goal)
            xy_err = float(np.linalg.norm((tcp - target)[:2]))
            z_err = abs(float(tcp[2] - target[2]))
            return (xy_err <= self.engage_xy_tolerance_m and
                    z_err <= self.engage_z_tolerance_m)
        return False

    def act(self, cube, goal, tcp):
        if self.phase == "aborted":
            self.last_transition = None
            self.last_target = None
            return np.array([0., 0., 0., -1.], dtype=np.float32)

        goal = np.asarray(goal, float).reshape(3)
        self._observe(cube, tcp)
        self.total_steps += 1
        self.phase_steps += 1
        self.last_transition = None

        if not all(np.all(np.isfinite(x)) for x in
                   (goal, self.estimated_cube, self.estimated_tcp)):
            self._transition("aborted", "invalid_observation", goal)
        elif (self.phase != "push" and
              self.total_steps > self.steps_available - self.min_push_steps):
            self._transition("aborted", "setup_budget_exhausted", goal)
        elif self.phase == "align":
            # Two persistent filtered distance readings must indicate drift;
            # avoid treating a single noisy spike as physical displacement.
            distance = float(np.linalg.norm((goal - self.estimated_cube)[:2]))
            drift = (self.align_start_distance_m is not None and
                     distance > self.align_start_distance_m + .065)
            self._drift_hits = self._drift_hits + 1 if drift else 0
            if self._drift_hits >= 2:
                self._transition("aborted", "alignment_cube_displacement", goal)
            elif not self._clearance_ok():
                # Do not command lateral motion without confirmed clearance.
                self._transition("retract", "lost_clearance", goal)

        if self.phase not in ("push", "aborted"):
            if self._confirmed(goal):
                self.confirmed_steps += 1
            else:
                self.confirmed_steps = 0
            if self.confirmed_steps >= 2:
                next_phase = {"retract": "align", "align": "engage",
                              "engage": "push"}[self.phase]
                self._transition(next_phase, "waypoint_confirmed", goal)
            elif self.phase_steps >= self.PHASE_LIMITS[self.phase]:
                self._transition("aborted", self.phase + "_timeout", goal)
        elif self.phase == "push":
            distance = float(np.linalg.norm((goal - self.estimated_cube)[:2]))
            self._push_distances.append(distance)
            # Feedback is logged rather than forcing another full cycle: V3
            # prioritizes use of the remaining time for corrective pushing.

        if self.phase == "aborted":
            self.last_target = None
            self.last_target_error_m = None
            return np.array([0., 0., 0., -1.], dtype=np.float32)

        target = self._target(goal)
        self.last_target = target.copy()
        self.last_target_error_m = float(np.linalg.norm(
            target - self.estimated_tcp))
        delta = np.clip((target - self.estimated_tcp) * self.gain, -1., 1.)
        return np.array([*delta, -1.], dtype=np.float32)
