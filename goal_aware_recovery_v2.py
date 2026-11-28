"""V2 goal-aware recovery: verified waypoints, safe retries, and short pushes.

The caller provides *noisy* cube and TCP poses. No simulator ground truth is
read by this controller. Phase failures cannot silently advance to pushing.
"""
from __future__ import annotations

from collections import deque
import numpy as np


class GoalAwareRecoveryV2:
    """Bounded retract -> align -> engage -> feedback push controller.

    The state machine verifies each waypoint from filtered noisy measurements.
    On failed alignment, engagement, or pushing progress, it can retry once by
    returning to a safe vertical retract. After that it enters 'aborted', never
    pushing from an unverified pose. All values are exploratory, not tuned on
    the previously examined diagnostic or held-out seeds.

    'aborted' is a terminal recovery state; the calling rollout may fall back
    to the normal controller, but must not start another recovery episode.
    """

    PHASE_LIMITS = {"retract": 6, "align": 12, "engage": 12}
    PHASES = ("retract", "align", "engage", "push", "aborted")

    def __init__(self, behind_m=0.065, lift_m=0.10, contact_z_m=0.015,
                 align_tolerance_m=0.030, engage_tolerance_m=0.028,
                 height_tolerance_m=0.025, filter_alpha=0.45,
                 confirmations=2, max_retries=1, push_lead_m=0.045,
                 push_stall_window=8, push_min_progress_m=0.006,
                 gain=10.0):
        if not (behind_m > 0 and lift_m > 0 and push_lead_m > 0
                and align_tolerance_m > 0 and engage_tolerance_m > 0
                and height_tolerance_m > 0 and gain > 0):
            raise ValueError("Recovery geometry, tolerances and gain must be positive")
        if not 0 < filter_alpha <= 1:
            raise ValueError("filter_alpha must be in (0, 1]")
        if confirmations < 1 or max_retries < 0 or push_stall_window < 6:
            raise ValueError("Invalid confirmations, retries, or push stall window")
        if push_min_progress_m < 0:
            raise ValueError("push_min_progress_m must be nonnegative")

        self.behind_m = float(behind_m)
        self.lift_m = float(lift_m)
        self.contact_z_m = float(contact_z_m)
        self.align_tolerance_m = float(align_tolerance_m)
        self.engage_tolerance_m = float(engage_tolerance_m)
        self.height_tolerance_m = float(height_tolerance_m)
        self.filter_alpha = float(filter_alpha)
        self.confirmations = int(confirmations)
        self.max_retries = int(max_retries)
        self.push_lead_m = float(push_lead_m)
        self.push_stall_window = int(push_stall_window)
        self.push_min_progress_m = float(push_min_progress_m)
        self.gain = float(gain)

        self.phase = "retract"
        self.phase_steps = 0
        self.total_steps = 0
        self.confirmed_steps = 0
        self.retry_count = 0
        self.abort_reason = None
        self.last_transition = None
        self.last_target = None
        self.last_target_error_m = None
        self.estimated_cube = None
        self.estimated_tcp = None
        self.push_distances = deque(maxlen=self.push_stall_window)

    @staticmethod
    def _direction(cube, goal):
        d = np.asarray(goal, dtype=float)[:2] - np.asarray(cube, dtype=float)[:2]
        length = float(np.linalg.norm(d))
        return d / length if length > 1e-6 else np.array([1.0, 0.0])

    def _filtered_poses(self, cube, tcp):
        cube = np.asarray(cube, dtype=float).reshape(3)
        tcp = np.asarray(tcp, dtype=float).reshape(3)
        a = self.filter_alpha
        if self.estimated_cube is None:
            self.estimated_cube, self.estimated_tcp = cube.copy(), tcp.copy()
        else:
            self.estimated_cube = a * cube + (1 - a) * self.estimated_cube
            self.estimated_tcp = a * tcp + (1 - a) * self.estimated_tcp
        return self.estimated_cube, self.estimated_tcp

    def _behind(self, cube, goal):
        behind = cube.copy()
        behind[:2] -= self.behind_m * self._direction(cube, goal)
        behind[2] += self.contact_z_m
        return behind

    def _target(self, cube, goal, tcp):
        behind = self._behind(cube, goal)
        clearance_z = cube[2] + self.lift_m
        if self.phase == "retract":
            # No horizontal movement while retracting near the cube.
            return np.array([tcp[0], tcp[1], max(tcp[2], clearance_z)])
        if self.phase == "align":
            return np.array([behind[0], behind[1], clearance_z])
        if self.phase == "engage":
            return behind
        if self.phase == "push":
            # Short lookahead referenced to the *observed cube*, not the
            # distant goal; recalculate as the cube advances.
            target = cube.copy()
            target[:2] += self.push_lead_m * self._direction(cube, goal)
            target[2] += self.contact_z_m
            return target
        return tcp.copy()

    def _waypoint_satisfied(self, cube, goal, tcp, target):
        err_xy = float(np.linalg.norm((tcp - target)[:2]))
        if self.phase == "retract":
            return bool(tcp[2] >= cube[2] + self.lift_m - self.height_tolerance_m)
        if self.phase == "align":
            z_ok = tcp[2] >= cube[2] + self.lift_m - self.height_tolerance_m
            return bool(err_xy <= self.align_tolerance_m and z_ok)
        if self.phase == "engage":
            z_ok = abs(tcp[2] - target[2]) <= self.height_tolerance_m
            return bool(err_xy <= self.engage_tolerance_m and z_ok)
        return False

    def _transition(self, new_phase, reason):
        previous = self.phase
        self.phase = new_phase
        self.phase_steps = 0
        self.confirmed_steps = 0
        self.push_distances.clear()
        self.last_transition = {
            "from_phase": previous,
            "to_phase": new_phase,
            "reason": reason,
            "retry_count": self.retry_count,
            "step": self.total_steps,
        }
        if new_phase == "aborted":
            self.abort_reason = reason

    def _retry_or_abort(self, reason):
        if self.retry_count < self.max_retries:
            self.retry_count += 1
            self._transition("retract", "retry_" + reason)
        else:
            self._transition("aborted", reason)

    def act(self, cube, goal, tcp):
        if self.phase == "aborted":
            self.last_transition = None
            self.last_target = None
            return np.array([0., 0., 0., -1.], dtype=np.float32)

        goal = np.asarray(goal, dtype=float).reshape(3)
        cube, tcp = self._filtered_poses(cube, tcp)
        self.total_steps += 1
        self.last_transition = None

        if not (np.all(np.isfinite(cube)) and np.all(np.isfinite(tcp))
                and np.all(np.isfinite(goal))):
            self._transition("aborted", "nonfinite_observation")
        elif self.phase in self.PHASE_LIMITS:
            target = self._target(cube, goal, tcp)
            reached = self._waypoint_satisfied(cube, goal, tcp, target)
            self.confirmed_steps = self.confirmed_steps + 1 if reached else 0

            if self.confirmed_steps >= self.confirmations:
                successor = {"retract": "align", "align": "engage",
                             "engage": "push"}[self.phase]
                self._transition(successor, "waypoint_confirmed")
            elif self.phase_steps >= self.PHASE_LIMITS[self.phase]:
                if self.phase == "retract":
                    # If clearance cannot be verified, horizontal motion is unsafe.
                    self._transition("aborted", "retract_timeout")
                else:
                    self._retry_or_abort(self.phase + "_timeout")
        else:  # push
            distance = float(np.linalg.norm((goal - cube)[:2]))
            self.push_distances.append(distance)
            if len(self.push_distances) == self.push_stall_window:
                ds = np.asarray(self.push_distances, dtype=float)
                half = len(ds) // 2
                progress = float(np.median(ds[:half]) - np.median(ds[half:]))
                if progress < self.push_min_progress_m:
                    self._retry_or_abort("push_no_progress")
                    # Evaluate a fresh full window if push resumes.
                else:
                    # Sliding-window progress check is repeated each step.
                    pass

        if self.phase == "aborted":
            self.last_target = None
            self.last_target_error_m = None
            return np.array([0., 0., 0., -1.], dtype=np.float32)

        target = self._target(cube, goal, tcp)
        self.last_target = target.copy()
        self.last_target_error_m = float(np.linalg.norm(tcp - target))
        self.phase_steps += 1
        delta = np.clip((target - tcp) * self.gain, -1., 1.)
        return np.asarray([*delta, -1.0], dtype=np.float32)
