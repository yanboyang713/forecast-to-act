"""Focused noisy-observation regression tests for V2.1 (no ManiSkill)."""
import unittest
import numpy as np

from goal_aware_recovery_v21 import GoalAwareRecoveryV21

CUBE = np.array([0., 0., .02])
GOAL = np.array([.2, 0., .02])


class TestRecoveryV21(unittest.TestCase):
    def test_initial_high_clearance_spike_does_not_authorize_alignment(self):
        ctrl = GoalAwareRecoveryV21(filter_alpha=1.0)
        # Actual clearance is low; first noisy reading is wildly optimistic.
        for h in [0.137, 0.028, 0.055]:
            action = ctrl.act(CUBE, GOAL, np.array([0., 0., .02 + h]))
            self.assertEqual(ctrl.phase, "retract")
            self.assertAlmostEqual(float(action[0]), 0., places=6)
            self.assertAlmostEqual(float(action[1]), 0., places=6)
        self.assertLess(ctrl.last_clearance_estimate_m, .075)

    def test_retraction_can_confirm_with_sustained_clearance(self):
        ctrl = GoalAwareRecoveryV21()
        for _ in range(7):
            ctrl.act(CUBE, GOAL, np.array([0., 0., .125]))
        self.assertEqual(ctrl.phase, "align")
        self.assertGreaterEqual(ctrl.last_clearance_estimate_m, .075)

    def test_alignment_pauses_lateral_motion_if_clearance_is_uncertain(self):
        ctrl = GoalAwareRecoveryV21()
        ctrl.phase = "align"
        ctrl._align_start_distance = .2
        for _ in range(4):
            action = ctrl.act(CUBE, GOAL, np.array([.10, .02, .04]))
            self.assertAlmostEqual(float(action[0]), 0., places=6)
            self.assertAlmostEqual(float(action[1]), 0., places=6)
            self.assertEqual(ctrl.phase, "align")

    def test_large_alignment_drift_forces_retry(self):
        ctrl = GoalAwareRecoveryV21(alignment_drift_limit_m=.08)
        ctrl.phase = "align"
        ctrl._align_start_distance = .2
        high = np.array([.0, .0, .14])
        for _ in range(3):
            ctrl.act(CUBE, GOAL, high)
        displaced = np.array([-.11, .0, .02])
        for _ in range(3):
            ctrl.act(displaced, GOAL, high)
            if ctrl.retry_count:
                break
        self.assertEqual(ctrl.retry_count, 1)
        self.assertEqual(ctrl.phase, "retract")
        self.assertEqual(ctrl.last_transition["reason"], "retry_alignment_cube_drift")

    def test_single_recovery_attempt_does_not_create_ground_truth_access(self):
        ctrl = GoalAwareRecoveryV21()
        cmd = ctrl.act(CUBE, GOAL, np.array([0., 0., .1]))
        self.assertEqual(cmd.shape, (4,))
        self.assertTrue(np.all(np.abs(cmd) <= 1.0))
        self.assertEqual(float(cmd[-1]), -1.)

if __name__ == "__main__":
    unittest.main()
