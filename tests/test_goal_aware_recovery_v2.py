"""V2 recovery state-machine tests without ManiSkill physics."""
import unittest
import numpy as np

from goal_aware_recovery_v2 import GoalAwareRecoveryV2


CUBE = np.array([0., 0., .02])
GOAL = np.array([.2, .1, .02])


class TestRecoveryV2(unittest.TestCase):
    def test_no_unverified_align_to_engage(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2)
        ctrl.phase = "align"
        far = np.array([1., 1., .2])
        for _ in range(15):
            cmd = ctrl.act(CUBE, GOAL, far)
            self.assertTrue(np.all(np.abs(cmd) <= 1))
            self.assertNotEqual(ctrl.phase, "engage")
            self.assertNotEqual(ctrl.phase, "push")
        self.assertEqual(ctrl.retry_count, 1)
        self.assertTrue(any(ctrl.phase == p for p in ("retract", "aborted")))

    def test_unverified_engage_never_pushes(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2)
        ctrl.phase = "engage"
        far = np.array([-.4, .4, .2])
        for _ in range(14):
            ctrl.act(CUBE, GOAL, far)
            self.assertNotEqual(ctrl.phase, "push")
        self.assertEqual(ctrl.retry_count, 1)

    def test_retract_timeout_aborts_without_lateral_move(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2, max_retries=0)
        tcp = np.array([.0, .0, -.3])
        for _ in range(9):
            cmd = ctrl.act(CUBE, GOAL, tcp)
            self.assertAlmostEqual(cmd[0], 0., places=6)
            self.assertAlmostEqual(cmd[1], 0., places=6)
        self.assertEqual(ctrl.phase, "aborted")
        self.assertEqual(ctrl.abort_reason, "retract_timeout")

    def test_confirmed_retract_then_align(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2, filter_alpha=1.0)
        high = np.array([0., 0., .20])
        ctrl.act(CUBE, GOAL, high)
        self.assertEqual(ctrl.phase, "retract")
        ctrl.act(CUBE, GOAL, high)
        self.assertEqual(ctrl.phase, "align")
        self.assertEqual(ctrl.last_transition["reason"], "waypoint_confirmed")

    def test_confirmed_alignment_then_engagement(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2, filter_alpha=1.0)
        ctrl.phase = "align"
        behind = ctrl._behind(CUBE, GOAL)
        high = np.array([behind[0], behind[1], CUBE[2] + ctrl.lift_m])
        ctrl.act(CUBE, GOAL, high)
        ctrl.act(CUBE, GOAL, high)
        self.assertEqual(ctrl.phase, "engage")
        self.assertEqual(ctrl.last_transition["reason"], "waypoint_confirmed")

    def test_confirmed_engagement_then_push(self):
        ctrl = GoalAwareRecoveryV2(confirmations=2, filter_alpha=1.0)
        ctrl.phase = "engage"
        behind = ctrl._behind(CUBE, GOAL)
        ctrl.act(CUBE, GOAL, behind)
        ctrl.act(CUBE, GOAL, behind)
        self.assertEqual(ctrl.phase, "push")
        self.assertEqual(ctrl.last_transition["reason"], "waypoint_confirmed")

    def test_push_target_is_short_goal_directed_step(self):
        ctrl = GoalAwareRecoveryV2(filter_alpha=1.0)
        ctrl.phase = "push"
        tcp = np.array([-.05, -.02, .035])
        ctrl.act(CUBE, GOAL, tcp)
        target = ctrl.last_target
        direction = ctrl._direction(CUBE, GOAL)
        np.testing.assert_allclose(target[:2], CUBE[:2] + ctrl.push_lead_m * direction)
        self.assertAlmostEqual(target[2], CUBE[2] + ctrl.contact_z_m)

    def test_nonprogress_push_retries_once_then_aborts(self):
        ctrl = GoalAwareRecoveryV2(push_stall_window=8, filter_alpha=1.0)
        ctrl.phase = "push"
        tcp = np.array([-.05, -.02, .035])
        for _ in range(9):
            ctrl.act(CUBE, GOAL, tcp)
        self.assertEqual(ctrl.retry_count, 1)
        self.assertEqual(ctrl.phase, "retract")
        ctrl.phase = "push"
        ctrl.push_distances.clear()
        for _ in range(9):
            ctrl.act(CUBE, GOAL, tcp)
        self.assertEqual(ctrl.phase, "aborted")
        self.assertEqual(ctrl.abort_reason, "push_no_progress")

    def test_finite_actions_and_no_ground_truth_dependency(self):
        ctrl = GoalAwareRecoveryV2()
        act = ctrl.act(CUBE, GOAL, np.array([.01, .02, .03]))
        self.assertEqual(act.shape, (4,))
        self.assertTrue(np.all(np.isfinite(act)))
        self.assertTrue(np.all(np.abs(act) <= 1))
        self.assertEqual(float(act[-1]), -1.0)


if __name__ == "__main__":
    unittest.main()
