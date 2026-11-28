"""V3 controller tests requiring NumPy only, no ManiSkill."""
import unittest
import numpy as np

from goal_aware_recovery_v3 import GoalAwareRecoveryV3


CUBE = np.array([0., 0., .02])
GOAL = np.array([.20, .08, .02])


class TestRecoveryV3(unittest.TestCase):
    def test_single_high_clearance_noise_spike_is_not_enough(self):
        v = GoalAwareRecoveryV3()
        for height in [.14, .02, .04, .05]:
            a = v.act(CUBE, GOAL, np.array([0., 0., .02 + height]))
            self.assertEqual(v.phase, 'retract')
            self.assertAlmostEqual(float(a[0]), 0.)
            self.assertAlmostEqual(float(a[1]), 0.)

    def test_clearance_then_verified_align_and_engage(self):
        v = GoalAwareRecoveryV3()
        high = np.array([0., 0., .17])
        for _ in range(4):
            v.act(CUBE, GOAL, high)
        self.assertEqual(v.phase, 'align')
        frozen = v.frozen_behind_xyz_m.copy()
        at_behind_high = np.array([*frozen[:2], .02 + .095])
        for _ in range(3):
            v.act(CUBE, GOAL, at_behind_high)
        self.assertEqual(v.phase, 'engage')
        at_contact = np.array([*frozen[:2], .02 + .015])
        for _ in range(3):
            v.act(CUBE, GOAL, at_contact)
        self.assertEqual(v.phase, 'push')
        action = v.act(CUBE, GOAL, at_contact)
        self.assertGreater(float(action[0]), 0.)
        self.assertGreater(float(action[1]), 0.)

    def test_align_waypoint_is_frozen_under_noisy_cube_measurements(self):
        v = GoalAwareRecoveryV3()
        high = np.array([0., 0., .17])
        for _ in range(4):
            v.act(CUBE, GOAL, high)
        frozen_xy = v.frozen_behind_xyz_m[:2].copy()
        for xy in ([.015, -.01], [-.012, .005], [.009, .011]):
            v.act(np.array([*xy, .02]), GOAL, high)
            if v.phase == 'align':
                np.testing.assert_allclose(v.last_target[:2], frozen_xy)
        np.testing.assert_allclose(v.frozen_behind_xyz_m[:2], frozen_xy)

    def test_budget_abort_never_promotes_unverified_phase(self):
        v = GoalAwareRecoveryV3(steps_available=8)
        for _ in range(8):
            v.act(CUBE, GOAL, np.array([0., 0., .03]))
        self.assertEqual(v.phase, 'aborted')
        self.assertEqual(v.abort_reason, 'setup_budget_exhausted')

    def test_alignment_cube_displacement_aborts(self):
        v = GoalAwareRecoveryV3()
        high = np.array([0., 0., .17])
        for _ in range(4):
            v.act(CUBE, GOAL, high)
        self.assertEqual(v.phase, 'align')
        far = CUBE + [-.12, 0., 0.]
        for _ in range(6):
            v.act(far, GOAL, high)
            if v.phase == 'aborted':
                break
        self.assertEqual(v.phase, 'aborted')
        self.assertEqual(v.abort_reason, 'alignment_cube_displacement')

    def test_unverified_align_times_out(self):
        v = GoalAwareRecoveryV3(steps_available=40)
        high = np.array([.5, .5, .17])
        for _ in range(4):
            v.act(CUBE, GOAL, high)
        self.assertEqual(v.phase, 'align')
        for _ in range(11):
            v.act(CUBE, GOAL, high)
            if v.phase == 'aborted':
                break
        self.assertEqual(v.phase, 'aborted')
        self.assertEqual(v.abort_reason, 'align_timeout')

    def test_command_bounds(self):
        v = GoalAwareRecoveryV3()
        for _ in range(4):
            cmd = v.act(CUBE, GOAL, np.array([0., 0., .1]))
            self.assertEqual(cmd.shape, (4,))
            self.assertTrue(np.all(np.isfinite(cmd)))
            self.assertTrue(np.all(np.abs(cmd) <= 1.))
            self.assertEqual(float(cmd[-1]), -1.)


if __name__ == '__main__':
    unittest.main()
