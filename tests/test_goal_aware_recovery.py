"""Unit checks for goal-aware recovery geometry (no ManiSkill required)."""
import unittest
import numpy as np
from goal_aware_recovery import GoalAwareRecovery

class RecoveryGeometryTests(unittest.TestCase):
    def test_goal_direction_changes_with_y(self):
        r = GoalAwareRecovery()
        cube = np.array([0., 0., 0.02]); goal = np.array([0.2, 0.2, 0.02]); tcp = np.array([-0.05, 0., 0.1])
        r.phase = "align"
        r.act(cube, goal, tcp)
        target = r.last_target
        self.assertLess(target[0], cube[0])
        self.assertLess(target[1], cube[1])
        self.assertGreater(target[2], cube[2])

    def test_retract_precedes_approach(self):
        r = GoalAwareRecovery()
        cube = np.array([0., 0., 0.02]); goal = np.array([0.2, 0., 0.02]); tcp = np.array([0., 0., 0.02])
        actions=[]; phases=[]
        for _ in range(6):
            a = r.act(cube, goal, tcp)
            self.assertEqual(a.shape, (4,))
            self.assertTrue(np.all(np.abs(a) <= 1))
            self.assertEqual(float(a[-1]), -1.0)
            actions.append(a); phases.append(r.phase)
        self.assertIn("align", phases)
        self.assertGreater(float(actions[0][2]), 0)

    def test_engage_then_goal_directed_push(self):
        r = GoalAwareRecovery()
        cube = np.array([0., 0., 0.02]); goal = np.array([0.2, 0.1, 0.02]); tcp = np.array([0., 0., 0.1])
        r.phase = "push"
        a = r.act(cube, goal, tcp)
        self.assertGreater(float(a[0]), 0)
        self.assertGreater(float(a[1]), 0)

    def test_fallback_direction_when_goal_equals_cube(self):
        d = GoalAwareRecovery._direction(np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(d, [1., 0.])

    def test_phases_bounded_even_if_position_never_reached(self):
        r = GoalAwareRecovery()
        cube = np.zeros(3); goal = np.array([0.2, 0., 0.]); tcp = np.array([1., 1., -1.])
        phases=[]
        for _ in range(24):
            r.act(cube, goal, tcp)
            phases.append(r.phase)
        self.assertEqual(r.phase, "push")
        self.assertIn("align", phases)
        self.assertIn("engage", phases)

if __name__ == "__main__":
    unittest.main()
