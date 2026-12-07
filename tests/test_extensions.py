"""Unit tests without ManiSkill. These tests do NOT validate real robot physics."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

# A minimal substitute for upstream experiment, allowing tests to exercise
# evaluation logic without installing ManiSkill or copying the repository.
core = types.ModuleType('experiment')
core.WINDOW = 6
core.MAX_STEPS = 50

def features(cube, goal, tcp):
    cg, tc = cube-goal, tcp-cube
    return np.array([cg[0],cg[1],tc[0],tc[1],tc[2], np.linalg.norm(cg[:2]),np.linalg.norm(tc)])

def input_for_model(history, mode, window=6):
    w = np.stack(list(history)[-window:])
    x = w[-1]
    if mode=='current': return x
    if mode=='temporal': return np.r_[x, (w[-1]-w[0])/(window-1), w.std(axis=0)]
    delta = np.diff(w, axis=0)
    return np.r_[x,w[-1]-w[0],delta.mean(axis=0),np.diff(delta,axis=0).mean(axis=0),w.std(axis=0)]

def calibration_error(y,p,bins=10):
    y,p=np.asarray(y),np.asarray(p)
    out=0.
    for k in range(bins):
        mask=(p>=k/bins)&((p<(k+1)/bins) if k<bins-1 else (p<=1))
        if mask.any():out+=mask.mean()*abs(p[mask].mean()-y[mask].mean())
    return out

class FakeController:
    def __init__(self): self.stage=0
    def act(self, cube, goal, tcp):
        if self.stage == 0: self.stage=1
        return np.array([.2,0.,0.,-1.], dtype=float)

class FakeEnv:
    def __init__(self): self.t=0;self.start_seed=None
    def reset(self, seed):
        self.t=0;self.start_seed=seed
        return self.obs(),{}
    def obs(self):
        return {'extra':{'obj_pose':np.array([self.t*.005,0,0]),'goal_pos':np.array([1.,0,0]),'tcp_pose':np.array([self.t*.004,0,.1])}}
    def step(self,cmd):
        self.t+=1
        success = self.t>=12
        return self.obs(),0.,success,False,{'success':success}
    def close(self): pass

core.features=features
core.input_for_model=input_for_model
core.calibration_error=calibration_error
core.PushController=FakeController
core.poses=lambda obs:(obs['extra']['obj_pose'],obs['extra']['goal_pos'],obs['extra']['tcp_pose'])
core.scalar=lambda x: bool(np.asarray(x).reshape(-1)[0])
core.sample_noise=lambda seed: .012
core.env_factory=FakeEnv
sys.modules['experiment']=core
spec=importlib.util.spec_from_file_location('forecast_extensions', Path(__file__).parents[1]/'forecast_extensions.py')
ext=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

class ConstantModel:
    classes_ = np.array([0,1])
    def __init__(self,p):self.p=p
    def predict_proba(self,X):
        return np.tile([1-self.p,self.p],(len(X),1))

class Tests(unittest.TestCase):
    def setUp(self):
        self.models={'current':ConstantModel(.6),'temporal':ConstantModel(.3),
                     'temporal_rich':ConstantModel(.7),'temporal_large':ConstantModel(.4)}

    def test_features_four_architectures(self):
        history=np.arange(42).reshape(6,7)
        self.assertEqual(input_for_model(history,'current').shape,(7,))
        self.assertEqual(input_for_model(history,'temporal').shape,(21,))
        self.assertEqual(input_for_model(history,'temporal_rich').shape,(35,))
        self.assertEqual(input_for_model(history,'temporal_large').shape,(35,))
        # Upstream code currently produces 35 rich features, NOT 28.

    def test_risk_corruption(self):
        self.assertAlmostEqual(ext.transformed_risk(.5, variant='raw'),.5)
        self.assertGreater(ext.transformed_risk(.5, variant='bias_up'),.5)
        self.assertLess(ext.transformed_risk(.5, variant='bias_down'),.5)
        p=ext.transformed_risk(.5,variant='noise', noise_rng=np.random.default_rng(3))
        self.assertTrue(0<p<1)

    def test_paired_bootstrap_ci(self):
        y=[0,1,0,1,0,1,0,1]
        a=[.1,.9,.2,.8,.3,.7,.2,.8]
        b=a
        ci=ext.paired_bootstrap_difference(y,a,b,n_boot=100)
        self.assertAlmostEqual(ci['lower_95'],0)
        self.assertAlmostEqual(ci['upper_95'],0)

    def test_rollout_reapproach_and_log(self):
        rec=ext.one_rollout(FakeEnv(),201,self.models,'current',threshold=.5,
                            intervention='reapproach')
        self.assertTrue(rec['success'])
        self.assertGreater(rec['interventions'],0)
        self.assertIn('reapproach',set(x['action'] for x in rec['decisions']))
        self.assertTrue(all(x['t']<=29 for x in rec['decisions']))
        self.assertTrue(all(len(x['shadow_raw_risks'])==4 for x in rec['decisions']))

    def test_zero_threshold_is_preserved(self):
        # A deliberately forced alert must be treated as tau=0, never 0.5.
        models = {'current': ConstantModel(.1)}
        summary, records, decisions = ext.evaluate_rollouts(
            models, episodes=1, seed_base=10, thresholds=[0.0],
            intervention='reapproach', env=FakeEnv())
        self.assertEqual(len(summary), 2)
        self.assertGreater(summary['current_tau_0']['mean_interventions'], 0)
        self.assertTrue(any(d['action'] == 'reapproach' for d in decisions))

    def test_selected_policy(self):
        m={'no_intervention':{'illustrative_cost':2,'success_rate':.8},
           'current_tau_0.3':{'illustrative_cost':1,'success_rate':.9},
           'temporal_tau_0.5':{'illustrative_cost':3,'success_rate':.9}}
        picks=ext.selection_from_validation(m,['current','temporal'])
        self.assertEqual(picks['current']['threshold'],.3)
        self.assertIsNone(picks['temporal']['threshold'])

    def test_matched_pair_report(self):
        rows=[dict(seed=1,policy='no_intervention',success=False,cost=10.),
              dict(seed=1,policy='current_tau_0.5',success=True,cost=1.),
              dict(seed=2,policy='no_intervention',success=True,cost=.5),
              dict(seed=2,policy='current_tau_0.5',success=False,cost=10.)]
        outcome=ext.paired_rollout_analysis(rows)['current_tau_0.5']
        self.assertEqual(outcome['rescued'],1)
        self.assertEqual(outcome['harmed'],1)

    def test_equal_time_eligibility(self):
        records=[{'seed':i,'success':i%2==0,'noise':.005,
                  'observations':np.random.default_rng(i).normal(size=(5+i,7))}
                 for i in range(3)]
        report=ext.analyze_prediction(records,self.models,[5],n_boot=20)
        self.assertEqual(report['anchors']['5']['eligible_episodes'],2)
        self.assertEqual(report['anchors']['5']['excluded_early_terminated'],1)


class GoalAwareRolloutTests(unittest.TestCase):
    def test_stall_only_ignores_risk_score_and_activates_once(self):
        class StuckEnv(FakeEnv):
            def obs(self):
                return {'extra': {
                    'obj_pose': np.array([0., 0., .02]),
                    'goal_pos': np.array([.20, .10, .02]),
                    'tcp_pose': np.array([-.04, -.02, .08])}}
            def step(self, cmd):
                self.t += 1
                return self.obs(), 0., False, self.t >= 15, {'success': False}
        r = ext.one_rollout(
            StuckEnv(), 42, {'temporal': ConstantModel(.01)},
            mode='temporal', threshold=.8, intervention='goal_aware',
            decision_rule='stall_only', trace=True)
        self.assertEqual(r['interventions'], 1)
        self.assertEqual(
            sum(x['action'] == 'goal_aware_recovery' for x in r['decisions']), 1)
        self.assertTrue(any(x['recovery_phase_after'] == 'align'
                            for x in r['trajectory']))
        self.assertTrue(any(x['action_trigger'] and not x['risk_trigger']
                            for x in r['decisions']))
        # V1 intentionally has no V2 transition field; logging must tolerate it.
        self.assertTrue(all(step['recovery_transition'] is None
                            for step in r['trajectory']))
        self.assertTrue(any(step['recovery_target_xyz_m'] is not None
                            for step in r['trajectory']))

    def test_goal_aware_v2_rollout_uses_distinct_controller(self):
        class StuckEnv(FakeEnv):
            def obs(self):
                return {'extra': {
                    'obj_pose': np.array([0., 0., .02]),
                    'goal_pos': np.array([.20, .10, .02]),
                    'tcp_pose': np.array([-.04, -.02, .08])}}
            def step(self, cmd):
                self.t += 1
                return self.obs(), 0., False, self.t >= 23, {'success': False}
        row = ext.one_rollout(
            StuckEnv(), 42, {'temporal': ConstantModel(.01)},
            mode='temporal', threshold=.8, intervention='goal_aware_v2',
            decision_rule='stall_only', trace=True)
        self.assertEqual(row['interventions'], 1)
        self.assertTrue(any(d['action'] == 'goal_aware_recovery_v2'
                            for d in row['decisions']))
        self.assertTrue(any(step['recovery_transition'] is not None
                            for step in row['trajectory']))
        self.assertTrue(any(step['recovery_phase_after'] is not None
                            for step in row['trajectory']))
        self.assertTrue(all('recovery_target_error_m_estimated' in step
                            for step in row['trajectory']))
        # An aborted V2 maneuver sets last_target=None: logs must encode null
        # instead of attempting to call .tolist() on None.
        aborted = [step for step in row['trajectory']
                   if step['recovery_phase_after'] == 'aborted']
        self.assertTrue(aborted)
        self.assertTrue(all(step['recovery_target_xyz_m'] is None
                            for step in aborted))

    def test_goal_aware_v21_rollout_trace(self):
        class StuckEnv(FakeEnv):
            def obs(self):
                return {'extra': {
                    'obj_pose': np.array([0., 0., .02]),
                    'goal_pos': np.array([.20, .10, .02]),
                    'tcp_pose': np.array([-.04, -.02, .08])}}
            def step(self, cmd):
                self.t += 1
                return self.obs(), 0., False, self.t >= 24, {'success': False}

        row = ext.one_rollout(
            StuckEnv(), 42, {'temporal': ConstantModel(.01)},
            mode='temporal', threshold=.8, intervention='goal_aware_v21',
            decision_rule='stall_only', trace=True)
        self.assertEqual(row['interventions'], 1)
        self.assertTrue(any(d['action'] == 'goal_aware_recovery_v21'
                            for d in row['decisions']))
        recovery_steps = [x for x in row['trajectory']
                          if x['recovery_phase_after'] is not None]
        self.assertTrue(recovery_steps)
        self.assertTrue(all('recovery_clearance_estimate_m' in x
                            for x in recovery_steps))
        self.assertTrue(any(x['recovery_clearance_estimate_m'] is not None
                            for x in recovery_steps))

    def test_goal_aware_v3_budget_and_trace(self):
        class StuckEnv(FakeEnv):
            def obs(self):
                return {'extra': {
                    'obj_pose': np.array([0., 0., .02]),
                    'goal_pos': np.array([.20, .10, .02]),
                    'tcp_pose': np.array([-.04, -.02, .08])}}
            def step(self, cmd):
                self.t += 1
                return self.obs(), 0., False, self.t >= 24, {'success': False}
        result = ext.one_rollout(
            StuckEnv(), 42, {'temporal': ConstantModel(.01)},
            mode='temporal', threshold=.8, intervention='goal_aware_v3',
            decision_rule='stall_only', trace=True)
        self.assertEqual(result['interventions'], 1)
        self.assertTrue(any(d['action'] == 'goal_aware_recovery_v3'
                            for d in result['decisions']))
        recoveries = [x for x in result['trajectory']
                      if x['recovery_phase_after'] is not None]
        self.assertTrue(recoveries)
        self.assertTrue(all(x['recovery_budget_steps'] == core.MAX_STEPS - recoveries[0]['t']
                            for x in recoveries))
        self.assertTrue(all('recovery_frozen_behind_xyz_m' in x
                            for x in recoveries))
        self.assertTrue(any(x['recovery_clearance_estimate_m'] is not None
                            for x in recoveries))

    def test_risk_gated_goal_aware_requires_stall(self):
        class ProgressEnv(FakeEnv):
            def step(self, cmd):
                self.t += 1
                return self.obs(), 0., False, self.t >= 14, {'success': False}
        r = ext.one_rollout(
            ProgressEnv(), 42, {'temporal': ConstantModel(.99)},
            mode='temporal', threshold=.8, intervention='goal_aware',
            decision_rule='stage_stall_guard', trace=True)
        self.assertEqual(r['interventions'], 0)
        self.assertGreater(r['suppressed_alerts'], 0)

if __name__=='__main__': unittest.main()
