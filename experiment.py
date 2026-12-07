#!/usr/bin/env python3
"""Forecast-to-Act: reproducible ManiSkill PushCube-v1 pilot experiment.

Commands:
  collect --out PATH --episodes N --seed-base N
  train --train PATH --val PATH --test PATH --out DIR
  evaluate --models DIR --out DIR --episodes N --seed-base N
  smoke (pipeline test without ManiSkill)

Note: PushCube has success/timeout, not arbitrary failure events. Thus our
pilot label is eventual EPISODE NON-SUCCESS, not near-future failure.
"""
import argparse
import json
from collections import deque
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, f1_score,
                             precision_recall_curve)
import joblib
from arma_model import ARMAWindowFeatures

OBS_NAMES = ["cube_to_goal_x", "cube_to_goal_y", "tcp_to_cube_x", "tcp_to_cube_y", "tcp_to_cube_z", "goal_distance", "tcp_distance"]
WINDOW = 6
MAX_STEPS = 50


def numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def scalar(x):
    return bool(numpy(x).reshape(-1)[0])


def position(x):
    return numpy(x).reshape(-1)[:3].astype(float)


def poses(obs):
    # Official PushCube-v1: obs_mode='state_dict' -> obs['extra'].
    extra = obs['extra']
    return position(extra['obj_pose']), position(extra['goal_pos']), position(extra['tcp_pose'])


def features(cube, goal, tcp):
    cg = cube - goal
    tc = tcp - cube
    return np.array([cg[0], cg[1], tc[0], tc[1], tc[2],
                     np.linalg.norm(cg[:2]), np.linalg.norm(tc)], dtype=np.float32)


def input_for_model(history, mode, window=WINDOW):
    if len(history) < window:
        return None
    window_data = np.stack(list(history)[-window:])
    now = window_data[-1]
    if mode in ('current', 'logistic_current'):
        return now
    if mode in ('temporal', 'logistic_temporal', 'random_forest_temporal'):
        slope = (window_data[-1] - window_data[0]) / (window - 1)
        variability = window_data.std(axis=0)
        return np.concatenate([now, slope, variability])
    if mode in ('temporal_rich', 'temporal_large', 'random_forest_rich'):
        # All quantities use only the present and preceding observations.
        # Net displacement captures progress, first differences capture local
        # motion, second differences capture changes in motion, and variability
        # captures jitter over the same six-step window.
        delta = np.diff(window_data, axis=0)
        velocity = delta.mean(axis=0)
        acceleration = np.diff(delta, axis=0).mean(axis=0)
        variability = window_data.std(axis=0)
        return np.concatenate([now, window_data[-1] - window_data[0],
                               velocity, acceleration, variability])
    if mode == 'arma':
        # Keep the raw past-only sequence so the fitted ARMA feature mapper can
        # generate one-step forecasts and innovation scales at each decision.
        return window_data.reshape(-1)
    raise ValueError(mode)


class PushController:
    """Simple geometry-based push controller; benchmark baseline, not an expert policy."""
    def __init__(self):
        self.stage = 0

    def act(self, cube, goal, tcp):
        # Task goal is approximately +x of cube. Move behind, then push forward.
        behind = cube + np.array([-0.055, 0, 0.015])
        if self.stage == 0 and np.linalg.norm((behind - tcp)[:3]) < 0.025:
            self.stage = 1
        if self.stage == 0:
            target = behind
        else:
            target = np.array([goal[0] + 0.01, cube[1], cube[2] + 0.015])
        delta = np.clip((target - tcp) * 10.0, -1., 1.)
        # The Panda gripper's normalized +1 command opens the fingers. Close
        # them so the finger pads can push the cube instead of straddling it.
        return np.array([*delta, -1.0], dtype=np.float32)


def env_factory():
    import gymnasium as gym
    import mani_skill.envs

    return gym.make(
        "PushCube-v1",
        num_envs=1,
        obs_mode="state_dict",
        control_mode="pd_ee_delta_pos",
        sim_backend="physx_cpu",
        render_backend="gpu",
    )


def episode(env, seed, noise, predictor=None, threshold=0.5,
            window=WINDOW, stabilization_steps=8, record=True):
    """Run one real physics episode. An intervention temporarily removes sensing noise.

    noise acts on the controller's estimated cube/tcp positions, NOT the simulator
    physical state; predictions use the same noisy observations. The intervention
    provides accurate state estimation for N steps at an assumed cost.
    """
    rng = np.random.default_rng(seed + 9173)
    obs, info = env.reset(seed=int(seed))
    controller = PushController()
    hist = deque(maxlen=window)
    trajectory = []
    stabilized = 0
    interventions = 0
    success = False
    for t in range(MAX_STEPS):
        cube, goal, tcp = poses(obs)
        obs_noise = rng.normal(0.0, noise, size=(2, 3))
        noisy_cube, noisy_tcp = cube + obs_noise[0], tcp + obs_noise[1]
        # Prediction is based on noisy state; it cannot access clean information.
        hist.append(features(noisy_cube, goal, noisy_tcp))
        if predictor is not None and t >= window - 1 and stabilized == 0:
            model, mode = predictor
            f = input_for_model(hist, mode, window)
            risk = float(model.predict_proba(f[None, :])[0, 1])
            if risk >= threshold:
                stabilized = stabilization_steps
                interventions += 1
        use_cube, use_tcp = (cube, tcp) if stabilized > 0 else (noisy_cube, noisy_tcp)
        action = controller.act(use_cube, goal, use_tcp)
        # Vectorized ManiSkill envs receive one action per environment.
        action = action.reshape(1, -1)
        obs, reward, terminated, truncated, info = env.step(action)
        if record:
            trajectory.append(hist[-1].copy())
        success = scalar(info.get('success', False))
        if stabilized > 0:
            stabilized -= 1
        if success or scalar(terminated) or scalar(truncated):
            break
    return {'seed': int(seed), 'noise': float(noise), 'success': bool(success),
            'steps': len(trajectory) if record else t + 1,
            'interventions': int(interventions),
            'observations': np.array(trajectory, dtype=np.float32) if record else None}


def sample_noise(seed):
    # Fixed episode noise assignment ensures comparable train/validation/test regimes.
    return float(np.random.default_rng(seed + 5).choice([0.0, 0.005, 0.012, 0.025]))


def collect(out, episodes, seed_base):
    env = env_factory()
    records = []
    try:
        for j in range(episodes):
            seed = seed_base + j
            rec = episode(env, seed, sample_noise(seed))
            records.append(rec)
            if (j + 1) % 20 == 0:
                print(f'Collected {j+1}/{episodes} episodes')
    finally:
        env.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, records=np.array(records, dtype=object))
    successes = sum(x['success'] for x in records)
    print(f'Saved {len(records)} physics episodes to {out}; success: {successes}/{len(records)}')


def dataset(records, mode, window=WINDOW):
    X, y, episode_ids = [], [], []
    for i, rec in enumerate(records):
        obs = rec['observations']
        if len(obs) < window:
            continue
        label = int(not rec['success'])
        # Restrict to early/middle execution; cannot predict terminal timeout
        # using clock proximity. The pilot target is eventual unsuccessful episode.
        for t in range(window-1, min(len(obs), 30)):
            f = input_for_model(obs[:t+1], mode, window)
            X.append(f)
            y.append(label)
            episode_ids.append(i)
    return np.asarray(X), np.asarray(y), np.asarray(episode_ids)


def calibration_error(y, p, bins=10):
    """Equal-width expected calibration error on [0, 1]."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = ((p >= edges[i]) & (p < edges[i + 1]))
        if i == bins - 1:
            mask |= p == 1.0
        if np.any(mask):
            ece += np.mean(mask) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def select_f1_threshold(y, p):
    """Select a probability cutoff on validation windows only."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        raise ValueError('Cannot select an F1 threshold without validation examples.')
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(np.isclose(f1, f1.max()))
    # Prefer the more conservative cutoff when F1 ties.
    idx = best[np.argmax(thresholds[best])]
    return float(thresholds[idx])


def metrics(y, p, threshold):
    d = {'n_windows': len(y), 'failure_fraction': float(np.mean(y)),
         'positive_windows': int(np.sum(y)),
         'negative_windows': int(len(y) - np.sum(y)),
         'brier': float(brier_score_loss(y, p)),
         'ece_10_equal_width': calibration_error(y, p, bins=10),
         'f1': float(f1_score(y, p >= threshold, zero_division=0)),
         'f1_threshold_from_validation': float(threshold)}
    if len(np.unique(y)) == 2:
        d['auroc'] = float(roc_auc_score(y, p))
        d['auprc'] = float(average_precision_score(y, p))
    else:
        d['auroc'] = None
        d['auprc'] = None
    return d


def episode_bootstrap_ci(records, model, mode, threshold, window=WINDOW,
                         n_boot=500, seed=2026):
    """Percentile intervals from resampling whole held-out episodes."""
    groups = []
    for rec in records:
        X, y, _ = dataset([rec], mode, window)
        if len(y):
            p = model.predict_proba(X)[:, list(model.classes_).index(1)]
            groups.append((y, p))
    rng = np.random.default_rng(seed)
    values = {k: [] for k in ('auroc', 'auprc', 'brier', 'f1', 'ece_10_equal_width')}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(groups), size=len(groups))
        y = np.concatenate([groups[i][0] for i in chosen])
        p = np.concatenate([groups[i][1] for i in chosen])
        if len(np.unique(y)) < 2:
            continue
        m = metrics(y, p, threshold)
        for k in values:
            values[k].append(m[k])
    return {k: {'lower_95': float(np.quantile(v, 0.025)),
                'upper_95': float(np.quantile(v, 0.975)),
                'valid_resamples': len(v)}
            for k, v in values.items() if v}


def early_warning_summary(records, model, mode, threshold, window=WINDOW):
    """Measure earliest validation-cutoff alert before a failed episode's timeout.

    Scores are available only for steps window-1 through step 29. For failed
    episodes in this task, the observed failure event is timeout at step 50.
    This is lead time to episode timeout, not a future-H-step forecast metric.
    """
    missed, detected, false_alerts, lead_steps = [], [], [], []
    for rec in records:
        X, _, _ = dataset([rec], mode, window)
        if not len(X):
            continue
        p = model.predict_proba(X)[:, list(model.classes_).index(1)]
        alarm = np.flatnonzero(p >= threshold)
        alert_step = None if len(alarm) == 0 else (window - 1 + int(alarm[0]))
        if rec['success']:
            false_alerts.append(alert_step is not None)
        elif alert_step is None:
            missed.append(int(rec['seed']))
        else:
            detected.append(int(rec['seed']))
            lead_steps.append(int(rec['steps']) - alert_step)
    return {
        'threshold_from_validation_f1': float(threshold),
        'failure_episodes': len(detected) + len(missed),
        'detected_failure_episodes': len(detected),
        'missed_failure_seeds': missed,
        'detected_failure_seeds': detected,
        'detection_fraction': (len(detected) / (len(detected) + len(missed))
                              if detected or missed else None),
        'lead_time_to_timeout_steps': lead_steps,
        'lead_time_to_timeout_seconds': [x * 0.05 for x in lead_steps],
        'mean_lead_time_steps': float(np.mean(lead_steps)) if lead_steps else None,
        'median_lead_time_steps': float(np.median(lead_steps)) if lead_steps else None,
        'false_alert_success_episodes': int(sum(false_alerts)),
        'successful_episodes': len(false_alerts),
        'false_alert_episode_rate': (float(np.mean(false_alerts))
                                     if false_alerts else None),
        'scored_steps': [window - 1, 29],
        'failure_event': 'non-success at 50-step timeout',
    }


def train(train_file, val_file, test_file, out, window=WINDOW,
          tune=False, cv_folds=3, model_names=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [np.load(p, allow_pickle=True)['records'].tolist()
            for p in [train_file, val_file, test_file]]
    ids = [set(x['seed'] for x in s) for s in sets]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError('Train/validation/test seeds overlap!')
    results = {}
    model_specs = [
        {'name':'current', 'family':'mlp', 'hidden_layers':(32, 16)},
        {'name':'temporal', 'family':'mlp', 'hidden_layers':(32, 16)},
        {'name':'temporal_rich', 'family':'mlp', 'hidden_layers':(32, 16)},
        {'name':'temporal_large', 'family':'mlp', 'hidden_layers':(128, 64, 32)},
        {'name':'logistic_current', 'family':'logistic_regression'},
        {'name':'logistic_temporal', 'family':'logistic_regression'},
        {'name':'random_forest_temporal', 'family':'random_forest'},
        {'name':'random_forest_rich', 'family':'random_forest'},
        {'name':'arma', 'family':'arma_logistic'},
    ]
    if model_names is not None:
        requested = set(model_names)
        known = {spec['name'] for spec in model_specs}
        unknown = requested - known
        if unknown:
            raise ValueError(f'Unknown model names: {sorted(unknown)}')
        model_specs = [spec for spec in model_specs if spec['name'] in requested]
        if not model_specs:
            raise ValueError('At least one model must be selected')
    if tune and cv_folds < 2:
        raise ValueError('Grouped cross-validation needs at least two folds')
    fitted_specs = {}
    for spec in model_specs:
        mode = spec['name']
        trX, trY, tr_groups = dataset(sets[0], mode, window)
        vaX, vaY, _ = dataset(sets[1], mode, window)
        teX, teY, _ = dataset(sets[2], mode, window)
        if len(np.unique(trY)) < 2:
            raise ValueError('Training labels contain only one class. Adjust perturbation or policy.')
        if spec['family'] == 'mlp':
            estimator = MLPClassifier(
                hidden_layer_sizes=spec['hidden_layers'], max_iter=500,
                early_stopping=False, random_state=42)
        elif spec['family'] == 'logistic_regression':
            estimator = LogisticRegression(max_iter=2000, random_state=42)
        elif spec['family'] == 'random_forest':
            estimator = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                random_state=42)
        elif spec['family'] == 'arma_logistic':
            estimator = LogisticRegression(max_iter=2000, random_state=42)
        else:
            raise ValueError(f"Unknown model family: {spec['family']}")
        # Scaling is fitted only on training windows. It is needed by logistic
        # regression and harmless for the tree-based models.
        if spec['family'] == 'arma_logistic':
            model = Pipeline([('arma', ARMAWindowFeatures(window=window)),
                              ('scale', StandardScaler()), ('classifier', estimator)])
        else:
            model = Pipeline([('scale', StandardScaler()), ('classifier', estimator)])
        if tune:
            if spec['family'] == 'mlp':
                param_grid = {'classifier__alpha':[1e-5, 1e-4, 1e-3, 1e-2]}
            elif spec['family'] == 'logistic_regression':
                param_grid = {'classifier__C':[0.01, 0.1, 1.0, 10.0]}
            elif spec['family'] == 'arma_logistic':
                # Require a moving-average term so the selected traditional
                # baseline is genuinely ARMA rather than collapsing to AR(p).
                param_grid = {'arma__p':[1, 2], 'arma__q':[1],
                              'classifier__C':[0.1, 1.0, 10.0]}
            else:
                param_grid = {
                    'classifier__max_depth':[None, 12],
                    'classifier__min_samples_leaf':[1, 3],
                }
            search = GridSearchCV(
                model, param_grid=param_grid,
                cv=GroupKFold(n_splits=cv_folds), scoring='roc_auc',
                n_jobs=1, refit=True, return_train_score=False)
            search.fit(trX, trY, groups=tr_groups)
            model = search.best_estimator_
            fitted_specs[mode] = {
                'best_params':search.best_params_,
                'best_group_cv_auroc':float(search.best_score_),
                'cv_folds':cv_folds,
                'grouping':'episode seed; windows from an episode stay in one fold',
                'selection_metric':'AUROC on training-only grouped cross-validation',
            }
        else:
            model.fit(trX, trY)
            fitted_specs[mode] = {'best_params':'fixed defaults; no hyperparameter search'}
        val_proba = model.predict_proba(vaX)[:, list(model.classes_).index(1)]
        threshold = select_f1_threshold(vaY, val_proba)
        proba = model.predict_proba(teX)[:, list(model.classes_).index(1)]
        results[mode] = {'test': metrics(teY, proba, threshold),
                         'validation': metrics(vaY, val_proba, threshold),
                         'test_early_warning': early_warning_summary(
                             sets[2], model, mode, threshold, window=window),
                         'test_episode_bootstrap_95_ci': episode_bootstrap_ci(
                             sets[2], model, mode, threshold, window=window),
                         'train_windows': len(trY), 'val_windows': len(vaY),
                         'training_tuning':fitted_specs[mode],
                         'test_episodes': len(sets[2]),
                         'test_failure_episodes': int(sum(not x['success'] for x in sets[2]))}
        joblib.dump(model, out / f'{mode}.joblib')
        print(mode, results[mode])
    (out / 'prediction_metrics.json').write_text(json.dumps(results, indent=2))
    from importlib.metadata import PackageNotFoundError, version
    package_versions = {}
    for name, package in [
            ('mani_skill', 'mani-skill'), ('sapien', 'sapien'),
            ('gymnasium', 'gymnasium'), ('torch', 'torch'),
            ('scikit_learn', 'scikit-learn'), ('numpy', 'numpy')]:
        try:
            package_versions[name] = version(package)
        except PackageNotFoundError:
            # Offline training from saved simulator trajectories does not need
            # the simulator packages installed in the model-fitting environment.
            package_versions[name] = None
    (out / 'config.json').write_text(json.dumps({
         'window': window, 'max_steps': MAX_STEPS,
         'datasets': {'train':str(train_file), 'validation':str(val_file),
                      'test':str(test_file)},
         'episodes': {'train':len(sets[0]), 'validation':len(sets[1]),
                      'test':len(sets[2])},
         'task': 'PushCube-v1', 'robot': 'panda',
         'sim_backend': 'physx_cpu', 'control_mode': 'pd_ee_delta_pos',
         'observation_mode': 'state_dict',
         'controller': 'geometric approach-and-push; gripper closed',
         'label': 'eventual episode non-success by task timeout; not an H-step event',
         'temporal_features': {'temporal':'current + slope + population std over last 6 observations',
                               'temporal_rich':'current + net displacement + mean first difference + mean second difference + population std over last 6 observations'},
         'intervention': 'temporarily use exact simulator cube/tcp poses for 8 steps; illustrative sensing oracle',
         'prediction_threshold_for_f1': 'selected on validation windows per model',
         'calibration': '10 equal-width probability bins',
         'models': {spec['name']:{'family':spec['family'],
                   'hidden_layers':list(spec['hidden_layers'])
                       if 'hidden_layers' in spec else None,
                   'arma_orders':{'p':[1,2], 'q':[0,1]} if spec['family'] == 'arma_logistic' else None,
                   'feature_mode':spec['name']}
                   for spec in model_specs},
         'preprocessing':'StandardScaler fit on training windows for each model',
         'model_selection':('training-only episode-grouped CV selects model hyperparameters; '
                            'validation windows select each F1 threshold' if tune else
                            'fixed model settings; validation windows select each F1 threshold'),
         'hyperparameter_tuning': {
             'enabled':bool(tune),
             'method':'GridSearchCV with GroupKFold grouped by episode seed; select by training-only AUROC',
             'folds':cv_folds if tune else None,
             'candidate_settings_per_model':({'mlp':4, 'logistic_regression':4,
                                              'random_forest':4, 'arma_logistic':6}
                                             if tune else 1),
             'validation_role':'select F1 decision threshold only after fitting; not used for hyperparameter search',
             'selected':fitted_specs,
         },
         'random_state':42,
         'temporal_window': {'length':window, 'features':['slope','population_std','net_displacement','mean_first_difference','mean_second_difference'],
                             'computed_from_past_observations_only':True},
         'episode_bootstrap': {'resamples':500, 'seed':2026,
                               'confidence_interval':'percentile 95%; resample whole episodes'},
         'versions': package_versions
         }, indent=2))
    print('Models and prediction metrics saved to', out)


def evaluate(models_dir, out, episodes, seed_base, thresholds=(0.3, 0.5, 0.7), window=WINDOW):
    """Real closed-loop evaluation; tune threshold only on validation seed range."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_factory()
    model_modes = ['current', 'temporal', 'temporal_rich', 'temporal_large',
                   'logistic_current', 'logistic_temporal',
                   'random_forest_temporal', 'random_forest_rich']
    models = {m: joblib.load(Path(models_dir) / f'{m}.joblib')
              for m in model_modes if (Path(models_dir) / f'{m}.joblib').exists()}
    if not models:
        raise FileNotFoundError(f'No recognized predictor files in {models_dir}')
    results = {}
    try:
        conditions = [('no_intervention', None, None)] + [
            (f'{mode}_tau_{tau:.2f}', (models[mode], mode), tau)
            for mode in models for tau in thresholds]
        for name, predictor, tau in conditions:
            recs = []
            for j in range(episodes):
                seed = seed_base + j
                recs.append(episode(env, seed, sample_noise(seed), predictor,
                                    threshold=tau if tau is not None else 0.5,
                                    window=window, record=False))
            # Explicit cost is illustrative; adjust based on course project priorities.
            successes = int(sum(bool(r['success']) for r in recs))
            results[name] = {
                'episodes': len(recs), 'successes': successes,
                'failures': len(recs) - successes,
                'success_rate': successes / len(recs),
                'mean_steps': float(np.mean([r['steps'] for r in recs])),
                'mean_interventions': float(np.mean([r['interventions'] for r in recs])),
                'illustrative_cost': float(np.mean([10 * (not r['success']) +
                                0.5*r['interventions'] + 0.01*r['steps'] for r in recs]))}
            print(name, results[name])
    finally:
        env.close()
    (out / 'decision_metrics.json').write_text(json.dumps(results, indent=2))
    return results


def smoke():
    # Tests feature extraction, temporal windows, sample labeling and classification
    # without creating fake ManiSkill outcome metrics.
    fake = []
    rng = np.random.default_rng(1234)
    for i in range(80):
        success = i % 2 == 0
        trace = rng.normal(0, 0.02, (34, len(OBS_NAMES))).astype(np.float32)
        trace[:, 0] += np.linspace(0, 0.0 if success else 0.08, 34)
        fake.append({'seed': i, 'success': success, 'observations': trace})
    X, y, ids = dataset(fake, 'temporal')
    assert X.shape[1] == len(OBS_NAMES)*3 and len(X) == len(y)
    assert len(np.unique(y)) == 2 and len(np.unique(ids)) == 80
    model = Pipeline([('scale', StandardScaler()), ('mlp', MLPClassifier(
        hidden_layer_sizes=(8,), max_iter=100, random_state=42))])
    model.fit(X, y)
    print('PASS: feature/window/label/train pipeline smoke test (fabricated data, not a robotics result).')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect'); c.add_argument('--out', required=True)
    c.add_argument('--episodes', type=int, default=200); c.add_argument('--seed-base', type=int, default=0)
    t = sub.add_parser('train'); t.add_argument('--train', required=True)
    t.add_argument('--val', required=True); t.add_argument('--test', required=True)
    t.add_argument('--out', required=True); t.add_argument('--window', type=int, default=WINDOW)
    t.add_argument('--models', nargs='+', choices=['current','temporal','temporal_rich',
                   'temporal_large','logistic_current','logistic_temporal',
                   'random_forest_temporal','random_forest_rich','arma'])
    t.add_argument('--tune', action='store_true',
                   help='select hyperparameters with episode-grouped CV on training episodes only')
    t.add_argument('--cv-folds', type=int, default=3)
    e = sub.add_parser('evaluate'); e.add_argument('--models', required=True)
    e.add_argument('--out', required=True); e.add_argument('--episodes', type=int, default=40)
    e.add_argument('--seed-base', type=int, default=400000)
    e.add_argument('--thresholds', nargs='+', type=float, default=[0.3, 0.5, 0.7])
    sub.add_parser('smoke')
    args = p.parse_args()
    if args.cmd == 'collect': collect(args.out, args.episodes, args.seed_base)
    elif args.cmd == 'train': train(args.train, args.val, args.test, args.out,
                                    args.window, tune=args.tune, cv_folds=args.cv_folds,
                                    model_names=args.models)
    elif args.cmd == 'evaluate': evaluate(args.models, args.out, args.episodes, args.seed_base, args.thresholds)
    else: smoke()


if __name__ == '__main__':
    main()
