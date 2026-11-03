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
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import joblib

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
    if mode == 'current':
        return now
    if mode == 'temporal':
        slope = (window_data[-1] - window_data[0]) / (window - 1)
        variability = window_data.std(axis=0)
        return np.concatenate([now, slope, variability])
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
        return np.array([*delta, 1.0], dtype=np.float32)


def env_factory():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 - registers environments
    # Explicit one-env CPU backend keeps the dataset easy to inspect.
    return gym.make('PushCube-v1', num_envs=1, obs_mode='state_dict',
                    control_mode='pd_ee_delta_pos', sim_backend='physx_cpu')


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


def metrics(y, p):
    d = {'n_windows': len(y), 'failure_fraction': float(np.mean(y)),
         'brier': float(brier_score_loss(y, p))}
    if len(np.unique(y)) == 2:
        d['auroc'] = float(roc_auc_score(y, p))
        d['auprc'] = float(average_precision_score(y, p))
    else:
        d['auroc'] = None
        d['auprc'] = None
    return d


def train(train_file, val_file, test_file, out, window=WINDOW):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [np.load(p, allow_pickle=True)['records'].tolist()
            for p in [train_file, val_file, test_file]]
    ids = [set(x['seed'] for x in s) for s in sets]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError('Train/validation/test seeds overlap!')
    results = {}
    for mode in ['current', 'temporal']:
        trX, trY, _ = dataset(sets[0], mode, window)
        vaX, vaY, _ = dataset(sets[1], mode, window)
        teX, teY, _ = dataset(sets[2], mode, window)
        if len(np.unique(trY)) < 2:
            raise ValueError('Training labels contain only one class. Adjust perturbation or policy.')
        model = Pipeline([
            ('scale', StandardScaler()),
            ('mlp', MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300,
                                  early_stopping=True, random_state=42))])
        model.fit(trX, trY)
        proba = model.predict_proba(teX)[:, list(model.classes_).index(1)]
        results[mode] = {'test': metrics(teY, proba), 'train_windows': len(trY),
                         'val_windows': len(vaY)}
        joblib.dump(model, out / f'{mode}.joblib')
        print(mode, results[mode])
    (out / 'prediction_metrics.json').write_text(json.dumps(results, indent=2))
    (out / 'config.json').write_text(json.dumps({'window': window,
         'task': 'PushCube-v1', 'controller': 'pd_ee_delta_pos',
         'label': 'episode non-success by task timeout'}, indent=2))
    print('Models and prediction metrics saved to', out)


def evaluate(models_dir, out, episodes, seed_base, thresholds=(0.3, 0.5, 0.7), window=WINDOW):
    """Real closed-loop evaluation; tune threshold only on validation seed range."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_factory()
    models = {m: joblib.load(Path(models_dir) / f'{m}.joblib') for m in ['current', 'temporal']}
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
            results[name] = {
                'success_rate': float(np.mean([r['success'] for r in recs])),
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
    e = sub.add_parser('evaluate'); e.add_argument('--models', required=True)
    e.add_argument('--out', required=True); e.add_argument('--episodes', type=int, default=40)
    e.add_argument('--seed-base', type=int, default=400000)
    e.add_argument('--thresholds', nargs='+', type=float, default=[0.3, 0.5, 0.7])
    sub.add_parser('smoke')
    args = p.parse_args()
    if args.cmd == 'collect': collect(args.out, args.episodes, args.seed_base)
    elif args.cmd == 'train': train(args.train, args.val, args.test, args.out, args.window)
    elif args.cmd == 'evaluate': evaluate(args.models, args.out, args.episodes, args.seed_base, args.thresholds)
    else: smoke()


if __name__ == '__main__':
    main()
