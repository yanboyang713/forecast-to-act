#!/usr/bin/env python3
"""Supplementary experiments for yanboyang713/forecast-to-act.

Place beside upstream experiment.py. Does not change the original implementation,
model files, or historical reported results. Needs numpy, scikit-learn, joblib;
ManiSkill is required only by the `evaluate` and `test` commands.

Run `python forecast_extensions.py --help` for commands.
"""
from __future__ import annotations
import argparse
import json
import math
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, f1_score)

import experiment as core

MODES = ('current', 'temporal', 'temporal_rich', 'temporal_large')
SCORING_END = 29  # Upstream model training uses steps 5..29 inclusive.
FAIL_COST = 10.0
INTERVENTION_COST = 0.5
STEP_COST = 0.01


def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_records(path):
    return np.load(path, allow_pickle=True)['records'].tolist()


def load_models(path, requested=MODES):
    path = Path(path)
    models = {}
    for mode in requested:
        f = path / f'{mode}.joblib'
        if not f.exists():
            raise FileNotFoundError(f'Missing trained model: {f}')
        models[mode] = joblib.load(f)
    return models


def positive_prob(model, feature):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError('Expected positive class 1 for non-success')
    return float(model.predict_proba(np.asarray(feature)[None, :])[0, classes.index(1)])


def sigmoid(x):
    return float(1 / (1 + np.exp(-np.clip(x, -50, 50))))


def logit(p):
    p = float(np.clip(p, 1e-7, 1 - 1e-7))
    return math.log(p / (1 - p))


def calibrate_risk(p, calibrator):
    if calibrator is None:
        return float(p)
    return float(calibrator.predict_proba([[logit(p)]])[0, 1])


def transformed_risk(raw, calibrator=None, variant='raw', noise_rng=None):
    """Logit perturbations have interpretable, reproducible effect sizes.

    These are *stress tests*, not assumed empirical sensor-noise models.
    """
    p = calibrate_risk(raw, calibrator) if variant.startswith('calibrated') else raw
    if variant in ('raw', 'calibrated'):
        return float(p)
    if variant == 'bias_up':
        return sigmoid(logit(p) + 0.75)
    if variant == 'bias_down':
        return sigmoid(logit(p) - 0.75)
    if variant == 'noise':
        if noise_rng is None:
            raise ValueError('noise variant requires per-episode RNG')
        return sigmoid(logit(p) + float(noise_rng.normal(0, 0.75)))
    raise ValueError(f'Unknown risk variant: {variant}')


def safe_scores(y, p, cutoff=0.5):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if len(y) == 0:
        return {'n': 0, 'positive': 0, 'auroc': None, 'auprc': None,
                'brier': None, 'f1': None, 'ece_10': None}
    out = {'n': int(len(y)), 'positive': int(y.sum()),
           'auroc': float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
           'auprc': float(average_precision_score(y, p)) if len(set(y)) == 2 else None,
           'brier': float(brier_score_loss(y, p)),
           'f1': float(f1_score(y, p >= cutoff, zero_division=0)),
           'ece_10': float(core.calibration_error(y, p, bins=10))}
    return out


def score_at_step(rec, models, step, window=core.WINDOW):
    obs = rec['observations']
    # Episode must still be running at the selected decision time. Report
    # eligibility counts, since later steps introduce survival selection.
    if obs is None or len(obs) <= step or step < window - 1:
        return None
    history = obs[step - window + 1:step + 1]
    return {mode: positive_prob(model, core.input_for_model(history, mode, window))
            for mode, model in models.items()}


def paired_bootstrap_difference(y, p1, p2, metric='auroc', n_boot=1000, seed=2026):
    """Paired resampling of independent *episodes* at the same time point.

    `p1` and `p2` must be predictions for exactly the same episode ordering.
    """
    y = np.asarray(y, dtype=int)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    if not (len(y) == len(p1) == len(p2)):
        raise ValueError('Paired arrays have different lengths')
    scores = []
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        if metric in ('auroc', 'auprc') and len(np.unique(y[ix])) != 2:
            continue
        a = safe_scores(y[ix], p1[ix])[metric]
        b = safe_scores(y[ix], p2[ix])[metric]
        if a is not None and b is not None:
            scores.append(b - a)
    return {'metric': metric, 'difference': 'candidate_minus_reference',
            'lower_95': float(np.quantile(scores, .025)) if scores else None,
            'upper_95': float(np.quantile(scores, .975)) if scores else None,
            'valid_resamples': len(scores)}


def analyze_prediction(records, models, anchors, reference='current',
                       threshold=.5, n_boot=1000):
    if reference not in models:
        raise ValueError('Reference model was not loaded')
    result = {'label': 'eventual episode non-success, not H-step failure',
              'warnings': ['Later anchor-time samples exclude episodes that already ended',
                           'Sparse per-noise groups can lack both outcome classes'],
              'anchors': {}, 'false_alert_diagnostic': {}}
    for step in anchors:
        entries = []
        for rec in records:
            risks = score_at_step(rec, models, step)
            if risks is not None:
                entries.append((rec, risks))
        y = np.array([int(not rec['success']) for rec, _ in entries], dtype=int)
        recs_by_seed = [int(rec['seed']) for rec, _ in entries]
        scores = {m: np.array([risk[m] for _, risk in entries], float)
                  for m in models}
        anchor = {'step': int(step), 'eligible_episodes': len(entries),
                  'excluded_early_terminated': len(records) - len(entries),
                  'eligible_seeds': recs_by_seed,
                  'models': {m: safe_scores(y, p, threshold) for m, p in scores.items()},
                  'by_noise_mm': {}, 'paired_vs_reference': {}}
        for noise in sorted({float(rec['noise']) for rec, _ in entries}):
            subset = np.array([i for i, (rec, _) in enumerate(entries)
                               if abs(float(rec['noise']) - noise) < 1e-9], dtype=int)
            anchor['by_noise_mm'][str(round(noise * 1000, 3))] = {
                m: safe_scores(y[subset], p[subset], threshold)
                for m, p in scores.items()}
        for mode, p in scores.items():
            if mode != reference and len(y):
                anchor['paired_vs_reference'][mode] = {
                    metric: paired_bootstrap_difference(y, scores[reference], p,
                                                        metric, n_boot=n_boot)
                    for metric in ['auroc', 'auprc', 'brier']}
        result['anchors'][str(step)] = anchor

    # Early-warning analysis records alert coverage and false alerts at a
    # common fixed threshold, NOT as evidence of future-event lead time.
    always_alert = {'failed_alerted': 0, 'success_alerted': 0}
    by_model = {m: {'failed_alerted': 0, 'success_alerted': 0,
                     'failed_eligible': 0, 'success_eligible': 0,
                     'first_alert_steps': []} for m in models}
    for rec in records:
        max_step = min(len(rec['observations']) - 1, SCORING_END)
        if max_step < core.WINDOW - 1:
            continue
        outcome = 'success' if rec['success'] else 'failed'
        always_alert['success_alerted' if rec['success'] else 'failed_alerted'] += 1
        for mode, model in models.items():
            d = by_model[mode]
            d[f'{outcome}_eligible'] += 1
            first = None
            for step in range(core.WINDOW-1, max_step+1):
                f = core.input_for_model(rec['observations'][:step+1], mode)
                if positive_prob(model, f) >= threshold:
                    first = step
                    break
            if first is not None:
                d[f'{outcome}_alerted'] += 1
                d['first_alert_steps'].append(first)
    result['false_alert_diagnostic'] = {
        'threshold': threshold, 'always_alert_baseline': always_alert,
        'models': by_model,
        'note': 'First alert is not a physical-failure lead time; report coverage and false-alert burden.'}
    return result


def fit_calibrators(models, records, window=core.WINDOW):
    """Fit sigmoid calibration using independent validation trajectories.

    Each episode contributes equal *total* weight across its eligible windows.
    Never fit calibration on prediction test or closed-loop evaluation seeds.
    """
    out = {}
    for mode, model in models.items():
        xx, yy, weights = [], [], []
        for rec in records:
            if len(rec['observations']) < window:
                continue
            stop = min(len(rec['observations']), SCORING_END + 1)
            ps = [positive_prob(model, core.input_for_model(
                rec['observations'][:step + 1], mode, window))
                  for step in range(window - 1, stop)]
            n = len(ps)
            xx.extend([[logit(p)] for p in ps])
            yy.extend([int(not rec['success'])] * n)
            weights.extend([1.0 / n] * n)
        if len(set(yy)) < 2:
            raise ValueError('Calibration validation set needs both outcome classes')
        calibrator = LogisticRegression(max_iter=500)
        calibrator.fit(np.asarray(xx), np.asarray(yy), sample_weight=np.asarray(weights))
        out[mode] = calibrator
    return out


def load_calibrators(path, modes):
    if path is None:
        return {m: None for m in modes}
    return {m: joblib.load(Path(path) / f'{m}_calibration.joblib') for m in modes}


def one_rollout(env, seed, models, mode=None, threshold=.5,
                intervention='reapproach', variant='raw', calibrators=None,
                cooldown_steps=8, window=core.WINDOW, log_shadow=True):
    """Run actual simulator trajectory using upstream controller and pose features.

    reapproach: reset controller's geometric approach stage, so it physically
    moves behind the cube before attempting the push again using *noisy* state.
    oracle: original privileged eight-step noiseless state substitution.
    oracle_reapproach: reset approach and use exact cube/TCP poses during
    recovery. This is a privileged diagnostic, not a deployable policy.

    No interventions are triggered after step 29 because the predictors were
    trained/evaluated exclusively on windows ending at steps 5..29.
    """
    noise = core.sample_noise(seed)
    sensing_rng = np.random.default_rng(seed + 9173)
    corruption_rng = np.random.default_rng(seed + 177131)
    obs, _ = env.reset(seed=int(seed))
    controller = core.PushController()
    hist = deque(maxlen=window)
    active = 0
    n_interventions = 0
    decisions = []
    success = False
    steps = 0
    for t in range(core.MAX_STEPS):
        cube, goal, tcp = core.poses(obs)
        measurement_error = sensing_rng.normal(0, noise, (2, 3))
        noisy_cube, noisy_tcp = cube + measurement_error[0], tcp + measurement_error[1]
        hist.append(core.features(noisy_cube, goal, noisy_tcp))
        can_score = t >= window - 1 and t <= SCORING_END
        eligible = can_score and active == 0
        scores = {}
        if can_score and (log_shadow or mode is not None):
            targets = models if log_shadow else {mode: models[mode]}
            for other, model in targets.items():
                f = core.input_for_model(hist, other, window)
                scores[other] = positive_prob(model, f)
        raw_risk = scores.get(mode) if mode is not None else None
        risk = None
        if raw_risk is not None and eligible:
            cal = None if calibrators is None else calibrators.get(mode)
            risk = transformed_risk(raw_risk, cal, variant, corruption_rng)
        action = 'continue'
        if mode is not None and eligible and risk is not None and risk >= threshold:
            n_interventions += 1
            active = cooldown_steps
            if intervention == 'reapproach':
                # Existing controller autonomously moves to the approach pose
                # before attempting its push; never inject exact simulator state.
                controller.stage = 0
                action = 'reapproach'
            elif intervention == 'oracle_reapproach':
                # Diagnostic upper bound: use ground-truth pose inputs while
                # the same controller re-approaches and pushes again.
                controller.stage = 0
                action = 'oracle_reapproach'
            elif intervention == 'oracle':
                action = 'oracle_state_correction'
            else:
                raise ValueError(intervention)
        if can_score:
            decisions.append({'seed': int(seed), 't': int(t), 'noise_mm': noise*1000,
                              'policy_model': mode, 'threshold': threshold if mode else None,
                              'risk_variant': variant, 'recovery': intervention,
                              'eligible': bool(eligible), 'raw_risk': raw_risk,
                              'decision_risk': risk, 'shadow_raw_risks': scores,
                              'counterfactual_votes_at_0_5': {
                                  k: ('intervene' if v >= .5 else 'continue')
                                  for k, v in scores.items()},
                              'action': action,
                              'recovery_state_source': (
                                  'ground_truth' if intervention in ('oracle', 'oracle_reapproach') and active > 0
                                  else 'noisy_observation'),
                              'stage_after_decision': int(controller.stage)})
        # Re-approach uses noisy observations unless it is explicitly the
        # privileged oracle diagnostic. State substitution lasts cooldown_steps.
        use_ground_truth = intervention in ('oracle', 'oracle_reapproach') and active > 0
        use_cube, use_tcp = (cube, tcp) if use_ground_truth else (noisy_cube, noisy_tcp)
        cmd = controller.act(use_cube, goal, use_tcp).reshape(1, -1)
        obs, _, terminated, truncated, info = env.step(cmd)
        steps = t + 1
        success = core.scalar(info.get('success', False))
        if active:
            active -= 1
        if success or core.scalar(terminated) or core.scalar(truncated):
            break
    cost = FAIL_COST * int(not success) + INTERVENTION_COST*n_interventions + STEP_COST*steps
    return {'seed': int(seed), 'noise_mm': noise*1000, 'success': bool(success),
            'steps': int(steps), 'interventions': int(n_interventions),
            'cost': float(cost), 'decisions': decisions}


def evaluate_rollouts(models, episodes, seed_base, thresholds, intervention='reapproach',
                      variant='raw', calibrators=None, only_selected=None, env=None):
    """Use same seeds/noise assignment for every policy; no claims of state-wise
    counterfactual effect once policies diverge in physical state.
    """
    owns_env = env is None
    if owns_env:
        env = core.env_factory()
    policies = [('no_intervention', None, None)]
    if only_selected is None:
        for mode in models:
            for threshold in thresholds:
                policies.append((f'{mode}_tau_{threshold:g}', mode, float(threshold)))
    else:
        for mode, threshold in only_selected.items():
            if threshold is not None:
                policies.append((f'{mode}_tau_{float(threshold):g}', mode, float(threshold)))
    summaries = {}
    all_records = []
    all_decisions = []
    try:
        for name, mode, threshold in policies:
            recs = []
            for idx in range(episodes):
                seed = seed_base + idx
                row = one_rollout(env, seed, models, mode, threshold if threshold is not None else .5,
                                  intervention=intervention, variant=variant,
                                  calibrators=calibrators)
                recs.append({k:v for k,v in row.items() if k != 'decisions'})
                for dec in row['decisions']:
                    dec['policy'] = name
                    all_decisions.append(dec)
            all_records.extend([dict(policy=name, **r) for r in recs])
            summaries[name] = {
                'episodes': len(recs), 'successes': sum(x['success'] for x in recs),
                'success_rate': float(np.mean([x['success'] for x in recs])),
                'mean_interventions': float(np.mean([x['interventions'] for x in recs])),
                'mean_steps': float(np.mean([x['steps'] for x in recs])),
                'illustrative_cost': float(np.mean([x['cost'] for x in recs])),
                'failure_cost': FAIL_COST, 'intervention_cost': INTERVENTION_COST,
                'step_cost': STEP_COST, 'recovery': intervention, 'risk_variant': variant}
            print(name, summaries[name], flush=True)
    finally:
        if owns_env:
            env.close()
    return summaries, all_records, all_decisions


def selection_from_validation(metrics, modes):
    """Policies chosen on validation rollouts only, with no-intervention allowed."""
    baseline = metrics['no_intervention']
    result = {}
    for mode in modes:
        candidates = [('no_intervention', baseline)]
        candidates.extend((key,val) for key,val in metrics.items()
                          if key.startswith(f'{mode}_tau_'))
        best_key, best = min(candidates, key=lambda x:
                             (x[1]['illustrative_cost'], -x[1]['success_rate']))
        result[mode] = {'policy': best_key,
                        'threshold': None if best_key == 'no_intervention'
                        else float(best_key.split('_tau_')[-1]),
                        'validation_cost': best['illustrative_cost']}
    return result


def paired_rollout_analysis(records, reference='no_intervention'):
    """Episode-level paired outcomes and same-state shadow decision disagreements.

    Different policy trajectories diverge after intervention; comparisons of
    final cost by common seed are paired scenarios, not action causal effects.
    """
    by_policy = {}
    for r in records:
        by_policy.setdefault(r['policy'], {})[r['seed']] = r
    baseline = by_policy[reference]
    out = {}
    for name, cases in by_policy.items():
        if name == reference: continue
        shared = sorted(set(baseline) & set(cases))
        differences = np.array([cases[s]['cost'] - baseline[s]['cost'] for s in shared])
        helped = sum(not baseline[s]['success'] and cases[s]['success'] for s in shared)
        harmed = sum(baseline[s]['success'] and not cases[s]['success'] for s in shared)
        success_diff = np.array([int(cases[s]['success']) - int(baseline[s]['success'])
                                 for s in shared], dtype=float)
        rng = np.random.default_rng(2026)
        boot_cost, boot_success = [], []
        for _ in range(1000):
            if not shared: break
            ix = rng.integers(0, len(shared), len(shared))
            boot_cost.append(float(np.mean(differences[ix])))
            boot_success.append(float(np.mean(success_diff[ix])))
        out[name] = {'matched_seeds':len(shared), 'rescued':helped, 'harmed':harmed,
                     'mean_cost_difference_vs_none':float(np.mean(differences)) if len(shared) else None,
                     'mean_success_rate_difference_vs_none':float(np.mean(success_diff)) if len(shared) else None,
                     'paired_95_ci_cost_difference':
                         [float(np.quantile(boot_cost, .025)), float(np.quantile(boot_cost, .975))]
                         if boot_cost else None,
                     'paired_95_ci_success_rate_difference':
                         [float(np.quantile(boot_success, .025)), float(np.quantile(boot_success, .975))]
                         if boot_success else None,
                     'n_policy_wins_on_cost':int(np.sum(differences < -1e-9)),
                     'n_policy_loses_on_cost':int(np.sum(differences > 1e-9))}
    return out


def disagreement_analysis(decisions):
    """Compare all model scores on IDENTICAL no-intervention trajectory states."""
    ds = [d for d in decisions if d['policy']=='no_intervention' and d['eligible']]
    counts = {}
    by_seed = {}
    for d in ds:
        votes = d['counterfactual_votes_at_0_5']
        if not votes: continue
        values = set(votes.values())
        disagree = len(values) > 1
        by_seed.setdefault(d['seed'], []).append(disagree)
        for mode, action in votes.items():
            counts.setdefault(mode, {'intervene_votes': 0, 'observations': 0})
            counts[mode]['observations'] += 1
            counts[mode]['intervene_votes'] += int(action == 'intervene')
    n = len([d for d in ds if d['counterfactual_votes_at_0_5']])
    return {'shared_states': n, 'threshold':0.5,
            'different_action_rate': (sum(sum(v) for v in by_seed.values())/n if n else None),
            'episodes_with_disagreement':sum(any(v) for v in by_seed.values()),
            'eligible_episodes':len(by_seed), 'by_model':counts,
            'note':'Shadow actions are predictions on the same states, not executed outcomes.'}


def save_rollouts(out, summaries, records, decisions):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / 'decision_metrics.json', summaries)
    dump_json(out / 'paired_results.json', paired_rollout_analysis(records))
    dump_json(out / 'shadow_decision_disagreements.json', disagreement_analysis(decisions))
    with (out / 'episode_results.jsonl').open('w') as f:
        for rec in records: f.write(json.dumps(rec) + '\n')
    with (out / 'decision_log.jsonl').open('w') as f:
        for dec in decisions: f.write(json.dumps(dec) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    pr = subs.add_parser('prediction', help='Equal-time prediction metrics and paired bootstrap intervals')
    pr.add_argument('--models', required=True)
    pr.add_argument('--dataset', required=True)
    pr.add_argument('--out', required=True)
    pr.add_argument('--anchors', type=int, nargs='+', default=[5,10,15])
    pr.add_argument('--n-boot', type=int, default=1000)
    ca = subs.add_parser('calibrate', help='Fit sigmoid recalibrators on predictor validation episodes')
    ca.add_argument('--models', required=True)
    ca.add_argument('--validation', required=True)
    ca.add_argument('--out', required=True)
    ev = subs.add_parser('evaluate', help='Evaluate all models using fresh ManiSkill rollouts')
    ev.add_argument('--models', required=True)
    ev.add_argument('--out', required=True)
    ev.add_argument('--seed-base', type=int, required=True)
    ev.add_argument('--episodes', type=int, required=True)
    ev.add_argument('--thresholds', type=float, nargs='+', default=[.2,.35,.5,.65])
    ev.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    ev.add_argument('--intervention', choices=['oracle','reapproach','oracle_reapproach'], default='reapproach')
    ev.add_argument('--variant', choices=['raw','calibrated','bias_up','bias_down','noise'], default='raw')
    ev.add_argument('--calibrators')
    se = subs.add_parser('select', help='Select best policy per model on ONLY the validation output')
    se.add_argument('--validation-metrics', required=True)
    se.add_argument('--out', required=True)
    te = subs.add_parser('test', help='Run locked, validation-selected policies on fresh seeds')
    te.add_argument('--models', required=True)
    te.add_argument('--selection', required=True)
    te.add_argument('--out', required=True)
    te.add_argument('--seed-base', type=int, required=True)
    te.add_argument('--episodes', type=int, required=True)
    te.add_argument('--calibrators')
    args = parser.parse_args()
    if args.command == 'prediction':
        models = load_models(args.models)
        d = analyze_prediction(load_records(args.dataset), models, args.anchors, n_boot=args.n_boot)
        dump_json(args.out, d)
    elif args.command == 'calibrate':
        models = load_models(args.models)
        calibrators = fit_calibrators(models, load_records(args.validation))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        for mode, model in calibrators.items():
            joblib.dump(model, Path(args.out)/f'{mode}_calibration.joblib')
        dump_json(Path(args.out)/'README_calibration.json', {
            'trained_on': args.validation,
            'method':'sigmoid logistic on model log-odds, inverse-window-count episode weights',
            'warning':'Only a few failed validation episodes; calibration estimates are uncertain.'})
    elif args.command == 'evaluate':
        models = load_models(args.models, args.modes)
        calibrators = load_calibrators(args.calibrators, models)
        if args.variant == 'calibrated' and not args.calibrators:
            parser.error('--variant calibrated requires --calibrators')
        summaries, records, decisions = evaluate_rollouts(
            models, args.episodes, args.seed_base, args.thresholds,
            intervention=args.intervention, variant=args.variant,
            calibrators=calibrators)
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'configuration.json', {
            'models':args.models, 'seed_base':args.seed_base, 'episodes':args.episodes,
            'intervention':args.intervention, 'risk_variant':args.variant,
            'calibrators':args.calibrators, 'thresholds':args.thresholds,
            'note':'For validation selection, run `select` on these saved metrics.'})
    elif args.command == 'select':
        metrics = json.loads(Path(args.validation_metrics).read_text())
        available_modes = [m for m in MODES if any(k.startswith(m + '_tau_') for k in metrics)]
        if not available_modes:
            raise ValueError('No model threshold candidates found in validation results')
        chosen = selection_from_validation(metrics, available_modes)
        variants = {(x['recovery'], x['risk_variant']) for x in metrics.values()}
        if len(variants) != 1:
            raise ValueError('Expected same recovery/variant for all validation policies')
        intervention, variant = next(iter(variants))
        dump_json(args.out, {'selected':chosen,'models':available_modes,
                             'intervention':intervention,'variant':variant,
                             'validation_metrics':args.validation_metrics,
                             'selection':'lowest validation cost; no intervention is eligible'})
    elif args.command == 'test':
        selection = json.loads(Path(args.selection).read_text())
        models = load_models(args.models, selection['models'])
        calibrators = load_calibrators(args.calibrators, models)
        if selection['variant'] == 'calibrated' and not args.calibrators:
            parser.error('Selected calibrated policy requires --calibrators')
        # All selected thresholds are fixed by the validation-selection file.
        chosen = {m:v['threshold'] for m,v in selection['selected'].items()}
        summaries, records, decisions = evaluate_rollouts(
            models, args.episodes, args.seed_base, [], intervention=selection['intervention'],
            variant=selection['variant'],calibrators=calibrators, only_selected=chosen)
        save_rollouts(args.out, summaries, records, decisions)
        dump_json(Path(args.out)/'locked_test_configuration.json', {
            'selection':args.selection,'seed_base':args.seed_base,'episodes':args.episodes,
            'note':'Do not re-tune thresholds on held-out test metrics.'})

if __name__ == '__main__':
    main()
