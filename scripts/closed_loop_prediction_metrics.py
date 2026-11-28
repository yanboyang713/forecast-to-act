#!/usr/bin/env python3
"""Summarize predictor scores emitted during real closed-loop test rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='Closed-loop run with decision and episode JSONL logs')
    parser.add_argument('--selection', help='Optional validation-only policy selection JSON')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run = Path(args.run)
    episodes = [json.loads(s) for s in (run / 'episode_results.jsonl').read_text().splitlines() if s]
    decisions = [json.loads(s) for s in (run / 'decision_log.jsonl').read_text().splitlines() if s]
    if args.selection:
        selection = json.loads(Path(args.selection).read_text())['selected']
    else:
        modes = json.loads((run / 'configuration.json').read_text())['modes']
        selection = {mode: {'policy': 'no_intervention', 'threshold': None} for mode in modes}
    labels = {int(r['seed']): int(not r['success']) for r in episodes if r['policy'] == 'no_intervention'}
    rows = [d for d in decisions if d['policy'] == 'no_intervention' and d.get('eligible')]
    result = {
        'source': str(run),
        'protocol': 'online shadow predictions logged during no-intervention closed-loop ManiSkill controller rollouts',
        'label': 'eventual episode non-success for the same rollout; not a fixed-horizon event',
        'episode_count': len(labels),
        'failed_episodes': sum(labels.values()),
        'scored_steps': len(rows),
        'thresholds_from_validation_policy_selection': bool(args.selection),
        'models': {},
    }
    for model, selected in selection.items():
        scores, y, groups = [], [], []
        for row in rows:
            value = row.get('shadow_raw_risks', {}).get(model)
            if value is None or int(row['seed']) not in labels:
                continue
            scores.append(float(value))
            y.append(labels[int(row['seed'])])
            groups.append(int(row['seed']))
        scores, y, groups = np.asarray(scores), np.asarray(y, dtype=int), np.asarray(groups)
        positive_episodes = sum(labels.get(seed, 0) for seed in set(groups.tolist()))
        negative_episodes = len(set(groups.tolist())) - positive_episodes
        entry = {'scored_steps': int(len(y)), 'positive_steps': int(y.sum()),
                 'negative_steps': int(len(y) - y.sum()), 'selected_policy': selected['policy'],
                 'selected_threshold': selected['threshold'],
                 'positive_episodes': int(positive_episodes), 'negative_episodes': int(negative_episodes)}
        if len(np.unique(y)) < 2:
            entry.update({'auroc': None, 'auprc': None, 'brier': None, 'f1': None,
                          'undefined_reason': 'only one outcome class in closed-loop test steps'})
        else:
            threshold = selected['threshold']
            unique_groups = np.unique(groups)
            rng = np.random.default_rng(20261128)
            boot_auroc = []
            for _ in range(500):
                sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
                indices = np.concatenate([np.flatnonzero(groups == episode) for episode in sampled_groups])
                if len(np.unique(y[indices])) == 2:
                    boot_auroc.append(float(roc_auc_score(y[indices], scores[indices])))
            entry.update({
                'auroc': float(roc_auc_score(y, scores)),
                'auroc_episode_bootstrap_95_ci': [float(np.quantile(boot_auroc, 0.025)),
                                                  float(np.quantile(boot_auroc, 0.975))] if boot_auroc else None,
                'auprc': float(average_precision_score(y, scores)),
                'brier': float(brier_score_loss(y, scores)),
                'f1': float(f1_score(y, scores >= threshold, zero_division=0)) if threshold is not None else None,
            })
        result['models'][model] = entry
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
