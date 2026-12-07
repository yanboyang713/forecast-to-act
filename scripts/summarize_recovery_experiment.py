#!/usr/bin/env python3
"""Combine locked recovery-policy test results and a matched raw-pose comparator."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_run(path):
    path = Path(path)
    episodes = [json.loads(line) for line in (path / 'episode_results.jsonl').read_text().splitlines() if line]
    metrics = json.loads((path / 'decision_metrics.json').read_text())
    paired = json.loads((path / 'paired_results.json').read_text())
    by_policy = {}
    for row in episodes:
        by_policy.setdefault(row['policy'], {})[int(row['seed'])] = row
    return metrics, paired, by_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--filtered-run', required=True)
    parser.add_argument('--raw-run', required=True)
    parser.add_argument('--replication-run')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    filtered_metrics, filtered_paired, filtered_rows = read_run(args.filtered_run)
    raw_metrics, raw_paired, raw_rows = read_run(args.raw_run)
    base = filtered_rows['no_intervention']
    raw_base = raw_rows['no_intervention']
    shared = sorted(set(base) & set(raw_base))
    if len(shared) != len(base) or any(base[s]['success'] != raw_base[s]['success'] for s in shared):
        raise ValueError('Raw and filtered arms do not share identical no-intervention seed outcomes')

    filter_name = 'logistic_temporal_tau_0.5'
    filtered = filtered_rows[filter_name]
    raw = raw_rows[filter_name]
    differences = np.asarray([
        int(filtered[s]['success']) - int(raw[s]['success']) for s in shared
    ], dtype=float)
    rng = np.random.default_rng(807)
    boot = np.asarray([
        differences[rng.integers(0, len(differences), len(differences))].mean()
        for _ in range(20000)
    ])
    summary = {
        'protocol': {
            'environment': 'ManiSkill PushCube-v1 with SAPIEN CPU PhysX',
            'fixed_observation_noise_mm': 25,
            'test_seed_range': [min(shared), max(shared)],
            'episodes': len(shared),
            'decision_rule': 'stage_stall_guard',
            'stall_confirmations': 2,
            'recovery': 'reapproach; mean of latest 3 noisy cube/TCP poses during the reset approach, capped at 25 steps, with existing 8-step cooldown',
            'thresholds': 'validation-locked model-specific thresholds; see locked_selection_stall2.json',
        },
        'baseline': {
            'successes': filtered_metrics['no_intervention']['successes'],
            'failures': len(shared) - filtered_metrics['no_intervention']['successes'],
            'mean_steps': filtered_metrics['no_intervention']['mean_steps'],
            'illustrative_cost': filtered_metrics['no_intervention']['illustrative_cost'],
        },
        'filtered_model_policies': {},
        'raw_recovery_logistic_temporal': {
            'successes': raw_metrics[filter_name]['successes'],
            'failures': len(shared) - raw_metrics[filter_name]['successes'],
            'mean_interventions_per_episode': raw_metrics[filter_name]['mean_interventions'],
            'rescued': raw_paired[filter_name]['rescued'],
            'harmed': raw_paired[filter_name]['harmed'],
            'paired_success_difference': raw_paired[filter_name]['mean_success_rate_difference_vs_none'],
            'paired_success_95_ci': raw_paired[filter_name]['paired_95_ci_success_rate_difference'],
        },
        'filtered_vs_raw_logistic_temporal': {
            'paired_success_difference': float(differences.mean()),
            'policies_with_higher_success': int(np.sum(differences > 0)),
            'policies_with_lower_success': int(np.sum(differences < 0)),
            'ties': int(np.sum(differences == 0)),
            'episode_bootstrap_95_ci': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        },
        'notes': [
            'All active policy effects are paired by reset seed; trajectories may diverge after intervention.',
            'Cost weights are illustrative, not deployment-calibrated.',
            'The logistic temporal threshold was selected on a 100-episode closed-loop validation sweep; the other model cutoffs were selected in the earlier validation F1 search. Cross-model rankings are exploratory because cutoff objectives and validation sample sizes were not identical.',
        ],
    }
    if args.replication_run:
        replication_metrics, replication_paired, replication_rows = read_run(args.replication_run)
        key = 'logistic_temporal_tau_0.5'
        base = replication_metrics['no_intervention']
        active = replication_metrics[key]
        effect = replication_paired[key]
        baseline_rows = replication_rows['no_intervention']
        active_rows = replication_rows[key]
        summary['independent_logistic_temporal_replication'] = {
            'source': args.replication_run,
            'episodes': active['episodes'],
            'seed_base': min(replication_rows['no_intervention']),
            'baseline_successes': base['successes'],
            'baseline_failures': base['episodes'] - base['successes'],
            'policy_successes': active['successes'],
            'policy_failures': active['episodes'] - active['successes'],
            'mean_interventions_per_episode': active['mean_interventions'],
            'episodes_with_intervention': sum(row['interventions'] > 0 for row in active_rows.values()),
            'interventions_on_baseline_success_episodes': sum(
                row['interventions'] > 0 and baseline_rows[seed]['success']
                for seed, row in active_rows.items()
            ),
            'rescued': effect['rescued'],
            'harmed': effect['harmed'],
            'paired_success_difference': effect['mean_success_rate_difference_vs_none'],
            'paired_success_95_ci': effect['paired_95_ci_success_rate_difference'],
        }
    for name, row in filtered_metrics.items():
        if name == 'no_intervention':
            continue
        effect = filtered_paired[name]
        summary['filtered_model_policies'][name] = {
            'successes': row['successes'],
            'failures': row['episodes'] - row['successes'],
            'mean_interventions_per_episode': row['mean_interventions'],
            'mean_steps': row['mean_steps'],
            'illustrative_cost': row['illustrative_cost'],
            'rescued': effect['rescued'],
            'harmed': effect['harmed'],
            'paired_success_difference': effect['mean_success_rate_difference_vs_none'],
            'paired_success_95_ci': effect['paired_95_ci_success_rate_difference'],
            'paired_cost_difference': effect['mean_cost_difference_vs_none'],
            'paired_cost_95_ci': effect['paired_95_ci_cost_difference'],
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
