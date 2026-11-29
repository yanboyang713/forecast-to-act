#!/usr/bin/env python3
"""Summarize 10-bin ECE from online no-intervention shadow scores."""
import argparse
import json
from pathlib import Path

import numpy as np


def equal_width_ece(labels, probabilities, bins=10):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    detail = []
    ece = 0.0
    for index in range(bins):
        mask = ((probabilities >= edges[index]) &
                (probabilities < edges[index + 1]))
        if index == bins - 1:
            mask |= probabilities == 1.0
        count = int(mask.sum())
        if count:
            mean_probability = float(probabilities[mask].mean())
            outcome_rate = float(labels[mask].mean())
            contribution = count / len(labels) * abs(mean_probability - outcome_rate)
            ece += contribution
        else:
            mean_probability = None
            outcome_rate = None
            contribution = 0.0
        detail.append({
            'bin': index,
            'lower': float(edges[index]),
            'upper': float(edges[index + 1]),
            'count': count,
            'mean_probability': mean_probability,
            'outcome_rate': outcome_rate,
            'ece_contribution': float(contribution),
        })
    return float(ece), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--out-json', required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)

    episode_labels = {}
    for line in (run / 'episode_results.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['policy'] == 'no_intervention':
            episode_labels[int(row['seed'])] = int(not row['success'])

    predictions = {}
    for line in (run / 'decision_log.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['policy'] != 'no_intervention':
            continue
        label = episode_labels[int(row['seed'])]
        for model, probability in row['shadow_raw_risks'].items():
            predictions.setdefault(model, {'labels': [], 'probabilities': []})
            predictions[model]['labels'].append(label)
            predictions[model]['probabilities'].append(float(probability))

    models = {}
    for model, values in predictions.items():
        ece, detail = equal_width_ece(values['labels'], values['probabilities'])
        models[model] = {
            'ece_10': ece,
            'scored_steps': len(values['labels']),
            'bins': detail,
        }
    output = {
        'source_run': str(run),
        'protocol': 'Online shadow probabilities from no-intervention closed-loop rollouts; each scored control step inherits its episode eventual-outcome label.',
        'calibration_error': 'Expected calibration error: weighted absolute gap between mean predicted probability and empirical outcome frequency in 10 equal-width bins over [0, 1].',
        'unit': 'control step; observations are clustered by episode, so ECE is descriptive and no confidence interval is reported.',
        'episodes': len(episode_labels),
        'failed_episodes': sum(episode_labels.values()),
        'models': models,
    }
    destination = Path(args.out_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({key: value['ece_10'] for key, value in models.items()}, indent=2))


if __name__ == '__main__':
    main()
