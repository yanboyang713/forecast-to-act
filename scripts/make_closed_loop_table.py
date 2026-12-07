#!/usr/bin/env python3
"""Build a closed-loop policy-outcome table from measured JSON artifacts."""
import argparse
import json
from pathlib import Path


def fmt_paired_ci(entry):
    if not entry:
        return '--'
    value = 100 * entry['mean_success_rate_difference_vs_none']
    ci = [100 * x for x in entry['paired_95_ci_success_rate_difference']]
    return f"{value:+.0f} [{ci[0]:+.0f}, {ci[1]:+.0f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--decision-metrics', required=True)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--paired-results', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    decisions = json.loads(Path(args.decision_metrics).read_text())
    selection = json.loads(Path(args.selection).read_text())['selected']
    paired = json.loads(Path(args.paired_results).read_text())
    labels = {
        'current': 'MLP current',
        'temporal': 'MLP temporal',
        'temporal_rich': 'MLP rich temporal',
        'temporal_large': 'MLP large temporal',
        'logistic_current': 'Logistic current',
        'logistic_temporal': 'Logistic temporal',
        'random_forest_temporal': 'Random Forest temporal',
        'random_forest_rich': 'Random Forest rich',
        'arma': 'ARMA + logistic',
    }
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\caption{Closed-loop policy outcomes on the matched 100-seed test cohort. Success differences and percentile intervals are paired by reset seed; trajectories may diverge after intervention. Cost weights are illustrative.}',
        r'\label{tab:closed-loop}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lrrrrrrrr}',
        r'\toprule',
        r'Model & $\tau$ & Success & Failures & Rescued/harmed & Interventions/ep. & Mean steps & Cost & $\Delta$ success (pp) [95\% CI] \\',
        r'\midrule',
    ]
    for key, label in labels.items():
        picked = selection[key]
        policy = decisions[picked['policy']]
        effect = paired.get(picked['policy'], {})
        threshold = ('--' if picked['threshold'] is None
                     else f"{picked['threshold']:.2f}")
        rescued_harmed = f"{effect.get('rescued', '--')}/{effect.get('harmed', '--')}"
        row = (
            f"{label} & {threshold} & {policy['successes']}/{policy['episodes']} "
            f"& {policy['episodes'] - policy['successes']} & {rescued_harmed} "
            f"& {policy['mean_interventions']:.2f} & {policy['mean_steps']:.2f} "
            f"& {policy['illustrative_cost']:.3f} & {fmt_paired_ci(effect)} "
            + chr(92) * 2
        )
        lines.append(row)
    baseline = decisions['no_intervention']
    lines.extend([
        r'\midrule',
        f"No intervention & -- & {baseline['successes']}/{baseline['episodes']} "
        f"& {baseline['episodes'] - baseline['successes']} & -- & 0.00 "
        f"& {baseline['mean_steps']:.2f} & {baseline['illustrative_cost']:.3f} & -- "
        + chr(92) * 2,
        r'\bottomrule',
        r'\end{tabular}}',
        r'\end{table*}',
    ])
    Path(args.out).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
