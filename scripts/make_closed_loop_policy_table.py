#!/usr/bin/env python3
"""Generate a policy-outcome table from locked closed-loop test artifacts."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decision-metrics', required=True)
    ap.add_argument('--paired-results', required=True)
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='tab:closed-loop-policies')
    ap.add_argument('--selection-description', default='policies selected on validation rollouts by success rate; validation cost and intervention count break ties',
                    help='Accurate description of how the displayed policy thresholds were selected')
    ap.add_argument('--noise-mm', type=float, help='Fixed observation-noise level for this cohort')
    ap.add_argument('--seed-base', type=int, help='First matched test seed')
    args = ap.parse_args()
    decisions = json.loads(Path(args.decision_metrics).read_text())
    paired = json.loads(Path(args.paired_results).read_text())
    selection = json.loads(Path(args.selection).read_text())['selected']
    labels = {'current': 'MLP current', 'temporal': 'MLP temporal',
              'temporal_rich': 'MLP rich temporal', 'temporal_large': 'MLP large temporal',
              'logistic_current': 'Logistic current', 'logistic_temporal': 'Logistic temporal',
              'random_forest_temporal': 'Random Forest temporal',
              'random_forest_rich': 'Random Forest rich temporal',
              'arma': 'ARMA + logistic'}
    rows = []
    for model, chosen in selection.items():
        label = labels.get(model, model)
        name = chosen['policy']
        outcome = decisions[name]
        threshold = '--' if chosen['threshold'] is None else f"{chosen['threshold']:.2g}"
        delta = paired.get(name)
        if delta is None:
            change = '--'
        else:
            ci = delta['paired_95_ci_success_rate_difference']
            change = f"{delta['mean_success_rate_difference_vs_none']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
        rows.append(f"{label} & {threshold} & {outcome['successes']}/{outcome['episodes']} "
                    f"& {outcome['episodes'] - outcome['successes']} & {change} "
                    f"& {outcome['mean_interventions']:.2f} & {outcome['mean_steps']:.2f} "
                    f"& {outcome['illustrative_cost']:.3f} " + chr(92)*2)
    baseline = decisions['no_intervention']
    rows.append(f"No intervention & -- & {baseline['successes']}/{baseline['episodes']} "
                 f"& {baseline['episodes'] - baseline['successes']} & -- & 0.00 "
                 f"& {baseline['mean_steps']:.2f} & {baseline['illustrative_cost']:.3f} " + chr(92)*2)
    episodes = int(baseline['episodes'])
    cohort = ''
    if args.noise_mm is not None:
        cohort = f" Fixed observation noise: {args.noise_mm:g} mm."
    if args.seed_base is not None:
        cohort += f" Matched test seeds: {args.seed_base}--{args.seed_base + episodes - 1}."
    text = [r'\begin{table*}[t]', r'\centering', r'\scriptsize',
            rf'\caption{{Closed-loop ManiSkill test outcomes for {args.selection_description}.{cohort} Confidence intervals are paired episode bootstraps versus no intervention. Cost weights are illustrative.}}',
            rf'\label{{{args.label}}}', r'\resizebox{\textwidth}{!}{%',
            r'\begin{tabular}{lrrrlrrr}', r'\toprule',
            r'Model & Selected $\tau$ & Success & Failures & $\Delta$ success [95\% CI] & Interventions/ep. & Mean steps & Mean cost \\',
            r'\midrule', *rows, r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    Path(args.out).write_text('\n'.join(text) + '\n')


if __name__ == '__main__':
    main()
