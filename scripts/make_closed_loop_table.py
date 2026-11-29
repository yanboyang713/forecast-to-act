#!/usr/bin/env python3
"""Build the report table from closed-loop test JSON only."""
import argparse
import json
from pathlib import Path


def fmt_ci(entry):
    value = entry.get('auroc')
    ci = entry.get('auroc_episode_bootstrap_95_ci')
    return '--' if value is None else f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decision-metrics', required=True)
    ap.add_argument('--online-prediction-metrics', required=True)
    ap.add_argument('--selection', required=True)
    ap.add_argument('--paired-results')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    decisions = json.loads(Path(args.decision_metrics).read_text())
    predictions = json.loads(Path(args.online_prediction_metrics).read_text())['models']
    selection = json.loads(Path(args.selection).read_text())['selected']
    paired = json.loads(Path(args.paired_results).read_text()) if args.paired_results else {}
    nice = {
        'current': 'MLP current', 'temporal': 'MLP temporal',
        'temporal_rich': 'MLP rich', 'temporal_large': 'MLP large',
        'logistic_current': 'Logistic current', 'logistic_temporal': 'Logistic temporal',
        'random_forest_temporal': 'Random Forest temporal', 'random_forest_rich': 'Random Forest rich',
        'arma': 'ARMA + logistic',
    }
    lines = [
        r'\begin{table*}[t]', r'\centering', r'\scriptsize',
        r'\caption{Online risk diagnostics from the no-intervention arm and outcomes from validation-locked policies, all measured in closed-loop ManiSkill test rollouts. AUROC intervals bootstrap whole episodes.}',
        r'\label{tab:closed-loop}', r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lrrrrrrrrrrr}', r'\toprule',
        r'Model & Locked policy & Success & Failures & Rescued/harmed & Interventions/ep. & Steps & Illustrative cost & AUROC [95\% CI] & AUPRC & Brier & F1@locked $\tau$ \\', r'\midrule',
    ]
    for key, label in nice.items():
        picked = selection[key]
        outcome = decisions[picked['policy']]
        effect = paired.get(picked['policy'], {})
        pred = predictions[key]
        policy = 'none' if picked['threshold'] is None else f"$\\tau={picked['threshold']:.2g}$"
        auprc = pred.get('auprc')
        brier = pred.get('brier')
        f1 = pred.get('f1')
        row = (f"{label} & {policy} & {outcome['successes']}/{outcome['episodes']} "
               f"& {outcome['episodes'] - outcome['successes']} "
               f"& {effect.get('rescued', '--')}/{effect.get('harmed', '--')} "
               f"& {outcome['mean_interventions']:.2f} & {outcome['mean_steps']:.2f} "
               f"& {outcome['illustrative_cost']:.3f} "
               f"& {fmt_ci(pred)} & {'--' if auprc is None else f'{auprc:.3f}'} "
               f"& {'--' if brier is None else f'{brier:.3f}'} "
               f"& {'--' if f1 is None else f'{f1:.3f}'} ")
        lines.append(row + chr(92) * 2)
    baseline = decisions['no_intervention']
    lines += [r'\midrule',
              f"No intervention & -- & {baseline['successes']}/{baseline['episodes']} "
              f"& {baseline['episodes'] - baseline['successes']} & -- & 0.00 & {baseline['mean_steps']:.2f} "
              f"& {baseline['illustrative_cost']:.3f} & -- & -- & -- & -- " + chr(92) * 2,
              r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    Path(args.out).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
