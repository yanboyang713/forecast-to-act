#!/usr/bin/env python3
"""Create a LaTeX table from online closed-loop shadow-prediction metrics."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.metrics).read_text())
    labels = {'current': 'MLP current', 'temporal': 'MLP temporal',
              'temporal_rich': 'MLP rich temporal', 'temporal_large': 'MLP large temporal',
              'logistic_current': 'Logistic current', 'logistic_temporal': 'Logistic temporal',
              'random_forest_temporal': 'Random Forest temporal',
              'random_forest_rich': 'Random Forest rich'}
    rows = []
    for mode, label in labels.items():
        if mode not in data['models']:
            continue
        m = data['models'][mode]
        ci = m.get('auroc_episode_bootstrap_95_ci')
        auc = '--' if m.get('auroc') is None else f"{m['auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
        auprc = '--' if m.get('auprc') is None else f"{m['auprc']:.3f}"
        brier = '--' if m.get('brier') is None else f"{m['brier']:.3f}"
        rows.append(f"{label} & {m['scored_steps']} & {m['positive_episodes']}/{m['negative_episodes']} & {auc} & {auprc} & {brier} " + chr(92)*2)
    text = [r'\begin{table}[t]', r'\centering', r'\small',
            r'\caption{Online shadow-risk diagnostics measured on no-intervention closed-loop ManiSkill test episodes. Event labels are the outcome of the same simulator episode; AUROC intervals resample episodes.}',
            r'\label{tab:online-risk}', r'\begin{tabular}{lrrrrr}', r'\toprule',
            r'Model & Steps & Failed/success episodes & AUROC [95\% CI] & AUPRC & Brier \\', r'\midrule',
            *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}']
    Path(args.out).write_text('\n'.join(text) + '\n')


if __name__ == '__main__':
    main()
