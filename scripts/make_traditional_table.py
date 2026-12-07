#!/usr/bin/env python3
"""Generate a LaTeX table for non-neural classifier results from JSON metrics."""
import argparse
import json
from pathlib import Path


LABELS = {
    'logistic_current': r'Logistic regression, current (7)',
    'logistic_temporal': r'Logistic regression, temporal (21)',
    'random_forest_temporal': r'Random Forest, temporal (21)',
    'random_forest_rich': r'Random Forest, rich temporal (35)',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    metrics = json.loads(Path(args.metrics).read_text())
    missing = [name for name in LABELS if name not in metrics]
    if missing:
        raise ValueError(f'Metrics file is missing models: {missing}')

    rows = []
    for name, label in LABELS.items():
        result = metrics[name]['test']
        interval = metrics[name]['test_episode_bootstrap_95_ci']['auroc']
        warnings = metrics[name]['test_early_warning']
        auc = (f"{result['auroc']:.3f} "
               f"[{interval['lower_95']:.3f}, {interval['upper_95']:.3f}]")
        rows.append(
            f"{label} & {auc} & {result['auprc']:.3f} & {result['f1']:.3f} "
            f"& {result['brier']:.3f} & {result['ece_10_equal_width']:.3f} "
            f"& {warnings['false_alert_success_episodes']}/{warnings['successful_episodes']} \\\\")

    table = r'''\begin{table}[t]
\centering
\scriptsize
\caption{Traditional non-neural classifiers on the same held-out ManiSkill trajectories as the MLP comparison: 617 scored windows from 100 test episodes (nine timeout failures). Thresholds were selected on validation windows. AUROC intervals bootstrap whole episodes (500 resamples). False alerts count successful episodes alerted at least once.}
\label{tab:traditional-predictors}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Model & AUROC (episode 95\% CI) & AUPRC & F1 & Brier & ECE$_{10}$ & False alerts \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\end{table}
'''
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
