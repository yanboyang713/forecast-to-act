#!/usr/bin/env python3
"""Generate the tuned eight-model LaTeX table from prediction metrics JSON."""
import argparse
import json
from pathlib import Path


LABELS = {
    'current': 'MLP current-state (7)',
    'temporal': 'MLP temporal (21)',
    'temporal_rich': 'MLP rich temporal (35)',
    'temporal_large': 'MLP large (35)',
    'logistic_current': 'Logistic regression current (7)',
    'logistic_temporal': 'Logistic regression temporal (21)',
    'random_forest_temporal': 'Random Forest temporal (21)',
    'random_forest_rich': 'Random Forest rich temporal (35)',
}


def format_params(mode, params):
    values = {key.rsplit('__', 1)[-1]: value for key, value in params.items()}
    if mode.startswith('logistic'):
        return f"C={values['C']:g}"
    if mode.startswith('random_forest'):
        depth = values['max_depth']
        depth = 'None' if depth is None else str(depth)
        return f"depth={depth}, leaf={values['min_samples_leaf']}"
    return f"alpha={values['alpha']:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.metrics).read_text())
    rows = []
    for mode, label in LABELS.items():
        if mode not in data:
            raise ValueError(f'Missing model in metrics: {mode}')
        result = data[mode]
        test = result['test']
        ci = result['test_episode_bootstrap_95_ci']['auroc']
        tuning = result['training_tuning']
        if 'best_params' not in tuning:
            raise ValueError(f'Model {mode} has no recorded training-CV parameters')
        params = format_params(mode, tuning['best_params'])
        warn = result['test_early_warning']
        auc = f"{test['auroc']:.3f} [{ci['lower_95']:.3f}, {ci['upper_95']:.3f}]"
        cal = f"{test['brier']:.3f} / {test['ece_10_equal_width']:.3f}"
        rows.append(
            f"{label} & {params} & {tuning['best_group_cv_auroc']:.3f} & {auc} "
            f"& {test['auprc']:.3f} & {test['f1']:.3f} & {cal} "
            f"& {warn['false_alert_success_episodes']}/{warn['successful_episodes']} \\\\")

    output = r'''\begin{table}[t]
\centering
\scriptsize
\caption{Episode-grouped hyperparameter comparison on the same held-out ManiSkill trajectories: 617 scored windows from 100 test episodes (nine timeout failures). Four candidate settings per model were scored by three-fold GroupKFold AUROC using training episodes only. F1 thresholds were selected on validation windows. AUROC intervals bootstrap episodes (500 resamples). False alerts count successful episodes alerted at least once.}
\label{tab:tuned-predictors}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
Model & Selected settings & CV AUROC & Test AUROC (95\% CI) & AUPRC & F1 & Brier / ECE$_{10}$ & False alerts \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\end{table}
'''
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(output)
    print(f'Wrote {target}')


if __name__ == '__main__':
    main()
