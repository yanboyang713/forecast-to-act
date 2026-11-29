#!/usr/bin/env python3
"""Build the report's online risk table from measured prediction metrics."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    metrics = json.loads(Path(args.metrics).read_text())
    calibration = json.loads(Path(args.calibration).read_text())
    models = metrics['models']
    eces = calibration['models']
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
    failed = metrics['failed_episodes']
    succeeded = metrics['episode_count'] - failed
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\caption{Online risk diagnostics from 1,849 scored control steps in the no-intervention arm of the 25 mm test cohort (37 failed and 63 successful episodes; 925 failure-labeled and 924 success-labeled steps). AUROC confidence intervals resample episodes; ECE uses 10 equal-width bins at the control-step level and is descriptive. F1 is computed per step at the validation-locked threshold $\tau$.}',
        r'\label{tab:online-risk}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lrrrrrrr}',
        r'\toprule',
        r'Model & Steps & AUROC [95\% CI] & AUPRC & Brier & ECE$_{10}$ & $\tau$ & Step F1 \\',
        r'\midrule',
    ]
    for key, label in labels.items():
        row = models[key]
        ci = row['auroc_episode_bootstrap_95_ci']
        lines.append(
            f"{label} & {row['scored_steps']} "
            f"& {row['auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
            f"& {row['auprc']:.3f} & {row['brier']:.3f} "
            f"& {eces[key]['ece_10']:.3f} & {row['selected_threshold']:.2f} "
            f"& {row['f1']:.3f} " + chr(92) * 2
        )
    lines.extend([r'\bottomrule', r'\end{tabular}}', r'\end{table*}'])
    Path(args.out).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
