#!/usr/bin/env python3
"""Make a table from the paired risk-only vs stage-stall closed-loop runs."""
import argparse
import json
from pathlib import Path


def load(folder):
    root = Path(folder)
    return (json.loads((root / 'decision_metrics.json').read_text()),
            json.loads((root / 'paired_results.json').read_text()),
            json.loads((root / 'locked_test_configuration.json').read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--risk-only', required=True)
    ap.add_argument('--stage-stall', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs = [('No intervention', None),
            ('Risk threshold only', load(args.risk_only)),
            ('Risk + stage/stall guard', load(args.stage_stall))]
    rows = []
    base = None
    for label, item in runs:
        if item is None:
            source = Path(args.risk_only)
            metrics = json.loads((source / 'decision_metrics.json').read_text())
            config = json.loads((source / 'locked_test_configuration.json').read_text())
            baseline = metrics['no_intervention']
            row = f"{label} & -- & {baseline['successes']}/{baseline['episodes']} & 0 & {baseline['mean_steps']:.2f} & {baseline['illustrative_cost']:.3f} & -- "
            rows.append(row + chr(92) * 2)
            base = baseline
            continue
        metrics, paired, config = item
        expected_rule = 'risk_only' if label == 'Risk threshold only' else 'stage_stall_guard'
        selection_path = Path(config['selection'])
        if config.get('decision_rule') != expected_rule:
            raise ValueError(f'{label}: expected decision_rule={expected_rule}')
        if config['episodes'] != 100 or config['seed_base'] != 900000:
            raise ValueError(f'{label}: expected the locked 100-episode cohort starting at seed 900000')
        selected = json.loads(selection_path.read_text())['selected']['temporal']
        if selected.get('threshold') != 0.8:
            raise ValueError(f'{label}: expected validation-selected temporal threshold 0.8')
        candidates = [k for k in metrics if k != 'no_intervention']
        if len(candidates) != 1:
            raise ValueError(f'Expected one selected policy arm in {label}: {candidates}')
        key = candidates[0]
        outcome = metrics[key]
        comparison = paired[key]
        if config['seed_base'] != json.loads((Path(args.risk_only) / 'locked_test_configuration.json').read_text())['seed_base']:
            raise ValueError('Policy arms do not use matched test seeds')
        ci = comparison['paired_95_ci_cost_difference']
        if outcome['successes'] != metrics['no_intervention']['successes']:
            raise ValueError(f'{label}: success count differs from the no-intervention arm')
        if label == 'Risk + stage/stall guard':
            folder = Path(args.stage_stall)
            records = [json.loads(line) for line in (folder / 'episode_results.jsonl').read_text().splitlines() if line]
            policy_records = {r['seed']: r for r in records if r['policy'] == key}
            reference_records = {r['seed']: r for r in records if r['policy'] == 'no_intervention'}
            triggered = [seed for seed, row in policy_records.items() if row['interventions']]
            if any(policy_records[s]['success'] or reference_records[s]['success'] for s in triggered):
                raise ValueError('Guard intervention occurred on a successful policy/reference episode; update the manuscript interpretation')
            if comparison['rescued'] != 0 or comparison['harmed'] != 0:
                raise ValueError('Guarded policy changed success outcomes; update the manuscript interpretation')
        row = (f"{label} & $\\tau={float(key.rsplit('_',1)[1]):.2g}$ & "
               f"{outcome['successes']}/{outcome['episodes']} & {outcome['mean_interventions']*outcome['episodes']:.0f} "
               f"& {outcome['mean_steps']:.2f} & {outcome['illustrative_cost']:.3f} "
               f"& {comparison['mean_cost_difference_vs_none']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] ")
        rows.append(row + chr(92) * 2)
    text = [r'\begin{table}[t]', r'\centering', r'\small',
            r'\caption{Closed-loop ablation on matched 100-episode ManiSkill test seeds (900000--900099). Threshold $\tau=0.8$ was selected on separate validation rollouts. The guard reduces triggers but does not rescue failures. Cost differences are paired against no intervention; weights are illustrative.}',
            r'\label{tab:guard-ablation}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
            r'Policy & $\tau$ & Success & Interventions & Steps & Cost & $\Delta$ cost [95\% CI] \\', r'\midrule',
            *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}']
    Path(args.out).write_text('\n'.join(text) + '\n')


if __name__ == '__main__':
    main()
