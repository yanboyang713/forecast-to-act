#!/usr/bin/env python3
"""Create validation-selected active candidates, even if no intervention won overall."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.selection).read_text())
    for mode, chosen in data['selected'].items():
        if chosen.get('best_active_threshold') is None:
            raise ValueError(f'No validation-scored active threshold for {mode}')
        chosen['primary_policy'] = chosen['policy']
        chosen['policy'] = chosen['best_active_policy']
        chosen['threshold'] = chosen['best_active_threshold']
        chosen['selection_objective'] = 'best active candidate by validation success; cost and intervention count break ties'
    data['selection'] = 'validation-selected active candidate per model; no test outcomes used'
    data['active_policy_probe'] = True
    Path(args.out).write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
