#!/usr/bin/env python3
"""Select per-model threshold using validation physics rollouts only."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--validation',required=True)
p.add_argument('--out',required=True)
a=p.parse_args()
d=json.load(open(a.validation))
choices={}
for mode in ['current','temporal']:
    options=[(k,v) for k,v in d.items() if k.startswith(mode+'_tau_')]
    if not options:raise ValueError('No thresholds for '+mode)
    best=min(options,key=lambda kv:(kv[1]['illustrative_cost'],-kv[1]['success_rate']))
    choices[mode]={'threshold':float(best[0].rsplit('_',1)[1]),'validation_cost':best[1]['illustrative_cost']}
print('Validation selected:',choices)
thresholds=sorted(set(x['threshold'] for x in choices.values()))
Path(a.out).write_text(json.dumps({'selected':choices,'thresholds':thresholds,'note':'Report matching model-specific selections; test evaluation also contains cross-combinations.'},indent=2))
