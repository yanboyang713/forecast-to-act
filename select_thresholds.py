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
known_modes=['current','temporal','temporal_rich','temporal_large',
             'logistic_current','logistic_temporal',
             'random_forest_temporal','random_forest_rich']
for mode in known_modes:
    options=[(k,v) for k,v in d.items() if k.startswith(mode+'_tau_')]
    if not options:continue
    candidates=[('no_intervention',d['no_intervention'])]+options
    best=min(candidates,key=lambda kv:(kv[1]['illustrative_cost'],-kv[1]['success_rate']))
    threshold=None if best[0]=='no_intervention' else float(best[0].rsplit('_',1)[1])
    choices[mode]={'policy':best[0], 'threshold':threshold,
                   'validation_cost':best[1]['illustrative_cost'],
                   'validation_success_rate':best[1]['success_rate']}
if not choices:raise ValueError('No recognized model threshold candidates in validation file')
print('Validation selected:',choices)
thresholds=sorted(set(x['threshold'] for x in choices.values() if x['threshold'] is not None))
Path(a.out).write_text(json.dumps({'selected':choices,'thresholds':thresholds,
    'note':'Threshold selection compares each model with no intervention using validation rollouts only. Test candidates are reported separately.'},indent=2))
