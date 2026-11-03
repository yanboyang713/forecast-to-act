#!/usr/bin/env python3
"""Read only genuine output from experiment.py collect/train/evaluate. Never fabricate outcomes."""
import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',required=True)
    p.add_argument('--prediction')
    p.add_argument('--decision')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    result={'task':'ManiSkill PushCube-v1','source':'real ManiSkill physics rollout files, as produced by experiment.py','datasets':{}}
    for path in a.datasets:
        records=np.load(path,allow_pickle=True)['records'].tolist()
        n=len(records)
        if not n: raise ValueError('No episodes in '+path)
        successes=sum(bool(r['success']) for r in records)
        bins={}
        for noise in sorted(set(float(r['noise']) for r in records)):
            sub=[r for r in records if float(r['noise'])==noise]
            bins[str(noise)]={'episodes':len(sub),'successes':sum(bool(r['success']) for r in sub),'success_rate':sum(bool(r['success']) for r in sub)/len(sub)}
        result['datasets'][Path(path).stem]={'episodes':n,'successes':successes,'failures':n-successes,'success_rate':successes/n,'mean_steps':float(np.mean([r['steps'] for r in records])),'by_noise':bins}
        print(f'{Path(path).stem}: physics success={successes}/{n} ({100*successes/n:.1f}%), failure={n-successes}/{n}')
    if a.prediction:
        pred=json.load(open(a.prediction))
        result['held_out_prediction']=pred
        print('\nHELD-OUT ROBOT PREDICTION SCORES (episode non-success labels):')
        for model, data in pred.items():
            m=data['test']
            print(f"{model}: AUROC={m.get('auroc')}, AUPRC={m.get('auprc')}, Brier={m.get('brier')}, windows={m.get('n_windows')}")
    if a.decision:
        dec=json.load(open(a.decision))
        result['held_out_closed_loop']=dec
        print('\nHELD-OUT ROBOT PHYSICS INTERVENTION SCORES:')
        for name,m in dec.items():
            print(f"{name}: success={100*m['success_rate']:.1f}%, interventions/episode={m['mean_interventions']:.2f}, mean steps={m['mean_steps']:.2f}")
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2))
    print('Saved',out)
if __name__=='__main__':main()
