#!/usr/bin/env python3
"""Read only genuine output from experiment.py collect/train/evaluate. Never fabricate outcomes."""
import argparse, json, math, os, platform, sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from collections import Counter
import numpy as np

def wilson_interval(successes, total, z=1.96):
    if total == 0: return [None, None]
    p=successes/total
    denom=1+z*z/total
    center=(p+z*z/(2*total))/denom
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return [max(0.0,center-half),min(1.0,center+half)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',required=True)
    p.add_argument('--prediction')
    p.add_argument('--decision')
    p.add_argument('--selection')
    p.add_argument('--physics-provenance',
                   help='Prior physics summary for the same exact dataset splits')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    packages={'mani_skill':'mani-skill','sapien':'sapien','gymnasium':'gymnasium',
              'torch':'torch','scikit_learn':'scikit-learn','numpy':'numpy'}
    versions={}
    for key, package in packages.items():
        try: versions[key]=version(package)
        except PackageNotFoundError: versions[key]=None
    result={'task':'ManiSkill PushCube-v1',
            'source':'real ManiSkill/SAPIEN CPU physics rollout files, as produced by experiment.py',
            'runtime':{'python':sys.version.split()[0],'platform':platform.platform(),
                       'processor':platform.processor(),'machine':platform.machine(),
                       'sim_backend':'physx_cpu','vulkan_device':'llvmpipe (Mesa lavapipe; CPU renderer)',
                       'render_device_driver_file':os.environ.get('VK_DRIVER_FILES'),
                       'versions':versions},
            'experiment':{'robot':'panda','observation_mode':'state_dict',
                          'control_mode':'pd_ee_delta_pos','control_frequency_hz':20,
                          'simulation_frequency_hz':100,'episode_limit_steps':50,
                          'controller':'geometric approach-and-push, Panda gripper closed',
                          'noise_std_m':[0.0,0.005,0.012,0.025],
                          'noise_scope':'Gaussian cube/TCP position-estimate noise; fixed per-episode std',
                          'prediction_label':'eventual episode non-success by termination/timeout',
                          'prediction_horizon':'not defined by this pilot label',
                          'intervention':'not evaluated for predictor-only datasets; historical baseline used an 8-step oracle sensing ablation'},
            'datasets':{}}
    for path in a.datasets:
        records=np.load(path,allow_pickle=True)['records'].tolist()
        n=len(records)
        if not n: raise ValueError('No episodes in '+path)
        successes=sum(bool(r['success']) for r in records)
        bins={}
        for noise in sorted(set(float(r['noise']) for r in records)):
            sub=[r for r in records if float(r['noise'])==noise]
            sub_success=sum(bool(r['success']) for r in sub)
            bins[str(noise)]={'episodes':len(sub),'successes':sub_success,'success_rate':sub_success/len(sub),'success_rate_wilson_95':wilson_interval(sub_success,len(sub))}
        seeds=[int(r['seed']) for r in records]
        result['datasets'][Path(path).stem]={'episodes':n,'successes':successes,'failures':n-successes,'success_rate':successes/n,'success_rate_wilson_95':wilson_interval(successes,n),'mean_steps':float(np.mean([r['steps'] for r in records])),'median_steps':float(np.median([r['steps'] for r in records])),'seed_min':min(seeds),'seed_max':max(seeds),'unique_seeds':len(set(seeds)),'by_noise':bins}
        print(f'{Path(path).stem}: physics success={successes}/{n} ({100*successes/n:.1f}%), failure={n-successes}, median steps={np.median([r["steps"] for r in records]):.1f}')
    if a.physics_provenance:
        provenance_path = Path(a.physics_provenance)
        provenance = json.loads(provenance_path.read_text())
        source_datasets = provenance.get('datasets', {})
        for name, current in result['datasets'].items():
            source = source_datasets.get(name)
            if source is None or any(source.get(key) != current.get(key)
                                     for key in ('episodes','seed_min','seed_max','unique_seeds')):
                raise ValueError(f'Physics provenance does not match dataset split {name}')
        result['runtime'] = provenance['runtime']
        result['physics_provenance'] = {
            'source_summary':str(provenance_path),
            'matched_dataset_splits':list(result['datasets']),
            'note':'Simulator runtime metadata copied only after episode counts and seed ranges matched.'}
    if a.prediction:
        pred=json.load(open(a.prediction))
        result['held_out_prediction']=pred
        print('\nHELD-OUT ROBOT PREDICTION SCORES (episode non-success labels):')
        for model, data in pred.items():
            m=data['test']
            ci=data.get('test_episode_bootstrap_95_ci',{}).get('auroc')
            print(f"{model}: AUROC={m.get('auroc')}, AUPRC={m.get('auprc')}, F1={m.get('f1')} (validation cutoff={m.get('f1_threshold_from_validation'):.3f}), Brier={m.get('brier')}, ECE10={m.get('ece_10_equal_width')}, windows={m.get('n_windows')}, episode-bootstrap AUROC 95% CI={ci}")
            w=data.get('test_early_warning',{})
            print(f"  warning lead to timeout: detected {w.get('detected_failure_episodes')}/{w.get('failure_episodes')} failures; median={w.get('median_lead_time_steps')} control steps; false-alert successful episodes={w.get('false_alert_success_episodes')}/{w.get('successful_episodes')}")
    if a.decision:
        dec=json.load(open(a.decision))
        result['held_out_closed_loop']=dec
        print('\nHELD-OUT ROBOT PHYSICS INTERVENTION SCORES:')
        for name,m in dec.items():
            m['success_rate_wilson_95']=wilson_interval(m['successes'],m['episodes'])
            print(f"{name}: success={m['successes']}/{m['episodes']} ({100*m['success_rate']:.1f}%), interventions/episode={m['mean_interventions']:.2f}, mean steps={m['mean_steps']:.2f}")
    if a.selection:
        selected=json.load(open(a.selection))
        result['validation_selected_policies']=selected
        print('\nValidation-selected policies:', selected['selected'])
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2))
    print('Saved',out)
if __name__=='__main__':main()
