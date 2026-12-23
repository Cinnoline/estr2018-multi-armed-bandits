"""Verify provenance, saved identities, intervals, and optional exact replays."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mab_project.preprocessing import sha256
from mab_project.metrics import count_regret
from mab_project.statistics import mc_summary
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate

def run(profile='full',replay=False):
    env=json.loads((ROOT/'data/processed/environment.json').read_text())
    if (ROOT/'data/all.csv').exists():
        assert sha256(ROOT/'data/all.csv')==env['raw_sha256']
    assert env['selection_validated'] and env['arm_ids']==[71,74,16,76,53,37,47,60]
    base=ROOT/'results/data'/profile;count=0
    experiments=['E1','E2','E3'] + [e for e in ['E5','E1_long'] if (base/f'{e}.json').exists()]
    for e in experiments:
        data=json.loads((base/f'{e}.json').read_text())
        assert data['metadata']['environment']['raw_sha256']==env['raw_sha256']
        for records in data['records'].values():
            for r in records.values():
                raw=r['replicate_final'];counts=np.array(raw['counts']);values=np.array(raw['regret'])
                np.testing.assert_array_equal(counts.sum(axis=1),r['horizon'])
                np.testing.assert_allclose(values,count_regret(r['probabilities'],counts),rtol=1e-10,atol=1e-7)
                for key,value in mc_summary(values).items():np.testing.assert_allclose(r['final']['regret'][key],value)
                np.testing.assert_allclose(r['final']['average_reward']['mean'],np.mean(raw['reward'])/r['horizon'])
                np.testing.assert_allclose(r['final']['late_optimal']['mean'],np.mean(raw['late_optimal']))
                np.testing.assert_allclose(np.sum(r['final']['allocation']['mean']),1)
                assert np.all(np.array(raw['successes'])<=counts)
                if 'checkpoint_snapshots' in r and str(r['horizon']) in r['checkpoint_snapshots']:
                    end_snap=r['checkpoint_snapshots'][str(r['horizon'])]
                    np.testing.assert_allclose(end_snap['regret']['mean'],r['final']['regret']['mean'])
                    np.testing.assert_allclose(end_snap['allocation']['mean'],r['final']['allocation']['mean'])
                count+=1
    nested=json.loads((base/'E4.json').read_text())
    assert np.isclose(sum(nested['bootstrap_best_arm_frequency']),1)
    for policy in nested['policies'].values():
        for key,value in mc_summary(policy['outer_mean_regret']).items():
            np.testing.assert_allclose(policy['mean_over_bootstrap_environments'][key],value)
        for s in policy['outer_conditional_regret']:np.testing.assert_allclose(s['se'],s['sd']/np.sqrt(nested['inner']))
    print(f'{profile}: verified {count} bandit configurations, nested bootstrap summaries, and unchanged raw inputs.')
    if replay:
        main=json.loads((base/'E1.json').read_text())['records']['eight_obd_arms']
        for name in ['UCB1','Thompson Sampling']:
            r=main[name]
            got=simulate(r['probabilities'],PolicySpec(**r['spec']),r['horizon'],r['runs'],r['seed'])
            assert got=={k:v for k,v in r.items() if k!='elapsed_seconds'}
            print('Exact replay passed:',name,flush=True)
        if (base/'E5.json').exists():
            e5=json.loads((base/'E5.json').read_text())['records']['eight_obd_arms']
            name='c-UCB (c=0.05)' if 'c-UCB (c=0.05)' in e5 else next(iter(e5))
            r=e5[name]
            got=simulate(r['probabilities'],PolicySpec(**r['spec']),r['horizon'],r['runs'],r['seed'])
            assert got=={k:v for k,v in r.items() if k!='elapsed_seconds'}
            print('Exact replay passed:',name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['quick','full'],default='full');p.add_argument('--replay',action='store_true')
    a=p.parse_args();run(a.profile,a.replay)
