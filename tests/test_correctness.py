"""Analytic, deterministic, policy, and preprocessing checks (no raw file required)."""
import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mab_project.environment import BernoulliBandit
from mab_project.algorithms import PolicySpec, BatchedPolicy, ucb_indices, random_argmax
from mab_project.metrics import count_regret
from mab_project.simulation import simulate, stable_seed
from mab_project.preprocessing import aggregate_csv, selected_statistics
from mab_project.statistics import wilson, mc_summary


class Correctness(unittest.TestCase):
    def test_probabilities(self):
        for p in [[],[np.nan,0.2],[-.1,.5],[.3,1.2]]:
            with self.assertRaises(ValueError): BernoulliBandit(p)

    def test_bernoulli(self):
        b=BernoulliBandit([0,1,.3]); rng=np.random.default_rng(3)
        np.testing.assert_array_equal(b.pull(np.array([0,1]),rng),[0,1])
        samples=b.pull(np.full(100000,2),rng)
        self.assertLess(abs(samples.mean()-.3),.006)

    def test_action_validation(self):
        with self.assertRaises(ValueError): BernoulliBandit([0,1]).pull(np.array([2]),np.random.default_rng(1))
        with self.assertRaises(ValueError): BernoulliBandit([0,1]).pull(np.array([.5]),np.random.default_rng(1))

    def test_mean_and_posterior(self):
        q=BatchedPolicy(PolicySpec('TS','thompson',alpha=2,beta=3),1,2,np.random.default_rng(1))
        for y in [1,0,1]: q.update(np.array([1]),np.array([y]))
        np.testing.assert_allclose(q.empirical_means,[[0,2/3]])
        a,b=q.posterior
        np.testing.assert_array_equal(a,[[2,4]]); np.testing.assert_array_equal(b,[[3,4]])

    def test_all_actions_valid(self):
        for kind, kw in [('random',{}),('fixed',{}),('decreasing',{}),('ucb1',{}),('c_ucb',{'ucb_c':0.1}),('thompson',{})]:
            q=BatchedPolicy(PolicySpec(kind,kind,**kw),30,8,np.random.default_rng(1))
            for t0 in range(1,25):
                a=q.select(t0); self.assertTrue(np.all((a>=0)&(a<8)))
                q.update(a,np.zeros(30,dtype=int))

    def test_epsilon_zero(self):
        q=BatchedPolicy(PolicySpec('pure greedy','fixed',epsilon=0),2000,2,np.random.default_rng(1))
        q.counts[:]=10; q.successes[:,1]=10
        self.assertTrue(np.all(q.select(21)==1)); self.assertFalse(q.last_explored.any())

    def test_epsilon_one(self):
        q=BatchedPolicy(PolicySpec('explore','fixed',epsilon=1),20000,2,np.random.default_rng(1))
        q.counts[:]=10; q.successes[:,1]=10
        a=q.select(21)
        self.assertLess(abs((a==0).mean()-.5),.015); self.assertTrue(q.last_explored.all())

    def test_tie_breaking(self):
        a=random_argmax(np.ones((10000,4)),np.random.default_rng(2))
        self.assertTrue(np.all(abs(np.bincount(a,minlength=4)/10000-.25)<.025))
        self.assertEqual(random_argmax(np.array([[1,1+1e-12]]),np.random.default_rng(1))[0],1)

    def test_ucb_initialization(self):
        q=BatchedPolicy(PolicySpec('UCB1','ucb1'),10,4,np.random.default_rng(1))
        a=np.array([q.select(t0) for t0 in range(1,5)]).T
        np.testing.assert_array_equal(np.sort(a,axis=1),np.tile(np.arange(4),(10,1)))
        self.assertTrue(np.isinf(ucb_indices([[0,1]],[[0,1]],2)[0,0]))

    def test_ucb_calculation(self):
        got=ucb_indices(np.array([[2,1]]),np.array([[4,2]]),10)
        np.testing.assert_allclose(got,[[.5+np.sqrt(2*np.log(10)/4),.5+np.sqrt(2*np.log(10)/2)]])
        got_c=ucb_indices(np.array([[2,1]]),np.array([[4,2]]),10,c=0.1)
        np.testing.assert_allclose(got_c,[[.5+0.1*np.sqrt(np.log(10)/4),.5+0.1*np.sqrt(np.log(10)/2)]])
        got_sqrt2=ucb_indices(np.array([[2,1]]),np.array([[4,2]]),10,c=np.sqrt(2))
        np.testing.assert_allclose(got_sqrt2,got)

    def test_c_ucb_validation_and_serialization(self):
        for bad in [None, 0.0, -0.5, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                BatchedPolicy(PolicySpec('bad','c_ucb',ucb_c=bad),4,2,np.random.default_rng(1))
        r_ucb1=simulate([.01,.02],PolicySpec('UCB1','ucb1'),50,10,7)
        self.assertNotIn('ucb_c',r_ucb1['spec'])
        r_c=simulate([.01,.02],PolicySpec('c-UCB (c=0.05)','c_ucb',ucb_c=0.05),50,10,7)
        self.assertEqual(r_c['spec']['ucb_c'],0.05)
        self.assertEqual(simulate([.01,.02],PolicySpec(**r_c['spec']),50,10,7),r_c)
        np.testing.assert_allclose(r_c['replicate_final']['regret'],count_regret([.01,.02],r_c['replicate_final']['counts']))

    def test_regret_identity(self):
        r=simulate([.1,.3],PolicySpec('UCB1','ucb1'),100,30,5)
        np.testing.assert_allclose(r['replicate_final']['regret'],count_regret([.1,.3],r['replicate_final']['counts']))

    def test_reproducibility(self):
        args=([.01,.03],PolicySpec('TS','thompson'),200,20,42)
        self.assertEqual(simulate(*args),simulate(*args))
        self.assertNotEqual(stable_seed(1,'a'),stable_seed(1,'b'))

    def test_zero_click_and_short_horizon(self):
        for kind, kw in [('random',{}),('fixed',{}),('decreasing',{}),('ucb1',{}),('c_ucb',{'ucb_c':0.05}),('thompson',{})]:
            r=simulate([0,0,0],PolicySpec(kind,kind,**kw),2,10,1)
            self.assertEqual(r['final']['regret']['mean'],0)
            self.assertEqual(r['final']['optimal_fraction']['mean'],1)

    def test_random_analytic(self):
        r=simulate([0,1],PolicySpec('Random','random'),100,5000,9)
        s=r['final']['regret']; self.assertLess(abs(s['mean']-50),4*s['se'])

    def test_intervals(self):
        s=mc_summary([1,2,3,4]); self.assertEqual(s['mean'],2.5)
        self.assertAlmostEqual(s['high']-s['mean'],t.ppf(.975,3)*np.std([1,2,3,4],ddof=1)/2)
        lo,hi=wilson(0,100); self.assertEqual(lo,0); self.assertGreater(hi,0)

    def test_small_csv_preprocessing(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.csv'
            # A tiny synthetic fixture is a test, never project experimental data.
            pd.DataFrame({'item_id':[71,71,60,60,71], 'position':[2,2,2,2,1],
                'click':[0,0,1,0,1], 'timestamp':['2020-01-01']*5,
                'propensity_score':[.0125]*5,'unused_user_feature':['irrelevant']*5}).to_csv(path,index=False)
            items,pos,daily,meta=aggregate_csv(path,chunksize=2)
            s=selected_statistics(items,{'position':2,'selected_arms':[71,60]},validate=False)
            np.testing.assert_allclose(s.ctr,[0,.5]); self.assertEqual(meta['rows'],5)
            self.assertEqual(int(pos[pos.position==2].clicks.iloc[0]),1)
            self.assertNotIn('unused_user_feature',meta['used_columns'])

    def test_selected_actual_probabilities(self):
        import json
        env_path=ROOT/'data/processed/environment.json'
        if not env_path.exists(): self.skipTest('Run preprocessing for actual-data integration check')
        e=json.loads(env_path.read_text())
        self.assertEqual(e['arm_ids'],[71,74,16,76,53,37,47,60])
        self.assertEqual(e['position'],2)
        np.testing.assert_allclose(e['probabilities'],[c/n for _,n,c in e['selection']['reference_counts']])

    def test_nested_summary_unit(self):
        p=np.repeat([[0,1],[.5,.5]],4,axis=0)
        r=simulate(p,PolicySpec('Random','random'),10,8,2,group_size=4,curves=False)
        values=np.array(r['replicate_final']['regret']).reshape(2,4)
        self.assertAlmostEqual(r['final']['regret']['se'],values.mean(axis=1).std(ddof=1)/np.sqrt(2))
        self.assertEqual(r['summary_unit'],'outer_environment_mean')

    def test_checkpoint_snapshots_and_backward_compat(self):
        spec=PolicySpec('UCB1','ucb1')
        base=simulate([.005,.01],spec,100,12,77)
        self.assertNotIn('checkpoint_snapshots',base)
        with_snaps=simulate([.005,.01],spec,100,12,77,checkpoints=[50,100],snapshot_rounds=[50,100])
        self.assertEqual(with_snaps['final'],base['final'])
        self.assertEqual(with_snaps['replicate_final'],base['replicate_final'])
        end_snap=with_snaps['checkpoint_snapshots']['100']
        np.testing.assert_allclose(end_snap['regret']['mean'],base['final']['regret']['mean'])
        np.testing.assert_allclose(end_snap['allocation']['mean'],base['final']['allocation']['mean'])
        np.testing.assert_allclose(end_snap['ucb_bonus_if_used']['mean'],base['final']['ucb_bonus_if_used']['mean'])


if __name__=='__main__': unittest.main()
