"""E4: historical uncertainty and an explicit outer-bootstrap/inner-MC design."""
import json
import numpy as np
import pandas as pd
from common import ROOT, load, core_policies, c_ucb_eval_policies
from mab_project.simulation import simulate, stable_seed
from mab_project.statistics import mc_summary


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    settings = cfg['profiles'][profile]
    outer, inner, horizon = (settings[k] for k in ['bootstrap_outer','bootstrap_inner','bootstrap_horizon'])
    selected = pd.read_csv(ROOT/'data/processed/selected_arms.csv')
    n = selected.impressions.to_numpy()
    p = selected.ctr.to_numpy()
    rng = np.random.default_rng(stable_seed(cfg['master_seed'], f'{profile}:E4:outer'))
    # For binary observations this is EXACTLY the nonparametric within-arm bootstrap.
    # No raw observation is consumed, and no Bayesian prior is used here.
    boot = rng.binomial(n, p, size=(outer,len(n))) / n
    repeated = np.repeat(boot, inner, axis=0)
    policies = {}
    specs = [s for s in core_policies(cfg) if s.kind in {'fixed','ucb1','thompson'}] + c_ucb_eval_policies(cfg)
    for spec in specs:
        r = simulate(repeated, spec, horizon, outer*inner,
                     stable_seed(cfg['master_seed'], f'{profile}:E4:inner:{spec.name}'),
                     group_size=inner, curves=False)
        values = np.array(r['replicate_final']['regret']).reshape(outer,inner)
        policies[spec.name] = {'outer_conditional_regret': [mc_summary(row) for row in values],
            'outer_mean_regret': values.mean(axis=1).tolist(),
            'outer_distribution_quantiles': np.quantile(values.mean(axis=1), [.05,.5,.95]).tolist(),
            'mean_over_bootstrap_environments': mc_summary(values.mean(axis=1))}
        print(f'E4 {spec.name}: mean over {outer} outer environments = {values.mean():.3f}', flush=True)
    # Many cheap outer draws characterize CTR variability, separately from nested policy comparisons.
    diagnostic_rng = np.random.default_rng(stable_seed(cfg['master_seed'], 'E4:CTR-diagnostic'))
    diagnostic = diagnostic_rng.binomial(n,p,size=(20000,len(n)))/n
    winners = np.argmax(diagnostic,axis=1)
    best_frequency = np.bincount(winners,minlength=len(n))/len(winners)
    payload = {'metadata':meta, 'outer':outer, 'inner':inner, 'horizon':horizon,
        'bootstrap_probabilities':boot.tolist(), 'arm_ids': env['arm_ids'],
        'bootstrap_best_arm_frequency': best_frequency.tolist(), 'diagnostic_outer_draws':len(diagnostic),
        'bootstrap_ctr_quantiles':np.quantile(diagnostic,[.025,.5,.975],axis=0).tolist(),
        'policies':policies,
        'interpretation': 'Conditional bootstrap of the fixed selected arms; not a correction for original selection; inner CIs quantify conditional MC error, outer spread includes historical resampling and inner MC error'}
    names = list(policies)
    if 'UCB1' in policies and 'Thompson Sampling' in policies:
        differences = np.array(policies['UCB1']['outer_mean_regret']) - np.array(policies['Thompson Sampling']['outer_mean_regret'])
        payload['ucb_minus_thompson_outer_mean_regret'] = differences.tolist()
        payload['fraction_outer_thompson_lower_mean'] = float((differences>0).mean())
    for c_spec in c_ucb_eval_policies(cfg):
        cname = c_spec.name
        tag = f"cucb{int(round(c_spec.ucb_c * 100)):03d}"
        if cname in policies and 'UCB1' in policies:
            diff_u = np.array(policies['UCB1']['outer_mean_regret']) - np.array(policies[cname]['outer_mean_regret'])
            payload[f'fraction_outer_{tag}_lower_than_ucb1'] = float((diff_u > 0).mean())
        if cname in policies and 'Thompson Sampling' in policies:
            diff_t = np.array(policies['Thompson Sampling']['outer_mean_regret']) - np.array(policies[cname]['outer_mean_regret'])
            payload[f'fraction_outer_{tag}_lower_than_thompson'] = float((diff_t > 0).mean())
    (output/'E4.json').write_text(json.dumps(payload, separators=(',',':'))+'\n')
    pd.DataFrame({'item_id':env['arm_ids'], 'bootstrap_best_frequency':best_frequency,
        'ctr_low_quantile':payload['bootstrap_ctr_quantiles'][0],
        'ctr_high_quantile':payload['bootstrap_ctr_quantiles'][2]}).to_csv(output/'E4_ctr_bootstrap.csv',index=False)
    return payload


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E4'])
