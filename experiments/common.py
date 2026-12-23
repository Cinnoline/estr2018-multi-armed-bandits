"""Shared experiment configuration, provenance, execution, and result exports."""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import scipy
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate, stable_seed


def load(profile='quick', config_path=None):
    config_path = Path(config_path or ROOT/'configs/experiments.json')
    cfg = json.loads(config_path.read_text())
    env_path = ROOT/cfg['environment']
    env = json.loads(env_path.read_text())
    if not env['selection_validated'] or env['position'] != 2:
        raise ValueError('Preprocess and validate selected arms first')
    if env['arm_ids'] != env['selection']['selected_arms']:
        raise ValueError('Inconsistent selected-arm order')
    output = ROOT/'results/data'/profile
    output.mkdir(parents=True, exist_ok=True)
    meta = {'profile': profile, 'configuration': cfg, 'settings': cfg['profiles'][profile],
        'environment': env, 'environment_sha256': hashlib.sha256(env_path.read_bytes()).hexdigest(),
        'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
        'independent_policy_and_reward_streams': True, 'independent_algorithms': True,
        'evaluation': 'real-data-calibrated Bernoulli simulation; not replay or deployment'}
    return cfg, env, meta, output


def core_policies(cfg, secondary=False):
    result = [PolicySpec('Random','random'),
        PolicySpec(f"Fixed epsilon={cfg['main_epsilon']:.2f}",'fixed',epsilon=cfg['main_epsilon']),
        PolicySpec('UCB1','ucb1'), PolicySpec('Thompson Sampling','thompson')]
    if secondary:
        c = cfg['main_decay_c']
        result.append(PolicySpec(f'Decreasing c={c:g}','decreasing',decay_c=c))
    return result


def c_ucb_eval_policies(cfg):
    return [PolicySpec(f'c-UCB (c={float(c):.2f})', 'c_ucb', ucb_c=float(c))
            for c in cfg.get('eval_ucb_c_values', [0.05, 0.10])]


def evaluate(p, spec, profile, cfg, key):
    settings = cfg['profiles'][profile]
    start = time.perf_counter()
    result = simulate(p, spec, settings['horizon'], settings['runs'], stable_seed(cfg['master_seed'], key))
    result['elapsed_seconds'] = time.perf_counter()-start
    print(f"{key}: R={result['final']['regret']['mean']:.3f}, late-optimal={result['final']['late_optimal']['mean']:.3f}", flush=True)
    return result


def save(output, name, meta, records):
    payload = {'metadata': meta, 'records': records}
    (output/f'{name}.json').write_text(json.dumps(payload, separators=(',', ':'))+'\n')
    rows = []
    for instance, policies in records.items():
        for label, r in policies.items():
            f = r['final']; g = f['regret']
            rows.append({'instance': instance, 'policy': label, 'horizon': r['horizon'], 'runs': r['runs'],
                'mean_regret': g['mean'], 'sd_regret': g['sd'], 'se_regret': g['se'],
                'regret_low': g['low'], 'regret_high': g['high'],
                'average_reward': f['average_reward']['mean'], 'optimal_fraction': f['optimal_fraction']['mean'],
                'late_optimal': f['late_optimal']['mean'], 'exploration_pulls': f['exploration_pulls']['mean'],
                'exploration_regret': f['exploration_regret']['mean'],
                'exploitation_errors': f['exploitation_errors']['mean'], 'median_regret': f['regret_quantiles'][2]})
    with (output/f'{name}_summary.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return payload
