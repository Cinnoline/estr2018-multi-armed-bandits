"""E3: actual selected-item pairs; gap and variance both change."""
from common import load, core_policies, evaluate, save


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    observed = dict(zip(env['arm_ids'], env['probabilities']))
    records = {}
    for pair in cfg['gap_pairs']:
        key = '-'.join(map(str,pair)); p = [observed[i] for i in pair]
        print(f'Actual OBD pair {pair}, gap={abs(p[0]-p[1]):.9f}', flush=True)
        records[key] = {s.name: evaluate(p, s, profile, cfg, f'{profile}:E3:{key}:{s.name}')
                        for s in core_policies(cfg)}
    meta['gap_interpretation'] = 'Empirical subsets; competing arm and its Bernoulli variance change; no synthetic transformation'
    return save(output, 'E3', meta, records)


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E3'])
