"""E2: fixed epsilon and explicitly parameterized decreasing schedules."""
from common import load, evaluate, save, PolicySpec


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    specs = [PolicySpec(f'Fixed epsilon={e:.2f}','fixed',epsilon=e) for e in cfg['epsilons']]
    specs += [PolicySpec(f'Decreasing c={c:g}','decreasing',decay_c=c) for c in cfg['decay_coefficients']]
    records = {'eight_obd_arms': {s.name: evaluate(env['probabilities'], s, profile, cfg,
        f'{profile}:E2:{s.name}') for s in specs}}
    return save(output, 'E2', meta, records)


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E2'])
