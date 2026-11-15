"""E1: fixed eight-arm comparison and horizon checkpoints."""
from common import load, core_policies, evaluate, save


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    records = {'eight_obd_arms': {s.name: evaluate(env['probabilities'], s, profile, cfg,
        f'{profile}:E1:{s.name}') for s in core_policies(cfg, secondary=True)}}
    return save(output, 'E1', meta, records)


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E1'])
