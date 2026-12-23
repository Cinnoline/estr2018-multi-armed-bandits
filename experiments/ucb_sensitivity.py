"""E5: c-UCB exploration-coefficient sensitivity on the eight OBD-calibrated arms."""
import math
from common import load, evaluate, save, PolicySpec


def label_for_c(c):
    if math.isclose(c, math.sqrt(2.0), rel_tol=1e-9, abs_tol=1e-9):
        return 'c-UCB (c=sqrt(2))'
    return f'c-UCB (c={c:.2f})'


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    specs = [PolicySpec(label_for_c(c), 'c_ucb', ucb_c=float(c)) for c in cfg['ucb_c_values']]
    records = {'eight_obd_arms': {s.name: evaluate(env['probabilities'], s, profile, cfg,
        f'{profile}:E5:{s.name}') for s in specs}}
    meta['c_ucb_interpretation'] = (
        'Scaled Hoeffding-style bonus c*sqrt(ln(t)/N_i(t-1)); c=sqrt(2) recovers canonical UCB1; '
        'distinct from variance-adaptive UCB1-Tuned of Auer et al. (2002); '
        'fixed-environment sensitivity, not distribution-free tuning'
    )
    return save(output, 'E5', meta, records)


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E5'])
