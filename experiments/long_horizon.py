"""E1-long: reproducible long-horizon extension of E1 (T up to 1,000,000 on 8 OBD arms).

Belongs explicitly to Experiment E1 (core strategy comparison). Evaluates canonical UCB1,
Fixed epsilon=0.10, Thompson Sampling, and tuned c-UCB (c=0.05) across checkpoints up to
1,000,000 rounds to verify gradual UCB1 learning, linear fixed-epsilon scaling, and sublinear
Thompson / c-UCB behavior.
"""
import csv
import time
from common import load, save, PolicySpec, simulate, stable_seed


def run(profile='quick', config_path=None):
    cfg, env, meta, output = load(profile, config_path)
    settings = cfg['profiles'][profile]
    runs = int(settings['long_runs'])
    horizon = int(settings['long_horizon'])
    checkpoints = [int(t) for t in settings['long_checkpoints'] if int(t) <= horizon]
    main_c = float(cfg.get('main_ucb_c', 0.05))
    specs = [
        PolicySpec('UCB1', 'ucb1'),
        PolicySpec(f"Fixed epsilon={cfg['main_epsilon']:.2f}", 'fixed', epsilon=cfg['main_epsilon']),
        PolicySpec('Thompson Sampling', 'thompson'),
        PolicySpec(f'c-UCB (c={main_c:.2f})', 'c_ucb', ucb_c=main_c),
    ]
    records = {'eight_obd_arms': {}}
    checkpoint_rows = []
    for spec in specs:
        key = f'{profile}:E1_long:{spec.name}'
        seed = stable_seed(cfg['master_seed'], key)
        start = time.perf_counter()
        r = simulate(
            env['probabilities'], spec, horizon, runs, seed,
            checkpoints=checkpoints, snapshot_rounds=checkpoints,
        )
        r['elapsed_seconds'] = time.perf_counter() - start
        records['eight_obd_arms'][spec.name] = r
        print(
            f"{key}: T={horizon}, M={runs}, R={r['final']['regret']['mean']:.2f}, "
            f"R/T={r['final']['regret']['mean']/horizon:.6f}, "
            f"Arm-60={100*r['final']['allocation']['mean'][-1]:.2f}%, "
            f"late-opt={100*r['final']['late_optimal']['mean']:.2f}% "
            f"({r['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        snaps = r.get('checkpoint_snapshots', {})
        for t_cp in checkpoints:
            s = snaps[str(t_cp)]
            checkpoint_rows.append({
                'policy': spec.name,
                'horizon': t_cp,
                'runs': runs,
                'mean_regret': s['regret']['mean'],
                'sd_regret': s['regret']['sd'],
                'regret_low': s['regret']['low'],
                'regret_high': s['regret']['high'],
                'regret_rate': s['regret_rate']['mean'],
                'arm60_share': s['allocation']['mean'][-1],
                'bonus_item47': s['ucb_bonus_if_used']['mean'][-2] if spec.kind in {'ucb1', 'c_ucb'} else None,
                'bonus_item60': s['ucb_bonus_if_used']['mean'][-1] if spec.kind in {'ucb1', 'c_ucb'} else None,
            })

    meta['parent_experiment'] = 'E1'
    meta['long_horizon_settings'] = {'runs': runs, 'horizon': horizon, 'checkpoints': checkpoints}
    meta['long_horizon_interpretation'] = (
        'Long-horizon diagnostic extension of E1 on the same eight OBD position-2 arms; '
        'checkpoints within each policy share trajectories and are correlated.'
    )
    payload = save(output, 'E1_long', meta, records)
    with (output / 'E1_long_checkpoints.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checkpoint_rows[0]))
        writer.writeheader()
        writer.writerows(checkpoint_rows)
    return payload


if __name__ == '__main__':
    from run_experiments import cli
    cli(['E1_long'])
