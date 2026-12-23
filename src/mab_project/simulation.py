"""Sequential decisions vectorized across replications, with checkpoint storage."""
from dataclasses import asdict
import hashlib
import numpy as np
from .environment import BernoulliBandit
from .algorithms import BatchedPolicy
from .metrics import gaps, count_regret
from .statistics import mc_summary


def stable_seed(master, key):
    return int.from_bytes(hashlib.sha256(f'{master}:{key}'.encode()).digest()[:8], 'little')


def simulate(probabilities, spec, horizon, runs, seed, *, checkpoints=None, group_size=None, curves=True, snapshot_rounds=None):
    """Matrix probabilities are reserved for explicit nested bootstrap designs.

    In that case group_size gives inner runs per outer environment. Summary
    intervals use independent OUTER mean outcomes; raw final outcomes allow
    separate conditional inner-run summaries. Pooled inner rows are never used
    as independent historical-data uncertainty replications.
    """
    env = BernoulliBandit(probabilities)
    p = env.probabilities
    if not isinstance(horizon, int) or horizon < 1 or runs < 2:
        raise ValueError('Need a positive integer horizon and at least two runs')
    if p.ndim == 2 and (len(p) != runs or group_size is None or runs % group_size):
        raise ValueError('Matrix probabilities require correctly grouped nested runs')
    ps, rs = np.random.SeedSequence(seed).spawn(2)
    policy = BatchedPolicy(spec, runs, p.shape[-1], np.random.default_rng(ps))
    reward_rng = np.random.default_rng(rs)
    delta = gaps(p)
    if p.ndim == 1:
        gap_for = lambda actions: delta[actions]
    else:
        gap_for = lambda actions: delta[np.arange(runs), actions]
    def stats(x):
        y = np.asarray(x)
        if group_size:
            y = y.reshape((-1, group_size) + y.shape[1:]).mean(axis=1)
        return mc_summary(y)
    snap_set = set(int(t) for t in (snapshot_rounds or []) if 1 <= int(t) <= horizon)
    targets = np.unique(np.r_[np.geomspace(1, horizon, 140).astype(int),
        [t for t in (10,100,1000,10000,25000,50000,100000,200000,300000,500000,1000000) if t <= horizon],
        list(checkpoints or []), sorted(snap_set), horizon])
    targets = targets[(targets >= 1) & (targets <= horizon)]
    checkpoint_set = set(targets)
    snapshots = {}
    reward_sum, regret_sum, optimal_sum = np.zeros((3, runs))
    explored, exploration_regret, exploitation_errors = np.zeros((3, runs))
    window_sum = np.zeros(runs)
    width = max(1, horizon//100)
    last_start = horizon - max(1, horizon//10) + 1
    late_optimal, late_reward = np.zeros((2, runs))
    records = {key: [] for key in ['regret','average_reward','optimal_fraction']}
    windows = []
    for t in range(1, horizon+1):
        a = policy.select(t)
        y = env.pull(a, reward_rng)
        policy.update(a, y)
        d = gap_for(a)
        optimal = d == 0
        reward_sum += y; regret_sum += d; optimal_sum += optimal
        window_sum += optimal
        explored += policy.last_explored
        exploration_regret += d * policy.last_explored
        if t > p.shape[-1] and spec.kind in {'fixed','decreasing'}:
            exploitation_errors += (~optimal) & (~policy.last_explored)
        if t >= last_start:
            late_optimal += optimal; late_reward += y
        if curves and t in checkpoint_set:
            for key, x in [('regret',regret_sum),('average_reward',reward_sum/t),('optimal_fraction',optimal_sum/t)]:
                records[key].append(stats(x))
        if t in snap_set:
            np.testing.assert_allclose(regret_sum, count_regret(p, policy.counts), rtol=1e-10, atol=1e-7)
            c_scale = np.sqrt(2.0) if spec.ucb_c is None else float(spec.ucb_c)
            snap_bonus = c_scale * np.sqrt(np.log(t + 1) / np.maximum(policy.counts, 1))
            snapshots[str(t)] = {
                'round': t,
                'regret': stats(regret_sum),
                'regret_rate': stats(regret_sum / t),
                'optimal_fraction': stats(optimal_sum / t),
                'allocation': stats(policy.counts / t),
                'ucb_bonus_if_used': stats(snap_bonus),
            }
        if curves and (t % width == 0 or t == horizon):
            denominator = width if t % width == 0 else t % width
            windows.append({'round': t, 'width': denominator, 'optimal_probability': stats(window_sum/denominator)})
            window_sum.fill(0)
    np.testing.assert_allclose(regret_sum, count_regret(p, policy.counts), rtol=1e-10, atol=1e-7)
    late_width = horizon-last_start+1
    ucb_bonus = (
        np.sqrt(2*np.log(horizon+1)/np.maximum(policy.counts,1))
        if spec.ucb_c is None
        else spec.ucb_c * np.sqrt(np.log(horizon+1)/np.maximum(policy.counts,1))
    )
    final = {key: stats(value) for key, value in {
        'regret': regret_sum, 'average_reward': reward_sum/horizon,
        'optimal_fraction': optimal_sum/horizon, 'late_optimal': late_optimal/late_width,
        'late_reward': late_reward/late_width, 'allocation': policy.counts/horizon,
        'exploration_pulls': explored, 'exploration_regret': exploration_regret,
        'exploitation_errors': exploitation_errors,
        'final_empirical_means': policy.empirical_means,
        'ucb_bonus_if_used': ucb_bonus}.items()}
    final['regret_quantiles'] = np.quantile(regret_sum, [.05,.25,.5,.75,.95,.99]).tolist()
    spec_dict = {k: v for k, v in asdict(spec).items() if v is not None}
    out = {'spec': spec_dict, 'probabilities': (p[::group_size] if p.ndim==2 else p).tolist(),
        'horizon': horizon, 'runs': runs, 'seed': seed, 'inner_runs': group_size,
        'summary_unit': 'outer_environment_mean' if group_size else 'independent_simulation_run',
        'rounds': targets.tolist() if curves else [],
        'curves': {k: {f: [s[f] for s in v] for f in v[0]} for k,v in records.items() if v},
        'windows': windows, 'final': final,
        'replicate_final': {'regret': regret_sum.tolist(), 'reward': reward_sum.tolist(),
            'counts': policy.counts.tolist(), 'successes': policy.successes.tolist(),
            'late_optimal': (late_optimal/late_width).tolist()}}
    if snap_set:
        out['checkpoint_snapshots'] = snapshots
    return out
