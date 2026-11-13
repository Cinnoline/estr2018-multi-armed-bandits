"""Batched independent Monte Carlo simulation with compact checkpoint storage."""
import hashlib
from dataclasses import asdict
import numpy as np
from .bandits import BernoulliBandit
from .algorithms import BatchedPolicy
from .metrics import summary


def stable_seed(master, key):
    """Ordering-independent seeds, unlike Python's process-randomized hash()."""
    digest = hashlib.sha256(f"{master}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def simulate(means, spec, horizon, replications, seed, checkpoint_count=180):
    if horizon < len(means) or replications < 2:
        raise ValueError("Horizon must cover all arms and replications must exceed one")
    env = BernoulliBandit(means)
    policy_seed, reward_seed = np.random.SeedSequence(seed).spawn(2)
    policy = BatchedPolicy(spec, replications, len(means), np.random.default_rng(policy_seed))
    rewards_rng = np.random.default_rng(reward_seed)
    checkpoints = np.unique(np.r_[np.arange(1, min(25, horizon) + 1),
        np.geomspace(1, horizon, checkpoint_count).astype(int),
        [x for x in [100, 500, 1000, 5000, 10000, 15000, 30000] if x <= horizon], horizon])
    checkpoint_set = set(checkpoints)
    cumulative_reward = np.zeros(replications)
    cumulative_regret = np.zeros(replications)
    cumulative_optimal = np.zeros(replications)
    block_optimal = np.zeros(replications)
    block_size = max(20, horizon // 100)
    block_rounds, block_stats = [], []
    curves = {key: [] for key in ["regret", "reward", "optimal_fraction"]}
    final_window_start = max(1, horizon - max(1, horizon // 10) + 1)
    final_window_optimal = np.zeros(replications)
    for t in range(1, horizon + 1):
        actions = policy.select(t)
        reward = env.pull(actions, rewards_rng)
        policy.update(actions, reward)
        optimal = env.gaps[actions] == 0
        cumulative_reward += reward
        cumulative_regret += env.gaps[actions]
        cumulative_optimal += optimal
        block_optimal += optimal
        if t >= final_window_start:
            final_window_optimal += optimal
        if t in checkpoint_set:
            for key, values in [("regret", cumulative_regret),
                                ("reward", cumulative_reward / t),
                                ("optimal_fraction", cumulative_optimal / t)]:
                curves[key].append(summary(values))
        if t % block_size == 0:
            block_rounds.append(t)
            block_stats.append(summary(block_optimal / block_size))
            block_optimal.fill(0)
    # Identity is checked against independent count-based bookkeeping.
    if not np.allclose(cumulative_regret, policy.counts @ env.gaps, atol=1e-8):
        raise AssertionError("Regret/count identity failed")
    return {"spec": asdict(spec), "means": env.means.tolist(), "horizon": horizon,
        "replications": replications, "seed": seed, "rounds": checkpoints.tolist(),
        "curves": {key: {field: [v[field] for v in vals] for field in vals[0]}
                   for key, vals in curves.items()},
        "block_rounds": block_rounds, "block_optimal": block_stats,
        "final": {"regret": summary(cumulative_regret),
                  "reward": summary(cumulative_reward / horizon),
                  "optimal_fraction": summary(cumulative_optimal / horizon),
                  "late_optimal": summary(final_window_optimal / (horizon - final_window_start + 1)),
                  "arm_frequencies": summary(policy.counts / horizon),
                  "regret_quantiles": np.quantile(cumulative_regret, [0.05, 0.5, 0.95]).tolist()},
        "replicate_final": {"regret": cumulative_regret.tolist(),
                            "counts": policy.counts.tolist()}}
