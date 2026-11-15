"""Consistent policy interface: policies see counts/rewards, never true CTRs."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    name: str
    kind: str
    epsilon: float = 0.1
    decay_c: float = 100.0
    alpha: float = 1.0
    beta: float = 1.0


def random_argmax(values, rng):
    ties = values == values.max(axis=1, keepdims=True)
    return np.argmax(np.where(ties, rng.random(values.shape), -1), axis=1)


def ucb_indices(successes, counts, t):
    """Canonical coefficient, natural logarithm, counts immediately before t."""
    n = np.asarray(counts)
    empirical = np.asarray(successes) / np.maximum(n, 1)
    bonus = np.sqrt(2*np.log(max(1, t)) / np.maximum(n, 1))
    return np.where(n > 0, empirical + bonus, np.inf)


class BatchedPolicy:
    def __init__(self, spec, runs, arms, rng):
        if spec.kind not in {'random','fixed','decreasing','ucb1','thompson'}:
            raise ValueError('Unknown policy')
        if runs < 1 or arms < 1:
            raise ValueError('Need positive run and arm counts')
        if not 0 <= spec.epsilon <= 1 or not np.isfinite(spec.decay_c) or spec.decay_c <= 0:
            raise ValueError('Invalid exploration parameters')
        if not np.isfinite(spec.alpha + spec.beta) or min(spec.alpha, spec.beta) <= 0:
            raise ValueError('Invalid Beta prior')
        self.spec, self.rng = spec, rng
        self.counts = np.zeros((runs, arms), dtype=np.int64)
        self.successes = np.zeros_like(self.counts)
        self.rows = np.arange(runs)
        self.initial_order = np.argsort(rng.random((runs, arms)), axis=1)
        self.last_explored = np.zeros(runs, dtype=bool)

    @property
    def empirical_means(self):
        return self.successes / np.maximum(self.counts, 1)

    @property
    def posterior(self):
        return (self.spec.alpha + self.successes,
                self.spec.beta + self.counts - self.successes)

    def select(self, t):
        k = self.counts.shape[1]
        self.last_explored.fill(False)
        if t <= k:
            return self.initial_order[:, t-1]
        if self.spec.kind == 'random':
            return self.rng.integers(k, size=len(self.rows))
        if self.spec.kind == 'ucb1':
            return random_argmax(ucb_indices(self.successes, self.counts, t), self.rng)
        if self.spec.kind == 'thompson':
            a, b = self.posterior
            return random_argmax(self.rng.beta(a, b), self.rng)
        eps = self.spec.epsilon if self.spec.kind == 'fixed' else min(1, self.spec.decay_c*k/t)
        self.last_explored = self.rng.random(len(self.rows)) < eps
        random_arm = self.rng.integers(k, size=len(self.rows))
        greedy = random_argmax(self.empirical_means, self.rng)
        return np.where(self.last_explored, random_arm, greedy)

    def update(self, actions, rewards):
        self.counts[self.rows, actions] += 1
        self.successes[self.rows, actions] += rewards
