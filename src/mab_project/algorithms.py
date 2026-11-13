"""Policies vectorized across independent replications (rows), never across time."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    name: str
    kind: str
    epsilon: float = 0.1
    decay_c: float = 10.0
    alpha: float = 1.0
    beta: float = 1.0


MAIN_POLICIES = (
    PolicySpec("Random", "random"),
    PolicySpec("Fixed epsilon=0.10", "fixed"),
    PolicySpec("Decreasing epsilon (c=10)", "decreasing"),
    PolicySpec("UCB1", "ucb1"),
    PolicySpec("Thompson Sampling", "thompson"),
)


def random_argmax(values, rng):
    """Uniform tie-breaking; no additive noise that could change a strict winner."""
    mask = values == values.max(axis=1, keepdims=True)
    return np.argmax(np.where(mask, rng.random(values.shape), -1.0), axis=1)


class BatchedPolicy:
    def __init__(self, spec, replications, arms, rng):
        if spec.kind not in {"random", "fixed", "decreasing", "ucb1", "thompson"}:
            raise ValueError("Unknown policy kind")
        if not 0 <= spec.epsilon <= 1 or spec.decay_c <= 0:
            raise ValueError("Invalid exploration parameter")
        if spec.alpha <= 0 or spec.beta <= 0:
            raise ValueError("Beta prior parameters must be positive")
        self.spec, self.rng = spec, rng
        self.counts = np.zeros((replications, arms), dtype=np.int64)
        self.successes = np.zeros_like(self.counts)
        self.rows = np.arange(replications)
        # Every policy receives one initial pull per arm in random order.
        self.initial_order = np.argsort(rng.random(self.counts.shape), axis=1)

    @property
    def empirical_means(self):
        return self.successes / np.maximum(self.counts, 1)

    @property
    def posterior(self):
        return (self.spec.alpha + self.successes,
                self.spec.beta + self.counts - self.successes)

    def select(self, t):
        k = self.counts.shape[1]
        if t <= k:
            return self.initial_order[:, t - 1]
        kind = self.spec.kind
        if kind == "random":
            return self.rng.integers(k, size=len(self.rows))
        if kind == "thompson":
            a, b = self.posterior
            return np.argmax(self.rng.beta(a, b), axis=1)
        if kind == "ucb1":
            indices = self.empirical_means + np.sqrt(2.0 * np.log(t) / self.counts)
            return random_argmax(indices, self.rng)
        epsilon = (self.spec.epsilon if kind == "fixed" else
                   min(1.0, self.spec.decay_c * k / t))
        greedy = random_argmax(self.empirical_means, self.rng)
        explore = self.rng.random(len(self.rows)) < epsilon
        return np.where(explore, self.rng.integers(k, size=len(self.rows)), greedy)

    def update(self, actions, rewards):
        self.counts[self.rows, actions] += 1
        self.successes[self.rows, actions] += rewards
