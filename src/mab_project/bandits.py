"""Stationary environments; latent probabilities never enter policy decisions."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BernoulliBandit:
    means: np.ndarray

    def __post_init__(self):
        means = np.asarray(self.means, dtype=float).copy()
        if means.ndim != 1 or len(means) < 2 or not np.all(np.isfinite(means)):
            raise ValueError("Supply at least two finite arm means.")
        if np.any((means < 0) | (means > 1)):
            raise ValueError("Means must be in [0, 1].")
        means.setflags(write=False)
        object.__setattr__(self, "means", means)

    @property
    def gaps(self):
        return self.means.max() - self.means

    def pull(self, actions, rng):
        """One fresh independent Bernoulli draw per replication."""
        return (rng.random(len(actions)) < self.means[actions]).astype(np.int64)
