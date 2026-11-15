"""Stationary Bernoulli simulation, never historical replay."""
import numpy as np


class BernoulliBandit:
    def __init__(self, probabilities):
        p = np.asarray(probabilities, dtype=float).copy()
        if p.ndim not in (1, 2) or p.size == 0 or p.shape[-1] < 1:
            raise ValueError('Use a nonempty arm vector or replication-by-arm matrix')
        if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError('Probabilities must be finite and in [0,1]')
        p.setflags(write=False)
        self._probabilities = p

    @property
    def probabilities(self):
        return self._probabilities

    def pull(self, actions, rng):
        a = np.asarray(actions)
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError('Actions must be a one-dimensional integer vector')
        if np.any(a < 0) or np.any(a >= self._probabilities.shape[-1]):
            raise ValueError('Action outside the valid range')
        p = self._probabilities
        if p.ndim == 2:
            if len(a) != len(p):
                raise ValueError('One action required per probability-vector row')
            chosen = p[np.arange(len(a)), a]
        else:
            chosen = p[a]
        return (rng.random(len(a)) < chosen).astype(np.int64)
