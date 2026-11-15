"""Definitions used by simulation and analytic correctness checks."""
import numpy as np


def gaps(probabilities):
    p = np.asarray(probabilities)
    return p.max(axis=-1, keepdims=True) - p


def count_regret(probabilities, counts):
    return np.sum(gaps(probabilities) * counts, axis=-1)


def fixed_exploration_slope(probabilities, epsilon):
    return float(epsilon * gaps(probabilities).mean())
