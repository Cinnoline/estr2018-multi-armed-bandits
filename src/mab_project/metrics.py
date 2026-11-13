"""Monte Carlo intervals describe across-run uncertainty, not UCB indices."""
import numpy as np
from scipy.stats import t as student_t
from scipy.stats import norm


def summary(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        raise ValueError("At least two independent replications required")
    mean = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    se = sd / np.sqrt(len(x))
    half = student_t.ppf(0.975, len(x) - 1) * se
    return {"mean": mean.tolist(), "sd": sd.tolist(), "se": se.tolist(),
            "low": (mean - half).tolist(), "high": (mean + half).tolist()}


def wilson(successes, trials):
    """95% Wilson score interval for an independent binomial Monte Carlo count."""
    z = norm.ppf(0.975)
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / denom
    return float(center - half), float(center + half)
