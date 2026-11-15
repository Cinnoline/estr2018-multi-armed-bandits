"""Statistical intervals with distinct historical and Monte Carlo meanings."""
import numpy as np
from scipy.stats import norm, t


def wilson(successes, trials):
    """95% Wilson score interval; marginal, approximate, not post-selection adjusted."""
    s, n = np.asarray(successes), np.asarray(trials)
    if np.any(n <= 0) or np.any(s < 0) or np.any(s > n):
        raise ValueError("Require 0 <= successes <= trials and trials > 0")
    z = norm.ppf(0.975)
    p = s / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return np.where(s == 0, 0.0, np.maximum(0, center-half)), np.where(s == n, 1.0, np.minimum(1, center+half))


def mc_summary(values):
    """Pointwise approximate t interval for an across-replication mean."""
    x = np.asarray(values, dtype=float)
    if x.ndim == 0 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("At least two finite independent replication outcomes required")
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    se = sd / np.sqrt(len(x))
    half = t.ppf(.975, len(x)-1) * se
    return {"mean": mean.tolist(), "sd": sd.tolist(), "se": se.tolist(),
            "low": (mean-half).tolist(), "high": (mean+half).tolist()}
