"""Run all six investigations. No external dataset or network access required."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import scipy
from scipy.stats import binom
from mab_project.algorithms import MAIN_POLICIES, PolicySpec
from mab_project.metrics import wilson
from mab_project.simulation import simulate, stable_seed


def run(profile="quick", config_path=None):
    config_path = Path(config_path or ROOT / "configs/experiments.json")
    cfg = json.loads(config_path.read_text())
    p = cfg["profiles"][profile]
    output = ROOT / "results" / profile
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    data = {"metadata": {"profile": profile, "config": cfg, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "independent_algorithms": True,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()},
            "main": {}, "gap": {}, "arms": {}, "sensitivity": {}}

    def evaluate(section, instance, means, spec, horizon):
        key = f"{section}:{instance}:{spec.name}"
        seed = stable_seed(cfg["seed"], key)
        result = simulate(means, spec, horizon, p["replications"], seed)
        print(f"{key}: regret={result['final']['regret']['mean']:.3f}", flush=True)
        return result

    for spec in MAIN_POLICIES:
        data["main"][spec.name] = evaluate("main", "base", cfg["main_means"], spec, p["main_horizon"])
    for gap in cfg["gaps"]:
        means = [0.5 + gap / 2, 0.5 - gap / 2]
        data["gap"][str(gap)] = {s.name: evaluate("gap", gap, means, s, p["study_horizon"])
                                      for s in MAIN_POLICIES}
    for k in cfg["arm_counts"]:
        means = [0.6] + [0.5] * (k - 1)
        data["arms"][str(k)] = {s.name: evaluate("arms", k, means, s, p["study_horizon"])
                                     for s in MAIN_POLICIES}
    specs = [PolicySpec(f"Fixed epsilon={e:.2f}", "fixed", epsilon=e) for e in cfg["epsilons"]]
    specs += [PolicySpec(f"Decreasing c={c:g}", "decreasing", decay_c=c)
              for c in cfg["decay_coefficients"]]
    for spec in specs:
        data["sensitivity"][spec.name] = evaluate("sensitivity", "base", cfg["main_means"], spec, p["study_horizon"])
    # Experiment 4 uses checkpoints of the main trajectories: no extra simulation or lookahead.
    data["horizons"] = [t for t in [100, 500, 1000, 5000, 10000, 30000] if t <= p["main_horizon"]]

    rng = np.random.default_rng(stable_seed(cfg["seed"], "concentration"))
    cc = cfg["concentration"]
    mu, epsilon, m = cc["mean"], cc["threshold"], p["concentration_replications"]
    records = []
    for n in cc["sample_sizes"]:
        successes = rng.binomial(n, mu, size=m)
        # Small tolerance gives the intended inclusive >= event at decimal boundaries.
        hits = np.abs(successes / n - mu) >= epsilon - 1e-12
        k = np.arange(n + 1)
        event = np.abs(k / n - mu) >= epsilon - 1e-12
        lo, hi = wilson(int(hits.sum()), m)
        records.append({"n": n, "mean": mu, "threshold": epsilon, "replications": m,
            "deviations": int(hits.sum()), "empirical": float(hits.mean()),
            "low": lo, "high": hi, "exact": float(binom.pmf(k[event], n, mu).sum()),
            "hoeffding": float(min(1, 2 * np.exp(-2 * n * epsilon**2)))})
    data["concentration"] = records
    data["metadata"]["elapsed_seconds"] = time.perf_counter() - start
    target = output / "experiments.json"
    target.write_text(json.dumps(data, separators=(",", ":")))
    rows = []
    for section in ["main", "gap", "arms", "sensitivity"]:
        groups = {"base": data[section]} if section in {"main", "sensitivity"} else data[section]
        for instance, group in groups.items():
            for name, r in group.items():
                f = r["final"]
                rows.append({"experiment": section, "instance": instance, "algorithm": name,
                    "horizon": r["horizon"], "replications": r["replications"],
                    "regret": f["regret"]["mean"], "regret_low": f["regret"]["low"],
                    "regret_high": f["regret"]["high"], "average_reward": f["reward"]["mean"],
                    "optimal_fraction": f["optimal_fraction"]["mean"],
                    "late_optimal": f["late_optimal"]["mean"]})
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"Saved {target}; elapsed {data['metadata']['elapsed_seconds']:.1f}s", flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["quick", "final"], default="quick")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    run(args.profile, args.config)
