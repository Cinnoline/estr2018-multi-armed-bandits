"""Run with: python -m unittest discover -s tests -v."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.stats import binom, t
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mab_project.bandits import BernoulliBandit
from mab_project.algorithms import BatchedPolicy, PolicySpec, random_argmax
from mab_project.metrics import summary, wilson
from mab_project.simulation import simulate, stable_seed


class Correctness(unittest.TestCase):
    def test_invalid_environment(self):
        for means in [[0.5], [0.2, np.nan], [-0.1, 0.5], [0.2, 1.1]]:
            with self.assertRaises(ValueError):
                BernoulliBandit(means)

    def test_deterministic_rewards(self):
        b = BernoulliBandit([0, 1])
        np.testing.assert_array_equal(b.pull(np.array([0, 1, 1, 0]), np.random.default_rng(2)), [0, 1, 1, 0])

    def test_beta_bernoulli_update(self):
        p = BatchedPolicy(PolicySpec("TS", "thompson", alpha=2, beta=3), 1, 2, np.random.default_rng(1))
        p.update(np.array([1]), np.array([1]))
        p.update(np.array([1]), np.array([0]))
        a, b = p.posterior
        np.testing.assert_array_equal(a, [[2, 3]])
        np.testing.assert_array_equal(b, [[3, 4]])
        np.testing.assert_allclose(p.empirical_means, [[0, 0.5]])

    def test_ucb_index_choice(self):
        p = BatchedPolicy(PolicySpec("UCB1", "ucb1"), 1, 2, np.random.default_rng(4))
        p.counts[:] = [[100, 1]]
        p.successes[:] = [[80, 0]]
        # At t=102 the large uncertainty of the second arm outweighs the mean gap.
        self.assertEqual(p.select(102)[0], 1)

    def test_common_initialization(self):
        p = BatchedPolicy(PolicySpec("fixed", "fixed"), 100, 4, np.random.default_rng(1))
        actions = np.array([p.select(t) for t in range(1, 5)]).T
        np.testing.assert_array_equal(np.sort(actions, axis=1), np.tile(np.arange(4), (100, 1)))

    def test_ties_and_strict_winner(self):
        rng = np.random.default_rng(42)
        winners = random_argmax(np.ones((10000, 4)), rng)
        self.assertTrue(np.all(abs(np.bincount(winners, minlength=4) / 10000 - 0.25) < 0.025))
        self.assertEqual(random_argmax(np.array([[1, 1 + 1e-14]]), rng)[0], 1)

    def test_equal_means_zero_regret(self):
        for kind in ["random", "fixed", "decreasing", "ucb1", "thompson"]:
            r = simulate([0.4, 0.4], PolicySpec(kind, kind), 40, 8, 2)
            self.assertEqual(r["final"]["regret"]["mean"], 0)
            self.assertEqual(r["final"]["late_optimal"]["mean"], 1)

    def test_metric_identity_and_reproducibility(self):
        args = ([0.7, 0.4, 0.1], PolicySpec("UCB1", "ucb1"), 200, 20, 9)
        a, b = simulate(*args), simulate(*args)
        self.assertEqual(a, b)
        np.testing.assert_allclose(a["replicate_final"]["regret"], np.array(a["replicate_final"]["counts"]) @ np.array([0, 0.3, 0.6]))
        self.assertEqual(stable_seed(1, "a"), stable_seed(1, "a"))
        self.assertNotEqual(stable_seed(1, "a"), stable_seed(1, "b"))

    def test_random_matches_analytic_reference(self):
        r = simulate([0.8, 0.4], PolicySpec("Random", "random"), 200, 4096, 52)
        # E[R_T] = T * mean(gaps) = 40, including forced initialization.
        self.assertLess(abs(r["final"]["regret"]["mean"] - 40), 4 * r["final"]["regret"]["se"])

    def test_student_interval(self):
        s = summary([1, 2, 3, 4])
        self.assertAlmostEqual(s["mean"], 2.5)
        self.assertAlmostEqual(s["se"], np.std([1, 2, 3, 4], ddof=1) / 2)
        self.assertAlmostEqual(s["high"] - s["mean"], t.ppf(0.975, 3) * s["se"])

    def test_hoeffding_bounds_exact_binomial(self):
        for n in [10, 50, 100, 500]:
            k = np.arange(n + 1)
            tail = binom.pmf(k[np.abs(k / n - 0.5) >= 0.1 - 1e-12], n, 0.5).sum()
            self.assertLessEqual(tail, min(1, 2 * np.exp(-2 * n * 0.1**2)) + 1e-14)
        lo, hi = wilson(0, 1000)
        self.assertAlmostEqual(lo, 0)
        self.assertGreater(hi, 0)


if __name__ == "__main__":
    unittest.main()
