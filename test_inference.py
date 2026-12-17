"""Run these tests from the repository root with python -m unittest."""

import unittest

import numpy as np

from inference import (
    bernoulli_release,
    calibrate_lrt,
    combine_means,
    gaussian_release,
)
from estimation.estimate import pooled, raw_mse, weights


class TestGaussian(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = [32, 8] * 5
        cls.eps = [1.0, 0.25] * 5
        cls.test = calibrate_lrt(cls.n, cls.eps)

    def test_mixed_design(self):
        self.assertAlmostEqual(self.test.size, 0.05, places=8)
        self.assertAlmostEqual(self.test.power, 0.642301, places=5)
        self.assertEqual([law.n for law in self.test.laws], self.n)

    def test_laplace_tails_and_symmetry(self):
        bounds = np.array([law.n * law.k * self.test.delta for law in self.test.laws])
        llr = self.test.contributions
        np.testing.assert_allclose(llr(bounds), llr(2 * bounds), atol=1e-8)
        np.testing.assert_allclose(llr(-bounds), -llr(2 * bounds), atol=1e-8)
        self.assertTrue(np.all(llr(bounds) > llr(0 * bounds)))
        rng = np.random.default_rng(33)
        self.assertTrue(self.test.reject(bounds, rng))
        self.assertFalse(self.test.reject(-bounds, rng))

    def test_clipping_precedes_summation(self):
        def example(x):
            return gaussian_release(x, 0.5, 0.2, np.random.default_rng(7))

        self.assertAlmostEqual(example([20, -10]), example([0, 0]))

    def test_invalid_input(self):
        for args in [([1.5], 1), ([0], 1), ([1], 0), ([1, 2], [1, 2, 3])]:
            with self.assertRaises(ValueError):
                calibrate_lrt(*args)
        with self.assertRaises(ValueError):
            self.test.contributions([0])


class TestBernoulli(unittest.TestCase):
    def test_postprocessing(self):
        n = [10, 10]
        self.assertAlmostEqual(combine_means([-2, 1], n, 1), -0.5)
        self.assertEqual(combine_means([-2, 1], n, 1, project=True), 0)
        with self.assertRaises(ValueError):
            bernoulli_release([1, 0.1], 1, np.random.default_rng(7))

    def test_equal_budgets(self):
        n, eps = np.array([40, 60, 100]), 0.5
        w, scale, risk = pooled(n, eps)
        np.testing.assert_allclose(w, n / n.sum())
        self.assertAlmostEqual(scale, 1 / (n.sum() * eps))
        self.assertAlmostEqual(risk, 0.25 / n.sum() + 2 * scale**2)
        rules = weights(n, eps)
        optimum = raw_mse(n, eps, rules["inverse_variance"])
        self.assertLess(risk, optimum)
        for rule in rules.values():
            self.assertAlmostEqual(rule.sum(), 1)
            self.assertGreaterEqual(raw_mse(n, eps, rule), optimum - 1e-12)


if __name__ == "__main__":
    unittest.main()
