"""Simulated number of confirming tools (handbook 16.6.7)."""
import unittest

import data.source  # noqa: F401
import numpy as np
from scipy.stats import wilcoxon

from v21.evaluation import power


class Power(unittest.TestCase):
    def test_signed_rank_against_scipy(self):
        rng = np.random.default_rng(0)
        for n in (12, 30):
            x = np.round(rng.normal(0.3, 1, n), 1)
            want = wilcoxon(x, zero_method="wilcox", correction=True, method="approx").pvalue
            self.assertAlmostEqual(power.signed_rank(x)[0], want, places=9)

    def test_level_and_growth(self):
        d = np.random.default_rng(1).normal(-50, 60, 10)
        still = np.r_[d, -d] + 1e-9
        self.assertAlmostEqual(power.power(still, 20, draws=4000), 0.025, delta=0.01)  # half of 5%: one direction counts
        p = [power.power(d, n) for n in (8, 14, 30)]
        self.assertTrue(p[0] < p[1] < p[2])
        self.assertLess(power.power(d, 14, shrink=0.5), p[1])
        self.assertLess(power.power(d, 14, censored=0.2), p[1])

    def test_smallest_number(self):
        d = np.random.default_rng(2).normal(-50, 60, 10)
        n = power.needed(d)
        self.assertGreaterEqual(power.power(d, n), 0.8)
        before = power.SIZES[power.SIZES.index(n) - 1]
        self.assertLess(power.power(d, before), 0.8)
        self.assertIsNone(power.needed(d - d.mean() + 0.5))
        t = power.table(d, draws=300)
        self.assertEqual(len(t["needed"]), 12)


if __name__ == "__main__":
    unittest.main()
