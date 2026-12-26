"""The V2.1 forecast distribution against numerical integration (handbook 8.1, 8.2, 8.9, 9.5, 9.6, 15.6)."""
import math
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import lognorm

from v21.models.lifetime import Lifetime, Mixed

BOUNDS = np.array([0.0, 100.0, 300.0, 600.0, np.inf])
MU, SD, W = np.array([-0.5, 0.4, 1.1]), np.array([0.6, 0.7, 0.8]), np.array([0.25, 0.30, 0.45])
ETAS = [np.zeros(4), np.array([0.6, 0.4, -0.2, 0.0]), np.array([2.0, -2.0, 1.0, 0.0])]


def make(eta=None, w=W, mu=MU, sd=SD):
    t = lambda x: torch.tensor(np.asarray(x, float))  # noqa: E731
    return Lifetime(t(w).log(), t(mu), t(sd), None if eta is None else t(eta))


def density(eta):
    """The adjusted density written directly from handbook 8.9, in SciPy."""
    base = lambda x: W @ lognorm.pdf(x, SD, scale=100 * np.exp(MU))  # noqa: E731
    mass = np.array([quad(base, a, b, epsabs=1e-13, epsrel=1e-12)[0] for a, b in zip(BOUNDS, BOUNDS[1:])])
    z = mass @ np.exp(eta)
    return lambda x: base(x) * np.exp(eta[np.searchsorted(BOUNDS[1:-1], x)]) / z


def integrate(f, a, b):
    cuts = sorted({a, b, *[c for c in (100.0, 300.0, 600.0) if a < c < b]})
    return sum(quad(f, x, y, epsabs=1e-12, epsrel=1e-11, limit=200)[0] for x, y in zip(cuts, cuts[1:]))


class Distribution(unittest.TestCase):
    def test_against_integration(self):
        for eta in ETAS:
            f, d = density(eta), make(eta)
            self.assertAlmostEqual(float(d.bands()[1].exp().sum()), 1, delta=1e-12)
            for r in (1.0, 40.0, 100.0, 250.0, 300.0, 599.0, 601.0, 3000.0):
                g = torch.tensor([r])
                cdf = integrate(f, 0, r)
                self.assertAlmostEqual(float(d.log_cdf(g).exp()), cdf, delta=1e-8)
                self.assertAlmostEqual(float(d.log_sf(g).exp()), 1 - cdf, delta=1e-8)
                self.assertAlmostEqual(float(d.sf(g)), 1 - cdf, delta=1e-8)
                self.assertAlmostEqual(float(d.log_pdf(torch.tensor(r)).exp()), f(r), delta=1e-10)
            self.assertAlmostEqual(float(d.log_interval(torch.tensor([50.0]), torch.tensor([450.0])).exp()),
                                   integrate(f, 50, 450), delta=1e-8)
            mean = integrate(lambda x: x * f(x), 0, np.inf)
            second = integrate(lambda x: x * x * f(x), 0, np.inf)
            np.testing.assert_allclose(float(d.mean()), mean, rtol=1e-7)
            np.testing.assert_allclose(float(d.variance()), second - mean**2, rtol=1e-6)

    def test_handbook_fixture_15_6(self):
        logs = np.array([-np.inf, 0, np.log(3), np.log(6), np.inf])
        for eta in ETAS[:2]:
            def pieces(h):
                z = (logs[None] - MU[:, None] - h * SD[:, None] ** 2) / SD[:, None]
                return (100.0**h * np.exp(h * MU + 0.5 * (h * SD) ** 2))[:, None] * np.diff(ndtr(z), axis=1)
            mult = np.exp(eta)
            mult = mult / (W @ pieces(0) @ mult)
            d = make(eta)
            np.testing.assert_allclose(float(d.mean()), W @ pieces(1) @ mult, rtol=1e-10)
            np.testing.assert_allclose(float(d.variance()), W @ pieces(2) @ mult - (W @ pieces(1) @ mult) ** 2, rtol=1e-9)

    def test_zero_adjustment_is_the_identity(self):
        a, b, r = make(), make(ETAS[0]), torch.tensor([1.0, 100, 170, 300, 600, 5000])
        for x, y in ((a.log_sf(r), b.log_sf(r)), (a.log_cdf(r), b.log_cdf(r)), (a.sf(r), b.sf(r)), (a.mean(), b.mean()),
                     (a.variance(), b.variance()), (a.log_pdf(torch.tensor(170.0)), b.log_pdf(torch.tensor(170.0)))):
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)

    def test_continuous_at_the_edges(self):
        d = make(ETAS[2])
        for e in (100.0, 300.0, 600.0):
            s = d.sf(torch.tensor([e * (1 - 1e-9), e, e * (1 + 1e-9)]))
            self.assertLess(float(s.max() - s.min()), 1e-8)

    def test_lognormal_facts(self):
        d = make(w=[1.0], mu=[0.0], sd=[1.5])
        self.assertAlmostEqual(float(d.quantile([0.5])), 100, delta=1e-6)
        self.assertAlmostEqual(float(d.mean()), 308.02, delta=0.01)
        kinds = torch.tensor([2, 2, 1, 3, 0])
        nll = Lifetime(torch.zeros(5, 1), torch.zeros(5, 1), torch.full((5, 1), 1.5)).nll(
            kinds, torch.tensor([1.0, 1, 100, 1, -5]), torch.tensor([100.0, 0, 0, 100, 0]), torch.tensor([math.inf, math.inf, 0, math.inf, 0]))
        np.testing.assert_allclose(nll, [math.log(2), 0, math.log(1.5) + math.log(100) + 0.5 * math.log(2 * math.pi), math.log(2), 0],
                                   atol=1e-12)

    def test_far_tails_stay_finite(self):
        d = make(ETAS[2], w=[1.0], mu=[3.0], sd=[0.05])
        self.assertTrue(d.bands()[0].isfinite().all())
        self.assertTrue(d.log_cdf(torch.tensor([1.0])).isfinite().all())
        d = make(ETAS[2], w=[1.0], mu=[-3.0], sd=[0.05])
        self.assertTrue(d.log_sf(torch.tensor([5000.0])).isfinite().all())
        self.assertTrue(math.isfinite(float(d.log_pdf(torch.tensor(5000.0)))))

    def test_quantiles_and_scale(self):
        d = make(ETAS[1])
        q = d.quantile([0.05, 0.5, 0.95])
        np.testing.assert_allclose(1 - d.sf(q), [0.05, 0.5, 0.95], atol=1e-9)
        self.assertAlmostEqual(float(make().scaled(1.3, keep_mean=True).mean()), float(make().mean()), delta=1e-9)

    def test_crps(self):
        d1 = make(w=[1.0], mu=[0.4], sd=[0.7])
        y, m, s = 220.0, 0.4, 0.7  # closed form for one lognormal
        z = (math.log(y / 100) - m) / s
        exact = y * (2 * ndtr(z) - 1) - 2 * 100 * math.exp(m + s * s / 2) * (ndtr(z - s) + ndtr(s / math.sqrt(2)) - 1)
        np.testing.assert_allclose(float(d1.crps(torch.tensor(y))), exact, rtol=1e-6)
        for y in (5.0, 100.0, 450.0, 2500.0):
            f, d = density(ETAS[2]), make(ETAS[2])
            grid = np.unique(np.r_[np.linspace(0, 3000, 60001), np.geomspace(3000, 60000, 20001), y])
            below = 1 - d.sf(torch.tensor(grid)).numpy()
            a, b = grid <= y, grid >= y
            direct = np.trapezoid(below[a] ** 2, grid[a]) + np.trapezoid((1 - below[b]) ** 2, grid[b])
            np.testing.assert_allclose(float(d.crps(torch.tensor(y))), direct, rtol=2e-5)
            self.assertAlmostEqual(integrate(f, 0, np.inf), 1, delta=1e-8)

    def test_no_news_forecast(self):
        d = make(ETAS[1])
        s, ok = d.conditional_sf(torch.tensor(100.0), torch.tensor([0.0, 25, 300]))
        self.assertTrue(bool(ok))
        np.testing.assert_allclose(s, d.sf(torch.tensor([100.0, 125, 400])) / d.sf(torch.tensor([100.0])), rtol=1e-12)
        self.assertAlmostEqual(float(d.conditional_sf(torch.tensor(0.0), torch.tensor([300.0]))[0]), float(d.sf(torch.tensor([300.0]))))
        self.assertFalse(bool(make(w=[1.0], mu=[0.0], sd=[0.05]).conditional_sf(torch.tensor(900.0), torch.tensor([10.0]))[1]))

    def test_gradients(self):
        rng = np.random.default_rng(1)
        lw = torch.log_softmax(torch.tensor(rng.normal(size=(4, 6))), -1)
        mu = torch.tensor(rng.normal(0.8, 0.5, (4, 6)), requires_grad=True)
        sd = torch.tensor(rng.uniform(0.3, 1, (4, 6)), requires_grad=True)
        eta = torch.tensor(rng.normal(size=(4, 4)), requires_grad=True)
        kind, t = torch.tensor([1, 2, 3, 1]), torch.tensor([250.0, 150, 80, 900])

        def f(mu, sd, eta):
            d = Lifetime(lw, mu, sd, eta)
            return torch.stack([d.nll(kind, t, t, t + 300).sum(), d.mean().sum() / 100, d.sf(torch.tensor([50.0, 400])).sum(),
                                d.variance().sum() / 1e4])
        self.assertTrue(torch.autograd.gradcheck(f, (mu, sd, eta), atol=1e-6, rtol=1e-4))

    def test_mixed(self):
        a, b = make(ETAS[1]), make(ETAS[2])
        m = Mixed([a, b], [0.3, 0.7])
        r = torch.tensor([50.0, 700.0])
        np.testing.assert_allclose(m.sf(r), 0.3 * a.sf(r) + 0.7 * b.sf(r))
        q = m.quantile([0.1, 0.9])
        np.testing.assert_allclose(1 - m.sf(q), [0.1, 0.9], atol=1e-9)
        self.assertGreater(float(m.variance()), 0)
        with self.assertRaises(ValueError):
            Mixed([a, b], [0.5, 0.6])


if __name__ == "__main__":
    unittest.main()
