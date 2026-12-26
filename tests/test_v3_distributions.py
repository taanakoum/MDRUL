"""V3 handbook 8 and 15: splines, direct law, hazard, structural histogram and blends against independent numerical references."""
import math
import unittest

import numpy as np
import torch
from scipy import integrate, stats

from v3.distributions import spline
from v3.distributions.hazard import HazardLaw, HazardNet
from v3.distributions.law import Blend, Histogram, Lognormal, Mixture, log_minus

torch.set_num_threads(1)


def raw(*shape, bins=16, scale=1.0, seed=0):
    return scale * torch.randn(*shape, spline.width(bins), dtype=torch.float64, generator=torch.Generator().manual_seed(seed))


class Splines(unittest.TestCase):
    def test_zero_is_the_identity_and_tails_are_linear(self):
        k = spline.knots(torch.zeros(1, 47, dtype=torch.float64))
        u = torch.linspace(-8, 8, 201, dtype=torch.float64)[None]
        y, slope = spline.forward(k, u)
        torch.testing.assert_close(y, u, atol=1e-12, rtol=0)
        torch.testing.assert_close(slope, torch.zeros_like(u), atol=1e-12, rtol=0)
        k = spline.knots(raw(1))
        out = u.abs() >= 5
        self.assertTrue(torch.equal(spline.forward(k, u)[0][out], u[out]))

    def test_inverse_slope_and_continuity(self):
        for bins in (8, 16, 32):
            k = spline.knots(raw(5, bins=bins))
            u = torch.linspace(-6, 6, 997, dtype=torch.float64).expand(5, -1)
            y, slope = spline.forward(k, u)
            self.assertTrue((y.diff(dim=-1) > 0).all())
            back, again = spline.inverse(k, y)
            self.assertLess(float((back - u).abs().max()), 1e-7)
            self.assertLess(float((again - slope).abs().max()), 1e-6)
            self.assertLess(float((spline.inverse_by_bisection(k, y) - back).abs().max()), 1e-7)
            h = 1e-6
            near = (spline.forward(k, u + h)[0] - spline.forward(k, u - h)[0]) / (2 * h)
            clear = (u[..., None] - k[0][:, None]).abs().amin(-1) > 1e-4
            self.assertLess(float(((near / slope.exp() - 1).abs())[clear].max()), 1e-6)
            at = k[0][:, 1:-1]
            self.assertLess(float((spline.forward(k, at + 1e-10)[0] - spline.forward(k, at - 1e-10)[0]).abs().max()), 1e-8)

    def test_gradients_of_the_inverse(self):
        r = raw(2, scale=0.5).requires_grad_()
        y = torch.tensor([[-3.1, 0.2, 2.7], [-1.3, 0.9, 4.1]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: spline.inverse(spline.knots(a), b), (r, y), eps=1e-6, atol=1e-6))

    def test_student_base(self):
        t = torch.tensor([-300.0, -8, -1, 0, 0.5, 3, 40, 2000], dtype=torch.float64)
        np.testing.assert_allclose(spline.student5_log_sf(t).numpy(), stats.t.logsf(t.numpy(), 5), rtol=1e-9, atol=1e-14)  # a log this close to zero carries the rounding of one
        np.testing.assert_allclose(spline.student5_log_pdf(t).numpy(), stats.t.logpdf(t.numpy(), 5), rtol=1e-12)


def direct(seed=0, base="normal", layers=2, components=3, bins=16):
    p = spline.Direct(raw(2, components, layers, bins=bins, scale=0.7, seed=seed), 1.9, 0.6, base)
    return Mixture(torch.log_softmax(torch.randn(2, components, dtype=torch.float64, generator=torch.Generator().manual_seed(seed + 9)), -1), p)


class Laws(unittest.TestCase):
    def proper(self, law, top=4e5, moment=2e-3):
        """The density is the derivative of the cdf and of minus the survival function at every point, both tails add to one, and
        the mean is the integral of the survival curve."""
        n = law.shape[0]
        r = torch.tensor(np.geomspace(3.1, 8970.0, 60)).expand(n, -1).clone().requires_grad_()
        pdf = torch.stack([law.log_pdf(r[:, j]) for j in range(r.shape[1])], 1).exp().detach()
        for side, sign in ((law.cdf, 1), (law.sf, -1)):
            slope = torch.autograd.grad(side(r).sum(), r)[0] * sign
            torch.testing.assert_close(slope, pdf, atol=1e-12, rtol=1e-6)
        r = r.detach()
        torch.testing.assert_close(law.sf(r) + law.cdf(r), torch.ones_like(r), atol=1e-12, rtol=0)
        x, w = np.polynomial.legendre.leggauss(1000)
        t = torch.tensor(np.exp((x + 1) / 2 * math.log(top / 1e-3) + math.log(1e-3)))
        with torch.no_grad():
            mean = (law.sf(t.expand(n, -1)) * t * torch.tensor(w / 2 * math.log(top / 1e-3))).sum(-1) + 1e-3
            torch.testing.assert_close(mean, law.mean(), atol=0, rtol=moment)
        q = law.quantile([0.05, 0.5, 0.95])
        self.assertTrue((q.diff(dim=-1) > 0).all())
        torch.testing.assert_close(law.cdf(q), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64).expand(*law.shape, 3), atol=1e-6, rtol=0)

    def test_direct_law(self):
        self.proper(direct())
        self.proper(direct(3, layers=4, bins=8))

    def test_direct_law_with_student_base(self):
        self.proper(direct(1, "t5"), top=1e8)

    def test_untrained_expert_is_the_lognormal_of_the_fit_tools(self):
        p = Mixture(torch.zeros(1, 1), spline.Direct(torch.zeros(1, 1, 2, 47, dtype=torch.float64), 1.5, 0.4))
        q = Mixture(torch.zeros(1, 1), Lognormal(torch.full((1, 1), 1.5), torch.full((1, 1), 0.4, dtype=torch.float64)))
        r = torch.tensor([[20.0, 448, 9000]], dtype=torch.float64)
        torch.testing.assert_close(p.log_sf(r), q.log_sf(r), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p.log_pdf(r[:, 1]), q.log_pdf(r[:, 1]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p.mean(), q.mean(), atol=1e-3, rtol=1e-6)

    def test_moment_quadrature_settles(self):
        for base in ("normal", "t5"):
            p = direct(base=base).part
            for a, b in zip(p.moments(), p.moments(20)):
                torch.testing.assert_close(a, b, atol=0, rtol=1e-3)
        smooth = spline.Direct(raw(2, 3, 2, scale=0.05), 1.9, 0.6)  # where the handbook's rule is accurate, both agree
        for a, b in zip(smooth.moments(), smooth.hermite(128)):
            torch.testing.assert_close(a, b, atol=0, rtol=2e-3)
        p = direct().part  # and where it is not, doubling its nodes shows it
        self.assertGreater(float((p.hermite(64)[0] / p.hermite(128)[0] - 1).abs().max()), 0.01)

    def test_hazard_law(self):
        torch.manual_seed(0)
        net = HazardNet(6, level=0.1)
        torch.nn.init.normal_(net.net[-1].weight, std=0.5)
        net, x = net.double(), torch.randn(2, 3, 6, dtype=torch.float64)
        self.proper(Mixture(torch.log_softmax(torch.zeros(2, 3, dtype=torch.float64), -1), HazardLaw(net, x, nodes=8)), top=1e6)
        with torch.no_grad():
            law = Mixture(torch.log_softmax(torch.zeros(2, 3, dtype=torch.float64), -1), HazardLaw(net, x))
            fine = Mixture(law.log_weight, HazardLaw(net, x, nodes=64))
            r = torch.tensor([[70.0, 640, 5000]], dtype=torch.float64).expand(2, -1)
            torch.testing.assert_close(law.log_sf(r), fine.log_sf(r), atol=1e-9, rtol=1e-9)

    def test_histogram(self):
        counts = torch.zeros(2, 129)
        counts[0, 3:9], counts[1, 0], counts[1, 128] = 100, 300, 700
        law = Histogram.from_counts(counts, excess_s=1000.0)
        torch.testing.assert_close(law.log_mass.exp().sum(-1), torch.ones(2, dtype=torch.float64))
        self.proper(law, moment=2e-2)
        self.assertGreater(float(Histogram.from_counts(counts, pseudo=0.01).sf([12800.0])[1, 0]), float(law.sf([12800.0])[1, 0]))

    def test_censored_and_interval_outcomes(self):
        law = direct()
        kind, nan = torch.tensor([2, 3]), math.nan
        got = law.nll(kind, torch.tensor([nan, nan]), torch.tensor([400.0, 200.0], dtype=torch.float64), torch.tensor([math.inf, 900.0], dtype=torch.float64))
        self.assertAlmostEqual(float(got[0]), -math.log(float(law.sf([400.0])[0, 0])), places=10)
        self.assertAlmostEqual(float(got[1]), -math.log(float(law.cdf([900.0])[1, 0] - law.cdf([200.0])[1, 0])), places=9)
        a, b = torch.tensor([-1e-9, -50.0], dtype=torch.float64), torch.tensor([-2e-9, -800.0], dtype=torch.float64)
        np.testing.assert_allclose(log_minus(a, b).numpy(), [math.log(1e-9), -50.0], rtol=1e-6)
        self.assertEqual(float(log_minus(a[:1], a[:1])), -math.inf)

    def test_crps_against_the_energy_form(self):
        law = Mixture(torch.zeros(1, 1), Lognormal(torch.full((1, 1), 1.0), torch.full((1, 1), 0.5, dtype=torch.float64)))
        y = 400.0
        d = stats.lognorm(0.5, scale=100 * math.e)
        want = integrate.quad(lambda r: d.cdf(r) ** 2, 0, y)[0] + integrate.quad(lambda r: d.sf(r) ** 2, y, 2e4, limit=300)[0]
        self.assertAlmostEqual(float(law.crps(torch.tensor([y]))[0]), want, places=4)

    def test_blend_and_a_missing_branch(self):
        a, b = direct(1), direct(2)
        s = Histogram.from_counts(torch.ones(2, 129))
        w = torch.tensor([[0.5, 0.2, 0.3], [0.7, 0.3, 0.0]], dtype=torch.float64)
        law = Blend([a, b, s], w.log())
        r = torch.tensor([[50.0, 800]], dtype=torch.float64).expand(2, -1)
        torch.testing.assert_close(law.sf(r), w[:, :1] * a.sf(r) + w[:, 1:2] * b.sf(r) + w[:, 2:] * s.sf(r), atol=1e-12, rtol=1e-12)
        self.proper(law, moment=2e-2)
        broken = Histogram(torch.full((2, 129), math.nan))
        got = Blend([a, b, broken], torch.tensor([[0.4, 0.6, 0.0]] * 2, dtype=torch.float64).log())
        self.assertTrue(got.sf(r).isfinite().all())


if __name__ == "__main__":
    unittest.main()
