"""V3 handbook 7 and 15: generator, kernel, couplings, joint filter by enumeration, susceptibility flows against quadrature."""
import itertools
import math
import unittest

import numpy as np
import torch
from scipy.linalg import expm

from v21.models.emission import Emission as Reference
from v21.models.phase_generator import PhaseGenerator, kernel as chain
from v3.dynamics import filtering, neural_generator as ng
from v3.dynamics.emissions import Couplings, Emission
from v3.dynamics.susceptibility import Flow, Susceptibility, normal, summarize

torch.set_num_threads(1)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def lam(*shape, seed=0):
    return torch.exp(torch.randn(*shape, 4, dtype=torch.float64, generator=gen(seed)) * 0.7)


class Generator(unittest.TestCase):
    def test_rows_kernels_and_half_steps(self):
        for skip in (None, torch.tensor([-1.0, 0.5], dtype=torch.float64)):
            q = ng.build(lam(3, 2), skip=skip)
            self.assertLess(float(q.sum(-1).abs().max()), 1e-12)
            self.assertTrue((q[..., -1, :] == 0).all())
            for gap in (0.0, 3.0, 80.0, 1500.0):
                p = ng.kernel(q, gap)
                self.assertGreaterEqual(float(p.min()), 0.0)
                self.assertLess(float((p.sum(-1) - 1).abs().max()), 1e-10)
                np.testing.assert_allclose(p[1, 1].numpy(), expm(q[1, 1].numpy() * gap / 100), atol=1e-12)
                half = ng.kernel(q, gap / 2)
                torch.testing.assert_close(half @ half, p, atol=1e-12, rtol=0)
                row = torch.softmax(torch.randn(3, 2, 8, dtype=torch.float64, generator=gen(1)), -1)
                torch.testing.assert_close(ng.advance(row, q, gap), (row[..., None, :] @ p)[..., 0, :], atol=1e-11, rtol=0)

    def test_zero_adjustment_is_the_reference_chain(self):
        ref = PhaseGenerator(2500.0)
        with torch.no_grad():
            ref.alpha += torch.tensor([0.3, -0.2, 0.1, 0.4])
        speeds, c = torch.linspace(-0.5, 0.5, 9, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
        for kind in ng.KINDS:
            net = ng.RateAdjustment(kind)
            g = net(torch.randn(1, 96), torch.randn(1, 16), torch.ones(1), speeds, torch.full((1, 4), 0.25))
            self.assertEqual(float(g.abs().max()), 0.0)
        q = ng.build(ng.rates(ref.alpha, ref.beta, c, speeds, g[0]))
        torch.testing.assert_close(q, ref.full(c, speeds), atol=1e-13, rtol=0)
        torch.testing.assert_close(ng.kernel(q, 140.0)[..., :7, :7], chain(ref.transient(c, speeds), 140.0), atol=1e-12, rtol=0)

    def test_adjustment_is_centred_on_the_fit_prefixes(self):
        net, speeds = ng.RateAdjustment("state"), torch.linspace(-1, 1, 3, dtype=torch.float64)
        torch.nn.init.normal_(net.net[-1].weight), torch.nn.init.normal_(net.personal.weight)
        rows = [(torch.randn(n, 96), torch.randn(n, 16), torch.rand(n), speeds, torch.full((n, 4), 0.25)) for n in (5, 11)]
        net.centre(rows)
        mean = torch.stack([net(*r).mean((0, 1)) for r in rows]).mean(0)
        self.assertLess(float(mean.abs().max()), 1e-6)

    def test_gradient_through_the_kernel(self):
        x = lam(1).log().requires_grad_()
        skip = torch.tensor([-1.0, 0.3], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, s: ng.kernel(ng.build(a.exp(), skip=s), 260.0), (x, skip), eps=1e-6, atol=1e-6))

    def test_skip_share(self):
        q = ng.build(torch.ones(4, dtype=torch.float64), skip=torch.tensor([50.0, 50.0], dtype=torch.float64))
        mass = torch.zeros(8, dtype=torch.float64)
        mass[1] = 1.0
        self.assertAlmostEqual(float(ng.skip_share(q, mass)), 0.1 / 1.1, places=10)


class Emissions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.base = Reference()
        with torch.no_grad():
            for p in (self.base.mean, self.base.log_sd, self.base.offset):
                p += torch.randn_like(p) * 0.4
        self.v, self.h, self.c = torch.randn(6, 16), torch.randn(6, 96), torch.randn(6, 16)
        self.pattern, self.quality = torch.tensor([1, 2, 3, 1, 2, 3]), torch.rand(6, dtype=torch.float64)

    def test_start_is_the_reference_gaussian(self):
        want = self.base(self.v, self.pattern, self.quality)
        for full in (False, True):
            got = Emission(True, full)(self.base, self.v, self.pattern, self.quality, self.h, self.c)
            torch.testing.assert_close(got, want, atol=1e-10, rtol=0)

    def test_round_trip_and_determinant(self):
        net = Couplings()
        for n in net.nets:
            torch.nn.init.normal_(n[-1].weight, std=0.2)
        y = torch.randn(6, 4, 16, dtype=torch.float64)
        z, up = net(y, self.h, self.c, self.pattern)
        back, down = net.inverse(z, self.h, self.c, self.pattern)
        self.assertLess(float((back - y).abs().max()), 1e-6)   # the conditioner reads float32
        self.assertLess(float((up + down).abs().max()), 1e-6)
        net = net.double()
        z, up = net(y, self.h.double(), self.c.double(), self.pattern)
        back, down = net.inverse(z, self.h.double(), self.c.double(), self.pattern)
        self.assertLess(float((back - y).abs().max()), 1e-8), self.assertLess(float((up + down).abs().max()), 1e-8)
        one = lambda a: net(a.view(1, 4, 16), self.h[:1].double(), self.c[:1].double(), self.pattern[:1])[0][0, 2]  # noqa: E731
        j = torch.autograd.functional.jacobian(one, y[:1].flatten()).view(16, 4, 16)[:, 2]
        self.assertAlmostEqual(float(torch.linalg.slogdet(j)[1]), float(up[0, 2]), places=8)

    def test_density_integrates_to_one_with_correlations(self):
        net = Emission(True, True).double()
        for n in net.couplings.nets:
            torch.nn.init.normal_(n[-1].weight, std=0.1)
        torch.nn.init.normal_(net.lower, std=0.2)
        mean, sd = net.gaussian(self.base, self.pattern[:1], self.quality[:1])
        n, wide = 200000, 1.6   # importance sampling from a wider Gaussian
        e = torch.randn(n, 16, dtype=torch.float64, generator=gen(5))
        v = mean[0, 1] + wide * sd[0, 1] * e
        wrap = lambda x: x[:1].double().expand(n, -1)  # noqa: E731
        with torch.no_grad():
            log_p = net(self.base, v, self.pattern[:1].expand(n), self.quality[:1].expand(n), wrap(self.h), wrap(self.c))[:, 1]
        w = torch.exp(log_p - (normal(e).sum(-1) - (wide * sd[0, 1]).log().sum()))
        self.assertLess(abs(float(w.mean()) - 1), 4 * float(w.std()) / math.sqrt(n))

    def test_the_pattern_stays_unknown_unless_declared(self):
        net = Emission(True)
        for n in net.couplings.nets:
            torch.nn.init.normal_(n[-1].weight, std=0.2)
        a = net(self.base, self.v, self.pattern, self.quality, self.h, self.c)
        with torch.no_grad():
            net.couplings.pattern.weight[1:] += 5
        torch.testing.assert_close(net(self.base, self.v, self.pattern, self.quality, self.h, self.c), a)
        self.assertGreater(float((net(self.base, self.v, self.pattern, self.quality, self.h, self.c, True) - a).abs().max()), 1e-3)


class Filter(unittest.TestCase):
    def enumerate(self, weight, kernels, like, survived):
        """Sums over every path of node and phase: posterior after the last event and total evidence."""
        d, t, n = len(weight), len(kernels), kernels[0].shape[-1]
        post = np.zeros((d, n))
        for node in range(d):
            for path in itertools.product(range(n), repeat=t):
                p, now = weight[node], 0
                for k, b, to in zip(kernels, like, path):
                    p *= float(k[node, now, to]) * (1.0 if b is None else float(b[to]))
                    p *= 0.0 if survived and to == n - 1 else 1.0
                    now = to
                post[node, path[-1]] += p
        return post / post.sum(), math.log(post.sum())

    def test_two_nodes_three_phases_three_events(self):
        q = torch.zeros(2, 4, 4, dtype=torch.float64)
        for node, r in enumerate(((1.0, 2.0, 0.7), (0.4, 1.1, 2.0))):
            for j, x in enumerate(r):
                q[node, j, j], q[node, j, j + 1] = -x, x
        w = torch.tensor([0.3, 0.7], dtype=torch.float64)
        like = [torch.tensor([0.2, 1.4, 0.3, 0.9], dtype=torch.float64), None, torch.tensor([0.05, 0.4, 2.0, 0.6], dtype=torch.float64)]
        kernels = [ng.kernel(q, g) for g in (60.0, 110.0, 0.0)]
        for survived in (False, True):
            log_w, total = filtering.start(w.log(), 4), 0.0
            for k, b in zip(kernels, like):
                log_w, s = filtering.predict(log_w, k, survived)
                total = total + s
                if b is not None:
                    log_w, z = filtering.assimilate(log_w, b.log())
                    total = total + z
            post, evidence = self.enumerate(w.numpy(), kernels, like, survived)
            np.testing.assert_allclose(log_w.exp().numpy(), post, atol=1e-9)
            self.assertAlmostEqual(float(total), evidence, places=9)
            if not survived:  # no news: nothing is lost
                self.assertAlmostEqual(float(filtering.predict(log_w, kernels[0])[0].exp().sum()), 1.0, places=12)

    def test_reading_the_mass(self):
        group = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1, 2, 2, 3]), 4)
        w = torch.rand(5, 9, 8, dtype=torch.float64, generator=gen(2))
        w = w / w.sum((-1, -2), keepdim=True)
        w[4] = 0.0
        w[4, :, 7] = 1 / 9
        s = filtering.read(filtering.safe_log(w), group, torch.linspace(-1, 1, 9, dtype=torch.float64))
        torch.testing.assert_close(s["gamma"].sum(-1), torch.ones(5, dtype=torch.float64))
        torch.testing.assert_close(s["crossed"], w[..., 7].sum(-1))
        self.assertEqual(s["fallback"].tolist(), [False] * 4 + [True])
        torch.testing.assert_close(s["gamma"][4], torch.tensor([0, 0, 0, 1.0], dtype=torch.float64), atol=1e-12, rtol=0)


class Draws(unittest.TestCase):
    def test_flow_round_trips(self):
        for p in (1, 2, 4, 8):
            f = Flow(p, 16).double()
            for n in f.nets:
                torch.nn.init.normal_(n[-1].weight, std=0.3)
            e, c = torch.randn(7, p, dtype=torch.float64), torch.randn(1, 16, dtype=torch.float64)
            u, up = f(e, c)
            back, again = f.inverse(u, c)
            self.assertLess(float((back - e).abs().max()), 1e-7)
            self.assertLess(float((up - again).abs().max()), 1e-6)

    def test_equal_prior_and_proposal(self):
        for prior in ("gaussian", "flow"):
            s = Susceptibility(2, prior, "prior")
            u, ratio = s.draw(torch.randn(3, 32, 2, dtype=torch.float64), None, torch.zeros(3, 16))
            _, w, ess = summarize(ratio, torch.zeros(3, 32, dtype=torch.float64))
            torch.testing.assert_close(ess, torch.full((3,), 32.0, dtype=torch.float64))

    def test_importance_sampling_against_quadrature(self):
        """One coordinate, a Gaussian observation of twice its value: evidence and posterior mean are known by integration."""
        torch.manual_seed(1)
        s = Susceptibility(1, "flow", "learned")
        for n in (*s.prior.nets, *s.shape.nets, s.guess):
            torch.nn.init.normal_(n[-1].weight, std=0.03)
        c0, code = torch.randn(1, 16), torch.randn(1, 96)
        like = lambda u: normal((1.3 - 2 * u[..., 0]) / 0.8) - math.log(0.8)  # noqa: E731
        with torch.no_grad():
            grid = torch.linspace(-9, 9, 6001, dtype=torch.float64)[None, :, None]
            joint = torch.exp(s.log_prior(grid, c0) + like(grid))[0]
            z = float(torch.trapezoid(joint, grid[0, :, 0]))
            mean = float(torch.trapezoid(joint * grid[0, :, 0], grid[0, :, 0])) / z
            self.assertAlmostEqual(float(torch.trapezoid(s.log_prior(grid, c0).exp()[0], grid[0, :, 0])), 1.0, places=6)
            u, ratio = s.draw(torch.randn(1, 200000, 1, dtype=torch.float64), code, c0)
            bound, w, ess = summarize(ratio, like(u))
        self.assertGreater(float(ess), 2000)
        each = torch.exp(ratio + like(u))[0]
        self.assertLess(abs(math.exp(-float(bound)) - z), 4 * float(each.std()) / math.sqrt(200000))
        spread = math.sqrt(float((w[0].square() * (u[0, :, 0] - mean).square()).sum()))
        self.assertLess(abs(float((w[0] * u[0, :, 0]).sum()) - mean), 4 * spread)


if __name__ == "__main__":
    unittest.main()
