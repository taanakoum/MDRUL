"""V2.1 state model against independent references (handbook 7.1 to 7.6, 15.1, 15.4)."""
import math
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm
from wp03.core import filter_sequence, log_kernel, tail_factor

from v21.models import joint_filter as jf
from v21.models.phase_generator import PhaseGenerator, exits, kernel
from v21.models.speed_grid import SpeedGrid

ZERO = torch.zeros(3, dtype=torch.float64)


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(np.asarray(torch.as_tensor(a).detach()), np.asarray(torch.as_tensor(b).detach()), atol=tol, rtol=tol)


def model(phases=(2, 2, 2, 1), nodes=9, life=400.0, spread=0.2):
    return PhaseGenerator(life, phases), SpeedGrid(nodes, spread)


def forward(gen, grid, gaps, log_b, fresh=None, valid=None):
    """gaps, fresh, valid [B, L]; log_b [B, L, K]"""
    gaps = torch.as_tensor(gaps, dtype=torch.float64)
    fresh = torch.ones_like(gaps, dtype=torch.bool) if fresh is None else fresh
    valid = torch.ones_like(gaps, dtype=torch.bool) if valid is None else valid
    t = gen.transient(ZERO, grid.speeds())
    k = kernel(t.expand(*gaps.shape, *t.shape), gaps[..., None].expand(*gaps.shape, len(grid)))
    return jf.run(jf.initial(grid.log_weight, len(gen.state), len(gaps)), k, log_b, gen.state, fresh, valid), t


class Generator(unittest.TestCase):
    def test_one_rate_and_units(self):
        gen = PhaseGenerator(50.0, (1,))  # rate 2 per 100 s
        t = gen.transient(ZERO, torch.zeros(1, dtype=torch.float64))
        close(kernel(t, 50.0)[0, 0, 0], np.exp(-1))
        close(jf.passage_mean(torch.ones(1, 1, dtype=torch.float64), t), 50.0)

    def test_four_equal_states_last_400_seconds(self):
        for phases in ((1, 1, 1, 1), (2, 2, 2, 1), (3, 1, 2, 2)):
            gen = PhaseGenerator(400.0, phases)
            t = gen.transient(ZERO, torch.zeros(1, dtype=torch.float64))
            start = torch.zeros(1, sum(phases), dtype=torch.float64)
            start[0, 0] = 1
            close(jf.passage_mean(start, t), 400.0)  # phases do not lengthen a state

    def test_dwell_variance_shrinks_with_phases(self):
        gen = PhaseGenerator(100.0, (2,))
        t = gen.transient(ZERO, torch.zeros(1, dtype=torch.float64))[0].detach().numpy()
        one, u = np.ones(2), np.linalg.inv(-t)
        mean, second = u[0] @ one * 100, 2 * (u @ u)[0] @ one * 1e4
        close(mean, 100.0)
        close(second - mean**2, 1e4 / 2)

    def test_full_generator_and_semigroup(self):
        gen, grid = model()
        with torch.no_grad():
            gen.beta += torch.tensor([0.3, -0.2, 0.1])
        q = gen.full(torch.tensor([1.0, 0.5, -1.0]), grid.speeds())
        close(q.sum(-1), torch.zeros(9, 8))
        off = q - torch.diag_embed(torch.diagonal(q, dim1=-2, dim2=-1))
        self.assertTrue((off >= 0).all())
        close(q[:, -1], torch.zeros(9, 8))
        p = kernel(q, 130.0)
        close(p.sum(-1), torch.ones(9, 8))
        close(p, np.stack([expm(m * 1.3) for m in q.detach().numpy()]))
        close(kernel(q, 0.0), torch.eye(8).expand(9, 8, 8))
        close(kernel(q, 25.0) @ kernel(q, 75.0), kernel(q, 100.0))
        close(p[:, :7, :7], kernel(gen.transient(torch.tensor([1.0, 0.5, -1.0]), grid.speeds()), 130.0))

    def test_faster_tools_have_higher_rates(self):
        gen, grid = model()
        r = gen.rates(ZERO, grid.speeds())
        self.assertTrue((r.diff(dim=0) > 0).all())
        with self.assertRaises(ValueError):
            kernel(gen.transient(ZERO, grid.speeds()), -1.0)

    def test_quadrature(self):
        grid = SpeedGrid(9, 0.2)
        w, b = grid.log_weight.exp(), grid.speeds()
        close([w.sum(), (w * b).sum(), (w * b * b).sum()], [1, 0, 0.04])


class HandbookFixture(unittest.TestCase):
    """Handbook 15.4 written out in NumPy, and the same numbers from the PyTorch code."""

    def reference(self):
        x, w = hermgauss(9)
        w, b = w / np.sqrt(np.pi), 0.2 * np.sqrt(2) * x
        k, d, g = np.array([0, 0, 1, 1, 2, 2, 3]), np.array([2, 2, 2, 1]), np.eye(4)

        def ker(offset, gap):
            rates = np.logaddexp(0, offset) * d[k]
            q = np.zeros((8, 8))
            q[np.arange(7), np.arange(7)] = -rates
            q[np.arange(7), np.arange(1, 8)] = rates
            return expm(q * gap / 100)[:7, :7]
        u = w[:, None] * np.stack([ker(z, 200)[0] for z in b])
        v = u * np.array([0.1, 0.2, 0.6, 0.1])[k]
        return u.sum(), v / v.sum(), (v / v.sum()) @ g[k], b

    def test_published_numbers(self):
        from v21.models.lifetime import Lifetime

        survival, joint, macro, b = self.reference()
        gen, grid = model()
        with torch.no_grad():
            gen.alpha.zero_()  # the fixture uses softplus(b) without the 1e-6 floor
        f, _ = forward(gen, grid, [[200.0]], torch.log(torch.tensor([[[0.1, 0.2, 0.6, 0.1]]])))
        self.assertAlmostEqual(float(f.log_survival[0, 0].exp()), 0.98309806, delta=1e-6)
        self.assertAlmostEqual(survival, 0.98309806, delta=1e-7)
        close(f.posterior[0, 0], joint, 1e-5)  # differs by the rate floor only
        mu = torch.tensor(b)[:, None] - torch.arange(4, dtype=torch.float64) * 0.1
        d = Lifetime(torch.tensor(macro).log().flatten(), mu.flatten(), torch.tensor(0.5))
        self.assertAlmostEqual(float(d.mean()), 101.25629394, delta=1e-7)
        self.assertAlmostEqual(float(d.variance()), 3436.81278857, delta=1e-6)
        mean, *parts = d.parts(9, 4)
        close(sum(parts), d.variance())
        close(mean, d.mean())


class Filter(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.gaps = torch.tensor(rng.uniform(20, 150, (2, 6)))
        self.gaps[:, 3] = 0
        self.log_b = torch.tensor(rng.normal(0, 2, (2, 6, 4)))

    def test_matches_wp03_without_phases_and_speed(self):
        gen, grid = model((1, 1, 1, 1), 1, 700.0)
        fresh = torch.ones(2, 6, dtype=torch.bool)
        fresh[1, 2] = False
        f, t = forward(gen, grid, self.gaps, self.log_b, fresh)
        q = gen.full(ZERO, grid.speeds())[0]
        for i in range(2):
            mass = torch.log(torch.tensor([1.0, 0, 0, 0], dtype=torch.float64))
            total = 0.0
            for j in range(6):
                k = log_kernel(q, self.gaps[i, j])[:4, :4]
                u = torch.logsumexp(mass[:, None] + k, 0) + (self.log_b[i, j] if fresh[i, j] else 0)
                total, mass = total + torch.logsumexp(u, 0), u - torch.logsumexp(u, 0)
                close(f.posterior[i, j, 0], mass.exp())
            close(f.log_step[i].sum(), total)
            for kind, bounds in ((1, dict(gap_s=torch.tensor(90.0))), (2, dict(gap_s=torch.tensor(90.0))),
                                 (3, dict(lower_s=torch.tensor(50.0), upper_s=torch.tensor(90.0)))):
                mine = jf.tail(f.final[i:i + 1], t[None], torch.tensor([kind]), torch.tensor([90.0]),
                               torch.tensor([90.0 if kind == 2 else 50.0]), torch.tensor([90.0]))
                name = {1: "exact", 2: "right_censored", 3: "interval"}[kind]
                other = torch.logsumexp(mass + tail_factor(q, name, **bounds), -1)
                close(mine[0], other)

    def test_brute_force_over_speed(self):
        """Each node alone, then Bayes over nodes: the joint filter must give the same speeds, states and likelihood."""
        gen, grid = model(life=700.0)
        f, t = forward(gen, grid, self.gaps, self.log_b)
        weight, posts = [], []
        for d in range(9):
            mass, total = np.eye(7)[0], 0.0
            for j in range(6):
                u = mass @ expm(t[d].detach().numpy() * float(self.gaps[0, j]) / 100) * np.exp(self.log_b[0, j].numpy())[gen.state]
                total, mass = total + np.log(u.sum()), u / u.sum()
            weight.append(float(grid.log_weight[d]) + total)
            posts.append(mass)
        weight = np.array(weight)
        evidence = np.logaddexp.reduce(weight)
        close(f.log_step[0].sum(), evidence)
        close(f.posterior[0, -1], np.exp(weight - evidence)[:, None] * np.array(posts))

    def test_empty_and_padded_events(self):
        gen, grid = model(life=700.0)
        fresh, valid = torch.ones(2, 6, dtype=torch.bool), torch.ones(2, 6, dtype=torch.bool)
        fresh[:, 3], valid[1, 4:] = False, False
        noise = self.log_b.clone()
        noise[1, 4:], noise[:, 3] = 1e6, float("nan")
        f, _ = forward(gen, grid, self.gaps, noise, fresh, valid)
        close(f.posterior[:, 3], f.posterior[:, 2])  # nothing new and no cutting time: nothing changes
        close(f.log_step[:, 3], torch.zeros(2))
        close(f.final[1], f.posterior[1, 3])
        g, _ = forward(gen, grid, self.gaps[1:, :4], self.log_b[1:, :4], fresh[1:, :4])
        close(g.final[0], f.final[1])
        close(f.log_step[1, 4:], torch.zeros(2))

    def test_time_alone_moves_the_state(self):
        gen, grid = model(life=700.0)
        fresh = torch.zeros(1, 3, dtype=torch.bool)
        f, _ = forward(gen, grid, [[100.0, 100.0, 100.0]], torch.zeros(1, 3, 4), fresh)
        first = f.posterior[0, :, :, :2].sum((1, 2))
        self.assertTrue((first.diff() < 0).all())
        _, mean, var = jf.speed_moments(f.posterior[0], grid.speeds())
        self.assertTrue((mean.diff() < 0).all() and (mean < 0).all())  # surviving without news speaks for a slow tool
        self.assertTrue((var > 0).all())

    def test_gradients_match_finite_differences(self):
        gen, grid = model(life=700.0)

        def score():
            f, t = forward(gen, grid, self.gaps, self.log_b)
            return -(f.log_step.sum() + jf.tail(f.final, t.expand(2, -1, -1, -1), torch.tensor([1, 2]), torch.tensor([80.0, 0]),
                                                torch.tensor([0.0, 60]), torch.tensor([0.0, 0])).sum())
        score().backward()
        for p in (gen.alpha, grid.raw):
            flat, g = p.data.view(-1), p.grad.view(-1)
            for i in range(len(flat)):
                old = float(flat[i])
                flat[i] = old + 1e-5
                up = float(score())
                flat[i] = old - 1e-5
                down = float(score())
                flat[i] = old
                self.assertAlmostEqual(float(g[i]), (up - down) / 2e-5, delta=1e-5 * max(1, abs(float(g[i]))))

    def test_passage(self):
        gen, grid = model(life=700.0)
        f, t = forward(gen, grid, self.gaps, self.log_b)
        s = jf.passage_survival(f.final, t.expand(2, -1, -1, -1), (0, 100, 300))
        close(s[:, 0], torch.ones(2))
        self.assertTrue((s.diff(dim=-1) < 0).all())
        r = torch.linspace(0, 20000, 4001, dtype=torch.float64)
        area = torch.trapezoid(jf.passage_survival(f.final[:1], t[None], r)[0], r)
        self.assertAlmostEqual(float(area), float(jf.passage_mean(f.final[:1], t[None])[0]), delta=0.2)
        self.assertTrue((exits(t)[:, :-1].abs() < 1e-12).all())  # only the last phase can end


class SmallProbabilities(unittest.TestCase):
    """A late state is almost impossible after a short gap, yet a measurement may point to it. Value and gradient must stay
    accurate relative to such tiny probabilities (found in the first synthetic P5: gradients of 1e22)."""

    def test_entries_are_exact_however_small(self):
        rate = 0.3
        t = torch.diag_embed(torch.full((7,), -rate, dtype=torch.float64)) + torch.diag_embed(torch.full((6,), rate, dtype=torch.float64), offset=1)
        for gap in (1e-4, 0.5, 90.0, 4000.0, 60000.0):
            x = rate * gap / 100
            want = torch.tensor([math.exp(-x + j * math.log(x) - math.lgamma(j + 1)) for j in range(7)], dtype=torch.float64)  # Poisson
            torch.testing.assert_close(kernel(t, gap)[0], want, rtol=1e-11, atol=0.0)

    def test_gradient_under_contradicting_evidence(self):
        g = PhaseGenerator(3000.0)
        state = g.state

        def score(alpha):
            old = g.alpha.data
            g.alpha.data = alpha
            k = kernel(g.transient(torch.zeros(3), torch.tensor([-0.4, 0.0, 0.4], dtype=torch.float64)), torch.tensor(5.0))
            log_b = torch.tensor([[[-300.0, -200.0, -100.0, 0.0]]], dtype=torch.float64)
            start = jf.initial(torch.full((3,), -math.log(3), dtype=torch.float64), 7, 1)
            out = jf.run(start, k[None, None], log_b, state, torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)).log_step.sum()
            grad = torch.autograd.grad(out, g.alpha)[0]
            g.alpha.data = old
            return float(out), grad
        a = g.alpha.data.clone()
        _, grad = score(a)
        for j in range(4):
            e = torch.zeros(4, dtype=torch.float64)
            e[j] = 1e-5
            slope = (score(a + e)[0] - score(a - e)[0]) / 2e-5
            self.assertAlmostEqual(float(grad[j]), slope, delta=1e-5 * max(1.0, abs(slope)))


if __name__ == "__main__":
    unittest.main()
