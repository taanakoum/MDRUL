"""V3 handbook 7 (V3.7c) and 15: jumps, crossings, energy score, score-function gradients and the two alternative samplers."""
import math
import unittest

import numpy as np
import torch
from scipy import stats

from v3.dynamics import stochastic_dynamics as sd
from v3.dynamics.neural_generator import advance, build

torch.set_num_threads(1)


def start(b, n, wear=1.0, phase=0):
    return dict(h=torch.randn(b, 96), context=torch.randn(b, 16), wear=torch.full((b,), wear), nodes=torch.zeros(b, n, dtype=torch.float64), phase=torch.full((b, n), phase))


class Fixed(sd.WearProcess):
    """A process with constant coefficients, whose answers are known."""

    def __init__(self, kind="full", rate=0.3, shock=0.8, size=-1.0, spread=0.4):
        super().__init__(kind)
        self.k = torch.nn.Parameter(torch.tensor([rate, shock, size, spread]))

    def coefficients(self, z, macro, context, node):
        one = torch.ones(z.shape[:-1])
        return dict(drift=z * 0, noise=z * 0, rate=self.k[0] * one, shock=self.k[1] * one * (self.kind in ("full", "jumps")), size=self.k[2] * one, spread=self.k[3] * one)


class Process(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_mean_jump_damage(self):
        p, n, delta = Fixed(rate=0.0), 100000, 1.5
        with torch.no_grad():
            out = sd.rollout(p, start(1, n, 0.0), None, torch.tensor([[delta]], dtype=torch.float64))
        x = out["level"][0, :, 0]
        want = delta * 0.8 * math.exp(-1.0 + 0.4**2 / 2)
        self.assertLess(abs(float(x.mean()) - want), 4 * float(x.std()) / math.sqrt(n))

    def test_kinds(self):
        t = torch.arange(1, 5, dtype=torch.float64)[None]
        for kind in sd.KINDS:
            p = sd.WearProcess(kind, rate=0.1)
            with torch.no_grad():
                p.step[-1].bias[33] = 1.0
                out = sd.rollout(p, start(1, 200), None, t)
            self.assertTrue((out["level"].diff(dim=-1) >= 0).all())
            self.assertEqual(bool(out["count"].sum() > 0), kind in ("full", "jumps"))
            self.assertAlmostEqual(float(out["rate"][0, 0, 0]), 0.1, delta=0.03)

    def test_crossing_time_without_jumps(self):
        with torch.no_grad():
            out = sd.rollout(Fixed("deterministic", rate=0.25), start(1, 2, 1.0), None, torch.arange(1, 9, dtype=torch.float64)[None], threshold=torch.tensor([2.1]))
        self.assertAlmostEqual(float(out["crossed"][0, 0]), 1.1 / 0.25, places=5)

    def test_crossing_time_with_jumps(self):
        """Against a slow reference that walks through one step event by event."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            k = int(rng.integers(0, 4))
            when, size, smooth, need = rng.random(sd.MOST_JUMPS), rng.random(sd.MOST_JUMPS) * 0.5, rng.random() * 0.6, rng.random() * 1.2
            level, now, want = 0.0, 0.0, math.inf
            for i in sorted(range(k), key=lambda i: when[i]):
                if level + smooth * (when[i] - now) >= need:
                    break
                level, now = level + smooth * (when[i] - now) + size[i], when[i]
                if level >= need:
                    want = now
                    break
            if want == math.inf and now + (need - level) / smooth <= 1:
                want = now + (need - level) / smooth
            j = torch.arange(sd.MOST_JUMPS) < k
            got = float(sd.first_crossing(torch.tensor(0.0), torch.tensor(smooth), torch.tensor(size) * j, torch.tensor(when), torch.tensor(k), torch.tensor(need)))
            self.assertTrue(got == want or abs(got - want) < 1e-6, (got, want))

    def test_phase_simulation_matches_the_kernel(self):
        q = build(torch.tensor([0.5, 0.8, 1.0, 0.6], dtype=torch.float64))
        one = torch.eye(8, dtype=torch.float64)
        with torch.no_grad():
            out = sd.rollout(Fixed(), start(1, 40000), None, torch.tensor([[1.0, 2.5]], dtype=torch.float64),
                             lambda ph, level, delta, s: advance(one[ph], q.expand(*ph.shape, 8, 8), delta * 100))
        got = torch.bincount(out["phase"][0, :, 1], minlength=8) / 40000
        want = advance(one[0], q, 250.0)
        self.assertLess(float((got - want).abs().max()), 4 * 0.5 / math.sqrt(40000))
        self.assertAlmostEqual(float((out["absorbed"] <= 2.5).double().mean()), float(want[7]), delta=0.01)

    def test_counterfactuals_share_their_draws(self):
        p, s, t = sd.WearProcess(), start(1, 50), torch.arange(1, 4, dtype=torch.float64)[None]
        make = lambda: sd.noise(1, 50, 3, torch.Generator().manual_seed(4))  # noqa: E731
        with torch.no_grad():
            a, b = sd.rollout(p, s, None, t, draws=make()), sd.rollout(p, s, None, t, draws=make())
        self.assertTrue(torch.equal(a["level"], b["level"]))


class Scores(unittest.TestCase):
    def test_energy_score_in_one_dimension_is_the_crps(self):
        x = torch.randn(1, 40000, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 2 + 1
        y, on = torch.tensor([[2.5]], dtype=torch.float64), torch.ones(1, 1, dtype=torch.bool)
        z = (2.5 - 1) / 2
        want = 2 * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
        self.assertAlmostEqual(float(sd.energy(x, y, on)[0]), want, delta=0.04)
        few = x[:, :400]
        self.assertAlmostEqual(float(sd.energy_all_pairs(few, y, on)), float(sd.energy(few, y, on)[0]), delta=0.12)

    def test_unobserved_horizons_do_not_count(self):
        x, y = torch.randn(2, 8, 3), torch.randn(2, 3)
        on = torch.tensor([[True, False, True], [True, True, False]])
        a = sd.energy(x, y, on)[0]
        self.assertTrue(torch.equal(a, sd.energy(x, torch.where(on, y, 1e6), on)[0]))

    def test_score_function_against_enumeration(self):
        """d/d(shock) of E[energy score] for a small jump rate: exact sum over the number of jumps against the estimator."""
        torch.manual_seed(2)
        b, n, delta, fixed = 1, 2, 1.0, 0.5   # jumps of exactly 0.5 and no drift: the score depends on the counts alone
        y = 0.4
        score = lambda i, j: 0.5 * (abs(fixed * i - y) + abs(fixed * j - y)) - 0.5 * abs(fixed * (i - j))  # noqa: E731
        rate = 0.3
        p = lambda k, r: stats.poisson.pmf(k, r)  # noqa: E731
        mean = lambda r: sum(p(i, r) * p(j, r) * score(i, j) for i in range(12) for j in range(12))  # noqa: E731
        want = (mean(rate + 1e-5) - mean(rate - 1e-5)) / 2e-5
        r = torch.full((), rate, dtype=torch.float64, requires_grad=True)
        m = 200000
        count = torch.poisson(torch.full((m, 2), rate, dtype=torch.float64))
        log_p = torch.special.xlogy(count, r) - r - torch.lgamma(count + 1)
        _, each = sd.energy((fixed * count)[..., None], torch.full((m, 1), y, dtype=torch.float64), torch.ones(m, 1, dtype=torch.bool))
        single = (each - each.mean()).detach() * (count / rate - 1)
        sd.score_gradient(each - each.mean(), log_p).backward()
        self.assertLess(abs(float(r.grad) / m - want), 4 * float(single.sum(1).std()) / math.sqrt(m))

    def test_path_loss_reaches_every_part(self):
        torch.manual_seed(3)
        p = sd.WearProcess()
        with torch.no_grad():
            p.step[-1].bias[33] = 0.0
        t, y = torch.tensor([[1.0, 2.0, 4.0]] * 3, dtype=torch.float64), torch.rand(3, 3) + 1
        on = torch.tensor([[True] * 3, [True, False, False], [False] * 3])
        q = build(torch.ones(4, dtype=torch.float64))
        step = lambda ph, level, delta, s: advance(torch.eye(8, dtype=torch.float64)[ph], q.expand(*ph.shape, 8, 8), delta * 100)  # noqa: E731
        s = start(3, 16)
        paths = sd.rollout(p, s, None, t, step)
        aux = sd.rollout(p, s, None, t, step, posterior=torch.rand(3, 2))
        last = dict(reading=torch.full((3, 3), 0.9), level=torch.ones(3, 3), scale=0.2)
        loss, log = sd.path_loss(paths, torch.zeros(3, 3), y, on, last, sd.Baseline(), sd.Baseline(), aux)
        loss.backward()
        self.assertEqual(set(log), {"energy", "reading", "increment", "kl", "auxiliary"})
        for name, w in p.named_parameters():
            self.assertTrue(w.grad is not None and w.grad.isfinite().all() and w.grad.abs().sum() > 0, name)


class Samplers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.h, self.c, self.z = torch.randn(1, 96), torch.randn(1, 16), torch.randn(1, 16)

    def test_autoregressive_density_and_samples_agree(self):
        net, n = sd.Autoregressive(), 4000
        torch.nn.init.normal_(net.out[-1].weight, std=0.5)
        wide = lambda x: x.expand(n, -1)  # noqa: E731
        gaps, node = torch.full((n, 1), 1.0, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        with torch.no_grad():
            y = net.sample(wide(self.h), wide(self.z), wide(self.c), gaps, node, torch.randn(n, 1))
            grid = torch.linspace(-9, 9, n, dtype=torch.float64)[:, None]
            p = net.log_prob(wide(self.h), wide(self.z), wide(self.c), gaps, node, grid).exp()
        self.assertAlmostEqual(float(torch.trapezoid(p, grid[:, 0])), 1.0, delta=1e-3)
        mean = float(torch.trapezoid(p * grid[:, 0], grid[:, 0]))
        self.assertLess(abs(float(y.mean()) - mean), 4 * float(y.std()) / math.sqrt(n))

    def test_flow_matching_learns_a_shift(self):
        net, n = sd.FlowMatching(), 256
        opt = torch.optim.Adam(net.parameters(), 3e-3)
        gaps = torch.ones(n, 4, dtype=torch.float64)
        for _ in range(150):
            y = 1.5 + 0.3 * torch.randn(n, 4, dtype=torch.float64)
            loss = net.loss(y, self.h.expand(n, -1), self.c.expand(n, -1), gaps, torch.rand(n), torch.randn(n, 4))
            opt.zero_grad(), loss.backward(), opt.step()
        e = torch.randn(n, 4)
        a, b = (net.sample(self.h.expand(n, -1), self.c.expand(n, -1), gaps, e, k) for k in (32, 64))
        self.assertAlmostEqual(float(a.mean()), 1.5, delta=0.15)
        self.assertLess(float(a.std()), 0.6)
        self.assertLess(float((a - b).abs().mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
