"""Graph, usefulness, stochastic adapter, temporary decoders and memory of V3 (handbook inserts to sections 4 to 6)."""
import math
import unittest

import torch
from scipy.stats import t as student

from v3.adapters.stochastic import StochasticFactors, divergence
from v3.fusion import graph, utility
from v3.models.innovation import Innovation, quality_channels
from v3.objectives import predictive


class Graph(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.g = graph.ConceptGraph().eval()
        self.v = torch.randn(5, 3, 64)

    def test_only_admissible_edges_and_valid_sources(self):
        on = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 0]]).bool()
        out = self.g(self.v, on, torch.randn(5, 16), torch.tensor([1, 0, 1, 1, 0]).bool(), keep=True)
        for w in out["weights"]:
            self.assertEqual(float(w[:, :, ~graph.edges()].abs().max()), 0.0)
            self.assertEqual(float(w[1, :, 1:, 0].abs().max()), 0.0)  # settings unknown: node 1 sends nothing
            torch.testing.assert_close(w[0].sum(-1), torch.ones(4, 8))
        self.assertTrue(torch.equal(out["add"][3], torch.zeros(32)))
        self.assertFalse(out["valid"][3].any())
        self.assertEqual(out["valid"][:, 0].tolist(), [True, False, True, False, False])
        self.assertTrue(torch.isfinite(out["nodes"]).all())

    def test_masked_source_cannot_reach_the_output(self):
        on = torch.tensor([[1, 0, 1]] * 5).bool()
        a = self.g(self.v, on)["add"]
        w = self.v.clone()
        w[:, 1] = 1e6
        self.assertTrue(torch.equal(a, self.g(w, on)["add"]))

    def test_arms(self):
        for kind in ("static", "full", "random"):
            g = graph.ConceptGraph(kind)
            self.assertEqual(int(g.allowed.sum()), 64 if kind == "full" else 8 + sum(map(len, graph.INCOMING)))
            g(self.v, torch.ones(5, 3, dtype=torch.bool))["add"].square().sum().backward()
        g = graph.ConceptGraph("static").eval()
        w1 = g(self.v, torch.ones(5, 3, dtype=torch.bool), keep=True)["weights"][0]
        w2 = g(self.v * 3, torch.ones(5, 3, dtype=torch.bool), keep=True)["weights"][0]
        torch.testing.assert_close(w1, w2)  # static weights ignore content


class Usefulness(unittest.TestCase):
    def test_student_probability_and_loss(self):
        a, b = torch.tensor([-2.0, -0.1, 0.0, 0.3, 4.0], dtype=torch.float64), torch.tensor([0.5, 1.0, 0.2, 2.0, 0.7], dtype=torch.float64)
        p = utility.positive_probability(a.requires_grad_(), b)
        torch.testing.assert_close(p.detach(), torch.tensor(student.sf(-a.detach() / b, 5)), atol=1e-10, rtol=0)
        g, = torch.autograd.grad(p.sum(), a)
        torch.testing.assert_close(g, torch.tensor(student.pdf(-a.detach() / b, 5)) / b, atol=1e-10, rtol=0)
        net = utility.Usefulness()
        raw, d = torch.randn(7, 2, dtype=torch.float64), torch.randn(7, dtype=torch.float64)
        loc, scale, prob = net.parts(raw)
        c = float(student.logpdf(0, 5))
        want = -torch.tensor(student.logpdf(d, 5, loc, scale)) + c + 0.2 * (prob - (d > 0).double()).square()
        torch.testing.assert_close(net.loss(raw, d), want, atol=1e-9, rtol=0)

    def test_others_never_contain_the_source_itself(self):
        net = utility.Usefulness()
        v, on = torch.randn(4, 3, 64), torch.ones(4, 3, dtype=torch.bool)
        x = net.inputs(torch.zeros(4, 16), torch.zeros(4, 96), v, on, torch.zeros(4, 3, 8))
        w = v.clone()
        w[:, 0] += 10
        y = net.inputs(torch.zeros(4, 16), torch.zeros(4, 96), w, on, torch.zeros(4, 3, 8))
        mean = slice(144, 208)
        self.assertTrue(torch.equal(x[:, 0, mean], y[:, 0, mean]))
        self.assertFalse(torch.equal(x[:, 1, mean], y[:, 1, mean]))

    def test_every_kind_learns(self):
        for kind in utility.KINDS:
            net = utility.Usefulness(kind, opportunities=3)
            x = torch.randn(6, 3, 224)
            loss = net.loss(net(x), torch.randn(6, 3)).mean() + net.loss(net(x, later=True), torch.randn(6, 3)).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and net.net[0].weight.grad.abs().sum() > 0 and net.later[0].weight.grad.abs().sum() > 0)
        q = utility.Usefulness("quantile")
        raw = torch.randn(9, 19)
        self.assertTrue((q.quantiles(raw).diff(dim=-1) > 0).all())
        _, _, p = q.parts(raw)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_interactions_and_choice(self):
        gain = {(): 0.0, (0,): 0.5, (1,): 0.4, (2,): -0.1, (0, 1): 0.6, (0, 2): 0.7}
        self.assertEqual({k: round(v, 9) for k, v in utility.interactions(gain).items()}, {(0, 1): -0.3, (0, 2): 0.3})
        value = torch.tensor([[0.5, 0.4, -0.1], [-1.0, -1.0, -1.0], [0.3, 0.3, 0.3], [0.5, 0.4, 0.2]])
        pair = torch.tensor([[-0.6, 0.3, 0.0], [0.0, 0.0, 0.0], [-0.3, -0.3, -0.3], [0.0, 0.0, 0.0]])
        on = torch.ones(4, 3, dtype=torch.bool)
        mask, best = utility.choose(value, pair, on)
        self.assertEqual(mask.int().tolist(), [[1, 0, 1], [0, 0, 0], [1, 0, 0], [1, 1, 1]])  # ties go to fewer sources
        torch.testing.assert_close(best, torch.tensor([0.7, 0.0, 0.3, 1.1], dtype=torch.float64), atol=1e-6, rtol=0)
        mask, _ = utility.choose(value, pair, on, same_root=((0, 2),))
        self.assertFalse((mask[:, 0] & mask[:, 2]).any())
        net = utility.Usefulness()
        nn_ = net.both[-1].weight
        torch.nn.init.normal_(nn_)
        v = torch.randn(2, 3, 64)
        torch.testing.assert_close(net.interaction(v)[:, 0], net.interaction(v[:, [1, 0, 2]])[:, 0])

    def test_opportunities(self):
        g, on = torch.tensor([[1.0, 2.0, 3.0], [1.0, 9.0, 9.0], [0.0, 0.0, 0.0]]), torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]]).bool()
        out = utility.over_opportunities(g, on)
        self.assertAlmostEqual(float(out[0]), (1 + 1.8 + 2.43) / 2.71, 6)
        self.assertAlmostEqual(float(out[1]), 1.0, 9)
        self.assertTrue(math.isnan(out[2]))


class Adapter(unittest.TestCase):
    def test_interface_numbers_and_evaluation(self):
        torch.manual_seed(0)
        f = StochasticFactors().eval()
        z = torch.randn(2, 5, 3, 64)
        r1, r2 = f(0, z[..., 0, :]), f(0, z[..., 0, :])
        self.assertEqual([x.shape[-1] for x in r1], [32, 16, 16])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(r1, r2)))  # inference uses the mean
        f.draw((2, 5), 7)
        a = f(0, z[..., 0, :])
        self.assertFalse(torch.equal(a[1], r1[1]))
        self.assertTrue(torch.equal(f(0, z[..., 0, :])[1], a[1]))        # a release keeps its numbers
        f.draw((2, 5), 7)
        self.assertTrue(torch.equal(f(0, z[..., 0, :])[1], a[1]))
        for m, n in enumerate((16, 9, 4)):
            s, v = f.tokens(m, torch.randn(2, 5, n, 64))
            self.assertEqual((s.shape, v.shape), (torch.Size([2, 5, n, 32]), torch.Size([2, 5, n, 16])))

    def test_which_part_is_random(self):
        z = torch.randn(1, 4, 64)
        for kind, moves in (("deterministic", (False, False, False)), ("private", (False, True, False)), ("stochastic", (True, True, True))):
            torch.manual_seed(1)
            f = StochasticFactors(kind).eval()
            base = f.parts(0, z)
            noisy = f.parts(0, z, torch.randn(1, 4, 64))
            self.assertEqual(tuple(not torch.equal(a, b) for a, b in zip(base, noisy)), moves)

    def test_spread_limits_and_divergence(self):
        f = StochasticFactors()
        mean, sd = f.refine[1].law(torch.randn(50, 64) * 30)
        self.assertTrue(((sd >= 0.01) & (sd <= 0.5)).all())
        on = torch.tensor([True, False])
        m, s = torch.randn(2, 64, dtype=torch.float64), torch.rand(2, 64, dtype=torch.float64) + 0.1
        want = torch.distributions.kl_divergence(torch.distributions.Normal(m[0], s[0]), torch.distributions.Normal(0.0, 1.0)).mean()
        torch.testing.assert_close(divergence(m, s, on), want, atol=1e-10, rtol=0)


class Decoders(unittest.TestCase):
    def test_low_rank_score_with_gaps(self):
        torch.manual_seed(0)
        w, n = 12, 4
        mean, raw, u, y = torch.randn(n, w), torch.randn(n, w), torch.randn(n, w, 3), torch.randn(n, w)
        on = torch.rand(n, w) > 0.3
        got = predictive.low_rank_nll(mean, raw, u, y, on)
        for i in range(n):
            k = on[i]
            sd = (0.03 + torch.nn.functional.softplus(raw[i, k])).double()
            cov = torch.diag(sd**2 + predictive.JITTER) + (u[i, k].double() / 2) @ (u[i, k].double() / 2).T
            want = -torch.distributions.MultivariateNormal(mean[i, k].double(), cov).log_prob(y[i, k].double()) / k.sum()
            torch.testing.assert_close(got[i], want, atol=1e-8, rtol=0)

    def test_joint_forecast(self):
        torch.manual_seed(0)
        net = predictive.JointFuture().eval()
        x = torch.randn(6, 32), torch.randn(6, 16), torch.rand(6) * 300
        y, on = torch.randn(6, 3, 32), torch.tensor([[1, 1, 1]] * 3 + [[1, 0, 0]] * 2 + [[0, 0, 0]]).bool()
        a = net.loss(*x, y, on)
        y2 = y.clone()
        y2[3, 1:] = 1e3
        self.assertTrue(torch.equal(a, net.loss(*x, y2, on)))  # unobserved horizons do not count
        self.assertEqual(net.report(*x, y, on).keys() >= {"covariance_rank", "nll_4", "persistence_1", "residual_correlation_1_2"}, True)
        self.assertIsNone(net.loss(*x, y, on & False))
        single = predictive.JointFuture(joint=False)
        self.assertEqual(float(single(*x)[2].abs().max()), 0.0)

    def test_leave_one_family_out(self):
        torch.manual_seed(0)
        net = predictive.LeaveOneOut().eval()
        s, on, c, gap = torch.randn(5, 3, 32), torch.ones(5, 3, dtype=torch.bool), torch.randn(5, 16), torch.rand(5) * 200
        target, legal = torch.randn(5, 3, 64), torch.ones(5, 3, 3, dtype=torch.bool)
        legal[:, 0, 2] = False                                  # the report was written from the force recording
        a = net(s, on, c, gap, target, legal)
        only0 = torch.tensor([[1, 0, 1]] * 5).bool()            # force has no legal partner left: only the report is predicted
        t2 = target.clone()
        t2[:, 0] = 1e3
        self.assertTrue(torch.isfinite(a))
        self.assertTrue(torch.equal(net(s, only0, c, gap, target, legal), net(s, only0, c, gap, t2, legal)))
        self.assertIsNone(net(s, torch.tensor([[1, 0, 0]] * 5).bool(), c, gap, target, legal))

    def test_gap_codes(self):
        for learned in (False, True):
            code = predictive.GapCode(learned)(torch.tensor([0.0, 100.0, 5000.0]))
            self.assertEqual(code.shape, (3, 8))
            self.assertTrue(torch.isfinite(code).all())


class Memory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = Innovation()
        self.fast, self.slow = torch.randn(3, 32), torch.randn(3, 96)
        self.c, self.q, self.r, self.p = torch.randn(3, 16), torch.randn(3, 8), torch.randn(3, 32), torch.full((3, 4), 0.25)

    def test_fading(self):
        f, s = self.m.decay(self.fast, self.slow, torch.tensor([100.0, 0.0, 200.0]), torch.tensor([1.0, math.nan, 0.0]))
        torch.testing.assert_close(f[0] / self.fast[0], torch.full((32,), math.exp(-0.1)), atol=1e-6, rtol=0)
        torch.testing.assert_close(s[2] / self.slow[2], torch.full((96,), math.exp(-0.02)), atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(f[1], self.fast[1]) and torch.equal(s[1], self.slow[1]) and torch.equal(f[2], self.fast[2]))
        f, _ = self.m.decay(self.fast, self.slow, torch.zeros(3), None)
        self.assertTrue(torch.equal(f, self.fast))

    def test_no_evidence_no_change(self):
        on = torch.tensor([True, False, True])
        e, _ = self.m.surprise(torch.randn(3, 16), self.slow, self.c, on)
        f, s, k = self.m.update(self.fast, self.slow, e, self.q, self.r, self.c, self.p, on)
        self.assertTrue(torch.equal(f[1], self.fast[1]) and torch.equal(s[1], self.slow[1]) and not k[1].any())
        self.assertFalse(torch.equal(s[0], self.slow[0]))

    def test_expectation_cannot_be_earned_by_moving_the_observation(self):
        z = torch.randn(3, 16, requires_grad=True)
        e, score = self.m.surprise(z, self.slow, self.c, torch.ones(3, dtype=torch.bool))
        g, = torch.autograd.grad(score.sum(), z, allow_unused=True, retain_graph=True)
        self.assertTrue(g is None or not g.any())
        g, = torch.autograd.grad(e.sum(), z)
        self.assertTrue(g.any())
        self.assertLessEqual(float(e.abs().max()), 8.0)

    def test_gains(self):
        on = torch.ones(3, dtype=torch.bool)
        e = torch.randn(3, 16)
        for kind, distinct in (("vector", True), ("scalar", False), ("unit", False)):
            k = Innovation(kind).update(self.fast, self.slow, e, self.q, self.r, self.c, self.p, on)[2]
            self.assertEqual(k.shape, (3, 96))
            self.assertEqual(bool((k.std(-1) > 1e-6).all()), distinct)
        q = quality_channels(torch.ones(3, 3), torch.ones(3, 3), torch.zeros(3, 16, requires_grad=True), on)
        q.sum().backward()
        self.assertEqual(q.shape, (3, 8))


if __name__ == "__main__":
    unittest.main()
