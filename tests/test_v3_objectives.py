"""Losses on whole laws (V3 handbook 9.7, 10) against direct calculations, and the state likelihood on stored memories against the model."""
import math
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from scipy import stats
from wp05.replay import Event, View

from objectives.survival import CENSORED, EXACT, INTERVAL, NONE
from tests import test_v3_model as made
from v3.distributions.law import Lognormal, Mixture
from v3.dynamics import filtering
from v3.models import routing
from v3.objectives import forecast
from v3.training.course import Course
from v21.data import streams

D = torch.float64


def law(mu, sd=0.4):
    mu = torch.as_tensor(mu, dtype=D)
    return Mixture(torch.zeros((*mu.shape, 1), dtype=D), Lognormal(mu[..., None], torch.full_like(mu, sd)[..., None]))


def part(pi, alpha=2.0, beta=3.0):
    pi = torch.as_tensor(pi, dtype=D)
    return dict(log_pi=pi.log(), log_not=torch.log1p(-pi), alpha=torch.full_like(pi, alpha), beta=torch.full_like(pi, beta))


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.on = torch.ones(3, 2, dtype=torch.bool)
        self.records = [(EXACT, 1000.0, 1000.0, 1000.0), (EXACT, 400.0, 400.0, 400.0), (CENSORED, math.nan, 900.0, math.inf)]
        self.now = torch.tensor([200.0, 1300.0, 100.0, 500.0, 800.0, 950.0], dtype=D)
        self.part, self.law = part([0.1, 0.8, 0.05, 0.6, 0.2, 0.3]), law([2.0, 1.0, 1.5, 1.0, 1.0, 1.0])

    def test_scores_by_hand(self):
        got, known = forecast.endpoint_nll(self.part, self.law, self.now, *forecast.ends(self.records, self.on))
        self.assertTrue(known.all())
        pdf = lambda x, mu: math.exp(-((math.log(x / 100) - mu) / 0.4) ** 2 / 2) / (x * 0.4 * math.sqrt(2 * math.pi))  # noqa: E731
        past = lambda x, e: 12 * (x / e) * (1 - x / e) ** 2 / e  # Beta(2, 3)  # noqa: E731
        want = [-math.log(0.9 * pdf(800, 2.0)), -math.log(0.8 * past(1000, 1300)), -math.log(0.95 * pdf(300, 1.5)), -math.log(0.6 * past(400, 500))]
        np.testing.assert_allclose(got[:4], want, rtol=1e-9)
        sf = 0.5 * math.erfc((math.log(1.0) - 1.0) / 0.4 / math.sqrt(2))
        self.assertAlmostEqual(float(got[4]), -math.log(0.8 * sf), 9)     # sound at 900 s, seen from 800 s
        gone = 1 - (0.3 * stats.beta.cdf(900 / 950, 2, 3))
        self.assertAlmostEqual(float(got[5]), -math.log(gone), 9)         # the same reading, seen from 950 s

    def test_interval_mass_behind_ahead_and_across(self):
        records = [(INTERVAL, math.nan, 700.0, 1100.0)]
        now = torch.tensor([200.0, 900.0, 1500.0], dtype=D)
        p, f = part([0.1, 0.4, 0.7]), law([1.5, 0.5, 0.5])
        got, known = forecast.endpoint_nll(p, f, now, *forecast.ends(records, torch.ones(1, 3, dtype=torch.bool)))
        cdf = routing.absolute_cdf(p, f, torch.tensor([[700.0, 1100.0]] * 3, dtype=D), now)
        torch.testing.assert_close(torch.exp(-got), cdf[:, 1] - cdf[:, 0], atol=1e-10, rtol=0)
        self.assertTrue(known.all())

    def test_beta_mass_and_its_gradients(self):
        """Against scipy, and gradients against central differences, as the handbook asks before the interval version is used."""
        a = torch.tensor([0.1, 0.5, 1.0, 2.0, 30.0, 8.0], dtype=D, requires_grad=True)
        b = torch.tensor([0.1, 0.3, 1.0, 5.0, 2.0, 0.7], dtype=D, requires_grad=True)
        for lo, hi in ((0.0, 1.0), (0.0, 0.3), (0.2, 0.9), (0.95, 1.0), (1e-9, 1e-4), (0.999999, 1.0)):
            x0, x1 = torch.full((6,), lo, dtype=D), torch.full((6,), hi, dtype=D)
            f = lambda p, q: stats.beta.cdf(hi, p, q) - stats.beta.cdf(lo, p, q) if hi < 1 else stats.beta.sf(lo, p, q)  # noqa: B023,E731
            got = forecast.beta_mass(x0, x1, a, b)
            np.testing.assert_allclose(got.detach(), f(a.detach().numpy(), b.detach().numpy()), atol=1e-10)
            ga, gb = torch.autograd.grad(got.sum(), (a, b))
            e, p, q = 1e-5, a.detach().numpy(), b.detach().numpy()
            np.testing.assert_allclose(ga, (f(p + e, q) - f(p - e, q)) / (2 * e), atol=2e-7)
            np.testing.assert_allclose(gb, (f(p, q + e) - f(p, q - e)) / (2 * e), atol=2e-7)

    def test_early_risk_is_a_cross_entropy_of_the_same_law(self):
        value, known = forecast.early(self.part, self.law, self.now, *forecast.ends(self.records, self.on))
        h = torch.tensor([100.0, 300.0, 600.0], dtype=D)
        p = routing.within(self.part, self.law, h)
        yes = (forecast.ends(self.records, self.on)[1] - self.now)[:, None] <= h
        want = torch.where(yes, -p.log(), -torch.log1p(-p))
        torch.testing.assert_close(value[:4], want[:4], atol=1e-9, rtol=0)
        self.assertEqual(known[4:].tolist(), [[True, False, False], [False] * 3])  # an unfinished tool says "not yet" only up to its last reading
        torch.testing.assert_close(value[4, 0], -torch.log1p(-p[4, 0]))

    def test_the_two_exact_sides_meet_the_absolute_distribution(self):
        """The density equals the slope of the absolute distribution function on both sides of now."""
        for t in (300.0, 900.0):
            e = torch.tensor([600.0], dtype=D)
            a, b = (routing.absolute_cdf(part([0.4]), law([1.0]), torch.tensor([[t + s]], dtype=D), e) for s in (-0.01, 0.01))
            got, _ = forecast.endpoint_nll(part([0.4]), law([1.0]), e, *[torch.tensor([t], dtype=D)] * 2)
            self.assertAlmostEqual(float(torch.exp(-got)), float(b - a) / 0.02, 8)


class Consecutive(unittest.TestCase):
    def test_differences_and_their_basis(self):
        b = dict(time=torch.tensor([[100.0, 250.0, 900.0]], dtype=D), last_query=torch.tensor([[-1, 0, 1]]))
        on = torch.ones(1, 3, dtype=torch.bool)
        p, f = part([0.1, 0.2, 0.3]), law([1.0, 0.8, 0.5])
        gamma = torch.tensor([[[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]], dtype=D)
        d, basis, valid = forecast.consecutive(p, f, b, on, gamma, ((0.0, 1.0), (0.0, 1.0)))
        self.assertEqual(valid[0].tolist(), [[False] * 3, [False, True, True], [False, False, False]])
        cdf = lambda i, r: float(p["log_pi"][i].exp() + p["log_not"][i].exp() * f[i].cdf(torch.tensor([r], dtype=D))[0])  # noqa: E731
        self.assertAlmostEqual(float(d[0, 1, 1]), cdf(1, 400 - 250) - cdf(0, 300), 10)
        np.testing.assert_allclose(basis[0, 1, 1], [1.0, cdf(0, 300), math.log(2.0), 0.0], atol=1e-10)
        two = lambda x: x.expand(2, *x.shape[1:])  # noqa: E731
        mean = [(d[0, 1, h] * basis[0, 1, h]).square().sum() for h in (1, 2)]
        self.assertAlmostEqual(float(forecast.moments(two(d), two(basis), two(valid), torch.tensor([0, 1]))), float(sum(mean) / 2), 10)
        self.assertIsNone(forecast.moments(d, basis, valid, torch.tensor([0])))  # one tool says nothing about a mean over tools

    def test_opposite_errors_of_two_tools_cancel(self):
        d, basis = torch.tensor([[[0.2]], [[-0.2]]], dtype=D), torch.ones(2, 1, 1, 4, dtype=D)
        self.assertEqual(float(forecast.moments(d, basis, torch.ones(2, 1, 1, dtype=torch.bool), torch.tensor([0, 1]))), 0.0)


class Laws(unittest.TestCase):
    def test_masses_and_divergence(self):
        f = law([2.0, 0.0])
        m = forecast.masses(f)
        torch.testing.assert_close(m.sum(-1), torch.ones(2, dtype=D))
        self.assertAlmostEqual(float(m[0, 0]), float(f[0].cdf(torch.tensor([100.0], dtype=D))[0]), 6)
        self.assertAlmostEqual(float(forecast.same_forecast(f, f).max()), 0.0, 12)
        self.assertGreater(float(forecast.same_forecast(f, law([2.3, 0.3])).min()), 0.0)

    def test_importance_bound(self):
        torch.manual_seed(0)
        r, e, t = torch.randn(2, 5, dtype=D), torch.randn(2, 5, dtype=D), torch.randn(2, 5, dtype=D)
        want = -np.mean([np.log(np.mean(np.exp((r + e + t)[k].numpy()))) / n for k, n in enumerate((4, 10))])
        self.assertAlmostEqual(float(forecast.importance_bound(r, e, t, torch.tensor([4, 10]))), want, 10)

    def test_entropy_scale_gives_every_tool_the_same_say(self):
        times = [torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=D), torch.tensor([3.0], dtype=D)]
        (mean, sd), _ = forecast.entropy_scale(times, times)
        self.assertEqual((mean, sd), (2.0, 1.0))


class StoredMemories(made.Setup):
    """`filtered` reads what a pass stored; under verified survival it must be the filter inside the model."""

    def test_same_evidence_as_the_model(self):
        net = made.model(endpoint="verified")
        for s in ([streams.cut(self.s["T103"], 12)], [streams.cut(self.s["T103"], 9), streams.cut(self.s["T101"], 14)]):
            x, o = self.go(s, net)
            now, who = net.ref.direct(x), net.people(len(s))
            memory = Course.remembered(o, x)
            with torch.no_grad():
                evidence, last, extra = forecast.filtered(net, x, o["z"], now, memory, who, filtering.start(who["log_weight"][:, 0]))
            n = x["valid"].sum(1)
            rows = torch.arange(len(s))
            # the rate network works in float32, whose last digit depends on the shape of a batch
            self.same(last.exp(), o["state"]["log_w"][rows, n - 1].exp(), 1e-6)
            survive = (1 - o["prior_crossed"]) if "prior_crossed" in o else None
            self.assertIsNotNone(survive)
            some = o["any"] & x["valid"]
            self.assertTrue(evidence[some].isfinite().all())
            self.assertFalse(evidence[~x["valid"]].any())
            self.same(extra["generator"][x["valid"]], o["generator"][x["valid"]], 1e-6)

    def test_what_follows_the_last_event_reads_the_memory_it_left(self):
        """Found on 27 December 2026: the endpoint was scored with the rates that had held before the last event."""
        net = made.model(endpoint="verified")
        events = self.w.events["T103"][:12]
        later = Event("later", events[-1].op, events[-1].time + 150.0, query=False)
        make = lambda e: streams.stream(e, View("physical"), self.a, self.w.texts)  # noqa: E731
        (x, o), (_, more) = self.go(make(events), net), self.go(make([*events, later]), net)
        who = net.people(1)
        with torch.no_grad():
            extra = forecast.filtered(net, x, o["z"], net.ref.direct(x), Course.remembered(o, x), who, filtering.start(who["log_weight"][:, 0]))[2]
        self.same(extra["tail"][0], more["generator"][0, -1], 1e-6)
        self.assertGreater(float((extra["tail"][0] - extra["generator"][0, -1]).abs().max()), 1e-6)

    def test_sequence_adds_the_endpoint_and_learns_only_the_dynamics(self):
        net = made.model(endpoint="verified")
        x, o = self.go([streams.cut(self.s["T103"], 12)], net)
        memory = Course.remembered(o, x)
        who, now = net.people(1), net.ref.direct(x)
        parts = {}
        for kind, gap in ((NONE, 0.0), (EXACT, 200.0), (CENSORED, 200.0), (INTERVAL, 0.0)):
            end = dict(kind=torch.tensor([kind]), gap=torch.tensor([gap], dtype=D), lower=torch.tensor([gap if kind == CENSORED else 100.0], dtype=D),
                       upper=torch.tensor([300.0], dtype=D))
            net.zero_grad(set_to_none=True)
            evidence, last, extra = forecast.filtered(net, x, o["z"], now, memory, net.people(1), filtering.start(who["log_weight"][:, 0]))
            value, record = forecast.sequence(net, x, evidence, last, extra, end, 7)
            value.backward()
            parts[kind] = record["sequence"] + float(evidence.sum()) / 12
            touched = {n.split(".")[1] if n.startswith("ref.") else n.split(".")[0] for n, p in net.named_parameters() if p.grad is not None and p.grad.any()}
            self.assertLessEqual(touched, {"adjust", "emission", "generator", "grid"})
            self.assertTrue({"adjust", "emission", "generator"} <= touched, touched)
        self.assertAlmostEqual(parts[NONE], 0.0, 9)
        w, q = last.exp()[0], extra["tail"][0]
        alive = sum(float((w[d, :-1] @ torch.linalg.matrix_exp(q[d, :-1, :-1] * 2.0)).sum()) for d in range(9))
        self.assertAlmostEqual(-parts[CENSORED], math.log(alive), 6)


if __name__ == "__main__":
    unittest.main()
