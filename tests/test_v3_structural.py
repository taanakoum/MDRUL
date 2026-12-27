"""Branch S: a law of the first crossing of simulated wear, that answers only where such a crossing is the endpoint."""
import math
import unittest
from functools import lru_cache
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_training import labels_of
from tests.test_v3_deployment import shaken
from tests.test_v3_tasks import ONE, How, arms
from v3.distributions.law import Blend, Histogram
from v3.dynamics import stochastic_dynamics as sd
from v3.dynamics import structural
from v3.evaluation import deployment, records
from v3.training import excluded, keys, tasks
from v3.training.course import Course
from v21.data import synthetic
from v21.data.events import Spec
from v21.training.replays import Made, Replays

FIT, WATCH, NEW = ("T101", "T102", "T103", "T104"), ("T105",), "T106"


@lru_cache
def shop():
    return synthetic.workshop(6, seed=8, rate=9.0, extra=1)


def role(known=True):
    made = Made(shop())
    if known:
        made.wear_limit_um = synthetic.LIMIT                          # in the workshop a tool ends when its wear reaches this limit
    return Replays(made, FIT, labels_of(shop(), [*FIT, *WATCH]), pool=1)


def course(known=True, paths=64, **given):
    s, h, _ = arms.build(dict(set=given))
    c = shaken(Course(role(known), WATCH, s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8, "structural_paths": paths}), 0, log=lambda *_: None))
    c.paths_ready = True                                              # the process as it was built: its rate is that of the fit tools
    return c


@lru_cache
def shared(known=True):
    return course(known)


def passed(c, u=NEW, n=4):
    x = c.batch([deployment.first(c, c.item(u), n)])
    on = x["b"]["valid"] & x["b"]["query"]
    with torch.no_grad():
        return x, on, c.net(x["b"], keep_tasks=True)


class Numbers(unittest.TestCase):
    def test_counts_follow_the_poisson_law(self):
        u = (torch.arange(20000, dtype=torch.float64) + 0.5) / 20000
        for mean in (0.0, 0.3, 2.0):
            k = sd.number(torch.full((20000,), mean, dtype=torch.float64), u)
            for j in range(4):
                self.assertAlmostEqual(float((k == j).double().mean()), math.exp(-mean) * mean**j / math.factorial(j), delta=2e-4)
        self.assertEqual(float(sd.number(torch.tensor([1e3], dtype=torch.float64), torch.tensor([0.5], dtype=torch.float64))), sd.MOST_JUMPS)


class Eligibility(unittest.TestCase):
    def test_only_where_the_endpoint_is_a_crossing(self):
        self.assertTrue(shared().structural)
        self.assertFalse(shared(False).structural)
        self.assertFalse(structural.active(mock.Mock(settings=mock.Mock(branches="PN", anchored=True), how=mock.Mock(trajectory="full"), role=role())))
        x, on, o = passed(shared(False))
        laws = shared(False).laws(o, x, on)
        self.assertNotIn("S", laws)
        self.assertTrue(torch.isneginf(laws["branch"][:, 2]).all())

    def test_the_third_weight_opens_and_closes_exactly(self):
        c = shared()
        x, on, o = passed(c)
        with torch.no_grad():
            self.closes(c, x, on, o, c.laws(o, x, on))

    def closes(self, c, x, on, o, laws):
        np.testing.assert_allclose(laws["branch"].exp().sum(-1), 1, atol=1e-12)
        self.assertTrue((laws["branch"][:, 2] > -30).all())
        q = c.routing_inputs(laws, o, x, on)
        closed = q["use"].clone()
        closed[:, 2] = False
        got = c.net.router(q["invariant"], q["quality"], q["summaries"], closed, latent=laws["x"])
        zero = q["summaries"].clone()
        zero[:, 2] = 0.0
        self.assertTrue(torch.equal(got, c.net.router(q["invariant"], q["quality"], zero, closed, latent=laws["x"])))   # no trace of its numbers
        mixed = laws["mix"].cdf([300.0])[:, 0]
        parts = torch.stack([laws[k].cdf([300.0])[:, 0] for k in "PNS"], -1)
        np.testing.assert_allclose(mixed, (laws["branch"].exp() * parts).sum(-1), rtol=1e-9)

    def test_a_tool_over_the_limit_leaves_no_path_to_speak(self):
        c = shared()
        x, on, o = passed(c)
        o["state"] = dict(o["state"], common=torch.full_like(o["state"]["common"], synthetic.LIMIT + 5))
        r = structural.branch(c, o, on)
        self.assertFalse(r["s_use"].any())
        self.assertTrue((r["s_past"] == 1).all())
        self.assertTrue(torch.isneginf(c.laws(o, x, on)["branch"][:, 2]).all())


class Crossings(unittest.TestCase):
    def test_a_steady_rate_crosses_when_it_must(self):
        """Without noise and jumps the crossing is (limit - wear) / rate."""
        c = shared()
        x, on, o = passed(c)

        class Steady(torch.nn.Module):
            kind, prior, posterior = "deterministic", None, None

            def latent(self, which, given):
                return torch.zeros(*given.shape[:-1], 16), torch.ones(*given.shape[:-1], 16)

            def coefficients(self, z, state, context, nodes):
                still = torch.zeros(z.shape[:-1])
                return dict(drift=torch.zeros_like(z), noise=torch.zeros_like(z), rate=still + 4.0 / c.facts["wear_sd"], shock=still, size=still, spread=still + 0.1)

            def reading(self, z, context, level):
                return torch.zeros_like(level), torch.ones_like(level)
        with mock.patch.object(c, "wear", Steady()):
            counts, past = structural.crossings(c, o, on, 110.0, 16)
        when = (110.0 - o["state"]["common"][on].double()) / 4.0                      # in steps of 100 s
        self.assertTrue(torch.equal(counts.argmax(-1), torch.ceil(when).long() - 1))
        self.assertTrue((counts.max(-1).values == 16).all() and (past == 0).all())

    def test_dropping_finished_paths_changes_nothing(self):
        """The same paths, simulated to the end by the function that trains the process."""
        c = shared()
        x, on, o = passed(c)
        st, (k, j), scale, who = o["state"], on.nonzero().unbind(1), c.facts["wear_sd"], c.who(o, len(on))
        pick = lambda v: v.expand(*on.shape, *v.shape[2:])[k, j]  # noqa: E731
        w = dict(h=st["slow"][k, j], context=st["context"][k, j], common=st["common"][k, j] / scale, log_w=st["log_w"][k, j], controls=st["told"][k, j, :3], speed=pick(who["speed"]),
                 shift=pick(who["shift"]), times=torch.arange(1, 6, dtype=torch.float64).expand(len(k), 5))
        with torch.no_grad():
            limit = float(c.simulate(w, 48, 7, common=True)["level"][:, :, -1].median())        # wear never falls, so half of the paths cross and half do not
            long = c.simulate(w, 48, 7, threshold=torch.full((len(k),), limit, dtype=torch.float64), common=True)["crossed"]
            short = structural.first_passage(c, w, 48, 5, 7, limit)
        self.assertTrue(long.isfinite().any() and long.isinf().any())
        self.assertTrue(torch.equal(long.isinf(), short.isinf()))
        some = long.isfinite()
        np.testing.assert_allclose(short[some], long[some], atol=1e-4)

    def test_the_answer_does_not_depend_on_company(self):
        """One forecast alone, and the same among others: the random numbers are shared, not dealt out in order."""
        c = shared()
        x, on, o = passed(c)
        every, _ = structural.crossings(c, o, on, 110.0, 32)
        alone = torch.zeros_like(on)
        alone[0, on[0].nonzero()[-1]] = True
        one, _ = structural.crossings(c, o, alone, 110.0, 32)
        self.assertTrue(torch.equal(one[0], every[-1]))

    def test_no_gradient_passes(self):
        c = shared()
        x, on, _ = passed(c)
        o = c.net(x["b"], keep_tasks=True)
        laws = c.laws(o, x, on)
        self.assertFalse(laws["S"].log_mass.requires_grad)
        laws["mix"].log_pdf(torch.full((int(on.sum()),), 200.0, dtype=torch.float64)).sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.any() for n, p in c.net.named_parameters() if n.startswith("router.")))
        self.assertTrue(all(p.grad is None for p in c.wear.parameters()))
        c.net.zero_grad(set_to_none=True)

    def test_tail_and_pseudo_counts(self):
        c = mock.Mock(lives=[500.0, 13000.0, 14000.0])
        self.assertEqual(structural.excess(c), 700.0)
        self.assertEqual(structural.excess(mock.Mock(lives=[500.0])), 1000.0)
        self.assertEqual(structural.excess(mock.Mock(lives=[12801.0])), 100.0)
        n = torch.zeros(1, 129, dtype=torch.float64)
        n[0, 3] = 1024
        self.assertAlmostEqual(float(Histogram.from_counts(n).log_mass.exp()[0, 3]), 1024.5 / (1024 + 129 / 2), places=12)


class Files(unittest.TestCase):
    def test_forecasts_hold_the_branch_or_the_diagnostic(self):
        for known in (True, False):
            with self.subTest(known=known):
                c = shared(known)
                item = c.item(NEW)
                r, = records.forecasts(c, [NEW], {"natural": Spec()}).values()
                self.assertEqual(r["log_branch"].shape[1], 3 if known else 2)
                self.assertEqual(r["s_log_mass"].shape, (int(item.stream["query"].sum()), 129))
                self.assertEqual("s_limit_um" in r, not known)
                if known:
                    x, on, o = passed(c, n=99)
                    with torch.no_grad():
                        laws = c.laws(o, x, on)
                    self.assertIsInstance(laws["mix"], Blend)
                    np.testing.assert_allclose(records.law(r, "exact").cdf([200.0, 900.0]), laws["mix"].cdf([200.0, 900.0]), atol=2e-3)
                np.testing.assert_allclose(records.law(r, "S").cdf([1e9])[:, 0], 1, atol=1e-6)

    def test_packet_by_packet_equals_the_ordinary_pass(self):
        c = shared()
        got = deployment.replayed(c, deployment.first(c, c.item(NEW), 6))
        self.assertLess(max(got.values()), 5e-3, got)                     # one of 64 paths may fall on the other side of an edge by rounding


class Graph(unittest.TestCase):
    def test_the_router_waits_for_the_wear_paths_of_every_teacher(self):
        def material(known):
            return lambda *_: (role5(known), WATCH, (NEW,))

        def role5(known):
            made = Made(shop())
            if known:
                made.wear_limit_um = synthetic.LIMIT
            return Replays(made, (*FIT, NEW), labels_of(shop(), [*FIT, NEW, *WATCH]), pool=1)
        configure = lambda _: (lambda s, h, o: (s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE}), o))(*arms.build({}))  # noqa: E731
        with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", configure):
            on, off = (tasks.plan([tasks.run_of("full", 0, 0, "inner0")], material=material(k)) for k in (True, False))
        for plan, known in ((on, True), (off, False)):
            router, = [t for t in plan.values() if t["stage"] == "P7c" and not t["left"]]
            needed = [plan[n] for n in router["needs"]]
            self.assertEqual(sum(n["stage"] == "P6b" and not n["left"] for n in needed), int(known))
            self.assertEqual(sum(n["stage"] == "P6b" and len(n["left"]) == 1 for n in needed), 5 * known)
        same = lambda stage: {k for k, t in on.items() if t["stage"] == stage} == {k for k, t in off.items() if t["stage"] == stage}  # noqa: E731
        self.assertTrue(same("P7b"))                                       # shared up to here
        self.assertFalse(same("P7c"))


class Router(unittest.TestCase):
    def test_a_branch_that_knows_more_earns_more_weight(self):
        """Rows as the teachers write them, with the third column alive."""
        c = shared()
        with mock.patch.object(c, "without", lambda tools, until: Course(c.role, (), c.settings, c.how, 0, log=lambda *_: None)):
            x, on, o = passed(c)
        rows = excluded.branch_rows(c, [deployment.first(c, c.item(NEW), 6)], lambda n, items: excluded.outcomes(items, NEW, labels_of(shop(), [NEW]), n), c)
        self.assertEqual(rows["ahead"].shape[1], 3)
        self.assertTrue(rows["ahead"][rows["known"]][:, 2].isfinite().all())
        w = excluded.share(rows["stream"], rows["known"])
        best = excluded.constant(rows, w)
        self.assertAlmostEqual(float(best.sum()), 1, places=9)
        third = dict(rows, ahead=rows["ahead"] + torch.tensor([0.0, 0.0, 9.0]))
        self.assertGreater(float(excluded.constant(third, w)[2]), 0.9)


if __name__ == "__main__":
    unittest.main()
