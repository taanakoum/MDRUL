"""The integrated V3 model: causality, padding, clock-only packets, one step for forecasts and replays, gradient ownership."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event, View

from tests import test_v21_network as old
from v3.models import routing
from v3.models.mdrul import MDRUL, STATE, settings
from v21.data import streams

FACTS = dict(gap_s=97.0, life_s=3000.0, first_wear=30.0, rate=2.0, step=10.0, wear_mean=60.0, wear_sd=30.0)
TIMES = torch.tensor([100.0, 300.0, 600.0, 2000.0], dtype=torch.float64)


def model(seed=0, warm=True, filtering=True, personal=True, valuing=True, **k):
    torch.manual_seed(seed)
    net = MDRUL(settings(**k), FACTS).eval()
    net.ref.fit_inputs(old.INPUTS)
    if warm:  # nothing at its zero start, so a leak through any path would show
        with torch.no_grad():
            for p in net.parameters():
                if p.ndim and not p.any():
                    p.add_(0.05 * torch.randn_like(p))
            net.ref.emission.mean.add_(torch.randn_like(net.ref.emission.mean))
    net.filtering.fill_(filtering), net.ref.filtering.fill_(filtering), net.personal.fill_(personal), net.valuing.fill_(valuing)
    return net


class Setup(old.Setup):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.net = model()

    def go(self, s, net=None, **k):
        x = streams.collate(s if isinstance(s, list) else [s])
        with torch.no_grad():
            return x, (net or self.net)(x, **k)

    def seen(self, o, b, i, net=None):
        on = torch.zeros(o["any"].shape, dtype=torch.bool)
        on[b, i] = True
        with torch.no_grad():
            law = (net or self.net).neural(**(net or self.net).rows(o, on))
        out = {k: o["state"][k][b, i] for k in ("fast", "slow", "log_w", "level", "rate", "gamma")}
        return dict(out, z=o["z"][b, i], direct=o["direct"][b, i], cdf=law["law"].cdf(TIMES), mean=law["law"].mean())


class Whole(Setup):
    def test_shapes_and_settings(self):
        x, o = self.go([streams.cut(s, 12) for s in self.s.values()])
        n, length = x["valid"].shape
        self.assertEqual(o["direct"].shape, (n, length, 160))
        self.assertEqual(o["state"]["log_w"].shape, (n, length, 9, 8))
        torch.testing.assert_close(o["state"]["log_w"].exp().sum((-1, -2)), torch.ones(n, length, dtype=torch.float64), atol=1e-10, rtol=0)
        self.assertEqual(set(STATE), set(o["state"]))
        with self.assertRaises(ValueError):
            settings(graphs="dynamic")
        d = self.net.describe()
        self.assertGreater(d["parameters"]["experts"], 4 * (145 * 128 + 128 * 128))

    def test_padding_changes_nothing(self):
        s = streams.cut(self.s["T103"], 9)
        _, alone = self.go(s)
        x, padded = self.go([s, streams.cut(self.s["T101"], 14)])
        for k, v in self.seen(alone, 0, slice(0, 9)).items():
            self.same(v, self.seen(padded, 0, slice(0, 9))[k])
        for k in STATE:
            self.assertTrue(torch.equal(padded["state"][k][0, 8], padded["state"][k][0, 13]))  # padding leaves the state alone

    def test_later_events_change_nothing_earlier(self):
        s = streams.cut(self.s["T102"], 20)
        _, full = self.go(s)
        for n in (4, 13):
            _, short = self.go(streams.cut(s, n))
            for k, v in self.seen(short, 0, slice(0, n)).items():
                self.same(v, self.seen(full, 0, slice(0, n))[k])

    def test_event_with_nothing_new_only_lets_time_pass(self):
        s = self.s["T101"]
        i = next(j for j, e in enumerate(s["events"]) if e.endswith("/again"))
        _, o = self.go(streams.cut(s, i + 1))
        self.assertFalse(bool(o["new"][0, i]))
        for k in ("log_w", "slow", "fast", "level"):
            self.same(o["state"][k][0, i], o["state"][k][0, i - 1], 1e-8)

    def test_nothing_ever_arrives(self):
        e = [Event(v.key, v.op, v.time, query=v.query) for v in self.w.events["T103"] if v.query][:10]
        x, o = self.go(streams.stream(e, View("physical"), self.a, self.w.texts))
        for v in self.seen(o, 0, slice(None)).values():
            self.assertTrue(v.exp().isfinite().all())
        self.assertFalse(o["state"]["slow"].any() or o["state"]["fast"].any())
        torch.testing.assert_close(o["state"]["log_w"].exp().sum((-1, -2)), torch.ones(1, len(e), dtype=torch.float64), atol=1e-10, rtol=0)
        self.assertGreater(float(o["crossed"][0, -1]), float(o["crossed"][0, 0]))  # without news the endpoint comes nearer

    def test_copies_of_a_report_change_nothing(self):
        out = {}
        for n in (1, 4):
            events = []
            for e in self.w.events["T103"][:12]:
                events.append(e)
                if e.report:
                    events += [Event(f"{e.key}/copy{j}", e.op, e.time, e.raw, e.report, query=False) for j in range(n - 1)]
            s = streams.stream(events, View("physical"), self.a, self.w.texts)
            _, o = self.go(s)
            out[n] = {k: v[torch.tensor(s["query"])] for k, v in self.seen(o, 0, slice(None)).items() if k in ("log_w", "slow", "fast", "level", "z")}
        for k, v in out[1].items():
            if k != "z":
                self.same(v, out[4][k], 1e-6)

    def test_reports_never_reach_the_observation(self):
        from dataclasses import replace

        events = [replace(e, report=None) for e in self.w.events["T103"][:15]]
        fixed = model(personal=False)
        _, silent = self.go(streams.stream(events, View("physical"), self.a, self.w.texts), fixed)
        _, full = self.go(streams.stream(self.w.events["T103"][:15], View("physical"), self.a, self.w.texts), fixed)
        self.assertTrue(torch.equal(silent["z"], full["z"]))
        self.assertTrue(torch.equal(silent["gamma"], full["gamma"]))       # with the reference dynamics the state ignores reports
        self.assertFalse(torch.equal(silent["state"]["slow"], full["state"]["slow"]))

    def test_personal_dynamics_start_as_the_reference(self):
        fixed, new = model(warm=False, personal=False), model(warm=False, personal=True)
        s = streams.cut(self.s["T103"], 12)
        a, b = self.go(s, fixed)[1], self.go(s, new)[1]
        self.same(a["state"]["log_w"].exp(), b["state"]["log_w"].exp(), 1e-10)


class Kinds(Setup):
    def test_all_arms_run_and_learn(self):
        s = [streams.cut(v, 7) for v in self.s.values()]
        x = streams.collate(s)
        arms = (dict(adapter="linear", graph="none", utility="none", gain="unit", generator="fixed", emission="gaussian", decoder="lognormal", state_routing="posterior"),
                dict(adapter="private", graph="static", utility="point", gain="scalar", generator="tied", emission="full", decoder="mdn"),
                dict(graph="full", utility="sign", rejection="hard", generator="skip", sharing="shared_state", state_routing="free"),
                dict(graph="random", utility="quantile", rejection="blind", susceptibility="fixed", sharing="shared", state_routing="direct"),
                dict(susceptibility="flow", latent=2, draws=5, judged_by="three", decoder="hazard", trunk="mlp"),
                dict(susceptibility="gaussian", latent=4, proposal="prior", draws=5, decoder="single", dropped="conflict"),
                dict(sharing="features", anchored=False, endpoint="verified", base="t5", bins=8, layers=4, trunk_width=64, without="wear+quality"))
        for k in arms:
            with self.subTest(**k):
                net = model(**k)
                net.experts.fit_scale([[500.0, 900.0], [2000.0]])
                net.train()
                net.noise(x["valid"].shape, 3)
                o = net(x)
                on = x["query"] & x["valid"]
                law = net.neural(**net.rows(o, on))
                loss = -law["law"].log_pdf(torch.full((int(on.sum()),), 700.0)).mean() - o["evidence"][x["valid"]].mean() + o["surprise"].mean()
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                bad = [n for n, p in net.named_parameters() if p.grad is not None and not p.grad.isfinite().all()]
                self.assertEqual(bad, [])
                for part in ("trunk", "experts", "memory"):
                    self.assertTrue(any(p.grad is not None and p.grad.any() for p in getattr(net, part).parameters()), part)
                if k.get("without"):
                    self.assertFalse(o["direct"][..., 144:152].any() or o["direct"][..., 158:].any())

    def test_likelihood_never_trains_the_encoder(self):
        x = streams.collate([streams.cut(self.s["T103"], 9)])
        net = model()
        o = net(x, detach=True)
        (-o["evidence"].sum()).backward()
        touched = {n.split(".")[1] if n.startswith("ref.") else n.split(".")[0] for n, p in net.named_parameters() if p.grad is not None and p.grad.any()}
        self.assertTrue({"emission", "adjust", "generator"} <= touched, touched)
        z_only = [n for n, p in net.named_parameters() if n.startswith("ref.bottleneck") and p.grad is not None and p.grad.any()]
        self.assertEqual(z_only, [])


class Replays(Setup):
    replayed = old.Branches.replayed

    def test_withholding_nothing_is_the_forecast_itself(self):
        x = streams.collate([streams.cut(s, 12) for s in self.s.values()])
        with torch.no_grad():
            o = self.net(x)
            r = self.net.branch(x, o, (True, True, True))
        q = x["query"] & x["valid"]
        for k in STATE:
            self.same(r["state"][k][q].double(), o["state"][k][q].double(), 1e-5)
        self.same(r["direct"][q], o["direct"][q], 1e-5)

    def compare(self, keep, q, feed=False):
        x, o = self.go(streams.cut(self.whole, q + 1))
        y, p = self.go(self.replayed(keep, q, feed))
        with torch.no_grad():
            r = self.net.branch(x, o, keep, feed=feed)
        for k in ("log_w", "slow", "fast", "level", "rate", "gamma"):
            with self.subTest(keep=keep, feed=feed, q=q, part=k):
                a, c = r["state"][k][0, q].double(), p["state"][k][0, q].double()
                self.same(a.exp() if k == "log_w" else a, c.exp() if k == "log_w" else c, 2e-5)
        self.same(r["direct"][0, q], p["direct"][0, q], 2e-5)

    def test_withholding_equals_a_replay_without_it(self):
        s = self.whole = self.s["T103"]
        q = [i for i in np.flatnonzero(s["query"]) if s["fresh"][i, 0] and s["fresh"][s["segment"][i][0], 1]][2]
        for keep in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 0)):
            self.compare(tuple(map(bool, keep)), q)
        self.compare((False, True, True), q, feed=True)


class Routing(unittest.TestCase):
    def setUp(self):
        from v3.models.experts import DirectExperts

        torch.manual_seed(0)
        self.x, self.node = torch.randn(3, 128), torch.linspace(-0.6, 0.6, 9, dtype=torch.float64).expand(3, -1)
        self.experts = DirectExperts().fit_scale([[500.0, 900.0], [2000.0]])
        self.macro = torch.rand(3, 9, 4, dtype=torch.float64)
        self.macro[0, :, 3] = 0.0
        self.macro /= self.macro.sum((1, 2), keepdim=True)
        self.prior = torch.log_softmax(torch.zeros(3, 9, dtype=torch.float64), -1)

    def test_experts_are_separate_and_start_as_the_fitted_lognormal(self):
        from v3.distributions.law import Lognormal, Mixture

        e = self.experts
        storages = {p.untyped_storage().data_ptr() for net in e.nets for p in net.parameters()}
        self.assertEqual(len(storages), sum(1 for net in e.nets for _ in net.parameters()))
        with torch.no_grad():
            for net in e.nets:
                net.out.weight.zero_()
        want = Mixture(torch.zeros(3, 1, dtype=torch.float64), Lognormal(e.m0.expand(3, 1), e.s0.expand(3, 1)))
        got = Mixture(torch.full((3, 36), -np.log(36), dtype=torch.float64), e(self.x, self.node))
        torch.testing.assert_close(got.cdf(TIMES), want.cdf(TIMES), atol=1e-6, rtol=0)

    def test_one_logit_raises_one_expert(self):
        from v3.distributions.law import Lognormal, Mixture

        r = routing.StateRouting("corrected")
        at = torch.arange(4, dtype=torch.float64).repeat(9).expand(3, -1)
        law = lambda: Mixture(r(self.x, self.macro, self.node, self.prior).flatten(1), Lognormal(at, torch.full_like(at, 0.3)))  # noqa: E731
        before, base = r(self.x, self.macro, self.node, self.prior).exp(), law().cdf(TIMES)
        torch.testing.assert_close(before, self.macro)          # zero corrections: the posterior itself
        for k in range(4):
            with torch.no_grad():
                r.net[-1].bias.zero_()[k] = 1.0
            after = r(self.x, self.macro, self.node, self.prior).exp()
            torch.testing.assert_close(after.sum((1, 2)), torch.ones(3, dtype=torch.float64))
            some = self.macro[..., k].sum(-1) > 0
            self.assertTrue((after[..., k].sum(-1) > before[..., k].sum(-1))[some].all())
            self.assertGreater(float((law().cdf(TIMES) - base)[some].abs().max()), 1e-3)
        self.assertFalse(after[0, :, 3].any())                  # a state without posterior mass stays empty

    def test_other_gates(self):
        for kind in ("posterior", "free", "direct"):
            w = routing.StateRouting(kind)(self.x, self.macro, self.node, self.prior).exp()
            torch.testing.assert_close(w.sum((1, 2)), torch.ones(3, dtype=torch.float64))
        speed = w.sum(-1) / w.sum((1, 2))[:, None]
        self.assertEqual(speed.shape, (3, 9))
        r = routing.StateRouting("corrected")
        self.assertAlmostEqual(float(r.divergence(r(self.x, self.macro, self.node, self.prior), self.macro).max()), 0.0, 9)
        self.assertGreater(float(routing.effective(r(self.x, self.macro, self.node, self.prior))[1]), 3)

    def test_a_missing_branch_changes_nothing(self):
        from v3.distributions.law import Lognormal, Mixture

        one = lambda m: Mixture(torch.zeros(3, 1, dtype=torch.float64), Lognormal(torch.full((3, 1), m), torch.full((3, 1), 0.5)))  # noqa: E731
        laws, r = [one(1.0), one(2.0), one(3.0)], routing.BranchRouter()
        torch.nn.init.normal_(r.net[-1].weight)
        inv, q, on = torch.randn(3, 15), torch.randn(3, 8), torch.tensor([[1, 1, 0]] * 3).bool()
        sums = torch.stack([r.describe(law, on[:, k]) for k, law in enumerate(laws)], 1)
        w = r(inv, q, sums, on)
        sums[:, 2] = 1e6
        self.assertTrue(torch.equal(w, r(inv, q, sums, on)))
        self.assertTrue(torch.isneginf(w[:, 2]).all())
        two = w[:, 0].exp()[:, None] * laws[0].cdf(TIMES) + w[:, 1].exp()[:, None] * laws[1].cdf(TIMES)
        torch.testing.assert_close(routing.combine(laws, w).cdf(TIMES), two, atol=1e-12, rtol=0)
        eq = routing.BranchRouter("equal")(inv, q, sums, on).exp()
        torch.testing.assert_close(eq, torch.tensor([[0.5, 0.5, 0.0]] * 3, dtype=torch.float64))

    def test_endpoint_wrapper(self):
        from v3.distributions.law import Lognormal, Mixture

        end, e = routing.Endpoint(), torch.tensor([0.0, 800.0, 1500.0], dtype=torch.float64)
        torch.nn.init.normal_(end.past[-1].weight)
        law = Mixture(torch.zeros(3, 1, dtype=torch.float64), Lognormal(torch.full((3, 1), 2.0), torch.full((3, 1), 0.4)))
        with torch.no_grad():
            part = end(self.x, e)
        self.assertEqual(float(part["log_pi"][0]), -np.inf)
        total = routing.absolute_cdf(part, law, torch.tensor([[1e9]] * 3, dtype=torch.float64), e)
        torch.testing.assert_close(total, torch.ones(3, 1, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(routing.absolute_cdf(part, law, e[:, None], e)[:, 0], part["log_pi"].exp(), atol=1e-12, rtol=0)
        # density before and after now integrates to one, and is the derivative of the cdf
        t = torch.linspace(0.5, 20000, 200001, dtype=torch.float64)
        dens = torch.stack([torch.exp(-routing.absolute_nll({k: v[1].expand(len(t)) for k, v in part.items()}, law[torch.full((len(t),), 1)], t, e[1].expand(len(t))))])
        self.assertAlmostEqual(float(torch.trapezoid(dens, t)), 1.0, 2)
        q = routing.clipped_quantile(part, law, [0.05, 0.5, 0.9])
        self.assertTrue((q.diff(dim=-1) >= 0).all())
        pos = q > 0
        level = torch.stack([routing.within(part, law, q[i][None].double())[i] for i in range(3)])
        torch.testing.assert_close(level[pos], torch.tensor([0.05, 0.5, 0.9], dtype=torch.float64).expand(3, -1)[pos], atol=1e-6, rtol=0)
        more = dict(part, log_pi=torch.log(torch.full((3,), 0.3, dtype=torch.float64)), log_not=torch.log(torch.full((3,), 0.7, dtype=torch.float64)))
        later = lambda p: (routing.within(p, law, TIMES) - p["log_pi"].exp()[:, None]) / p["log_not"].exp()[:, None]  # noqa: E731
        torch.testing.assert_close(later(more), later(part), atol=1e-12, rtol=0)  # the positive law does not move with pi

    def test_tilt_of_any_law(self):
        from v3.distributions.law import Lognormal, Mixture
        from v21.models.lifetime import Lifetime

        mu, sd = torch.tensor([[1.0, 2.0]] * 3, dtype=torch.float64), torch.tensor([[0.5, 0.8]] * 3, dtype=torch.float64)
        w = torch.log(torch.tensor([[0.3, 0.7]] * 3, dtype=torch.float64))
        eta = torch.tensor([[0.5, -1.0, 0.2, 0.0]] * 3, dtype=torch.float64)
        a, b = routing.Tilted(Mixture(w, Lognormal(mu, sd)), eta), Lifetime(w, mu, sd, eta)
        t = torch.tensor([50.0, 100.0, 250.0, 450.0, 600.0, 1500.0], dtype=torch.float64)
        torch.testing.assert_close(a.sf(t), b.sf(t), atol=1e-10, rtol=0)
        torch.testing.assert_close(a.cdf(t), 1 - b.sf(t), atol=1e-10, rtol=0)
        x = torch.tensor([50.0, 250.0, 1500.0], dtype=torch.float64)
        torch.testing.assert_close(a.log_pdf(x), b.log_pdf(x), atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()
