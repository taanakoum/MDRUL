"""One test for every defect that the audit of 27 December 2026 found in commit 94df102 (docs/V3_AUDIT.md). Each failed there."""
import math
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event, View

from tests import test_v3_model as base
from v21.data import streams
from v3.fusion.utility import Usefulness


def display(events, at, times):
    """The events of a tool with requests for a forecast at `times` after event `at`: they bring nothing and are not part of the schedule."""
    e = events[at]
    return [*events[: at + 1], *(Event(f"{e.key}/display{j}", e.op, t, query=False) for j, t in enumerate(times)), *events[at + 1:]]


class DisplayRequests(base.Setup):
    """Finding 3: the state may not depend on how often a forecast is asked for."""

    def test_asking_more_often_changes_nothing(self):
        events = self.w.events["T103"][:16]
        at = 5
        t0, t1 = events[at].time, events[at + 1].time
        if t1 <= t0:
            at = next(i for i in range(4, 14) if events[i + 1].time > events[i].time)
            t0, t1 = events[at].time, events[at + 1].time
        for generator in ("state", "skip"):
            net = base.model(generator=generator)
            make = lambda e: streams.stream(e, View("physical"), self.a, self.w.texts)  # noqa: E731
            _, plain = self.go(make(events), net)
            _, asked = self.go(make(display(events, at, [t0 + f * (t1 - t0) for f in (0.2, 0.5, 0.9)])), net)
            names = make(display(events, at, [t0 + f * (t1 - t0) for f in (0.2, 0.5, 0.9)]))["events"]
            extra = [i for i, n in enumerate(names) if "/display" in n]
            keep = torch.tensor([i for i in range(len(names)) if i not in extra])
            a, b = self.seen(plain, 0, slice(None), net), self.seen(asked, 0, keep, net)
            for k in a:
                with self.subTest(generator=generator, part=k):
                    x, y = (v.exp() if k == "log_w" else v for v in (a[k], b[k]))
                    self.assertTrue(torch.equal(x, y), float((x - y).abs().max()))
            between = self.seen(asked, 0, extra[1], net)["log_w"].exp()
            self.assertFalse(torch.equal(between, self.seen(asked, 0, extra[0] - 1, net)["log_w"].exp()))  # the answer itself does look ahead


class Refused(unittest.TestCase):
    """Finding 4: what was refused may not reach anything, then or later: not a copy, not a clause, not a relative feature, not the
    physical forecast."""

    @classmethod
    def setUpClass(cls):
        from tests.test_v21_training import labels_of
        from v21.data import synthetic
        from v21.training.replays import Made, Replays

        w = synthetic.workshop(6, seed=4, rate=14.0, extra=2)
        cls.w, cls.role = w, Replays(Made(w), ["T101", "T102", "T103", "T105"], labels_of(w, ["T101", "T102", "T103", "T104", "T105"]), pool=2)
        base.old.Setup.setUpClass()                                      # input scales for made-up networks
        cls.net = base.model(rejection="hard")

    def pick(self, refuse, net=None, item=None):
        """The item left when the choices are replaced by `refuse(packet number) -> families`, whatever the sources are worth."""
        from unittest import mock

        from v3.models import selection

        count = iter(range(10**6))

        def choose(value, pair, on, same_root=()):
            kept = on.clone()
            kept[:, list(refuse(next(count)))] = False
            return kept, None
        net = net or self.net
        dress, batch = (lambda i: i), (lambda i: streams.collate([i.stream]))
        with mock.patch.object(selection, "choose", choose):
            return selection.select(net, self.role, item or self.role.item("T103", whole=True), dress, batch)

    def test_accepting_everything_changes_nothing(self):
        item = self.role.item("T103", whole=True)
        self.assertIs(self.pick(lambda k: ()), item)
        self.assertTrue(np.array_equal(item.offered, item.kept) and item.offered.any())

    def test_a_refused_packet_never_came(self):
        """The same tool with the sources of three packets lost at the source, made by the audited replay from other events."""
        s = self.role.item("T103", whole=True).stream
        fresh = [i for i in range(len(s["events"])) if (s["unconsumed"][i] * s["fresh"][i] > 0).any()]
        gone = [s["events"][fresh[k]] for k in (2, 5, 6)]
        got = self.pick(lambda k: (0, 1, 2) if k in (2, 5, 6) else ())
        lost = {k for e in self.w.events["T103"] if e.key in gone for k in (*(r.key for r in e.raw), *(e.report.parents if e.report else ()))}
        events = []
        for e in self.w.events["T103"]:
            report = e.report
            if report is not None:
                left = tuple(k for k in report.parents if k not in lost)
                report = type(report)(report.key, left, {k: v for k, v in report.variants.items() if set(k) <= set(left)}) if left and e.key not in gone else None
            if e.key.endswith("/chip") and e.raw[0].key in lost:
                continue
            events.append(Event(e.key, e.op, e.time, tuple(r for r in e.raw if r.key not in lost), report, e.query))
        want = streams.stream(events, View("physical"), self.role.assets, self.role.source.texts)
        x, y = streams.collate([got.stream]), streams.collate([want])
        for k in x:
            with self.subTest(field=k):
                torch.testing.assert_close(x[k], y[k], rtol=0, atol=0, equal_nan=True)
        with torch.no_grad():
            a, b = self.net(x), self.net(y)
        self.assertTrue(torch.equal(a["direct"], b["direct"]))
        self.assertEqual([int(v) for v in got.offered.sum(0) - got.kept.sum(0)], got.refused["refused"])
        self.assertGreater(sum(got.refused["refused"]), 3)

    def test_a_refused_recording_takes_everything_it_shaped_along(self):
        """Its content is changed beyond recognition; if the change is visible anywhere after the refusal, something still reads it."""
        from dataclasses import replace

        item = self.role.item("T103", whole=True)
        fresh = [i for i in range(len(item.stream["events"])) if (item.stream["unconsumed"][i] * item.stream["fresh"][i] > 0).any()]
        k = next(j for j, i in enumerate(fresh) if j > 1 and item.stream["fresh"][i, 0] and item.stream["fresh"][i, 2])
        a, name = self.pick(lambda j: (0,) if j == k else ()), item.stream["events"][fresh[k]]
        old = self.w.events["T103"]

        def lie(e):
            r = e.raw[0]
            p = dict(r.payload, x=r.payload["x"] * -3 + 1, absolute=r.payload["absolute"] * 7, joint=r.payload["joint"] + 5)
            return replace(e, raw=(replace(r, payload=p),))
        self.w.events["T103"] = [lie(e) if e.key == name else e for e in old]
        self.role.items.clear()
        try:
            changed = self.role.item("T103", whole=True)
            self.assertFalse(np.array_equal(np.nan_to_num(changed.stream["physical"]), np.nan_to_num(item.stream["physical"])))
            b = self.pick(lambda j: (0,) if j == k else (), item=changed)
        finally:
            self.w.events["T103"] = old
            self.role.items.clear()
        x, y = streams.collate([a.stream]), streams.collate([b.stream])
        self.assertFalse(x["fresh"][0, fresh[k], 0])
        for f in x:
            self.assertTrue(torch.equal(x[f].nan_to_num(-7), y[f].nan_to_num(-7)), f)
        for f in a.base:                                                # the ridge has forgotten it as well
            self.assertTrue(np.array_equal(a.base[f], b.base[f], equal_nan=True), f)

    def test_blind_choice_never_sees_the_candidate(self):
        net = base.model(rejection="blind")
        x = streams.collate([streams.cut(self.role.item("T103", whole=True).stream, 9)])
        i = next(j for j in range(3, 9) if x["fresh"][0, j, 0])
        y = {k: v.clone() for k, v in x.items()}
        y["force_x"][0, i] *= -3
        out = []
        for b in (x, y):
            with torch.no_grad():
                e, who = net.encode(b), net.people(1)
                o = net(streams_cut(b, i))
                st = {k: v[:, -1:] for k, v in o["state"].items()}
                at = torch.full((1, 1), i)
                c = net.clock(b, st, who, at)
                out.append(net.value(e, c["time"], st, c["slow"], {k: v[:, i: i + 1] for k, v in net.ref.index(b).items()}, b["fresh"][:, i: i + 1])[0])
        self.assertTrue(torch.equal(*out))

    def test_choices_need_what_makes_them(self):
        with self.assertRaises(ValueError):
            base.settings(rejection="hard", utility="none")
        with self.assertRaises(ValueError):
            base.settings(rejection="hard", susceptibility="flow")


def streams_cut(b, n):
    return {k: v[:, :n] for k, v in b.items()}


class Gradients(base.Setup):
    """Finding 2: the task reads the state through the filter, the likelihood does not shape what it is scored on."""

    def touched(self, net):
        return {".".join(n.split(".")[:2]) if n.startswith("ref.") else n.split(".")[0] for n, p in net.named_parameters() if p.grad is not None and p.grad.any()}

    def test_the_forecast_trains_the_observation_through_the_posterior(self):
        x = streams.collate([streams.cut(self.s["T103"], 9)])
        for detach in (False, True):
            net = base.model()
            net.gamma_only = net(x, detach=detach)["gamma"][..., 3].sum()
            net.gamma_only.backward()
            self.assertEqual("ref.bottleneck" in self.touched(net), not detach)

    def test_the_likelihood_trains_the_state_model_and_nothing_before_it(self):
        from objectives.survival import EXACT
        from v3.dynamics import filtering
        from v3.objectives import forecast
        from v3.training.course import Course

        x = streams.collate([streams.cut(self.s["T103"], 9)])
        net = base.model(endpoint="verified")
        o = net(x)
        who = net.people(1)
        end = dict(kind=torch.tensor([EXACT]), gap=torch.tensor([200.0]).double(), lower=torch.tensor([0.0]).double(), upper=torch.tensor([0.0]).double())
        got = forecast.filtered(net, x, o["z"].detach(), net.ref.direct(x), Course.remembered(o, x), who, filtering.start(who["log_weight"][:, 0]))
        forecast.sequence(net, x, *got, end, 7)[0].backward()
        self.assertEqual(self.touched(net), {"adjust", "emission", "ref.emission", "ref.generator", "ref.grid"})

    def test_joint_training_asks_for_both_passes(self):
        """The defect sat in the course: every joint stage asked for the detached filter."""
        import inspect

        from v3.training import course

        self.assertNotIn("detach=True", inspect.getsource(course.Course.joint))


class Sampled(base.Setup):
    """Finding 6: a learned susceptibility must be the one that forecasts."""
    replayed, compare = base.Replays.replayed, base.Replays.compare

    def test_draws_take_the_place_of_the_grid(self):
        s = streams.cut(self.s["T103"], 9)
        for proposal in ("learned", "prior"):
            net = base.model(susceptibility="flow", latent=2, proposal=proposal, shown=16)
            _, a = self.go(s, net)
            self.assertEqual(a["state"]["log_w"].shape[-2], net.settings.shown)
            with torch.no_grad():
                net.latent.raw.add_(1.0)
            _, b = self.go(s, net)
            self.assertGreater(float((a["macro"].sum(-2) - b["macro"].sum(-2)).abs().max()), 1e-6)
            self.assertTrue(torch.equal(self.go(s, net)[1]["gamma"], b["gamma"]))   # the same numbers every time

    def test_later_events_change_nothing_earlier(self):
        net = base.model(susceptibility="flow", latent=2, shown=16)
        s = streams.cut(self.s["T102"], 14)
        _, full = self.go(s, net)
        _, short = self.go(streams.cut(s, 7), net)
        for k, v in self.seen(short, 0, slice(0, 7), net).items():
            self.same(v, self.seen(full, 0, slice(0, 7), net)[k], 1e-6)


    def test_replays_start_from_the_draws_of_their_forecast(self):
        self.net = net = base.model(susceptibility="flow", latent=2, shown=6)
        x, o = self.go(streams.cut(self.s["T103"], 12), net)
        with torch.no_grad():
            r = net.branch(x, o, (True, True, True))
        q = x["query"] & x["valid"]
        for k in ("log_w", "slow", "level"):
            a, c = (v["state"][k][q].double() for v in (r, o))
            self.same(a.exp() if k == "log_w" else a, c.exp() if k == "log_w" else c, 1e-5)
        s = self.whole = self.s["T103"]
        at = [i for i in np.flatnonzero(s["query"]) if s["fresh"][i, 0] and s["fresh"][s["segment"][i][0], 1]][2]
        x, o = self.go(streams.cut(s, at + 1), net)
        y, p = self.go(self.replayed((False, True, True), at), net)
        with torch.no_grad():
            r = net.branch(x, o, (False, True, True))
        # both are exact importance samples of the same posterior; the guess behind the draws may differ, the forecast only by their spread
        self.assertEqual(r["state"]["log_w"].shape, o["state"]["log_w"].shape)
        self.assertLess(float((r["gamma"][0, at] - p["gamma"][0, at]).abs().max()), 0.2)

    def test_weights_agree_with_quadrature(self):
        """One coordinate, a standard normal prior: the posterior of the phases must be the integral over the susceptibility."""
        net = base.model(susceptibility="gaussian", latent=1, proposal="prior", shown=4000)
        s = streams.cut(self.s["T103"], 6)
        u, w = np.polynomial.hermite_e.hermegauss(60)
        exact = (torch.from_numpy(u)[None, :, None], torch.log(torch.from_numpy(w / w.sum()))[None] + math.log(60))
        _, a = self.go(s, net)
        with torch.no_grad():
            b = net(streams.collate([s]), draws=exact)
        self.assertLess(float((a["gamma"] - b["gamma"]).abs().max()), 0.03)


class Divergence(base.Setup):
    """Finding 5: padding and missing features are not releases."""

    def test_padding_and_missing_sources_do_not_count(self):
        from v3.adapters.stochastic import total_divergence

        net, out = base.model(), []
        for more in (0, 5):
            x = streams.collate([streams.cut(self.s["T103"], 9), streams.cut(self.s["T101"], 9 + more)])
            x["valid"][1] = False                                          # the second tool only makes the batch longer
            x["fresh"][1] = False
            net.noise(x["valid"].shape, 1)
            net.ref.factors.noise = {k: ([v[:, :1].expand_as(v) for v in n] if isinstance(n, list) else n[:, :1].expand_as(n)) for k, n in net.ref.factors.noise.items()}
            net.ref.factors.seen.clear()
            with torch.no_grad():
                e = net.encode(x)
            out.append(float(total_divergence(net.ref.factors.seen)))
            count = sum(int(on.sum()) for *_, on in net.ref.factors.seen)
            self.assertEqual(count, int(x["fresh"][0].sum()) + int(e["token_mask"][0].sum()))
            net.noise(None, None)
        self.assertAlmostEqual(*out, 6)


class Usefulnesses(unittest.TestCase):
    """Finding 8."""

    def test_quantile_gate_reads_the_decoded_quantiles(self):
        u = Usefulness("quantile")
        raw = torch.zeros(1, 3, 19)
        raw[..., 1:] = 1.0                                     # equal steps on both sides of a median at zero
        self.assertAlmostEqual(float(u.quantiles(raw).mean()), 0.0, 9)
        self.assertAlmostEqual(float(u.location(raw).abs().max()), 0.0, 6)
        raw[..., 0] = 2.0
        self.assertAlmostEqual(float(u.location(raw)[0, 0]), 2.0, 5)

    def test_the_later_head_can_answer(self):
        class One(base.Setup):
            def runTest(self):
                pass
        One.setUpClass()
        t = One()
        s = streams.cut(One.s["T103"], 8)
        out = {}
        for judged in ("next", "three"):
            net = base.model(judged_by=judged)
            _, a = t.go(s, net)
            with torch.no_grad():
                net.utility.later[-1].bias.add_(3.0)
            _, b = t.go(s, net)
            out[judged] = float((a["direct"] - b["direct"]).abs().max())
        self.assertEqual(out["next"], 0.0)
        self.assertGreater(out["three"], 1e-4)


class Conditions(base.Setup):
    """Finding 9: recorded settings reach the context, the rates, the graph and the population law, and unknown ones reach nothing."""

    def test_settings_matter_where_they_are_recorded(self):
        net = base.model(reference=(("controls", "regime"),))
        with torch.no_grad():
            net.ref.regime_mean.zero_(), net.ref.regime_sd.fill_(1.0)
            net.ref.generator.beta.normal_()
        s = streams.cut(self.s["T103"], 9)
        n = len(s["valid"])
        told = lambda v: dict(s, regime=np.tile(np.array(v, float), (n, 1)))  # noqa: E731
        unknown, low, high = (self.go(told(v), net)[1] for v in ([math.nan] * 3, [-1.0, 0.5, math.nan], [1.0, 0.5, math.nan]))
        for k in ("context", "readout", "gamma", "z"):
            with self.subTest(part=k):
                self.assertGreater(float((low[k] - high[k]).abs().max()), 1e-6)
        plain = base.model()
        self.assertTrue(torch.equal(self.go(told([1.0, 2.0, 3.0]), plain)[1]["direct"], self.go(s, plain)[1]["direct"]))
        self.assertTrue(unknown["direct"].isfinite().all())
        self.assertTrue(low["concepts"][0, 1:, 0].any() and not unknown["concepts"][0, :, 0].any())   # node 1 of the graph


class Starts(unittest.TestCase):
    def test_every_expert_starts_at_the_identity(self):
        from v3.distributions import spline
        from v3.models.experts import DirectExperts

        for sharing in ("four", "shared_state", "shared", "features"):
            for bins, layers in ((16, 2), (8, 4)):
                e = DirectExperts(sharing, bins, layers)
                raw = e.raw(torch.randn(2, 128), torch.linspace(-1, 1, 9, dtype=torch.float64).expand(2, -1)).double()
                y = torch.linspace(-7, 7, 29, dtype=torch.float64)
                for k in range(layers):
                    x, slope = spline.forward(spline.knots(raw[0, 0, 0, k]), y)
                    torch.testing.assert_close(x, y, atol=1e-7, rtol=0)
                    self.assertLess(float(slope.abs().max()), 1e-7)

    def test_trunk_blocks_normalize_first(self):
        from v3.models.experts import Trunk

        t = Trunk().eval()
        seen = []
        t.blocks[0].net.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
        t(100 * torch.randn(5, 160))
        self.assertLess(float((seen[0].std(-1) - 1).abs().max()), 0.3)
        self.assertLess(float(seen[0].mean(-1).abs().max()), 0.2)


if __name__ == "__main__":
    unittest.main()
