"""The assembled network (handbook 4 to 8, 15.1): padding, causality, sources, branches, the start at the physical forecast."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event, Report, View

from v21.data import streams, synthetic
from v21.models import emission
from v21.models.network import Design, Network
from v21.models.prognosis import Trunk


def base_of(x, workshop=None):
    """A made-up physical forecast: numbers per event that differ, so copying mistakes show."""
    t = x["time"]
    return dict(log_a=torch.log((3000 - t).clamp_min(1)), log_usage=torch.log((2900 - t).clamp_min(1)), m=torch.full_like(t, 0.1),
                s=torch.full_like(t, 0.4), force=x["fresh"][..., 0].double())


INPUTS = {}


def network(design=Design(), seed=0, warm=True):
    torch.manual_seed(seed)
    net = Network(design, dict(gap_s=97.0, life_s=3000.0, first_wear=30.0, rate=2.0, step=10.0, wear_mean=60.0, wear_sd=30.0)).eval()
    net.fit_inputs(INPUTS)
    if warm:  # nothing at its zero start, so a leak through any path would show
        with torch.no_grad():
            for p in net.parameters():
                if p.ndim and not p.any():
                    p.add_(0.05 * torch.randn_like(p))
            net.emission.mean.add_(torch.randn_like(net.emission.mean))
        net.filtering.fill_(True), net.experts_on.fill_(True)
    return net


class Setup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cases = synthetic.awkward()
        cls.a = cls.w.assets()
        cls.s = {u: streams.stream(e, cases[u], cls.a, cls.w.texts) for u, e in cls.w.events.items()}
        cls.x = streams.collate([streams.cut(s, 40) for s in cls.s.values()])
        INPUTS.update({u: streams.collate([s]) for u, s in cls.s.items()})
        cls.net = network()
        torch.manual_seed(3)
        cls.value = torch.randn(3, cls.x["valid"].shape[1], 3) * 0.2

    def run_on(self, s, net=None, value=None, **k):
        x = streams.collate(s if isinstance(s, list) else [s])
        with torch.no_grad():
            return x, (net or self.net)(x, base_of(x), value, **k)

    def same(self, a, b, tol=2e-5):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol, equal_nan=True)

    def outputs(self, o, b, i):
        return dict(mean=o["life"].mean()[b, i], risk=o["life"].sf(torch.tensor([100.0, 300, 600], dtype=torch.float64))[b, i], gamma=o["state"]["gamma"][b, i],
                    node=o["state"]["node"][b, i], wear=o["wear"]["wear"][b, i], rate=o["wear"]["mean_rate"][b, i], used=o["used"][b, i],
                    h=o["read"]["h"][b, i], state_wear=o["state_wear"][b, i], x=o["x"][b, i])


class Contracts(Setup):
    def test_shapes_and_counts(self):
        x, o = self.run_on(list(self.s.values()))
        self.assertEqual(o["x"].shape[-2:], (9, 120))
        self.assertEqual(o["life"].log_weight.shape[-1], 36)
        self.assertEqual(sum(p.numel() for p in Trunk().parameters()), 11904)
        self.assertEqual(sum(p.numel() for p in self.net.experts.heads.parameters()), 520)
        self.assertEqual([len(self.net.generator.state), len(self.net.grid)], [7, 9])
        self.assertTrue(all(v.isfinite().all() for v in self.outputs(o, 0, slice(0, 5)).values()))

    def test_shared_parts_start_alike_in_every_arm(self):
        full, facts = network(warm=False), self.net.facts
        for change in (dict(factors="single"), dict(time_code="time2vec"), dict(chips="numbers"), dict(observation=32), dict(experts="free"), dict(nodes=1, progression=False)):
            other = network(Design(**change), warm=False)
            mine, changed = dict(full.named_parameters()), set()
            for n, p in other.named_parameters():
                if n not in mine or mine[n].shape != p.shape or not torch.equal(p, mine[n]):
                    changed.add(n.split(".")[0])
            allowed = dict(factors="factors", time_code="attention", chips="chip_numbers", observation="bottleneck emission bridge", experts="free_gate", nodes="")[next(iter(change))]
            self.assertLessEqual(changed, set(allowed.split()), change)
        self.assertTrue(facts)

    def test_padding_changes_nothing(self):
        s = self.s["T103"]
        _, alone = self.run_on(s)
        x, padded = self.run_on([s, max(self.s.values(), key=lambda v: len(v["valid"]))])
        n = len(s["valid"])
        self.assertGreater(x["valid"].shape[1], n)
        for k, v in self.outputs(alone, 0, slice(0, n)).items():
            self.same(v, self.outputs(padded, 0, slice(0, n))[k])

    def test_later_events_change_nothing_earlier(self):
        s = self.s["T102"]
        _, full = self.run_on(s)
        for n in (4, 13, 26):
            _, short = self.run_on(streams.cut(s, n))
            for k, v in self.outputs(short, 0, slice(0, n)).items():
                self.same(v, self.outputs(full, 0, slice(0, n))[k])

    def test_event_with_nothing_new_only_lets_time_pass(self):
        s = self.s["T101"]
        i = next(j for j, e in enumerate(s["events"]) if e.endswith("/again"))
        _, o = self.run_on(s)
        for k, v in self.outputs(o, 0, i).items():
            if k in ("gamma", "node", "wear", "rate"):
                self.same(v, self.outputs(o, 0, i - 1)[k], 1e-9 if v.dtype == torch.float64 else 1e-6)

    def test_nothing_ever_arrives(self):
        e = [Event(v.key, v.op, v.time, query=v.query) for v in self.w.events["T103"] if v.query]
        s = streams.stream(e, View("physical"), self.a, self.w.texts)
        x, o = self.run_on(s)
        for v in self.outputs(o, 0, slice(None)).values():
            self.assertTrue(v.isfinite().all())
        self.same(o["read"]["h"][0], self.net.attention.empty.expand_as(o["read"]["h"][0]))
        self.assertGreater(float(o["state"]["filtered"].log_survival[0].sum().abs()), 0)

    def test_reports_never_reach_the_state(self):
        from dataclasses import replace

        events = [replace(e, report=None) for e in self.w.events["T103"]]
        _, silent = self.run_on(streams.stream(events, View("physical"), self.a, self.w.texts))
        _, full = self.run_on(self.s["T103"])
        for k in ("gamma", "node", "wear"):
            a, b = self.outputs(silent, 0, slice(None))[k], self.outputs(full, 0, slice(None))[k]
            (self.assertTrue(torch.equal(a, b)) if k != "wear" else self.assertFalse(torch.equal(a, b)))  # reports may inform the readout

    def test_copies_of_a_report_change_nothing(self):
        out = {}
        for n in (1, 5, 20):
            events = []
            for e in self.w.events["T103"]:
                events.append(e)
                if e.report:
                    events += [Event(f"{e.key}/copy{j}", e.op, e.time, e.raw, e.report, query=False) for j in range(n - 1)]
            s = streams.stream(events, View("physical"), self.a, self.w.texts)
            _, o = self.run_on(s)
            q = torch.tensor(s["query"])
            out[n] = {k: v[q] for k, v in self.outputs(o, 0, slice(None)).items() if k != "x"}
        for n in (5, 20):
            for k in ("risk", "gamma", "mean", "used", "wear"):
                self.same(out[1][k], out[n][k], 1e-6)

    def test_all_kinds_of_design_run(self):
        x = streams.collate([streams.cut(s, 12) for s in list(self.s.values())[:2]])
        base = base_of(x)
        for k in (dict(factors="single"), dict(factors="no_private"), dict(factors="no_context"), dict(attention="free"), dict(attention="latest"),
                  dict(attention="uniform"), dict(attention="zero"), dict(attention="same_block"), dict(queries=2), dict(time_code="time2vec"),
                  dict(gate="quality"), dict(gate="utility"), dict(gate="constant"), dict(phases=(1, 1, 1, 1)), dict(nodes=1), dict(proportional=True),
                  dict(controls="regime"), dict(observation=32), dict(progression=False, nodes=1), dict(anchor="none"), dict(correction_gate=False),
                  dict(experts="single"), dict(experts="free"), dict(tilt="none"), dict(tilt="single"), dict(tilt="global"), dict(prospective=True),
                  dict(bypass=False)):
            net = network(Design(**k))
            o = net(x, base)
            self.assertTrue(o["life"].mean()[x["valid"]].isfinite().all(), k)
            o["life"].mean()[x["valid"]].sum().backward()


class Start(Setup):
    def test_untrained_network_is_the_physical_forecast(self):
        net = network(warm=False)
        net.filtering.fill_(True), net.experts_on.fill_(True)
        with torch.no_grad():
            net.emission.mean.add_(torch.randn_like(net.emission.mean))
            net.grid.raw.add_(0.3)
        x, o = self.run_on(self.s["T101"], net)
        self.assertGreater(float(o["state"]["gamma"][0].std()), 0.01)  # the posterior is not uniform
        b = base_of(x)
        self.same(o["life"].quantile([0.5])[0, ..., 0], torch.exp(b["log_a"] + b["m"])[0], 1e-6)
        self.same(o["life"].mean()[0], torch.exp(b["log_a"] + b["m"] + b["s"] ** 2 / 2)[0], 1e-9)


class Decoders(Setup):
    """One density of the sixteen numbers, judged also against the wear expected before them (handbook 7.9)."""

    def test_density_by_hand(self):
        torch.manual_seed(0)
        v, pattern, quality, level = torch.randn(5, 16), torch.tensor([1, 2, 3, 1, 2]), torch.rand(5).double(), torch.randn(5, 3).double()
        plain, wear, turned = emission.Emission(), emission.Emission(decoder="wear"), emission.Emission(decoder="factored")
        with torch.no_grad():
            for e in (plain, wear, turned):
                torch.manual_seed(1)
                e.mean.copy_(torch.randn(4, 16)), e.log_sd.copy_(0.3 * torch.randn(4, 16)), e.offset.copy_(torch.randn(3, 16))
            for e in (wear, turned):  # no effect of wear: every speed sees the ordinary density
                torch.testing.assert_close(e(v, pattern, quality, level=level), plain(v, pattern, quality)[:, None].expand(-1, 3, -1), atol=1e-12, rtol=0)
            wear.slope.copy_(torch.randn(16)), turned.slope.fill_(0.7)
            for d in range(3):
                torch.testing.assert_close(wear(v, pattern, quality, level=level)[:, d], plain(v.double() - wear.slope * level[:, d, None], pattern, quality), atol=1e-10, rtol=0)
                moved = v.double().clone()
                moved[:, 0] -= 0.7 * level[:, d]
                torch.testing.assert_close(turned(v, pattern, quality, level=level)[:, d], plain(moved, pattern, quality), atol=1e-10, rtol=0)

    def test_start_recovers_a_known_dependence(self):
        rng = torch.Generator().manual_seed(0)
        a = torch.randn(16, generator=rng, dtype=torch.float64)
        a, centre, rows = a / a.norm(), 2 * torch.randn(4, 16, generator=rng, dtype=torch.float64), []
        centre -= (centre @ a)[:, None] * a  # the states differ only in directions that say nothing about wear
        for _ in range(3):
            k = torch.randint(4, (1500,), generator=rng)
            w = torch.randn(1500, generator=rng, dtype=torch.float64)
            v = centre[k] + 1.2 * w[:, None] * a + 0.5 * torch.randn(1500, 16, generator=rng, dtype=torch.float64)
            rows.append(dict(v=v, pattern=torch.ones(1500, dtype=torch.long), gamma=torch.eye(4, dtype=torch.float64)[k], level=w, wear=torch.where(torch.rand(1500, generator=rng) < 0.5, w, torch.nan)))
        for kind in ("wear", "factored"):
            e = emission.Emission(decoder=kind)
            with torch.no_grad():
                e.mean.copy_(centre), e.log_sd.fill_(np.log(0.5))
            e.start_decoder(rows)
            torch.testing.assert_close(e.turn @ e.turn.T, torch.eye(16, dtype=torch.float64), atol=1e-12, rtol=0)
            if kind == "wear":
                torch.testing.assert_close(e.slope.detach(), 1.2 * a, atol=0.15, rtol=0)  # shrunk by a tenth
            else:
                torch.testing.assert_close(e.turn[0], a, atol=0.05, rtol=0)
                self.assertAlmostEqual(float(e.slope), 1.2, delta=0.15)
                torch.testing.assert_close(e.log_sd.detach().exp(), torch.full((4, 16), 0.5, dtype=torch.float64), atol=1e-9, rtol=0)  # a ball stays a ball
            r = rows[0]
            with_wear = e(r["v"], r["pattern"], torch.ones(1500), level=r["level"][:, None])[:, 0]
            fixed = emission.Emission()
            with torch.no_grad():
                fixed.mean.copy_(centre), fixed.log_sd.fill_(np.log(0.5))
            gain = ((with_wear - fixed(r["v"], r["pattern"], torch.ones(1500))) * r["gamma"]).sum(-1).mean()
            self.assertGreater(float(gain), 2.0)  # 1.44 / (2 * 0.25) = 2.88 in the limit

    def test_expected_wear_uses_the_past_only(self):
        net = network(Design(decoder="wear"))
        with torch.no_grad():
            net.emission.slope.copy_(torch.randn(16, dtype=torch.float64))
        net.expecting.fill_(True)
        s = self.s["T103"]
        _, o = self.run_on(s, net)
        for n in (3, 11, 20):
            _, p = self.run_on(streams.cut(s, n), net)
            self.same(p["expected"], o["expected"][:, :n], 1e-5)
            self.same(p["state"]["gamma"], o["state"]["gamma"][:, :n], 1e-5)
        net.expecting.fill_(False)
        self.assertIsNone(self.run_on(s, net)[1]["expected"])


class Chips(Setup):
    def test_numbers_take_the_place_of_the_sentence(self):
        net, s = network(Design(chips="numbers")), self.s["T103"]
        x, o = self.run_on(s, net)
        on = x["slot_mask"][..., 2]
        self.assertTrue(on.any() and x["chips"][on].isfinite().all() and x["chips"][~on].isnan().all())
        self.assertTrue((x["chip_age"][on] > 0).all())

        def change(key, f):
            y = {k: v.clone() for k, v in x.items()}
            y[key] = f(y[key])
            with torch.no_grad():
                return net(y, base_of(y))["life"].mean()

        def words(v):
            v[..., 2, :] += 1
            return v
        self.assertTrue(torch.equal(change("slots", words), o["life"].mean()))
        self.assertFalse(torch.equal(change("chips", lambda v: v + 0.3), o["life"].mean()))
        self.assertTrue(torch.equal(change("chips", lambda v: torch.where(on[..., None], v, 5.0)), o["life"].mean()))  # no clause, no numbers
        _, p = self.run_on(s)
        self.assertFalse(torch.equal(p["life"].mean(), o["life"].mean()))


class Branches(Setup):
    def forward(self):
        x = self.x
        with torch.no_grad():
            return x, self.net(x, base_of(x), self.value)

    def test_withholding_nothing_is_the_forecast_itself(self):
        x, o = self.forward()
        with torch.no_grad():
            b = self.net.branch(x, o, (True, True, True), base_of(x), self.value)
        q = x["query"] & x["valid"]
        for k in ("mean", "risk", "gamma", "h", "x"):
            if k == "mean":
                self.same(b["life"].mean()[q], o["life"].mean()[q], 1e-4)
            elif k == "gamma":
                self.same(b["state"]["gamma"][q], o["state"]["gamma"][q], 1e-9)
            elif k == "h":
                self.same(b["read"]["h"][q], o["read"]["h"][q], 1e-5)
            elif k == "x":
                self.same(b["x"][q], o["x"][q], 1e-4)

    def test_withholding_with_an_expected_wear(self):
        """The decoders that judge a measurement against the expected wear: nothing withheld gives the forecast itself, and
        the shortcut equals a replay in which the recordings never arrived."""
        old = self.net
        try:
            for kind in ("wear", "factored"):
                net = network(Design(decoder=kind))
                with torch.no_grad():
                    net.emission.slope.copy_(torch.randn(len(net.emission.slope), dtype=torch.float64))
                net.expecting.fill_(True)
                self.net = net
                x, o = self.forward()
                self.assertEqual(o["state"]["log_emission"].ndim, 4)
                self.assertGreater(float(o["expected"].std(-1).max()), 1e-3)  # the speeds expect different wear
                with torch.no_grad():
                    b = net.branch(x, o, (True, True, True), base_of(x), self.value)
                q = x["query"] & x["valid"]
                self.same(b["state"]["gamma"][q], o["state"]["gamma"][q], 1e-5)
                self.same(b["life"].mean()[q], o["life"].mean()[q], 1e-4)
                s = self.whole = self.s["T103"]
                torch.manual_seed(4)
                self.value1 = torch.randn(1, 1, 3) * 0.2
                q = [i for i in np.flatnonzero(s["query"]) if s["fresh"][i, 0] and s["fresh"][s["segment"][i][0], 1]][3]
                for keep in ((False, True, True), (True, False, True), (False, False, False)):
                    self.compare(keep, q, tight=1e-5)
        finally:
            self.net = old

    def replayed(self, keep, q, feed=False):
        """The tool of the test, replayed with the recordings after the previous forecast lost at the source."""
        from data.events import deliver

        events, op = self.w.events["T103"], int(self.whole["operation"][q])
        if feed:
            return streams.cut(streams.stream(events, View("feed", "fixed_block", onset=op, length=1, hidden="F"), self.a, self.w.texts), q + 1)
        late = {p.event for p in deliver(events, View("physical"))[self.whole["last_query"][q] + 1: q + 1]}
        lost, out = set(), []
        for e in events:
            kind = 1 if e.key.endswith("/image") else 2 if e.key.endswith("/chip") else 0
            if e.key.replace("/chip", "/image") in late and not keep[kind]:
                lost |= {r.key for r in e.raw}
        for e in events:
            report = e.report
            if report:
                left = tuple(k for k in report.parents if k not in lost)
                report = Report(report.key, left, {k: v for k, v in report.variants.items() if set(k) <= set(left)}) if left else None
            if e.key.endswith("/chip") and e.raw[0].key in lost:
                continue
            out.append(Event(e.key, e.op, e.time, tuple(r for r in e.raw if r.key not in lost), report, e.query))
        return streams.cut(streams.stream(out, View("physical"), self.a, self.w.texts), q + 1)

    def compare(self, keep, q, feed=False, tight=1e-10):
        x, o = self.run_on(streams.cut(self.whole, q + 1), value=self.value1)
        y, p = self.run_on(self.replayed(keep, q, feed), value=self.value1)
        self.assertEqual([bool(y["fresh"][0, x["last_query"][0, q] + 1:, m].any()) for m in (0, 1)],
                         [bool(keep[m] and x["fresh"][0, x["last_query"][0, q] + 1:, m].any()) for m in (0, 1)])
        with torch.no_grad():
            b = self.net.branch(x, o, keep, base_of(y), self.value1, feed=feed)
        for k, a, c, tol in (("gamma", b["state"]["gamma"], p["state"]["gamma"], tight), ("h", b["read"]["h"], p["read"]["h"], 2e-6),
                             ("trust", b["read"]["r"], p["read"]["r"], 1e-6), ("wear", b["wear"]["wear"], p["wear"]["wear"], 1e-4),
                             ("rate", b["wear"]["mean_rate"], p["wear"]["mean_rate"], 1e-4), ("risk", b["life"].sf(torch.tensor([300.0])), p["life"].sf(torch.tensor([300.0])), 1e-5),
                             ("mean", b["life"].mean(), p["life"].mean(), 1e-4)):
            with self.subTest(keep=keep, feed=feed, q=q, part=k):
                self.same(a[0, q], c[0, q], tol)

    def test_withholding_equals_a_replay_without_it(self):
        """What the shortcut computes must equal replaying the tool with those recordings lost, dependent text included."""
        s = self.whole = self.s["T103"]
        torch.manual_seed(4)
        self.value1 = torch.randn(1, 1, 3) * 0.2
        full = [i for i in np.flatnonzero(s["query"]) if s["fresh"][i, 0] and s["fresh"][s["segment"][i][0], 1]]
        for q in (full[2], full[5]):
            for keep in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 0)):
                self.compare(tuple(map(bool, keep)), q)

    def test_lost_feed_keeps_the_report(self):
        s = self.whole = self.s["T103"]
        self.value1 = None
        q = [i for i in np.flatnonzero(s["query"]) if s["fresh"][i, 0]][4]
        self.compare((False, True, True), q, feed=True)

    def test_another_physical_forecast_alone(self):
        x, o = self.forward()
        base = base_of(x)
        with torch.no_grad():
            same = self.net.rebase(o, base)["life"].mean()
            moved = self.net.rebase(o, dict(base, log_a=base["log_a"] - 0.5))["life"].mean()
        q = x["valid"]
        self.same(same[q], o["life"].mean()[q], 1e-6)
        self.assertTrue((moved[q] < same[q]).all())


class Handover(Setup):
    """Scales are refitted between stages; what was learned before must not change by it (handbook 6.3, 10.4)."""

    def before_p5(self, design=Design()):
        net = network(design)
        net.filtering.fill_(False), net.experts_on.fill_(False)
        return net

    def numbers(self, net):
        x, o = self.run_on([streams.cut(s, 40) for s in self.s.values()], net)
        on = x["valid"]
        return dict(mean=o["life"].mean()[on], sd=o["sd"][on], wear=o["wear"]["wear"][on], rate=o["wear"]["mean_rate"][on],
                    measured=o["state_wear"][on & o["now"]["any"]]), o

    def test_new_observation_scale_keeps_every_forecast(self):
        for design in (Design(), Design(observation=32)):
            net = self.before_p5(design)
            old, o = self.numbers(net)
            rows = [o["v"][k][o["now"]["any"][k]] for k in range(3)]
            net.fit_observation(rows)
            new, o2 = self.numbers(net)
            scaled = torch.cat([o2["v"][k][o2["now"]["any"][k]] for k in range(3)])
            self.assertLess(float(scaled.mean(0).abs().max()), 0.7)
            self.assertGreater(float((net.bottleneck.scale - 1).abs().max()), 0.1)
            for k in old:
                self.same(old[k], new[k], 2e-3 if k == "mean" else 2e-4)
        net.filtering.fill_(True)
        with self.assertRaises(RuntimeError):
            net.fit_observation(rows)

    def test_new_feature_scale_keeps_every_forecast(self):
        net = self.before_p5()
        old, o = self.numbers(net)
        net.fit_scale([o["x"][k][self.x["valid"][k]].flatten(0, -2) for k in range(3)])
        self.assertGreater(float((net.aux_sd - 1).abs().max()), 0.1)
        new, _ = self.numbers(net)
        for k in old:
            self.same(old[k], new[k], 2e-3 if k == "mean" else 2e-4)

    def test_experts_start_where_the_provisional_head_learned(self):
        net = self.before_p5()
        net.start_filter()
        for weight, columns in net.gates.state_columns():
            self.assertEqual(float(weight[:, columns].abs().max()), 0.0)
        net.start_experts()
        x, o = self.run_on([streams.cut(s, 40) for s in self.s.values()], net, tilted=False)
        b = base_of(x)
        self.same(o["mu"], (b["log_a"] - np.log(100) + b["m"])[..., None, None].expand_as(o["mu"]), 1e-9)
        self.same(net.experts.trunk.net[0].weight, net.provisional.trunk.net[0].weight, 0)

    def test_frozen_parts_can_be_reused(self):
        x, o = self.run_on([streams.cut(s, 40) for s in self.s.values()], value=self.value)
        _, again = self.run_on([streams.cut(s, 40) for s in self.s.values()], value=self.value, encoded=o["encoded"], state=o["state"], read=o["read"])
        self.assertTrue(torch.equal(o["life"].mean(), again["life"].mean()))


if __name__ == "__main__":
    unittest.main()
