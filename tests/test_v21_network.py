"""The assembled network (handbook 4 to 8, 15.1): padding, causality, sources, branches, the start at the physical forecast."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event, Report, View

from v21.data import streams, synthetic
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

    def compare(self, keep, q, feed=False):
        x, o = self.run_on(streams.cut(self.whole, q + 1), value=self.value1)
        y, p = self.run_on(self.replayed(keep, q, feed), value=self.value1)
        self.assertEqual([bool(y["fresh"][0, x["last_query"][0, q] + 1:, m].any()) for m in (0, 1)],
                         [bool(keep[m] and x["fresh"][0, x["last_query"][0, q] + 1:, m].any()) for m in (0, 1)])
        with torch.no_grad():
            b = self.net.branch(x, o, keep, base_of(y), self.value1, feed=feed)
        for k, a, c, tol in (("gamma", b["state"]["gamma"], p["state"]["gamma"], 1e-10), ("h", b["read"]["h"], p["read"]["h"], 2e-6),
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
