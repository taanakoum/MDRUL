"""Replacement policies, abstention and the value of a photo (handbook 14, 15.1)."""
import unittest
from types import SimpleNamespace

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_analysis import one, record
from v21.data import synthetic
from v21.evaluation import inspection as ins
from v21.evaluation import policies as pol
from v21.evaluation.records import lifetime


def simple(mu, sd=0.3, tau=None):
    mu = np.asarray(mu, float)
    return dict(events=np.array([f"T{i}" for i in range(len(mu))]), tau_s=np.arange(1, len(mu) + 1) * 100.0 if tau is None else tau, log_weight=np.zeros((len(mu), 1)), mu=mu[:, None], sd=np.full((len(mu), 1), sd))


class Policies(unittest.TestCase):
    def test_age_replacement_by_hand(self):
        lives = [1000.0, 2000, 3000, 4000]
        self.assertEqual(pol.best_age(lives, 1.0), pol.best_age(lives, 1.0))
        self.assertAlmostEqual(pol.best_age(lives, 10), 1000, places=3)  # planned costs only
        self.assertEqual(pol.best_age(lives, 0.5), np.inf)  # an unplanned end is the cheaper one
        self.assertAlmostEqual(pol.best_age([100.0, 1000, 1001, 1002], 2, unused=1.0), 1000, places=3)  # one early end is cheaper than wasting every life

    def test_first_replacement_ends_the_record(self):
        tau = np.arange(1, 11) * 100.0
        want = np.zeros(10, bool)
        want[[3, 6]] = True
        a = pol.outcome(tau, want, 950, 10, 1000.0)
        self.assertEqual((a["cost"], a["used_s"], a["lead_s"], a["missed"], a["premature"]), (1, 400, 550, False, False))
        self.assertAlmostEqual(pol.outcome(tau, want, 950, 10, 1000.0, unused=1.0)["cost"], 1.55)
        b = pol.outcome(tau, want, 480, 10, 1000.0, lead=1)  # decided in time, done too late
        self.assertEqual((b["cost"], b["missed"], b["used_s"]), (10, True, 480))
        c = pol.outcome(tau, want * False, 1500, 10, 1000.0, known=False)
        self.assertEqual((c["cost"], c["low"], c["high"], c["missed"]), (None, 1, 10, None))
        t = pol.table(dict(x=a, y=b, z=c))
        self.assertEqual((t["unknown"], t["cost"], t["missed"], t["cost_low"], t["cost_high"]), (1, 5.5, 1, 4.0, 7.0))
        self.assertAlmostEqual(t["cost_per_1000s"], 1000 * 11 / 880)

    def test_risk_policy_is_the_quantile_policy_at_its_level(self):
        r = record(3, 40)
        life = lifetime(r)
        for c in (5, 10):
            np.testing.assert_array_equal(pol.wishes(r, "risk", c, [1.0]), life.quantile([1 / c])[:, 0].numpy() <= 300)
        np.testing.assert_allclose(pol.risk(r, np.linspace(10, 900, 40)), [1 - float(life[i: i + 1].sf(torch.tensor([v], dtype=torch.float64))) for i, v in enumerate(np.linspace(10, 900, 40))], atol=1e-12)

    def test_threshold_never_uses_its_own_tool(self):
        rng = np.random.default_rng(0)
        records = {u: simple(np.log(np.maximum(20 - np.arange(1, 19), 0.5)) + 0.2 * rng.normal(size=18)) for u in "abcd"}
        ends, means = {u: 2000.0 for u in "abcd"}, {u: 2000.0 for u in "abcd"}
        a = pol.tuned(records, ends, 10, means, unused=1.0)
        b = pol.tuned(records, dict(ends, a=500.0), 10, means, unused=1.0)
        self.assertEqual(a["a"], b["a"])
        self.assertTrue(any(a[u] != b[u] for u in "bcd"))
        got = pol.compare(records, ends, {u: [1500.0, 2000, 2500] for u in "abcd"}, ratios=(10,), measured={u: (np.full(18, 50.0), 5.0) for u in "abcd"})
        self.assertEqual({k[0] for k in got}, set(pol.POLICIES) - {"estimated wear"})
        self.assertEqual(got["measured wear", 10, 0, 0.0]["missed"], 4)
        self.assertEqual(got["age", 10, 0, 0.0]["cost"], 1)

    def test_abstention(self):
        rng, records, y = np.random.default_rng(1), {}, {}
        for u in "abc":
            sd = rng.uniform(0.1, 1.2, 60)
            r = simple(np.full(60, 2.0))
            r["sd"], r["events"] = sd[:, None], np.array([f"{u}{i}" for i in range(60)])
            r["distance"] = np.where(np.arange(60) % 5 == 0, np.nan, rng.random(60))
            records[u] = r
            y.update({e: float(100 * np.exp(2 + s * rng.normal())) for e, s in zip(r["events"], sd)})
        a = pol.abstention(records, y, others={u: (records[u],) for u in "abc"})
        self.assertLess(a["interval width"]["curve"][3]["mae_s"], a["interval width"]["curve"][-1]["mae_s"] * 0.7)
        self.assertLess(a["interval width"]["area"], a["distance"]["area"])
        self.assertAlmostEqual(a["nothing"]["threshold"]["a"]["kept"], 1)
        self.assertAlmostEqual(a["distance"]["threshold"]["a"]["kept"], 0.8, delta=0.15)
        self.assertEqual(len({round(v["curve"][-1]["mae_s"], 9) for v in a.values()}), 1)


class Photos(unittest.TestCase):
    ANSWER = np.array([[0.9, 0.08, 0.02], [0.6, 0.3, 0.1], [0.1, 0.6, 0.3], [0.02, 0.18, 0.8]])

    def test_results_average_to_the_forecast(self):
        """The consistency requirement of handbook 14.1, with time bands, delays and a moving state."""
        rng = np.random.default_rng(0)
        moves = np.triu(rng.random((12, 9, 4, 4)))
        moves /= moves.sum(-1, keepdims=True)
        for tilt in (False, True):
            life = lifetime(record(1, tilt=tilt))
            for delay, m in ((0.0, None), (97.0, None), (97.0, moves), (250.0, moves)):
                a = ins.lookahead(life, self.ANSWER, 300.0, delay, m)
                np.testing.assert_allclose(a["p"].sum(1), 1, atol=1e-12)
                want, _ = life.conditional_sf(torch.full((12,), delay, dtype=torch.float64), torch.tensor([300.0], dtype=torch.float64))
                np.testing.assert_allclose((a["p"] * a["risk"]).sum(1), 1 - want[:, 0].numpy(), atol=1e-9)
                np.testing.assert_allclose(a["plain"], 1 - want[:, 0].numpy(), atol=1e-9)
                np.testing.assert_allclose(a["early"], 1 - life.sf(torch.tensor([delay], dtype=torch.float64))[:, 0].numpy(), atol=1e-12)

    def test_value_of_a_photo(self):
        life = lifetime(record(2))
        look = ins.lookahead(life, self.ANSWER)
        ratio = 1 / float(np.median(look["plain"]))  # where a decision can go either way
        v = ins.value(look, ratio, 0.0)
        self.assertGreaterEqual(v.min(), -1e-12)  # free information never hurts
        self.assertGreater(v.max(), 1e-3)
        np.testing.assert_allclose(ins.value(look, ratio, 0.05), v - 0.05, atol=1e-12)
        np.testing.assert_allclose(ins.value(look, 1000.0, 0.0), 0, atol=1e-12)  # replaced whatever the photo shows
        useless = ins.lookahead(life, np.full((4, 3), 1 / 3))
        np.testing.assert_allclose(ins.value(useless, 10, 0.0), 0, atol=1e-12)
        late = ins.lookahead(life, self.ANSWER, delay=200.0)
        self.assertTrue((ins.value(late, 10, 0.0) <= 1 - late["early"] * 10 + 1e-12).all())
        cheap = ins.value(look, 1.0, 0.0)
        self.assertLess(abs(cheap).max(), 1e-12)  # if an unplanned end costs no more, nothing can change the decision

    def test_response_counts(self):
        g = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0, 1]])
        a = ins.response([(g, np.array([50.0, 70, 95]))])
        np.testing.assert_allclose(a[0], np.array([1.5, 1.0, 0.5]) / 3)
        np.testing.assert_allclose(a[3], np.array([0.5, 0.5, 1.5]) / 2.5)
        twice = ins.response([(g, np.array([50.0, 70, 95])), (np.repeat(g, 2, 0), np.repeat([50.0, 70, 95], 2))])
        np.testing.assert_allclose(twice[1], (0.5 + np.array([0, 1.5, 0])) / 3)  # a longer record counts no more

    def test_states_move_like_the_chain(self):
        from v21.models.phase_generator import PhaseGenerator, kernel
        g, speeds = PhaseGenerator(3000.0), torch.tensor([-0.3, 0.0, 0.4], dtype=torch.float64)
        net = SimpleNamespace(generator=g, grid=SimpleNamespace(speeds=lambda: speeds))
        p = torch.from_numpy(np.random.default_rng(0).dirichlet(np.ones(21), 2).reshape(2, 3, 7))
        m = ins.state_moves(net, p, torch.zeros(2, 3, dtype=torch.float64), 400.0)
        np.testing.assert_allclose(m.sum(-1), 1, atol=1e-12)
        k = kernel(g.transient(torch.zeros(3).double(), speeds), torch.tensor(400.0)).detach().numpy()
        a = p[1, 2, 2:4].numpy()  # state 1 has phases 2 and 3
        to = a @ k[2, 2:4]
        self.assertAlmostEqual(m[1, 2, 1, 2], to[4:6].sum() / to.sum(), places=12)
        self.assertEqual(m[0, 0, 2, 0], 0)

    def test_photos_only_on_request(self):
        w = synthetic.workshop(1, seed=1)
        events = w.events["T101"]
        some = ins.without_photos(events, {2, 5})
        self.assertEqual([e.op for e in some if e.key.endswith("/image")], [2, 5])
        self.assertEqual([e.op for e in some if e.key.endswith("/chip")], [2, 5])
        self.assertEqual(sum(e.query for e in some), sum(e.query for e in events))
        reports = {e.op: e.report for e in some if e.query and e.report}
        whole = {e.op: e.report for e in events if e.query and e.report}
        self.assertEqual(reports.keys(), whole.keys())
        for op, r in reports.items():
            self.assertEqual(sum(k.startswith("chip:") for k in r.parents), int(op in (3, 6)))  # the chips of the pass before
            self.assertTrue(all(whole[op].variants[ids] is v for ids, v in r.variants.items()))
        late = ins.without_photos(events, {2, 5}, late=1)
        self.assertEqual({e.op: e.report.parents for e in late if e.query and e.report}, {op: r.parents for op, r in reports.items()})
        i = next(i for i, e in enumerate(late) if e.key.endswith("/image"))
        self.assertEqual((late[i].op, late[i].raw[0].capture), (3, events[[e.op for e in events if e.query].index(2) * 3].time))
        self.assertTrue(all(a.time <= b.time for a, b in zip(late, late[1:])))
        self.assertEqual(ins.without_photos(events, {e.op for e in events}), events)

    def test_simulated_requests(self):
        w = synthetic.workshop(1, seed=1)
        events, seen = w.events["T101"], []

        def forecast(ev):
            seen.append(sum(e.key.endswith("/image") for e in ev))
            known = np.cumsum([e.key.endswith("/image") for e in ev])
            return dict(op=np.array([e.op for e in ev]), query=np.array([e.query for e in ev]), time=np.array([e.time for e in ev]), photos=known)
        got = ins.simulate(events, forecast, lambda o, i: o["op"][i] % 3 == 0, lambda o, i: o["photos"][i] >= 2)
        self.assertEqual((got["photos"], got["op"], seen), ([3, 6], 6, [0, 1, 2]))  # the second photo decides its own pass
        late = ins.simulate(events, forecast, lambda o, i: o["op"][i] % 3 == 0, lambda o, i: o["photos"][i] >= 2, late=1)
        self.assertEqual((late["photos"], late["op"]), ([3, 6], 7))
        few = ins.simulate(events, forecast, lambda o, i: True, lambda o, i: False, limit=2)
        self.assertEqual((few["photos"], few["op"]), ([1, 2], None))
        times = {e.op: e.time for e in events if e.query}
        r = ins.scored(got, times, times[6] + 50, 10, 0.05, 3000.0)
        self.assertAlmostEqual(r["cost"], 1.1)
        r = ins.scored(got, times, times[4], 10, 0.05, 3000.0)  # the tool failed before the second photo
        self.assertEqual((r["photos"], r["missed"]), (1, True))
        self.assertAlmostEqual(r["cost"], 10.05)


if __name__ == "__main__":
    unittest.main()
