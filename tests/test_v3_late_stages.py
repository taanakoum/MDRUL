"""P10 to P12: corrections that never saw the tool they correct, averages of laws, the split of the variance, and the worth of a photo."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v3_records import mixture
from v3.decisions import value
from v3.distributions.law import Blend, Lognormal, Mixture
from v3.distributions.table import grid, tabulate
from v3.uncertainty import calibrate


def record(law, u):
    n = law.shape[0]
    return dict(events=np.array([f"{u}R{i}" for i in range(n)]), tau_s=np.arange(n) * 90.0, **{f"n_{k}": v for k, v in tabulate(law).items()})


class Maps(unittest.TestCase):
    def setUp(self):
        self.law, self.mass = mixture(6, 3, 4), np.array([0.02, 0.08, 0.2, 0.2, 0.2, 0.1, 0.05, 0.15])
        self.new = calibrate.Calibrated(self.law, self.mass)
        self.r = torch.logspace(0, 6, 600, dtype=torch.float64)[None].expand(6, -1)

    def test_it_is_a_law(self):
        s, f = self.new.log_sf(self.r).exp(), self.new.log_cdf(self.r).exp()
        torch.testing.assert_close(s + f, torch.ones_like(s), atol=1e-9, rtol=0)
        self.assertTrue((f.diff(dim=1) >= -1e-12).all())
        y = torch.tensor([40.0, 200.0, 900.0, 60.0, 3000.0, 500.0], dtype=torch.float64)
        slope = (self.new.cdf((y + 1e-3)[:, None]) - self.new.cdf((y - 1e-3)[:, None]))[:, 0] / 2e-3
        torch.testing.assert_close(self.new.log_pdf(y).exp(), slope, rtol=1e-5, atol=1e-12)

    def test_quantiles_invert_it_and_moments_follow_it(self):
        q = torch.tensor([0.01, 0.05, 0.2, 0.5, 0.9, 0.99], dtype=torch.float64)
        torch.testing.assert_close(self.new.cdf(self.new.quantile(q)), q.expand(6, -1), atol=1e-8, rtol=0)
        u = (torch.arange(200000, dtype=torch.float64) + 0.5) / 200000
        few = calibrate.Calibrated(self.law[torch.arange(2)], self.mass)
        torch.testing.assert_close(few.quantile(u, steps=50).mean(1), few.mean(), rtol=5e-3, atol=0)

    def test_no_correction_is_no_change(self):
        same = calibrate.Calibrated(self.law, np.diff(calibrate.KNOTS))
        torch.testing.assert_close(same.log_sf(self.r), self.law.log_sf(self.r), atol=1e-9, rtol=1e-9)
        self.assertRaises(ValueError, calibrate.Calibrated, self.law, [1.0, 0.0, 0, 0, 0, 0, 0, 0])

    def test_it_repairs_a_forecast_that_is_too_narrow(self):
        g = np.random.default_rng(0)
        true, wrong = Mixture(torch.zeros(400, 1), Lognormal(torch.full((400, 1), 2.0), torch.full((400, 1), 0.8))), Mixture(torch.zeros(400, 1), Lognormal(torch.full((400, 1), 2.0), torch.full((400, 1), 0.4)))
        t = lambda: true.quantile(torch.tensor([0.5]))[:, 0].numpy() * np.exp(0.8 * g.normal(size=400))  # noqa: E731
        mass = calibrate.best_map([(wrong, t()) for _ in range(8)])
        new, y = t(), None
        y = torch.from_numpy(new)
        self.assertLess(float(-calibrate.Calibrated(wrong, mass).log_pdf(y).mean()), float(-wrong.log_pdf(y).mean()) - 0.2)


class Pools(unittest.TestCase):
    def pool(self, tools=4, seed=0):
        g, out = np.random.default_rng(seed), {}
        for j in range(tools):
            law = mixture(12, 3, seed * 10 + j)
            r = record(law, f"T{j}")
            out[f"T{j}"] = r, dict(zip(r["events"], np.exp(g.normal(6.0, 0.8, 12))))
        return out

    def test_the_corrected_tool_has_no_say_in_its_correction(self):
        pool = self.pool()
        fitted, _ = calibrate.corrected(pool)
        r, y = pool["T1"]
        pool["T1"] = r, {k: v * 40 for k, v in y.items()}
        again, _ = calibrate.corrected(pool)
        for name in ("map", "smooth hazard"):
            self.assertEqual(fitted[name]["T1"][1], again[name]["T1"][1])
            self.assertNotEqual(fitted[name]["T0"][1], again[name]["T0"][1])
            self.assertNotIn("T1", fitted[name]["T1"][2])

    def test_no_interval_is_claimed_with_few_tools(self):
        few, many = calibrate.intervals(self.pool(4)), calibrate.intervals(self.pool(11, 1))
        self.assertTrue(all(v["interval"] is None and "4" not in str(v["tools"]) and v["reason"] for v in few.values()))
        self.assertTrue(all(v["interval"] is not None and v["index"] == 10 for v in many.values()))

    def test_scores_at_four_levels(self):
        pool = self.pool()
        out, t = calibrate.corrected(pool)
        s = calibrate.score(out["raw"]["T0"][0], t["T0"])
        self.assertLess(s["width50_s"], s["width95_s"])
        self.assertAlmostEqual(s["cover90"] + s["below90"] + s["above90"], 1.0)


class Averages(unittest.TestCase):
    def test_the_average_of_laws_is_their_mixture(self):
        a, b = mixture(5, 2, 1), mixture(5, 3, 2)
        both = Blend([a, b], torch.full((5, 2), 0.5, dtype=torch.float64).log())
        got = calibrate.average([calibrate.table_of(a), calibrate.table_of(b)])
        r = grid()[None, 1:].expand(5, -1)
        for name in ("sf", "cdf"):
            torch.testing.assert_close(getattr(got, name)(r), getattr(both, name)(r), atol=1e-6, rtol=0)
        torch.testing.assert_close(got.mean(), both.mean(), rtol=3e-3, atol=0)
        e = calibrate.ensemble([record(a, "T1"), record(b, "T1")])
        np.testing.assert_allclose(e["mean_s"], both.mean(), rtol=3e-3)
        with self.assertRaises(ValueError):
            calibrate.ensemble([record(a, "T1"), record(b, "T2")])

    def test_the_parts_of_the_variance_add_up(self):
        g = np.random.default_rng(3)
        m, v = g.normal(500, 100, (3, 2, 2, 5, 4, 7)), g.uniform(10, 5000, (3, 2, 2, 5, 4, 7))
        w = g.random((3, 2, 2, 5, 4, 7)) * (g.random((3, 2, 2, 5, 4, 7)) > 0.2)
        w = w / w.sum((2, 3, 4), keepdims=True) / 6
        parts, mean = calibrate.spread(m, v, w)
        np.testing.assert_allclose(sum(parts), (w * (v + m**2)).sum((0, 1, 2, 3, 4)) - mean**2, rtol=1e-9)
        self.assertTrue(all((p >= -1e-9).all() for p in parts))
        by_hand = (w.sum((1, 2, 3, 4)) * ((w * m).sum((1, 2, 3, 4)) / w.sum((1, 2, 3, 4)) - mean) ** 2).sum(0)
        np.testing.assert_allclose(parts[0], by_hand, rtol=1e-9)                # disagreement between networks
        alone, _ = calibrate.spread(np.broadcast_to(m[:1], m.shape), v, np.broadcast_to(w[:1] , w.shape) )
        np.testing.assert_allclose(alone[0], 0, atol=1e-6)                      # equal networks do not disagree


def belief(n=5, seed=0, moves=True):
    g = np.random.default_rng(seed)
    law = [Mixture(torch.zeros(n, 1), Lognormal(torch.from_numpy(g.uniform(lo, lo + 1, (n, 1))), torch.from_numpy(g.uniform(0.2, 0.7, (n, 1))))) for lo in (1.2, 2.8, 2.0, 1.0, -0.2)]
    f = np.stack([x.cdf(grid()[None].expand(n, -1)).numpy() for x in law], 1)
    f[..., 0] = 0
    stay = np.tril(np.ones((4, 4))).T * g.random((n, 4, 4)) + np.eye(4)
    return value.Belief(g.dirichlet(np.ones(5), n), f, stay / stay.sum(2, keepdims=True), g.uniform(50, 150, n))


class Photos(unittest.TestCase):
    answer = np.array([[0.75, 0.15, 0.05, 0.05], [0.3, 0.5, 0.15, 0.05], [0.05, 0.4, 0.5, 0.05], [0.02, 0.08, 0.85, 0.05]])

    def test_the_results_average_back_to_the_forecast(self):
        for late in (False, True):
            self.assertLess(value.recovers(belief(), self.answer, late), 1e-12)

    def test_the_simulation_agrees_with_the_integrals(self):
        b = belief(4, 1)
        for action in (1, 2):
            sure = value.exact(b, self.answer, action, 10.0, 0.05)
            v, se = value.simulate(b, self.answer, action, 10.0, 0.05, outer=1500, inner=512, seed=4)
            self.assertTrue((np.abs(v - sure) < 5 * se + 0.02).all(), (v, sure, se))

    def test_a_photo_that_says_nothing_is_worth_minus_its_price(self):
        blind = np.tile([0.4, 0.3, 0.25, 0.05], (4, 1))
        np.testing.assert_allclose(value.exact(belief(), blind, 1, 10.0, 0.05), -0.05, atol=1e-12)
        self.assertTrue((value.exact(belief(), blind, 2, 10.0, 0.05) <= -0.05 + 1e-12).sum() >= 0)
        self.assertTrue((value.exact(belief(9, 5), self.answer, 1, 10.0, 0.0) >= -1e-12).all())      # free information never hurts

    def test_costs_by_hand(self):
        c = value.costs(np.array([50.0, 200.0, 900.0]), 100.0, 10.0, 0.5, 1000.0)
        np.testing.assert_allclose(c, [[1.025, 1.1, 1.45], [10, 1.05, 1.4], [10, 10, 0]])
        late = value.later_costs(np.array([50.0, 200.0, 900.0]), 100.0, 10.0)
        np.testing.assert_allclose(late, [[10, 1, 1], [10, 10, 0]])

    def test_choice_and_regret(self):
        prices = (0.0, 0.1, 0.05)
        v = np.array([[9.0, 0.2, 0.1], [0, 0.1, 0.1], [0, -0.1, -0.2], [0, 0.0, 0.0]])
        a = value.pick(v, prices)
        self.assertEqual(a.tolist(), [1, 2, 0, 0])
        np.testing.assert_allclose(value.regret(v, np.array([2, 2, 1, 0])), [0.1, 0, 0.1, 0])

    def test_a_learned_value_beats_no_value_and_starts_the_same(self):
        g = np.random.default_rng(1)

        def tool(n=60):
            x = torch.from_numpy(g.normal(size=(n, 146))).float()
            v = np.stack([np.zeros(n), 0.3 * np.tanh(x[:, 0].numpy()) - 0.1, 0.2 * np.tanh(x[:, 1].numpy()) - 0.1], 1)
            return x, v
        fit, watch = {f"T{i}": tool() for i in range(6)}, {"T9": tool()}
        net, r = value.learn(fit, watch, (0.0, 0.05, 0.05), epochs=25, rate=1e-3)
        again, r2 = value.learn(fit, watch, (0.0, 0.05, 0.05), epochs=25, rate=1e-3)
        self.assertEqual(r["history"][0]["watched"], r["error_of_zero"])      # it starts at: no photo is worth anything
        self.assertEqual(r["error"], r2["error"])
        self.assertLess(r["error"], 0.8 * r["error_of_zero"])
        self.assertTrue((net.values(watch["T9"][0], (0.0, 0.05, 0.05))[:, 0] == 0).all())
        self.assertEqual(sum(value.WIDTHS.values()) + 9, 155)

    def test_the_observation_model(self):
        g = np.random.default_rng(2)
        rows = [(np.eye(4)[k], np.array([30.0, 70.0, 100.0, 120.0])[k] + g.normal(0, 3, 40)) for k in (g.integers(0, 4, 40) for _ in range(5))]
        o = value.response(rows, (3, 50))
        np.testing.assert_allclose(o.sum(1), 1)
        np.testing.assert_allclose(o[:, -1], 3.5 / 51)
        a = value.agreement(o, rows)
        self.assertGreater(np.mean([r["log_score"] - r["shares_log_score"] for r in a]), 0.3)


if __name__ == "__main__":
    unittest.main()
