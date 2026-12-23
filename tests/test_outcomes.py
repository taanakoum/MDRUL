"""Exact, right-censored and interval outcomes against known answers, and against WP06's own objective."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from wp03.core import log_kernel, tail_factor  # noqa: E402
from wp05.replay import Event, Packet  # noqa: E402
from wp06.model import objective  # noqa: E402

from data import censoring, endpoints  # noqa: E402
from models.fusion import Architecture  # noqa: E402
from models.prognostics import Lifetime, Mixture, fit_lifetime, moments  # noqa: E402
from objectives import survival as sv  # noqa: E402
from tests.fixtures import tools as fx  # noqa: E402

T = lambda *x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
INF = math.inf


def setUpModule():
    torch.set_num_threads(1)


class Algebra(unittest.TestCase):
    def loss(self, kind, exact=math.nan, lower=0.0, upper=INF, mu=(0.0,), sigma=(1.0,), w=(1.0,), **kw):
        return float(sv.mixture_loss(T(w).log(), T(mu), T(sigma), torch.tensor([kind]), T(exact), T(lower), T(upper), **kw)[0])

    def test_transition_matrix_time_units(self):
        q = T([-2.0, 2.0], [0.0, 0.0])
        self.assertAlmostEqual(float(log_kernel(q, T(50.0)[0])[0, 0]), -1.0, places=12)
        self.assertAlmostEqual(float(100 * torch.linalg.solve(-q[:1, :1], T([1.0]))[0, 0]), 50.0, places=10)
        self.assertAlmostEqual(float(tail_factor(q, "right_censored", gap_s=T(50.0)[0])[0]), -1.0, places=12)
        self.assertAlmostEqual(float(tail_factor(q, "exact", gap_s=T(50.0)[0])[0]), math.log(math.exp(-1) * 2 / 100), places=12)

    def test_four_unit_rates_take_400_seconds_and_the_kernel_is_a_probability(self):
        q = torch.zeros(5, 5, dtype=torch.float64)
        for i in range(4):
            q[i, i], q[i, i + 1] = -1, 1
        t = torch.linalg.solve(-q[:4, :4], torch.ones(4, 1, dtype=torch.float64))
        self.assertAlmostEqual(float(100 * t[0, 0]), 400.0, places=9)
        k = log_kernel(q, T(130.0)[0]).exp()
        self.assertTrue(torch.allclose(k.sum(-1), torch.ones(5, dtype=torch.float64), atol=1e-12))
        self.assertEqual(k[4].tolist(), [0, 0, 0, 0, 1])
        self.assertTrue(torch.allclose(log_kernel(q, T(70.0)[0]).exp() @ log_kernel(q, T(60.0)[0]).exp(), k, atol=1e-12))
        self.assertTrue(torch.equal(log_kernel(q, T(0.0)[0]).exp(), torch.eye(5, dtype=torch.float64)))

    def test_mixture_of_equal_experts_one_hot_weights_and_zero_probability(self):
        one = self.loss(sv.EXACT, 80.0, mu=(0.3,), sigma=(0.7,))
        self.assertAlmostEqual(self.loss(sv.EXACT, 80.0, mu=(0.3,) * 4, sigma=(0.7,) * 4, w=(.1, .2, .3, .4)), one, places=12)
        hot = self.loss(sv.EXACT, 80.0, mu=(9.0, 0.3), sigma=(0.1, 0.7), w=(0.0, 1.0))
        self.assertAlmostEqual(hot, one, places=12)
        mean, within, between = moments(T([.1, .2, .3, .4]), T([0.0] * 4), T([1.5] * 4))
        self.assertAlmostEqual(float(mean), 100 * math.exp(1.125), places=9)  # 308.02 s while the median is 100 s
        self.assertAlmostEqual(float(within), stats.lognorm(1.5, scale=100).var(), delta=1e-4)
        self.assertAlmostEqual(float(between), 0.0, places=8)

    def test_censoring_at_the_median_costs_log_two_and_a_zero_bound_costs_nothing(self):
        self.assertAlmostEqual(self.loss(sv.CENSORED, lower=100.0), math.log(2), places=12)
        self.assertEqual(self.loss(sv.CENSORED, lower=0.0), 0.0)
        self.assertEqual(self.loss(sv.INTERVAL, lower=0.0, upper=INF), 0.0)

    def test_interval_from_either_tail_in_narrow_far_and_open_cases(self):
        d = stats.lognorm(0.6, scale=100 * math.exp(0.4))
        for lo, hi in ((50, 90), (150, 400), (0, 70), (120, INF), (149.18, 149.19), (20, 5000)):
            got = self.loss(sv.INTERVAL, lower=float(lo), upper=float(hi), mu=(0.4,), sigma=(0.6,))
            self.assertAlmostEqual(got, -math.log(d.cdf(hi) - d.cdf(lo)), places=7, msg=(lo, hi))
        far = self.loss(sv.INTERVAL, lower=1e6, upper=2e6, mu=(0.0,), sigma=(0.3,))
        z = lambda t: math.log(t / 100) / 0.3  # noqa: E731
        want = -(stats.norm.logsf(z(1e6)) + math.log1p(-math.exp(stats.norm.logsf(z(2e6)) - stats.norm.logsf(z(1e6)))))
        self.assertAlmostEqual(far / want, 1.0, places=10)
        for w in (1e-3, 1e-6, 1e-9, 1e-12):  # a vanishing interval is density times width, on both sides of the switch
            got = self.loss(sv.INTERVAL, lower=200.0, upper=200.0 * (1 + w), mu=(0.4,), sigma=(0.6,))
            width = 200.0 * (1 + w) - 200.0
            mid = 200.0 * (1 + w / 2)
            self.assertAlmostEqual(got, -math.log(d.pdf(mid) * width), delta=1e-8 if w < 1e-3 else 1e-5, msg=w)
        for bad in ((50.0, 50.0), (60.0, 50.0), (-1.0, 50.0)):
            with self.assertRaises(ValueError):
                self.loss(sv.INTERVAL, lower=bad[0], upper=bad[1])

    def test_seconds_density_differs_by_log_100_and_integrates_to_one(self):
        a, b = self.loss(sv.EXACT, 80.0), self.loss(sv.EXACT, 80.0, per_second=True)
        self.assertAlmostEqual(b - a, math.log(100), places=12)
        total = quad(lambda x: math.exp(-self.loss(sv.EXACT, x, mu=(0.1, 1.0), sigma=(0.4, 0.8), w=(0.3, 0.7), per_second=True)),
                     0.01, 20000, limit=300, points=[50, 100, 300, 1000])[0]
        self.assertAlmostEqual(total, 1.0, places=5)

    def test_gradients_are_finite_in_every_branch_and_absent_from_the_others(self):
        kind = torch.tensor([sv.NONE, sv.EXACT, sv.CENSORED, sv.INTERVAL, sv.INTERVAL])
        mu, raw = torch.zeros(5, 4, dtype=torch.float64, requires_grad=True), torch.zeros(5, 4, dtype=torch.float64,
                                                                                         requires_grad=True)
        nan = math.nan
        value = sv.mixture_loss(torch.full((5, 4), 0.25, dtype=torch.float64).log(), mu, 0.05 + raw.sigmoid(), kind,
                                T(nan, 50.0, nan, nan, nan), T(nan, nan, 1e5, 100.0, 3e4), T(nan, nan, nan, 100.0001, 6e4))
        value.sum().backward()
        self.assertTrue(value.isfinite().all() and mu.grad.isfinite().all() and raw.grad.isfinite().all())
        self.assertEqual(float(mu.grad[0].abs().sum()), 0.0)
        self.assertTrue((mu.grad[1:].abs().sum(-1) > 0).all())


class AgainstSource(unittest.TestCase):
    def test_exact_only_losses_equal_the_original_objective(self):
        data = fx.tools()
        net, a = fx.model(Architecture(), data)
        views = list(fx.packets(data).values())
        b = fx.batch(views, a)
        out = net(b)
        lives = [1400.0, 1000.0, 1600.0]
        n = b["valid"].shape[1]
        outcome = endpoints.stack([endpoints.join(p, (sv.EXACT, t, t, t)) for p, t in zip(views, lives)], n)
        y = torch.where(b["query"], T(*lives)[:, None] - b["times"], torch.nan)
        gap = T(*[t - p[-1].time for p, t in zip(views, lives)])
        tail = dict(kind=torch.full((3,), sv.EXACT), gap=gap, lower=T(0, 0, 0), upper=T(INF, INF, INF))
        mine = sv.prediction_loss(out["filtered"].log_gamma, out["mu"], out["sd"], out["mean"], outcome, b["query"])
        self.assertAlmostEqual(float(mine), float(objective(out, y, b["query"], gap, "expert")[0]), places=12)
        got = sv.sequence_loss(out["filtered"], out["q"], out["regularizer"], tail)
        want = objective(out, y, b["query"], gap, "hmm")
        self.assertAlmostEqual(float(got[0]), float(want[0]), places=12)
        self.assertAlmostEqual(float(got[1]), float(want[1]), places=12)

    def test_mixed_endpoints_train_end_to_end_and_the_tail_matches_the_original(self):
        data = fx.tools()
        net, a = fx.model(Architecture(), data)
        views = list(fx.packets(data).values())
        b = fx.batch(views, a)
        records = [(sv.EXACT, 1000.0, 1000.0, 1000.0), (sv.INTERVAL, math.nan, 850.0, 1300.0),
                   (sv.CENSORED, math.nan, 1100.0, INF)]
        out = net(b)
        rows = [endpoints.tail(p, r) for p, r in zip(views, records)]
        tail = {k: torch.tensor([r[k] for r in rows]) if k == "kind" else T(*[r[k] for r in rows]) for k in rows[0]}
        outcome = endpoints.stack([endpoints.join(p, r) for p, r in zip(views, records)], b["valid"].shape[1])
        loss = sv.sequence_loss(out["filtered"], out["q"], out["regularizer"], tail)
        f = out["filtered"]
        last = out["q"][torch.arange(3), f.valid.sum(1) - 1]
        ends = [tail_factor(last[0], "exact", gap_s=tail["gap"][0]),
                tail_factor(last[1], "interval", lower_s=tail["lower"][1], upper_s=tail["upper"][1]),
                tail_factor(last[2], "right_censored", gap_s=tail["lower"][2])]
        data_term = -(f.log_likelihood / f.valid.sum(1)).mean() - torch.stack(
            [torch.logsumexp(f.final[i] + e, -1) for i, e in enumerate(ends)]).mean()
        self.assertAlmostEqual(float(loss[1]), float(data_term), places=12)
        total = loss[0] + sv.prediction_loss(f.log_gamma, out["mu"], out["sd"], out["mean"], outcome, b["query"])
        total.backward()
        grads = {n: p.grad for n, p in net.named_parameters() if not n.startswith("evidence")}
        self.assertTrue(all(g is not None and g.isfinite().all() for g in grads.values()))


class Records(unittest.TestCase):
    def test_crossing_is_the_interval_between_inspections(self):
        nan = math.nan
        self.assertEqual(censoring.crossing([10, 20, 30, 40], [50, 90, 115, 130], 110)[::2], (sv.INTERVAL, 20.0))
        self.assertEqual(censoring.crossing([10, 20, 30, 40], [50, nan, 115, 130], 110)[2:], (10.0, 30.0))
        self.assertEqual(censoring.crossing([10, 20], [50, 60], 110)[2:], (20.0, INF))
        self.assertEqual(censoring.crossing([10, 20, 30], [50, 120, 60], 110)[2:], (10.0, 20.0))
        with self.assertRaisesRegex(ValueError, "already above"):
            censoring.crossing([10, 20], [120, 130], 110)

    def test_remaining_life_per_query_and_what_a_censored_record_says_about_a_horizon(self):
        interval, late = (sv.INTERVAL, math.nan, 100.0, 200.0), (sv.CENSORED, math.nan, 100.0, INF)
        self.assertEqual(censoring.remaining(interval, 40.0)[2:], (60.0, 160.0))
        self.assertIsNone(censoring.remaining(interval, 150.0))
        self.assertEqual(censoring.remaining(late, 100.0)[2:], (0.0, INF))
        self.assertIsNone(censoring.remaining((sv.EXACT, 100.0, 100.0, 100.0), 100.0))
        self.assertEqual(censoring.remaining((sv.EXACT, 100.0, 100.0, 100.0), 99.0)[1], 1.0)
        self.assertEqual([censoring.known_at(r, 150.0) for r in (interval, late, (sv.CENSORED, math.nan, 150.0, INF),
                                                                 (sv.EXACT, 150.0, 0, 0))], [None, None, False, True])

    def test_joined_outcomes_skip_inspections_and_ineligible_queries(self):
        p = [Packet(f"e{i}", i + 1, 100.0 * (i + 1), q, "FIT", {}, {}, False) for i, q in enumerate((True, False, True, True))]
        r = endpoints.join(p, (sv.EXACT, 350.0, 350.0, 350.0))
        self.assertEqual(r["kind"].tolist(), [1, 0, 1, 0])
        self.assertEqual(r["exact"][[0, 2]].tolist(), [250.0, 50.0])
        self.assertEqual(endpoints.join(p, (sv.EXACT, 350.0, 350.0, 350.0), {"e0"})["kind"].tolist(), [1, 0, 0, 0])
        self.assertAlmostEqual(endpoints.mean_log_life({"u": r}), (math.log(2.5) + math.log(0.5)) / 2)
        self.assertEqual(len(endpoints.before_end([Event(x.event, x.op, x.time) for x in p], (sv.INTERVAL, 0, 300.0, 400.0))), 3)
        with self.assertRaisesRegex(ValueError, "past its endpoint"):
            endpoints.tail(p, (sv.EXACT, 400.0, 400.0, 400.0))


class LifetimeControl(unittest.TestCase):
    def test_fit_recovers_known_values_with_and_without_censoring(self):
        rng = np.random.default_rng(0)
        life = 100 * np.exp(rng.normal(3.0, 0.3, 4000))
        full = fit_lifetime([(sv.EXACT, t, t, t) for t in life])
        self.assertAlmostEqual(full.mu, 3.0, delta=0.02)
        self.assertAlmostEqual(full.sigma, 0.3, delta=0.02)
        end = 2100.0
        cut = fit_lifetime([(sv.EXACT, t, t, t) if t < end else (sv.CENSORED, math.nan, end, INF) for t in life])
        self.assertAlmostEqual(cut.mu, 3.0, delta=0.03)
        grid = fit_lifetime([(sv.INTERVAL, math.nan, 200 * math.floor(t / 200) or 1.0, 200 * math.floor(t / 200) + 200) for t in life])
        self.assertAlmostEqual(grid.mu, 3.0, delta=0.03)

    def test_conditional_remaining_life_matches_integration_and_inverts(self):
        b = Lifetime(3.0, 0.3, 4000.0)
        d = stats.lognorm(0.3, scale=100 * math.exp(3.0))
        for age in (0.0, 900.0, 3000.0, 9000.0):
            mean = quad(lambda r: float(d.sf(age + r) / d.sf(age)), 0, 40000, limit=400, points=[500, 2000])[0]
            self.assertAlmostEqual(float(b.remaining_mean(age)) / mean, 1.0, places=6, msg=age)
            for p in (0.05, 0.5, 0.95):
                q = b.remaining_quantile(p, age)
                self.assertAlmostEqual(float(b.remaining_cdf(q, age)), p, places=9)
        self.assertEqual(b.supported([100, 5000]).tolist(), [True, False])

    def test_blend_ends_equal_their_parts_and_its_numbers_agree_with_each_other(self):
        w, mu, s = np.array([[.2, .3, .5, 0]]), np.array([[1.0, 1.5, 2.0, 0]]), np.array([[.3, .4, .5, 1.0]])
        b, age = Lifetime(3.0, 0.3, 4000.0), np.array([900.0])
        neural = Mixture(w, mu, s)
        for g in (0.0, 0.35, 1.0):
            m = Mixture(w, mu, s, b, age, g)
            for p in (0.05, 0.1, 0.5, 0.95):
                self.assertAlmostEqual(float(m.cdf(m.quantile(p))[0]), p, places=9)
            density = lambda y: float(np.exp(m.log_density(np.array([y])))[0])  # noqa: B023,E731
            cuts = [200, 500, 1000, 3000]
            self.assertAlmostEqual(quad(density, 1e-3, 60000, limit=500, points=cuts)[0], 1.0, places=6)
            self.assertAlmostEqual(quad(lambda y: y * density(y), 1e-3, 90000, limit=500, points=cuts)[0] / float(m.mean()[0]),
                                   1.0, places=5)
        self.assertAlmostEqual(float(Mixture(w, mu, s, b, age, 1.0).quantile(0.5)[0]), float(neural.quantile(0.5)[0]), places=7)
        self.assertAlmostEqual(float(Mixture(w, mu, s, b, age, 0.0).quantile(0.5)[0]), float(b.remaining_quantile(0.5, 900.0)),
                               places=7)


if __name__ == "__main__":
    unittest.main()
