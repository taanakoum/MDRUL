"""Stored forecasts and their scores (handbook 12, 15.1): against the existing scorer, by hand, and by direct integration."""
import math
import tempfile
import unittest
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch
from scipy import integrate, stats

from evaluation import metrics
from v21.evaluation import records, scores
from v21.models.lifetime import Lifetime
from v21.training import crossfit


def example(n=12, seed=0, eta=False):
    rng = np.random.default_rng(seed)
    t = lambda x: torch.from_numpy(x)  # noqa: E731
    w = rng.dirichlet(np.ones(3), n)
    life = Lifetime(t(np.log(w)), t(rng.normal(2, 0.5, (n, 3))), t(rng.uniform(0.2, 0.6, (n, 3))), t(np.c_[rng.normal(0, 1, (n, 3)), np.zeros(n)]) if eta else None)
    s = dict(query=np.ones(n, bool), time=100.0 * np.arange(1, n + 1), events=[f"T1R{i}B1/end" for i in range(n)])
    y = {e: float(v) for e, v in zip(s["events"], rng.uniform(20, 2000, n))}
    y[s["events"][3]] = None
    return s, life, y


class Records(unittest.TestCase):
    def test_file_returns_the_same_forecast_and_no_outcome(self):
        s, life, _ = example(eta=True)
        r = records.record(s, life, gamma=torch.rand(1, 12, 4))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npz"
            records.write(p, dict(role="inner0"), {("T1", "natural"): r})
            head, rows = records.read(p)
            back = records.lifetime(rows["T1", "natural"])
            torch.testing.assert_close(back.mean(), life.mean(), rtol=0, atol=0)
            self.assertEqual((head["role"], rows["T1", "natural"]["gamma"].shape), ("inner0", (12, 4)))
            with self.assertRaises(FileExistsError):
                records.write(p, {}, {("T1", "natural"): r})
            with self.assertRaises(ValueError):
                records.write(Path(d) / "b.npz", {}, {("T1", "natural"): {**r, "exact": r["tau_s"]}})

    def test_registered_suites(self):
        self.assertEqual([len(records.views(n)) for n in ("natural", "monitor", "small", "large", "severity")], [1, 9, 16, 88, 10])


class Scores(unittest.TestCase):
    def test_agrees_with_the_existing_scorer(self):
        s, life, y = example()
        r = records.record(s, life)
        low, mid, high = life.quantile([0.05, 0.5, 0.95]).unbind(-1)
        p = dict(events=s["events"], tau_s=s["time"].tolist(), gamma=life.log_weight.exp().tolist(), mu=life.mu.tolist(), sd=life.sd.tolist(), mean=life.mean().tolist(),
                 median=mid.tolist(), lo=low.tolist(), hi=high.tolist(), risk300=(1 - life.sf(torch.full((12, 1), 300.0, dtype=torch.float64))[:, 0]).tolist())
        keep, truth = metrics.pick(p, y)
        got, m = scores.tool(r, y), metrics.mixture(keep)
        e = np.array(keep["mean"]) - truth
        self.assertAlmostEqual(got["mae_s"], abs(e).mean(), places=9)
        self.assertAlmostEqual(got["crps_s"], metrics.crps(keep, truth).mean(), delta=1e-3)
        self.assertAlmostEqual(got["brier300"], np.mean((m.cdf(300.0) - (truth <= 300)) ** 2), places=12)
        lo, hi = m.quantile(0.05), m.quantile(0.95)
        self.assertAlmostEqual(got["coverage90"], np.mean((truth >= lo) & (truth <= hi)), places=12)
        self.assertAlmostEqual(got["width90_s"], np.mean(hi - lo), delta=1e-3)
        self.assertEqual(got["n"], 11)

    def test_interval_score_by_hand(self):
        np.testing.assert_allclose(scores.interval_score(np.array([10.0] * 3), np.array([30.0] * 3), np.array([20.0, 5.0, 33.0])), [20, 20 + 20 * 5, 20 + 20 * 3])

    def test_filter_gain_never_sees_the_tool_it_is_for(self):
        def run(u, seed):
            s, life, y = example(seed=seed)
            s["events"] = [e.replace("T1", u) for e in s["events"]]
            return {(u, "natural"): records.record(s, life)}, {e.replace("T1", u): v for e, v in y.items()}
        rows, truth = zip(*(run(u, i) for i, u in enumerate(("T1", "T2", "T3"))))
        y = {k: v for t in truth for k, v in t.items()}
        gains = scores.held_out_gains(rows, y)
        other = {k: (v if not k.startswith("T2") or v is None else 5 * v) for k, v in y.items()}
        self.assertEqual(scores.held_out_gains(rows, other)[1, "T2"], gains[1, "T2"])
        self.assertEqual(set(gains), {(0, "T1"), (1, "T2"), (2, "T3")})

    def test_age_only_distribution(self):
        mu, sd, tau = 3.5, 0.25, np.array([0.0, 1500.0, 3300.0])
        t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
        d = records.Remaining(t([mu] * 3), t([sd] * 3), t(tau))
        whole, y = stats.lognorm(sd, scale=100 * math.exp(mu)), t([900.0, 1200.0, 700.0])
        for k, a in enumerate(tau):
            sf = lambda r: whole.sf(a + r) / whole.sf(a)  # noqa: E731,B023
            self.assertAlmostEqual(float(d.mean()[k]), integrate.quad(sf, 0, 60000, limit=400, points=[1000, 5000])[0], delta=1e-3)
            self.assertAlmostEqual(sf(float(d.quantile([0.3])[k, 0])), 0.7, places=9)
            self.assertAlmostEqual(float(d.log_pdf(y)[k]), math.log(whole.pdf(a + float(y[k])) / whole.sf(a)), places=9)
            want = integrate.quad(lambda r: (1 - sf(r)) ** 2, 0, float(y[k]))[0] + integrate.quad(lambda r: sf(r) ** 2, float(y[k]), 60000, limit=400, points=[2000, 8000])[0]  # noqa: B023
            self.assertAlmostEqual(float(d.crps(y)[k]), want, delta=1e-3)


class Residuals(unittest.TestCase):
    """The physical forecast with errors in seconds (V21-D13)."""

    def test_matched_moments(self):
        for point, bias, sd in ((3000.0, 50.0, 500.0), (200.0, -40.0, 600.0), (-900.0, 0.0, 400.0)):
            a, m, s = (float(x[0]) for x in crossfit.matched(np.array([point]), bias, sd))
            d = stats.truncnorm(-(point + bias) / sd, np.inf, loc=point + bias, scale=sd)
            self.assertAlmostEqual(a / d.mean(), 1, places=6)
            self.assertAlmostEqual(100 * math.exp(math.log(a / 100) + m + s * s / 2) / d.mean(), 1, places=6)
            self.assertAlmostEqual(s, max(0.05, math.sqrt(math.log1p(d.var() / d.mean() ** 2))), places=6)

    def test_far_below_zero_stays_finite_and_ordered(self):
        a, m, s = crossfit.matched(np.linspace(-20000, 3000, 400), 0.0, 400.0)
        self.assertTrue(np.isfinite(np.r_[a, m, s]).all() and (np.diff(a) > -1e-9).all())
        self.assertLess(abs(np.diff(np.log(a))).max(), 0.6)

    def test_fit_recovers_a_positive_normal(self):
        rng, rows = np.random.default_rng(0), {}
        for u in "abcdefgh":
            point = rng.uniform(-300, 3000, 800)
            y = stats.truncnorm(-(point + 80) / 400, np.inf, loc=point + 80, scale=400).rvs(random_state=rng)
            rows[u] = np.full(800, crossfit.EXACT), point, y, y
        b, s = crossfit.positive(rows)
        self.assertAlmostEqual(b, 80, delta=20)
        self.assertAlmostEqual(s, 400, delta=15)
        cut = {u: (np.where(y > 1500, crossfit.CENSORED, k), a, np.minimum(y, 1500), np.where(y > 1500, np.inf, y)) for u, (k, a, y, _) in rows.items()}
        b, s = crossfit.positive(cut)
        self.assertAlmostEqual(b, 80, delta=25)
        self.assertAlmostEqual(s, 400, delta=20)


if __name__ == "__main__":
    unittest.main()
