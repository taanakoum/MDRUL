"""Anchors, targets and losses (handbook 5, 7, 8, 9, 10, 15.1): exclusion, hand-worked numbers, masks and gradients."""
import math
import unittest
from types import SimpleNamespace

import data.source  # noqa: F401
import numpy as np
import torch

from data.cohort import Labels
from objectives.survival import CENSORED, EXACT, INTERVAL
from v21.data import streams, synthetic
from v21.models.lifetime import Lifetime
from v21.objectives import supervised as L
from v21.training import crossfit, targets


def labels_of(w, tools=None):
    tools = tools or list(w.events)
    return Labels({u: (EXACT, w.life[u], w.life[u], w.life[u]) for u in tools},
                  {str(e): w.life[u] - t for u in tools for e, t in zip(w.series[u].ids, w.series[u].tau) if t < w.life[u]},
                  {e: x for u in tools for e, x in w.wear[u].items()},
                  {e: float(x >= targets.SHARP_UM) for u in tools for e, x in w.wear[u].items()})


class Anchors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wp05.replay import View
        cls.w = synthetic.workshop(5, seed=2)
        cls.y = labels_of(cls.w)
        cls.fit = ["T101", "T102", "T103", "T104"]
        cls.a = cls.w.assets(cls.fit)
        cls.s = {u: streams.stream(e, View("physical"), cls.a, cls.w.texts) for u, e in cls.w.events.items()}

    def test_own_outcome_never_matters(self):
        """Changing a tool's own life changes the forecasts of the others and not its own."""
        w = synthetic.workshop(5, seed=2)
        w.life["T102"] *= 3
        for noise in ("seconds", "median"):
            a, b = (crossfit.Anchors(self.w.series, y, self.fit, noise=noise) for y in (self.y, labels_of(w)))
            for u in self.fit:
                p, q = a.trace(u, self.s[u]), b.trace(u, self.s[u])
                for k in ("log_a", "log_usage", "m", "s", "log_age", "raw"):
                    self.assertEqual(np.array_equal(p[k], q[k]), u == "T102", (noise, u, k))
                self.assertNotIn(u, a.scope(u))
        self.assertEqual(a.scope("T105"), tuple(self.fit))
        self.assertEqual(a.identity("T102")["sha256"], b.identity("T102")["sha256"])
        self.assertNotEqual(a.identity("T101")["sha256"], b.identity("T101")["sha256"])

    def test_same_ridge_as_the_control(self):
        from wp02.probes import fit_probe
        a, s = crossfit.Anchors(self.w.series, self.y, self.fit), self.s["T105"]
        probe = fit_probe({u: self.w.series[u] for u in self.fit}, {u: a.targets(u) for u in self.fit}, "usage_abs", 0.1)
        q = s["query"]
        np.testing.assert_allclose(a.trace("T105", s)["raw"][q], 100 * probe.predict(self.w.series["T105"]), rtol=1e-12)

    def test_branches(self):
        t, s = crossfit.Anchors(self.w.series, self.y, self.fit).trace("T105", self.s["T105"]), self.s["T105"]
        q = s["query"]
        np.testing.assert_array_equal(t["force"][q], s["fresh"][q, 0])
        gone = q & ~s["fresh"][:, 0]
        np.testing.assert_array_equal(t["log_a"][gone], t["log_usage"][gone])
        np.testing.assert_allclose(np.exp(t["log_a"][q & s["fresh"][:, 0]]), np.maximum(1, t["raw"][q & s["fresh"][:, 0]]))
        self.assertTrue(((t["s"] >= 0.05) & (t["s"] <= 4)).all())

    def test_damaged_force_moves_the_forecast(self):
        s = dict(self.s["T105"], absolute=self.s["T105"]["absolute"] + 1.0)
        for noise in crossfit.NOISE:
            a = crossfit.Anchors(self.w.series, self.y, self.fit, noise=noise)
            self.assertFalse(np.allclose(a.trace("T105", s)["log_a"], a.trace("T105", self.s["T105"])["log_a"]))

    def test_mean_of_the_start_is_the_mean_life_left(self):
        """The two mean-preserving forms put the mean of the lognormal at the point the residuals describe."""
        for noise in ("mean", "seconds"):
            t = crossfit.Anchors(self.w.series, self.y, self.fit, noise=noise).trace("T105", self.s["T105"])
            np.testing.assert_allclose(t["log_a"] + t["m"] + t["s"] ** 2 / 2, t["log_a"], atol=1e-12)

    def test_spread_by_hand(self):
        m, s = crossfit.spread_of({"a": [0.0, 0.2], "b": [0.4]})
        self.assertAlmostEqual(m, 0.25)
        self.assertAlmostEqual(s, math.sqrt(((0.0625 + 0.0025) / 2 + 0.0225) / 2))
        rows = {u: (np.full(len(e), EXACT), np.stack([e, e], 1)) for u, e in {"a": np.array([0.0, 0.2]), "b": np.array([0.4])}.items()}
        np.testing.assert_allclose(crossfit.spread_mixed(rows), (m, s), atol=1e-4)

    def test_transported_forecast(self):
        """Median of the old lognormal given survival over the gap, against direct numerical inversion."""
        from scipy.stats import norm
        x = streams.collate([self.s["T101"]])
        t = crossfit.stack([crossfit.Anchors(self.w.series, self.y, self.fit, noise="seconds").trace("T101", self.s["T101"])], x["time"].shape[1])
        out = crossfit.transported(t, x)
        q = torch.nonzero(x["query"][0])[3:5, 0]
        for i in q.tolist():
            j = int(x["last_query"][0, i])
            gap, mu, s = float(x["time"][0, i] - x["time"][0, j]), float(t["log_a"][0, j] + t["m"][0, j]) - math.log(100), float(t["s"][0, j])
            sf = lambda r: norm.sf((math.log(r / 100) - mu) / s)  # noqa: E731,B023
            median = math.exp(float(out["log_a"][0, i] + out["m"][0, i]))
            self.assertAlmostEqual(sf(gap + median) / sf(gap), 0.5, places=9)


class Targets(unittest.TestCase):
    def test_pairs_and_readings(self):
        from wp05.replay import View
        w = synthetic.workshop(2, seed=1)
        y, s = labels_of(w), streams.stream(w.events["T101"], View("physical"), w.assets(), w.texts)
        t = targets.outcome("T101", s, None, y)
        self.assertEqual((t["kind"] == EXACT).sum(), s["query"].sum())
        i = np.flatnonzero(s["query"])
        np.testing.assert_allclose(t["exact"][i], w.life["T101"] - s["time"][i])
        for k in np.flatnonzero(t["pair"] >= 0):
            j = t["pair"][k]
            self.assertLess(s["time"][j], s["time"][k])
            self.assertEqual(s["block"][j], s["block"][k])
            self.assertEqual(s["fresh"][j, 1], s["fresh"][k, 1])
        self.assertEqual((t["pair"][i] >= 0).sum(), len(i) - 4)
        self.assertEqual(targets.inside(s, y.tails["T101"]), len(s["time"]))
        facts = targets.wear_facts(y, w.events, w.series)
        self.assertGreater(facts["rate"], 0)
        self.assertGreater(facts["step"], 1)


class Losses(unittest.TestCase):
    def test_reduction_gives_each_tool_the_same_say(self):
        v = torch.tensor([[1.0, 1, 1, 1], [5, 9, 0, 0]])
        keep = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]]).bool()
        self.assertEqual(float(L.reduce(v, keep, torch.ones(2))), 3.0)
        self.assertAlmostEqual(float(L.reduce(v, keep, torch.tensor([0.5, 1.0]))), (0.5 + 5) / 1.5, places=5)
        self.assertIsNone(L.reduce(v, keep & False, torch.ones(2)))
        self.assertEqual(float(L.reduce(v, keep & torch.tensor([[True], [False]]), torch.ones(2))), 1.0)

    def test_risk_labels(self):
        y = dict(kind=torch.tensor([EXACT, EXACT, CENSORED, INTERVAL]), exact=torch.tensor([100.0, 450, math.nan, math.nan], dtype=torch.float64),
                 lower=torch.tensor([0.0, 0, 200, 150], dtype=torch.float64), upper=torch.tensor([math.inf, math.inf, math.inf, 500], dtype=torch.float64))
        label, known = L.known_risk(y)
        self.assertEqual(known.tolist(), [[True] * 3, [True] * 3, [True, False, False], [True, False, True]])
        self.assertEqual(label.tolist(), [[True] * 3, [False, False, True], [False] * 3, [False, False, True]])

    def life(self):
        torch.manual_seed(0)
        w = torch.log_softmax(torch.randn(1, 4, 6, dtype=torch.float64), -1)
        return Lifetime(w, 2 + torch.randn(1, 4, 6, dtype=torch.float64), 0.3 + torch.rand(1, 4, 6, dtype=torch.float64),
                        torch.tensor([[[1.0, -0.5, 0.2, 0]]], dtype=torch.float64).expand(1, 4, 4))

    def test_risk_equals_a_plain_cross_entropy(self):
        life, keep = self.life(), torch.tensor([[True, True, False, True]])
        exact = torch.tensor([[50.0, 250, 5, 900]], dtype=torch.float64)
        y = dict(kind=torch.full((1, 4), EXACT), exact=exact, lower=torch.zeros(1, 4), upper=torch.full((1, 4), math.inf))
        want = 0
        for h in (100.0, 300.0, 600.0):
            p = 1 - life.sf(torch.full((1, 4, 1), h, dtype=torch.float64))[0, :, 0]
            t = (exact[0] <= h).double()
            want += -(t * p.log() + (1 - t) * (1 - p).log())[keep[0]].mean() / 3
        self.assertAlmostEqual(float(L.risk(life, y, keep, torch.ones(1))), float(want), places=10)

    def test_masses_and_robust(self):
        life = self.life()
        p = L.bin_masses(life)
        torch.testing.assert_close(p.sum(-1), torch.ones(1, 4, dtype=torch.float64))
        self.assertAlmostEqual(float(L.robust(p, life, torch.ones(1, 4, dtype=torch.bool), torch.ones(1))), 0.0, places=12)
        self.assertIsNone(L.robust(p, life, torch.zeros(1, 4, dtype=torch.bool), torch.ones(1)))

    def test_evidence_and_revision(self):
        r, u = torch.tensor([[[0.9, 0.5, 1.0]]]), torch.tensor([[[0.2, -1.0, 5.0]]])
        new = torch.tensor([[[True, True, False]]])
        self.assertAlmostEqual(float(L.evidence(u, r, new, 0.2)), 0.9 * (1 - math.exp(-1)), places=6)
        self.assertEqual(float(L.evidence(u, r, new & False, 0.2)), 0.0)
        grid, v = L.trapezoid()
        self.assertAlmostEqual(float(v.sum()), 1.0)
        self.assertAlmostEqual(float((v * grid).sum()), (grid[1:] + grid[:-1]).mul(grid[1:] - grid[:-1]).sum().item() / 2 / float(grid[-1] - grid[0]), places=9)
        a, b = self.life(), self.life()
        at, gap, keep = torch.tensor([[-1, 0, 1, 2]]), torch.full((1, 4), 0.0, dtype=torch.float64), torch.ones(1, 4, dtype=torch.bool)
        value, log = L.revision(a, b, torch.zeros(1, 4), at, gap, keep, torch.ones(1))
        self.assertEqual((float(value), log["transport"]), (0.0, None))  # same forecasts, transport off by default (audit 9.7)
        c = Lifetime(a.log_weight, a.mu + 0.5, a.sd, a.eta)
        full, _ = L.revision(c, a, torch.zeros(1, 4), at, gap, keep, torch.ones(1))
        none, _ = L.revision(c, a, torch.ones(1, 4), at, gap, keep, torch.ones(1))
        self.assertGreater(float(full), 0)
        self.assertEqual(float(none), 0.0)  # fully convincing evidence may move the forecast freely

    def test_transport_worked_example(self):
        """Handbook 9.5: S(100) = 0.8 and S(400) = 0.32 give 0.40 for 300 s later, a failure probability of 0.60."""
        from scipy.stats import norm
        z1, z2 = norm.ppf(0.2), norm.ppf(0.68)
        s = math.log(4) / (z2 - z1)
        life = Lifetime(torch.zeros(1, 2, 1, dtype=torch.float64), torch.full((1, 2, 1), -z1 * s, dtype=torch.float64), torch.full((1, 2, 1), s, dtype=torch.float64))
        curve, ok = L.transported_curve(life, torch.tensor([[-1, 0]]), torch.tensor([[0.0, 100.0]], dtype=torch.float64), grid=(300,))
        self.assertEqual(ok.tolist(), [[False, True]])
        self.assertAlmostEqual(1 - float(curve[0, 1, 0]), 0.60, places=6)

    def test_moment_penalty_needs_several_tools(self):
        p, q = torch.rand(3, 5, 3, dtype=torch.float64), torch.rand(3, 5, 3, dtype=torch.float64)
        phi, on = torch.ones(3, 5, 2, dtype=torch.float64), torch.ones(3, 5, dtype=torch.bool)
        self.assertIsNone(L.moments(p, q, phi, on, torch.tensor([0, 0, 0])))
        want = 2 * float((p - q).mean() ** 2)
        self.assertAlmostEqual(float(L.moments(p, q, phi, on, torch.tensor([0, 1, 2]))), want, places=12)

    def test_cross_covariance(self):
        a, b = torch.randn(20, 3), torch.randn(20, 2)
        want = np.cov(a.numpy().T, b.numpy().T)[:3, 3:]
        self.assertAlmostEqual(float(L.cross_covariance(a, b)), float((want**2).sum() / 6), places=6)

    def test_value_targets_are_clipped(self):
        u, d = torch.tensor([[0.0, 0.0]]), torch.tensor([[0.1, 50.0]])
        got = L.value(u, d, torch.ones(1, 2, dtype=torch.bool), 0.1, (-1.0, 1.0), torch.ones(1))
        self.assertAlmostEqual(float(got), (0.5 + 9.5) / 2, places=5)


if __name__ == "__main__":
    unittest.main()
