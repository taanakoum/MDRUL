"""Wear controls with measured support (handbook 7.10, 16.6.3)."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch

from v21.evaluation import progression as pr


def world(tools, seed=0, speed=0.0, slope=0.0, offsets=(-5.0, 1.0, 4.0, 0.0), noise=1.0, n=32):
    rng, out = np.random.default_rng(seed), {}
    for k in range(tools):
        t = np.cumsum(rng.uniform(90, 105, n))
        b = np.arange(n) % 4 + 1
        s, c = t * np.exp(speed * rng.normal()), slope * rng.normal()
        out[f"T{k}"] = t, b, 28 + 2 * rng.normal() + 0.02 * s + 4e-6 * s**2 + c * t / 1000 + np.array(offsets)[b - 1] + noise * rng.normal(size=n)
    return out


class Models(unittest.TestCase):
    def test_wandering_rate_is_a_kalman_filter(self):
        t, b, w = world(1, seed=3)["T0"]
        m = pr.Model("filter")
        th = m.theta
        x, y, h = t / 1000, w / 30, 0.45
        level, slope, wander, noise = [float(v) for v in (2 * th[8:11]).exp()] + [float((2 * th[7]).exp())]
        curve = lambda s, p: float(th[0] + th[1] * s + th[2] * s**2 + (th[3:7] - th[3:7].mean())[p - 1])  # noqa: E731
        mean, cov, at = np.zeros(2), np.diag([level, slope]), 0.0

        def move(mean, cov, d):
            f = np.array([[1, d], [0, 1]])
            return f @ mean, f @ cov @ f.T + wander * np.array([[d**3 / 3, d**2 / 2], [d**2 / 2, d]])
        for s, p, v in zip(x, b, y):
            mean, cov = move(mean, cov, s - at)
            gain, at = cov[:, 0] / (cov[0, 0] + noise), s
            mean, cov = mean + gain * (v - curve(s, p) - mean[0]), cov - np.outer(gain, cov[0])
        mean, cov = move(mean, cov, h)
        got = m.predict((t, b, w), [1000 * (at + h)], [2])
        self.assertAlmostEqual(got[0][0], 30 * (curve(at + h, 2) + mean[0]), places=6)
        self.assertAlmostEqual(got[1][0], 30 * np.sqrt(cov[0, 0] + noise), places=6)

    def test_fit_recovers_offsets_and_speed(self):
        table = world(9, seed=1, speed=0.35)
        m = pr.Model("shared").fit(table)
        o = (m.theta[3:7] - m.theta[3:7].mean()).numpy() * 30
        np.testing.assert_allclose(o, [-5, 1, 4, 0], atol=0.7)
        self.assertAlmostEqual(float(m.theta[11].exp()), 0.35, delta=0.15)
        new = world(10, seed=1, speed=0.35)["T9"]
        t, b, w = new
        err = {k: abs(pr.Model(k).fit(table).predict((t[:8], b[:8], w[:8]), t[8:], b[8:])[0] - w[8:]).mean() for k in ("fixed", "shared")}
        self.assertLess(err["shared"], err["fixed"])

    def test_gradient_reaches_a_minimum(self):
        table = world(5, seed=2, slope=6.0)
        for k in pr.KINDS:
            m = pr.Model(k).fit(table)
            data, th = [m.arrays(r) for r in table.values()], m.theta.clone().requires_grad_(True)
            v = m.loss(th, data)
            g, = torch.autograd.grad(v, th)
            self.assertLess(float(g.abs().max()), 1e-2, k)
            self.assertLess(float(v), float(m.loss(m.theta0, data)), k)

    def test_shared_deviation_carries_to_a_hidden_position(self):
        table = world(9, seed=4, slope=8.0)
        rows = pr.compare({u: table[u] for u in list(table)[:8]}, table["T8"], shares=(0.5,))
        far = lambda name, away: np.mean([abs(r["error"]) for r in rows if r["model"] == name and r["position_hidden"] == away])  # noqa: E731
        self.assertLess(far("slope", True), far("independent", True))
        self.assertLess(far("slope", False), far("last reading", False))
        self.assertLess(far("slope", False), far("slope, positions shuffled", False))
        self.assertEqual(len([r for r in rows if r["model"] == "slope" and not r["position_hidden"]]), 16)

    def test_prediction_uses_no_later_reading(self):
        table = world(4, seed=5)
        a, b = pr.compare({u: table[u] for u in ("T0", "T1", "T2")}, table["T3"], (0.5,)), table["T3"]
        changed = b[0], b[1], np.r_[b[2][:16], b[2][16:] + 50]
        c = pr.compare({u: table[u] for u in ("T0", "T1", "T2")}, changed, (0.5,))
        for x, y in zip(a, c):
            self.assertAlmostEqual(x["error"], y["error"] + 50, places=9)

    def test_power_law(self):
        t = np.arange(1, 20) * 100.0
        law = pr.power_law(t, 25 + 12 * (t / 1000) ** 1.6)
        np.testing.assert_allclose(law, (25, 12, 1.6), atol=1e-6)
        self.assertAlmostEqual(pr.crossing(law), 1000 * (85 / 12) ** (1 / 1.6), places=3)
        self.assertEqual(pr.crossing((120, 1, 1)), 0)
        self.assertEqual(pr.crossing(pr.power_law(t, 50 - t / 1000)), np.inf)
        self.assertIsNone(pr.power_law(t[:3], t[:3]))


if __name__ == "__main__":
    unittest.main()
