"""The generic controls of experiment V21-K1: distributions, causality, trees, and a whole job on synthetic tools."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.integrate import quad

from objectives.survival import CENSORED, EXACT, INTERVAL
from tests.test_v21_pretrain import FIT, MONITOR, role
from tests.test_v21_training import labels_of
from v21.controls import inputs, networks, runs, trees
from v21.data import synthetic
from v21.evaluation import records
from v21.evaluation.piecewise import Piecewise
from v21.training import loop, roles
from v21.training.replays import Made, Replays, collate


class Bands(unittest.TestCase):
    def test_against_numerical_integration(self):
        torch.manual_seed(0)
        p = Piecewise(torch.randn(3, 13).double() * 0.7 - 2.5, networks.BANDS)
        for i in range(3):
            one = p[i: i + 1]
            s = lambda r, one=one: float(one.sf(torch.tensor([[float(r)]], dtype=torch.float64))[0, 0])  # noqa: E731
            cuts = [0, *networks.BANDS, 3e4, 3e5]
            area = lambda f, a=0.0: sum(quad(f, max(a, l), u, limit=200)[0] for l, u in zip(cuts, cuts[1:]) if u > a)  # noqa: E731
            self.assertAlmostEqual(float(one.mean()), area(s), delta=1e-5 * area(s))
            for y in (70.0, 640.0, 5000.0):
                t = torch.tensor([y], dtype=torch.float64)
                pieces = [q for q in cuts if q < y] + [y]
                left = sum(quad(lambda r: (1 - s(r)) ** 2, l, u, limit=200)[0] for l, u in zip(pieces, pieces[1:]))
                self.assertAlmostEqual(float(one.crps(t)), left + area(lambda r: s(r) ** 2, y), delta=1e-4 * y)
                self.assertAlmostEqual(float(one.log_pdf(t).exp()), (s(y - 1e-3) - s(y + 1e-3)) / 2e-3, delta=1e-8)
            q = torch.tensor([0.05, 0.5, 0.95, 0.9999], dtype=torch.float64)
            torch.testing.assert_close(1 - one.sf(one.quantile(q)), q[None], atol=1e-12, rtol=0)

    def test_censored_and_interval_outcomes(self):
        p = Piecewise(torch.full((3, 13), np.log(0.5), dtype=torch.float64), networks.BANDS)  # 0.5 per 100 s: an exponential life of 200 s
        kind = torch.tensor([EXACT, CENSORED, INTERVAL])
        got = p.nll(kind, torch.tensor([100.0, np.nan, np.nan]).double(), torch.tensor([np.nan, 300.0, 100.0]).double(), torch.tensor([np.nan, np.inf, 500.0]).double())
        want = torch.tensor([0.5 - np.log(0.005), 1.5, -np.log(np.exp(-0.5) - np.exp(-2.5))]).double()
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0)
        torch.testing.assert_close(p.mean(), torch.full((3,), 200.0).double(), atol=1e-9, rtol=0)


class Networks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.role = role()
        cls.items = [cls.role.item(FIT[0]), cls.role.altered(FIT[1], 0)]

    def test_nothing_later_and_no_padding_reaches_a_forecast(self):
        for body in networks.BODIES:
            for kind in ("numbers", "tokens"):
                x = runs.batch(self.items, kind)
                torch.manual_seed(1)
                net = networks.Control(body, kind, inputs.Scale([runs.prepared(self.role.item(u), kind).numpy() for u in FIT])).eval()
                torch.nn.init.normal_(net.out.weight, std=0.1)
                with torch.no_grad():
                    a = net(x["x"], x["b"]["valid"], x["base"]).mu
                    n = len(runs.prepared(self.items[0], kind))
                    later = x["x"].clone()
                    later[0, 9:] = 5.0
                    b = net(later, x["b"]["valid"], x["base"]).mu
                    alone = net(x["x"][:1, :n], x["b"]["valid"][:1, :n], x["base"]).mu
                torch.testing.assert_close(a[0, :9], b[0, :9], atol=1e-6, rtol=0)
                self.assertGreater(float((a[0, 9:n] - b[0, 9:n]).abs().max()), 1e-3)
                torch.testing.assert_close(a[0, :n], alone[0], atol=1e-5, rtol=0)

    def test_inputs_hold_what_was_delivered(self):
        s = self.items[0].stream
        x = inputs.rows(s, "numbers")
        self.assertEqual(x.shape[1], 44)
        i = [j for j in range(len(s["time"])) if s["fresh"][j, 0]][3]
        np.testing.assert_allclose(x[i, 8:32], s["absolute"][i].ravel(), rtol=1e-6)
        after = next(j for j in range(i + 1, len(s["time"])) if not s["fresh"][j, 0])
        np.testing.assert_array_equal(x[after, 8:], x[after - 1, 8:])
        self.assertEqual(x[after, 4], 0)  # not fresh
        self.assertEqual(inputs.rows(s, "tokens").shape[1], 1672)

    def test_refinement_starts_at_the_ridge(self):
        x = runs.batch(self.items, "numbers")
        t = runs.Trainer(self.role, MONITOR, 0, body="feedforward", kind="numbers", head="refine")
        with torch.no_grad():
            life, on = t.life(x), x["b"]["valid"]
        torch.testing.assert_close(life.mean()[on], torch.exp(x["base"]["log_a"] + x["base"]["m"] + x["base"]["s"] ** 2 / 2)[on], atol=1e-6, rtol=1e-9)
        self.assertEqual(life.eta.shape[-1], 13)


class Trees(unittest.TestCase):
    def test_logrank_by_hand(self):
        # times 1 2 3 4, all events, left group holds 1 and 2: observed 2, expected 1/2 + 1/3 = 5/6, variance 1/4 + 2/9
        got = trees.logrank(np.array([3.0, 1.0, 4.0, 2.0]), np.ones(4, bool), np.array([[0], [1], [0], [1]], bool))
        self.assertAlmostEqual(float(got[0]), (2 - 5 / 6) ** 2 / (1 / 4 + 2 / 9), places=12)
        tied = trees.logrank(np.array([1.0, 1.0, 2.0]), np.array([True, True, False]), np.array([[1], [0], [0]], bool))
        self.assertAlmostEqual(float(tied[0]), (1 - 2 / 3) ** 2 / (4 / 9), places=12)

    def test_forest_finds_a_dependence_and_keeps_its_leaves_wide(self):
        rng = np.random.default_rng(0)
        x, unit = rng.normal(size=(420, 6)), np.repeat(np.arange(7), 60)
        life = 100 * np.exp(1.0 + 1.2 * (x[:, 2] > 0) + 0.2 * rng.normal(size=420))
        with mock.patch.object(trees, "TREES", 40):
            f = trees.Forest(x, life, unit, np.ones(420))
        for rows, _, tree in f.trees[:10]:
            for _, leaf in trees.leaves(tree, x[rows]):
                self.assertTrue(len(leaf) >= 10 and len(np.unique(unit[rows[leaf]])) >= 2)
        q = np.zeros((2, 6))
        q[:, 2] = -1, 1
        w = f.weights(q)
        np.testing.assert_allclose(w.sum(1), 1)
        median = f(q).quantile([0.5])[:, 0].numpy()
        self.assertLess(median[0], 420)
        self.assertGreater(median[1], 600)
        self.assertTrue(np.isfinite(f(q).log_pdf(torch.tensor([300.0, 900.0]).double()).numpy()).all())


class Job(unittest.TestCase):
    def test_every_control_once(self):
        w = synthetic.workshop(6, seed=4, rate=6.0, extra=2)
        small = lambda fold, k, count=4, seed=0: (Replays(Made(w), FIT, labels_of(w, [*FIT, *MONITOR]), pool=6), tuple(MONITOR), ("T106",))  # noqa: E731
        real = loop.run
        with tempfile.TemporaryDirectory() as d, mock.patch.object(roles, "inner", small), mock.patch.object(runs, "CEILING", 1), mock.patch.object(trees, "TREES", 10), \
                mock.patch.object(runs.runs, "views", lambda: records.views("natural")), mock.patch.object(runs.loop, "run", real):
            runs.job(0, 0, root=d, log=lambda *_: None)
            for name in runs.ARMS:
                path = Path(d) / name.replace("/", "-") / "seed0" / "outer0-inner0.npz"
                head, rows = records.read(path)
                r = rows["T106", "natural"]
                life = records.lifetime(r)
                self.assertTrue(np.isfinite(life.mean().numpy()).all() and np.isfinite(life.quantile([0.05, 0.95]).numpy()).all(), name)
                self.assertFalse(set(r) & set(records.FORBIDDEN))
                self.assertEqual(head["arm"], name)
                json.loads(path.with_suffix(".json").read_text())


if __name__ == "__main__":
    unittest.main()
