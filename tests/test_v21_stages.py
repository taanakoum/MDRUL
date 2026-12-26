"""The training machinery (handbook 10, 15.1): who may be trained, exact restoration, items and their twins."""
import copy
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from torch import nn

from tests.test_v21_training import labels_of
from v21.data import synthetic
from v21.data.events import Spec
from v21.training import loop
from v21.training.replays import Made, Replays, collate, monitor_views


class Loop(unittest.TestCase):
    def net(self):
        torch.manual_seed(0)
        return nn.ModuleDict(dict(a=nn.Linear(3, 3), norm=nn.LayerNorm(3), b=nn.Sequential(nn.Linear(3, 1), nn.Dropout(0.5))))

    def test_only_named_parameters_move(self):
        m = self.net()
        before = copy.deepcopy(m.state_dict())
        x = torch.randn(20, 3)
        allowed = {n: 1e-2 for n, _ in m["b"].named_parameters(prefix="b")}
        r = loop.run("t", m, allowed, lambda u, n: ((m["b"](m["norm"](m["a"](x))) - 1).square().mean(), {}), 2, 3, log=lambda *_: None,
                     monitor=lambda: float((m["b"](m["norm"](m["a"](x))) - 1).square().mean()))
        for k, v in m.state_dict().items():
            self.assertEqual(torch.equal(v, before[k]), not k.startswith("b."), k)
        self.assertEqual((r["updates"], r["trained"]), (6, 4))
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        with self.assertRaises(KeyError):
            loop.freeze(m, {"nothing": 1.0}).__enter__()

    def test_dropout_rests_in_frozen_parts(self):
        m = self.net()
        with loop.freeze(m, {"a.weight": 1e-3, "a.bias": 1e-3}):
            self.assertFalse(m["b"][1].training)
        with loop.freeze(m, {"b.0.weight": 1e-3, "b.0.bias": 1e-3}):
            self.assertTrue(m["b"].training and m["b"][0].training and not m["a"].training)

    def test_best_epoch_comes_back_exactly(self):
        m, scores, states = self.net(), iter([3.0, 1.0, 2.0, 2.5]), []

        def monitor():
            states.append(copy.deepcopy(m.state_dict()))
            return next(scores)
        r = loop.run("t", m, {n: 1e-2 for n, _ in m.named_parameters()}, lambda u, n: (m["a"](torch.ones(2, 3)).square().sum(), {}), 1, 4, monitor,
                     patience=10, log=lambda *_: None)
        self.assertEqual((r["best_epoch"], r["monitor"], r["epochs_run"]), (2, 1.0, 4))
        self.assertTrue(all(torch.equal(v, states[1][k]) for k, v in m.state_dict().items()))

    def test_a_stage_that_never_helps_is_undone(self):
        m = self.net()
        before = copy.deepcopy(m.state_dict())
        scores = iter([1.0, 2.0, 3.0])
        r = loop.run("t", m, {n: 1e-2 for n, _ in m.named_parameters()}, lambda u, n: (m["a"](torch.ones(2, 3)).square().sum(), {}), 1, 2,
                     lambda: next(scores), start=True, log=lambda *_: None)
        self.assertEqual(r["best_epoch"], 0)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in m.state_dict().items()))

    def test_schedule_and_decay(self):
        p, q = nn.Parameter(torch.ones(2, 2)), nn.Parameter(torch.ones(2, 2))
        opt, s = loop.optimizer([("x.weight", p, 1.0), ("norm.weight", q, 1.0)], 100)
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [0.01, 0.0])
        rates = []
        for _ in range(100):
            rates.append(opt.param_groups[0]["lr"])
            opt.step(), s.step()
        self.assertEqual([round(r, 6) for r in rates[:6]], [0.2, 0.4, 0.6, 0.8, 1.0, 1.0])
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.01, places=6)
        with self.assertRaises(ValueError):
            loop.optimizer([("a", p, 1.0), ("b", p, 1.0)], 10)
        self.assertEqual([loop.round_up(x) for x in (2.5, 3.5, 2.4)], [3, 4, 2])


class Items(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = synthetic.workshop(6, seed=4, rate=4.0, extra=3)
        fit = ["T101", "T102", "T103", "T105"]
        cls.r = Replays(Made(cls.w), fit, labels_of(cls.w, [*fit, "T104"]), pool=4)

    def test_training_items_stop_before_the_endpoint(self):
        i, whole = self.r.item("T101"), self.r.item("T101", whole=True)
        self.assertLess(i.stream["time"][-1], self.w.life["T101"])
        self.assertGreater(whole.stream["time"][-1], self.w.life["T101"])
        self.assertGreater(i.end["gap"], 0)
        self.assertIsNone(self.r.item("T106").target)  # no label of a tool outside the role

    def test_too_few_tools_is_said_plainly(self):
        w, fit = self.w, ["T101", "T102", "T103"]
        r = Replays(Made(w), fit, labels_of(w, fit), pool=1)
        r.item("T106")  # a tool outside the fit set is still served
        with self.assertRaisesRegex(ValueError, "need three"):
            r.item("T101")

    def test_wear_reaches_its_events(self):
        t = self.r.item("T101").target
        q = self.r.item("T101").stream["query"]
        self.assertTrue(np.isfinite(t["wear"][q]).all())
        self.assertTrue(np.isfinite(t["wear"][self.r.item("T101").stream["fresh"][:, 1]]).all())

    def test_twins_and_severity(self):
        seen = set()
        for k in range(12):
            i = self.r.altered("T102", k)
            seen.add(i.spec.family)
            first = self.r.item("T102")
            names = first.stream["events"]
            for a, t in enumerate(i.twin):
                self.assertEqual(i.stream["events"][a] if t >= 0 else None, names[t] if t >= 0 else None)
            hit = np.nan_to_num(i.damage) > 0
            self.assertEqual(bool(hit.any()), i.spec.family in ("degraded", "contradiction"))
            self.assertFalse((hit & ~i.stream["fresh"]).any())
        self.assertGreater(len(seen), 3)
        self.assertIs(self.r.altered("T102", 1), self.r.altered("T102", 1))

    def test_collate_weights(self):
        x = collate([self.r.item("T101"), self.r.altered("T101", 0), self.r.item("T103")])
        self.assertEqual(x["weight"].tolist(), [0.5, 0.5, 1.0])
        self.assertEqual(x["unit"].tolist(), [0, 0, 1])
        self.assertEqual(x["natural"].tolist(), [True, False, True])
        on = x["match"][1, :, 1] >= 0
        self.assertTrue((x["match"][1, on, 0] == 0).all())
        self.assertTrue((x["match"][2, x["b"]["valid"][2], 0] == 2).all())
        self.assertEqual(x["y"]["exact"].shape, x["b"]["time"].shape)

    def test_monitor_views_are_distinct_and_run(self):
        views = monitor_views()
        self.assertEqual(len(set(views)), 9)
        x = collate([self.r.item("T104", v) for v in views])
        self.assertTrue(torch.isfinite(x["base"]["log_a"]).all())
        self.assertEqual(Spec(), views[0])


if __name__ == "__main__":
    unittest.main()
