"""Usefulness learned from one forecaster and judged by another (V21-N4)."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch

from v21.evaluation import exchange
from v21.models.root_attention import family_nets


def teacher(seed, link, tools=5, n=160):
    out = {}
    for i in range(tools):
        rng = np.random.default_rng([i])  # the same queries for every teacher
        x = torch.from_numpy(rng.normal(size=(n, 3, 28)).astype(np.float32))
        own = np.random.default_rng([seed, i])
        gain = 0.3 * link(x[..., 0].double().numpy()) + 0.05 * own.normal(size=(n, 3))
        out[f"T{i}"] = dict(x=x, gain=torch.from_numpy(gain), on=torch.from_numpy(rng.random((n, 3)) < 0.8), stream=torch.arange(n) // 40)
    return out


class Exchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.nets = family_nets(28, 16)
        exchange.EPOCHS, exchange.RATE = 60, 5e-3  # the made-up link must be learnable in seconds

    @classmethod
    def tearDownClass(cls):
        exchange.EPOCHS, exchange.RATE = exchange.usefulness.CEILING, 3e-4

    def test_shared_and_private_usefulness(self):
        same, other = teacher(1, lambda v: v), teacher(2, lambda v: v)
        opposite = teacher(3, lambda v: -v)
        a = exchange.exchange(same, other, self.nets)
        b = exchange.exchange(same, opposite, self.nets)
        for u in same:
            for s in exchange.SOURCES:
                self.assertGreater(a[u][s]["measured"]["rank"], 0.9)
                self.assertGreater(a[u][s]["1->2"]["rank"], 0.6)
                self.assertLess(b[u][s]["1->2"]["rank"], -0.6)
                self.assertGreater(b[u][s]["2->2"]["rank"], 0.6)

    def test_refuses_different_queries(self):
        one, two = teacher(1, lambda v: v), teacher(2, lambda v: v)
        two["T3"]["on"] = ~two["T3"]["on"]
        with self.assertRaises(ValueError):
            exchange.exchange(one, two, self.nets)

    def test_own_tool_teaches_nothing(self):
        one, two = teacher(1, lambda v: v), teacher(2, lambda v: v)
        a = exchange.exchange(one, two, self.nets)["T0"]
        spoiled = dict(one, T0=dict(one["T0"], gain=-one["T0"]["gain"]))
        b = exchange.exchange(spoiled, two, self.nets)["T0"]
        self.assertEqual(a["force"]["1->2"], b["force"]["1->2"])


if __name__ == "__main__":
    unittest.main()
