"""What each part has learned, what the forecast loses without it, and substitutes in which nothing bends."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch
from torch import nn

from tests.test_v3_adaptation import course as small
from v3.evaluation import contribution as co
from v3.models.linear import Cell
from v3.training import arms, tasks
from v3.training.keys import same
from v21.evaluation import records as files


class Parts(unittest.TestCase):
    def test_every_weight_belongs_to_one_part(self):
        c = small(susceptibility="flow", shown=8)
        parts = {co.part_of(n) for n, _ in c.net.named_parameters()}
        self.assertEqual(parts - {None}, set(co.PARTS) - {"encoders"})
        self.assertRaises(KeyError, co.part_of, "something.new")

    def test_every_part_has_its_arms_trained_anew(self):
        rows = arms.load()
        for part, names in co.RETRAINED.items():
            for what, name in names.items():
                r = rows[name]
                self.assertEqual(r["parent"], "full", name)
                if what == "frozen":
                    self.assertTrue(all(co.part_of(f + ".x") in (part, "gates") for f in r["how"]["frozen"]), name)
                elif what == "linear" and part != "router":
                    self.assertEqual(set(r["set"].values()), {"linear"}, name)
        self.assertEqual({p for p, a in co.RETRAINED.items() if "removed" not in a}, {"adapters", "trunk"})

    def test_differences_are_read_from_finished_tables(self):
        t = lambda shift: dict(mix={u: dict(criterion=5.0 + i + shift) for i, u in enumerate("abc")})  # noqa: E731
        got = co.retrained(dict(full=t(0), g_none=t(0.5), q_graph=t(0.25)))
        self.assertAlmostEqual(got["graph"]["removed"]["mean"], 0.5)
        self.assertAlmostEqual(got["graph"]["linear"]["mean"], 0.25)
        self.assertIsNone(got["graph"]["frozen"])


class Linear(unittest.TestCase):
    def test_nothing_inside_bends(self):
        """In a linear part the answer to the mean of two inputs is the mean of the answers."""
        plain, line = small(), small(graph="linear", gain="linear", generator="linear", emission="linear", state_routing="linear", utility="linear")
        self.assertEqual(sum(isinstance(m, Cell) for m in line.net.modules()), 2)
        torch.manual_seed(0)
        on = torch.ones(5, 3, dtype=torch.bool)
        cases = dict(graph=lambda n: lambda x: n.graph(x.view(5, 3, 64), on)["add"], adjust=lambda n: n.adjust.net, routing=lambda n: n.routing.net, utility=lambda n: n.utility,
                     memory=lambda n: n.memory.gain, emission=lambda n: n.emission.couplings.nets[0], cell=lambda n: lambda x: n.memory.slow(x[:, :92], x[:, 92:]))
        width = dict(graph=192, adjust=118, routing=128, utility=224, memory=124, emission=132, cell=188)
        for name, part in cases.items():
            a, b = torch.randn(5, width[name]), torch.randn(5, width[name])
            for c, straight in ((plain, False), (line, True)):
                with torch.no_grad():
                    for m in c.net.modules():                                # networks whose last layer starts at zero
                        if isinstance(m, nn.Linear) and not m.weight.any():
                            nn.init.xavier_uniform_(m.weight)
                    f = part(c.net.eval())
                    gap = float((f((a + b) / 2) - (f(a) + f(b)) / 2).abs().max())
                with self.subTest(part=name, straight=straight):
                    self.assertLess(gap, 1e-5) if straight else self.assertGreater(gap, 1e-5)

    def test_the_rest_starts_as_in_the_parent(self):
        a, b = (dict(co.started(c).named_parameters()) for c in (small(), small(generator="linear")))
        self.assertEqual({n for n in a if n not in b or not torch.equal(a[n], b[n])}, set())        # activations have no weights: even the start of the part is the same

    def test_a_linear_network_learns(self):
        c = small(graph="linear", gain="linear", generator="linear", emission="linear", state_routing="linear", utility="linear")
        pull, _ = co.pulls(c, 1)
        self.assertGreater(pull["mix"]["graph"], 0)
        self.assertGreater(pull["mix"]["memory"], 0)
        self.assertGreater(pull["sequence"]["emission"], 0)


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = small()
        cls.start = co.started(cls.c)
        cls.tools = ("T106", "T107")

    def test_movement_by_hand(self):
        got = co.movement(self.c.net, self.start)
        self.assertEqual(got["trunk"], dict(weights=sum(p.numel() for p in self.c.net.trunk.parameters()), changed=0.0, moved=0.0))
        a, b = (torch.cat([p.detach().double().flatten() for p in n.routing.parameters()]) for n in (self.c.net, self.start))
        self.assertAlmostEqual(got["routing"]["moved"], float((a - b).norm() / (b.norm() + 1e-8)))
        self.assertGreater(got["routing"]["changed"], 0.9)

    def test_who_pulls_on_what(self):
        before = {n: (p.requires_grad, p.detach().clone()) for n, p in self.c.net.named_parameters()}
        pull, each = co.pulls(self.c, 1)
        self.assertEqual(pull["sequence"]["observation"], 0.0)                 # the likelihood trains nothing before the state model
        self.assertGreater(pull["sequence"]["emission"], 0.0)
        self.assertGreater(pull["mix"]["observation"], 0.0)
        self.assertEqual(len(each), 4)
        self.assertTrue(all(p.requires_grad == before[n][0] and torch.equal(p, before[n][1]) and p.grad is None for n, p in self.c.net.named_parameters()))

    def test_interventions_leave_the_network_as_it_was(self):
        state = copy.deepcopy(self.c.net.state_dict())
        rows, change = co.interventions(self.c, self.tools, self.start, seeds=1)
        self.assertTrue(all(same(v, state[n]) for n, v in self.c.net.state_dict().items()))
        self.assertEqual(change["start-trunk"], dict(mean_life=0.0, distribution=0.0))        # it was never moved
        for v in ("start-memory", "start-experts", "exchanged-force-0"):
            self.assertGreater(change[v]["distribution"], 0, v)
        again = co.forecast(self.c, self.c.item("T106"))
        np.testing.assert_array_equal(again["mean_s"], rows["T106", "own"]["mean_s"])
        with tempfile.TemporaryDirectory() as d:
            files.write(Path(d) / "c.npz", dict(arm="x"), rows)
            back = files.read(Path(d) / "c.npz")[1]
        y = {str(e): 800.0 for u in self.tools for e in rows[u, "own"]["events"]}
        got = co.scores(back, y, {})
        self.assertEqual(got["own"]["worse"], dict(nll=0.0, mae_s=0.0))
        self.assertNotEqual(got["start-experts"]["worse"]["nll"], 0.0)

    def test_only_content_changes_places(self):
        self.assertEqual(co.exchanged(self.c.item("T106"), "force", np.random.default_rng(1))[1], 0)       # one capture per position and third: nothing to exchange
        item = self.c.item("T107")
        for family, m in (("force", 0), ("image", 1), ("report", 2)):
            other, share = co.exchanged(item, family, np.random.default_rng(1))
            a, b = item.stream, other.stream
            for k in set(a) - {"events", "quality"} - {k for c in co.CONTENT for k in c}:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
            heavy = co.CONTENT[m][0]
            name = lambda v: None if v is None else np.concatenate([np.ravel(x) for x in v if x is not None]).tobytes() if isinstance(v, list) else np.asarray(v).tobytes()  # noqa: E731
            came = np.flatnonzero(a["fresh"][:, m])
            self.assertEqual(sorted(name(a[heavy][i]) for i in came), sorted(name(b[heavy][i]) for i in came))       # nothing is lost or doubled
            third = np.searchsorted(np.quantile(a["time"], [1 / 3, 2 / 3]), a["time"])
            where = {name(a[heavy][i]): (third[i], a["block_of"][i, m]) for i in came}
            self.assertTrue(all(where[name(b[heavy][i])] == (third[i], a["block_of"][i, m]) for i in came))
            with self.subTest(family=family):
                self.assertGreater(share, 0)

    def test_directions_and_gates(self):
        got = co.activity(self.c, self.tools[:1])
        self.assertTrue(all(0 <= v["share"] <= 1 for v in got.values()), got)
        self.assertIn("trunk", got)
        from v3.evaluation import records
        from v21.data.events import NATURAL, Spec
        rows = {u: r for (u, _), r in records.forecasts(self.c, self.tools, {"natural": Spec(NATURAL)}).items()}
        g = co.gates(rows)
        self.assertAlmostEqual(sum(g["experts"]["share_of_state"]), 1, places=6)
        apart = np.array(g["experts_apart"])
        np.testing.assert_allclose(apart, apart.T)
        self.assertEqual(np.diag(apart).tolist(), [0.0] * 4)
        self.assertGreater(apart[0, 1], 0)


class Asked(unittest.TestCase):
    def test_the_command_line_of_a_study(self):
        got = tasks.asked("doc", ["full", "b_neural", "--folds", "2", "--seeds", "0", "1", "--only", "3"])
        self.assertEqual(got, [tasks.run_of(a, s, 2, "inner3", 4) for a in ("full", "b_neural") for s in (0, 1)])
        with mock.patch.dict("os.environ", SLURM_ARRAY_TASK_ID="7"):
            got = tasks.asked("doc", ["full", "--element", "--part", "1", "2"])
        self.assertEqual([(r["fold"], r["role"]) for r in got], [(7, "inner1"), (7, "inner3")])


if __name__ == "__main__":
    unittest.main()
