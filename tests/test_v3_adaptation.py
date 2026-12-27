"""Adaptation of a finished network: what it may learn from, what it may move, and that nothing else ever reaches it."""
import copy
import unittest
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np
import torch

from data.cohort import Labels
from tests.shelf import Shelf, use
from tests.test_v21_training import labels_of
from tests.test_v3_deployment import shaken
from tests.test_v3_tasks import ONE, How, arms
from v3.evaluation import adaptation as ad
from v3.training import keys
from v3.training.course import Course
from v21.data import synthetic
from v21.training.replays import Made, Replays

NEW = ("T106", "T107")


@lru_cache
def shop():
    return synthetic.workshop(7, seed=8, rate=5.5, extra=2)


def course(spoiled=False, shelf=None, **given):
    """A network that has seen T101 to T104, with T105 for its epochs. spoiled: the outcomes of the new tools are nonsense in the workshop itself."""
    w = shop()
    if spoiled:
        w = copy.deepcopy(w)
        for u in NEW:
            w.life[u], w.wear[u] = 1.0, {e: 1e6 for e in w.wear[u]}
    s, h, _ = arms.build(dict(set=given))
    c = Course(Replays(Made(w), ["T101", "T102", "T103", "T104"], labels_of(w, ["T101", "T102", "T103", "T104", "T105"]), pool=2), ("T105",), s,
               How(**{**h.__dict__, "encoder": "E0" if shelf is None else "E1", "ceilings": ONE, "paths": 8}), 0, log=lambda *_: None, prefix=shelf)
    return shaken(c)


@lru_cache
def shared():
    return course()


def truth(change=None):
    y = labels_of(shop(), NEW)
    return y if change is None else change(y)


def same(a, b):
    return set(a) == set(b) and all(set(a[u]) == set(b[u]) and all(np.array_equal(a[u][k], b[u][k], equal_nan=a[u][k].dtype.kind == "f") for k in a[u]) for u in a)


class Supports(unittest.TestCase):
    def test_a_prefix_ends_before_its_forecasts(self):
        c, reader = shared(), ad.Reader(truth())
        s = ad.prefix(c, reader, "T106", 5)
        i, = s.items
        self.assertEqual(reader.given, dict(wear=5, lives=0))
        self.assertEqual(int(np.isfinite(i.target["wear"][i.stream["query"]]).sum()), 5)
        whole = c.item("T106").stream
        last = max(i.stream["operation"])
        self.assertEqual(s.cutoff, last + 2)
        got = ad.forecasts(c, c.net, s)["T106"]
        first = [e for e, o, q in zip(whole["events"], whole["operation"], whole["query"]) if q and o == s.cutoff + 1][0]
        self.assertEqual(got["events"][0], first)
        self.assertAlmostEqual(s.lost["T106"]["forecasts"], 1 - len(got["events"]) / int(whole["query"].sum()))
        self.assertEqual(i.record[0], ad.CENSORED)                              # its readings lie below the limit; its running on is no proof
        self.assertLess(i.record[2], shop().life["T106"])

    def test_the_historical_prefix(self):
        s = ad.prefix(shared(), ad.Reader(truth()), "T106", operations=4)
        self.assertEqual((s.kind, s.cutoff), ("wp09", 6))

    def test_too_few_readings_are_said_so(self):
        with self.assertRaises(ad.Unsupported):
            ad.prefix(shared(), ad.Reader(truth()), "T106", 20)
        with self.assertRaises(ValueError):
            ad.tools(shared(), ad.Reader(truth()), ("T106",), ("T106",), 5)

    def test_support_tools_tell_their_life_only_where_it_is_allowed(self):
        for lives in (False, True):
            reader = ad.Reader(truth())
            s = ad.tools(shared(), reader, ("T107",), ("T106",), 5, lives)
            self.assertEqual(reader.given, dict(wear=5, lives=int(lives)))
            self.assertEqual(s.items[0].record[0] == 1, lives)
            self.assertEqual(len(s.passes["T107"]), 5)


class Levels(unittest.TestCase):
    def test_each_level_moves_its_own_part_and_leaves_the_source_alone(self):
        c = shared()
        source, support = copy.deepcopy(c.net.state_dict()), ad.prefix(c, ad.Reader(truth()), "T106", 5)
        may = dict(bias=("ref.", "graph.", "memory."), projection=("ref.adapters.", "ref.factors.", "ref.operating.", "graph."), adapters=("ref.adapters.", "ref.factors."),
                   reliability=("ref.adapters.", "ref.factors.", "ref.gates.integrity."), attention=("ref.attention.",))
        for name, parts in may.items():
            with self.subTest(name):
                (net, r), = ad.adapt(c, name, support, (1,)).values()
                changed = {n for n, v in net.state_dict().items() if n not in source or not keys.same(v, source[n])}
                learned = {n for n in changed if ".base." not in n}
                self.assertTrue(learned and all(n.startswith(parts) for n in learned), sorted(learned)[:4])
                self.assertGreater(r["reached"], 0.2 * r["trained"])
                self.assertFalse(any(n.startswith("router.") for n in changed))
                if name == "reliability":
                    self.assertTrue(any(n.startswith("ref.gates.integrity.") for n in learned))
                if name == "bias":
                    self.assertTrue(all(n.endswith("bias") for n in learned))
        self.assertTrue(all(keys.same(v, source[k]) for k, v in c.net.state_dict().items()))

    def test_updates_fit_the_support_and_count_their_labels(self):
        c = shared()
        support = ad.prefix(c, ad.Reader(truth()), "T106", 5)
        got = ad.adapt(c, "adapters", support, (1, 5))
        self.assertEqual(list(got), [1, 5])
        h = got[5][1]["history"]
        self.assertLess(h[-1]["wear"], h[0]["wear"])
        self.assertEqual(got[5][1]["given"], dict(wear=5, lives=0))
        self.assertGreater(h[-1]["moved"], 0)
        again = ad.adapt(c, "adapters", support, (1,))[1][0]                     # a new optimizer from the same source: the same first update
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(again.parameters(), got[1][0].parameters())))

    def test_the_low_rank_start_is_the_source(self):
        c = shared()
        net = copy.deepcopy(c.net)
        rates = ad.trained(net, "attention")
        self.assertEqual(set(rates.values()), {ad.RATE})
        s = ad.prefix(c, ad.Reader(truth()), "T106", 5)
        self.assertTrue(same(ad.forecasts(c, net.eval(), s), ad.forecasts(c, c.net, s)))

    def test_the_speed_follows_the_readings(self):
        """Exact weights: the nine speeds times the likelihood of the readings along the wear path of each."""
        c = shared()
        s = ad.prefix(c, ad.Reader(truth()), "T106", 5)
        (net, r), = ad.adapt(c, "speed", s).values()
        x = c.batch(s.items)
        with torch.no_grad():
            level = c.net(x["b"])["state"]["level"][0].double().numpy()
        y, w = x["y"]["wear"][0].numpy(), np.array(r["before"])
        for i in np.flatnonzero(np.isfinite(y) & s.items[0].stream["query"]):
            w = w * np.exp(-0.5 * ((level[i] - y[i]) / r["wear_sd"]) ** 2)
        np.testing.assert_allclose(r["after"], w / w.sum(), rtol=1e-9)
        self.assertEqual(r["readings"], 5)
        self.assertGreater(np.abs(np.array(r["after"]) - r["before"]).max(), 1e-4)
        self.assertEqual({n for n, v in net.state_dict().items() if not keys.same(v, c.net.state_dict()[n])}, {"ref.grid.log_weight"})
        with self.assertRaises(ad.Unsupported):
            ad.adapt(c, "speed", ad.tools(c, ad.Reader(truth()), ("T107",), ("T106",), 5))

    def test_levels_that_need_other_networks_say_so(self):
        s = ad.prefix(shared(), ad.Reader(truth()), "T106", 5)
        for name in ("foundation", "encoder", "encoder and decoder"):
            with self.assertRaises(ad.Unsupported):
                ad.adapt(shared(), name, s)


class Encoders(unittest.TestCase):
    """L5 and the arms of the adaptation boundary, with the real last blocks of the encoders."""

    @classmethod
    def setUpClass(cls):
        shelf = Shelf()
        use(cls, shelf)
        cls.c = course(shelf=shelf)

    def moved(self, name, support):
        (net, r), = ad.adapt(self.c, name, support, (1,)).values()
        source = self.c.net.state_dict()
        return {n for n, v in net.state_dict().items() if not keys.same(v, source[n])}, r

    def test_low_rank_updates_alone_then_with_the_mixture_then_with_the_experts(self):
        s = ad.prefix(self.c, ad.Reader(truth()), "T106", 5)
        low, r = self.moved("foundation", s)
        self.assertTrue(low and all(n.startswith("encoders.tails.") and (".a." in n or ".b." in n) for n in low))
        self.assertGreater(r["history"][0]["gradient"], 0)
        more, _ = self.moved("encoder", s)
        self.assertTrue(any(n.startswith("encoders.mixes.") for n in more) and all(n.startswith("encoders.") and ".base." not in n for n in more))
        most, r = self.moved("encoder and decoder", s)
        self.assertTrue(any(n.startswith(("trunk.", "experts.")) for n in most))
        self.assertFalse(any(n.startswith(("router.", "ref.")) for n in most))
        self.assertIn("life", r["history"][0])                                  # readings below the limit: the endpoint lies later
        self.assertEqual(r["given"], dict(wear=5, lives=0))

    def test_full_training_leaves_original_weights_and_router(self):
        s = ad.tools(self.c, ad.Reader(truth()), ("T107",), ("T106",), 5, True)
        every, r = self.moved("whole", s)
        self.assertFalse(any(n.startswith("router.") or n.startswith("encoders.tails.") and ".a." not in n and ".b." not in n for n in every))
        self.assertTrue({"ref", "trunk", "experts", "encoders"} <= {n.split(".")[0] for n in every})
        self.assertEqual(r["given"], dict(wear=5, lives=1))


class Leaks(unittest.TestCase):
    def test_without_labels_nothing_depends_on_them(self):
        """The outcomes of the new tools are nonsense in the source data, and the reader has none: every bit of every forecast stays."""
        blind = Labels({}, {}, {}, {})
        a, b = shared(), course(spoiled=True)
        for name in (k for k, v in ad.LEVELS.items() if v.free):
            with self.subTest(name):
                got = []
                for c, labels in ((a, truth()), (b, truth())):
                    s = ad.prefix(c, ad.Reader(labels), "T106", 5)
                    for i in s.items:
                        i.target, i.record = (None, None) if c is b else (i.target, i.record)       # deleted
                    got.append(ad.forecasts(c, *[n for n, _ in ad.adapt(c, name, s).values()], s))
                self.assertTrue(same(*got))
        with self.assertRaises(ad.Unsupported):
            ad.prefix(b, ad.Reader(blind), "T106", 5)

    def test_labels_outside_the_support_change_nothing(self):
        c = shared()
        allowed = set(ad.prefix(c, ad.Reader(truth()), "T106", 5).passes["T106"])
        spoil = lambda y: Labels({u: (1, 5.0, 5.0, 5.0) for u in y.tails}, {k: 1.0 for k in y.eligible}, {k: v if ad.of_pass(k) in allowed else 1e6 for k, v in y.wear.items()}, {})  # noqa: E731
        got = []
        for labels in (truth(), truth(spoil)):
            s = ad.prefix(c, ad.Reader(labels), "T106", 5)
            (net, _), = ad.adapt(c, "adapters", s, (2,)).values()
            got.append(ad.forecasts(c, net, s))
        self.assertTrue(same(*got))

    def test_later_packets_change_nothing_that_was_learned(self):
        c = shared()
        s = ad.prefix(c, ad.Reader(truth()), "T106", 5)
        self.assertLessEqual(max(s.items[0].stream["operation"]), s.cutoff - 2)
        self.assertLess(len(s.items[0].stream["time"]), len(c.item("T106").stream["time"]))


class Comparison(unittest.TestCase):
    def test_personalization_and_what_this_network_cannot_do(self):
        self.cells("prefix", {"zero", "speed"}, {"foundation"})

    def test_transfer_to_a_new_tool_and_what_means_nothing_there(self):
        self.cells("tools", {"zero"}, {"foundation", "speed"})

    def cells(self, kind, possible, impossible):
        c, labels = shared(), truth()
        rows, cells = ad.compare(c, NEW, ad.Reader(labels), names=("zero", "speed", "foundation"), kinds=(kind,), budgets=(5,), rehearsal=False, log=lambda *_: None)
        done = [x for x in cells if "mark" in x]
        self.assertEqual({x["name"] for x in done}, possible)
        self.assertEqual({x["name"] for x in cells if "unsupported" in x}, impossible)
        self.assertEqual({u for x in done for u in x["query"]}, set(NEW))
        scores = ad.table(rows, cells, labels)
        for x in done:
            for u in x["query"]:
                r = scores[x["mark"]][u]
                self.assertEqual(r["eligible_lost"] > 0, kind == "prefix")
                self.assertEqual(r["after"] is None, r["eligible_lost"] == 1)       # T106 is worn before its forecasts would begin
                self.assertEqual(r["after"] is None, kind == "prefix" and u == "T106")
                if r["after"] is not None:
                    self.assertTrue(np.isfinite(r["after"]["mae_s"]) and np.isfinite(r["before"]["mae_s"]))
                if x["name"] == "zero":
                    self.assertEqual(r["after"], r["before"])

    def test_a_tool_the_source_knows_is_refused(self):
        with self.assertRaises(AssertionError):
            ad.compare(shared(), ("T105",), ad.Reader(labels_of(shop(), ["T105"])), names=("zero",), kinds=("prefix",), budgets=(5,), log=lambda *_: None)


class Rehearsal(unittest.TestCase):
    def test_the_number_of_updates_comes_from_the_source_tools(self):
        c = shared()
        best, rows = ad.rehearse(c, "adapters", "prefix", 5, steps=(1, 3))
        self.assertEqual({r["tool"] for r in rows}, {"T105"})
        self.assertEqual({r["updates"] for r in rows}, {1, 3})
        self.assertEqual(best, min(rows, key=lambda r: (r["mae_s"], r["updates"]))["updates"])


if __name__ == "__main__":
    unittest.main()
