"""V2.1 inputs: sources, clauses, operating regime, damage, streams (handbook 2, 3, 4.2, 6.5, 6.10, 15.1)."""
import unittest

import data.source  # noqa: F401
import numpy as np

from v21.data import bank, clauses, regime
from v21.data.root_ledger import Record, ancestry, budgets, consume, deduplicate, remove


def records():
    return [Record("force:A/2", "force", "f2", 200, 200), Record("photo:A/1", "photo", "i1", 100, 200),
            Record("chip:A/1", "chip", "c1", 100, 200), Record("r2/force", "clause", "RMS 10", 200, 200, ("force:A/2",)),
            Record("r2/chip", "clause", "darker", 200, 200, ("chip:A/1",)),
            Record("r2/both", "clause", "summary", 200, 200, ("r2/force", "photo:A/1")),
            Record("r2/clock", "clause", "pass 2", 200, 200, ("record:clock",))]


class Ledger(unittest.TestCase):
    def test_roots_are_followed_through_summaries(self):
        tree = ancestry(records())
        self.assertEqual(tree["r2/both"], {"force:A/2", "photo:A/1"})
        self.assertEqual(budgets({"x": tree["r2/both"]})["x"], {"force:A/2": 0.5, "photo:A/1": 0.5})

    def test_bad_graphs_are_refused(self):
        with self.assertRaisesRegex(ValueError, "circular"):
            ancestry([Record("a", "clause", "", 0, 0, ("b",)), Record("b", "clause", "", 0, 0, ("a",))])
        with self.assertRaisesRegex(ValueError, "before its parent"):
            ancestry([Record("force:A/3", "force", "", 300, 300), Record("r", "clause", "", 100, 200, ("force:A/3",))])
        with self.assertRaisesRegex(ValueError, "unknown parent"):
            ancestry([Record("r", "clause", "", 0, 0, ("nothing",))])

    def test_physical_loss_takes_descendants(self):
        left = {r.key for r in remove(records(), ["force:A/2"])}
        self.assertEqual(left, {"photo:A/1", "chip:A/1", "r2/chip", "r2/clock"})

    def test_copies_are_dropped_and_do_not_count(self):
        r = records()
        copy = [Record(f"copy{i}", "clause", "RMS 10", 200, 210, ("force:A/2",)) for i in range(20)]
        kept, seen = deduplicate(r + copy)
        self.assertEqual([x.key for x in kept], [x.key for x in r])
        self.assertEqual(deduplicate([Record("late", "force", "f2", 200, 400)], seen)[0][0].key, "late")  # its own capture name differs

    def test_each_recording_updates_the_state_once(self):
        d, used = consume(records(), ())
        self.assertEqual(set(d.direct), {"force:A/2", "photo:A/1", "chip:A/1"})
        self.assertEqual(set(d.readout), {"r2/force", "r2/chip", "r2/both", "r2/clock"})
        again, _ = consume(records(), used)
        self.assertEqual(again.direct, ())
        self.assertEqual(set(again.assimilated), {"force:A/2", "photo:A/1", "chip:A/1"})

    def test_a_stand_in_report_uses_up_its_source(self):
        clause = [Record("r2/force", "clause", "RMS 10", 200, 200, ("force:A/2",))]
        d, used = consume(clause, (), proxy=True)
        self.assertEqual(d.direct, ("r2/force",))
        late, _ = consume([Record("force:A/2", "force", "f2", 200, 400)], used)
        self.assertEqual((late.direct, late.assimilated), ((), ("force:A/2",)))
        self.assertEqual(consume(clause, ())[0].readout, ("r2/force",))  # default policy: never in the likelihood
        half, _ = consume([Record("b", "clause", "", 200, 200, ("force:A/2", "photo:A/1"))], {"photo:A/1"}, proxy=True)
        self.assertEqual(half.readout, ("b",))  # partly used ancestry stays out
        lost, _ = consume([Record("b", "clause", "", 200, 200, ("unknown:x",))], ())
        self.assertEqual(lost.withheld, ("b",))


class Regime(unittest.TestCase):
    def test_turning_speed_of_a_four_edge_tool(self):
        t = np.arange(8192) / 1000
        for runout in (0.4, 1.0, 3.0):  # uneven edges raise the once-per-turn line
            x = np.stack([runout * np.sin(2 * np.pi * 200 / 3 * t + a) + np.sin(2 * np.pi * 800 / 3 * t) for a in (0, 1, 2)], 1)
            x += np.random.default_rng(0).normal(0, 1, x.shape)
            turn, _ = regime.rotation(x)
            self.assertAlmostEqual(turn, 200 / 3, delta=0.1)
            share = regime.lines(x, turn)
            self.assertEqual(set(np.argsort(share)[-2:] + 1), {1, 4})


class Damage(unittest.TestCase):
    def test_sizes(self):
        x = np.random.default_rng(1).normal(0, [1, 2, 5], (4000, 3))
        noisy = bank.force(x, "hbnoise", "severe", "s") - x
        np.testing.assert_allclose(noisy.std(0) / x.std(0), 0.5, rtol=0.05)
        self.assertEqual(np.isnan(bank.force(x, "hbgap", "severe", "s")).mean(), 0.4)
        self.assertEqual(np.isnan(bank.force(x, "hbgap", "moderate", "s")).mean(), 0.1)
        flat = bank.force(x, "hbflat", "severe", "s")
        self.assertEqual((np.ptp(flat, 0) == 0).tolist(), [False, False, True])
        self.assertTrue(np.isfinite(flat).all())
        np.testing.assert_array_equal(bank.force(x, "hbnoise", "severe", "s") - x, noisy)

    def test_photo_cover_and_focus(self):
        from PIL import Image
        im = Image.fromarray(np.random.default_rng(2).integers(0, 255, (300, 400, 3), np.uint8))
        a, b = np.asarray(im, int), np.asarray(bank.image(im, "hbcover", "severe", "s"), int)
        self.assertAlmostEqual((a != b).any(-1).sum() / 300**2, 0.35, delta=0.01)
        box = (50, 0, 350, 300)
        self.assertGreater(bank.sharpness(im, box), bank.sharpness(bank.image(im, "hbblur", "moderate", "s"), box))


class Clauses(unittest.TestCase):
    def test_no_clause_names_an_outcome(self):
        from data.provenance import check_text

        a = np.full((3, 8), 3.0)
        for other in (False, True):
            texts = [clauses.clock(7, 512.3, other), clauses.force(a, other), clauses.status("missing", "received", "none yet", other),
                     clauses.chip(np.array([.5, .2, .3, .1]), [np.array([.4, .2, .3, .1])], other)]
            for t in texts:
                self.assertTrue(check_text(t))
        self.assertNotEqual(clauses.force(a), clauses.force(a, True))
        self.assertEqual(clauses.force(np.full((3, 8), np.nan)), "")
        with self.assertRaises(ValueError):
            clauses.status("fine", "received", "received")


if __name__ == "__main__":
    unittest.main()
