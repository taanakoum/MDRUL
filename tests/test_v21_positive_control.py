"""The made-up tools of V21-N1's positive control."""
import unittest
from unittest import mock

import data.source  # noqa: F401
import numpy as np

from tests.test_v21_course import SHORT
from v21.evaluation import positive_control as pc
from v21.training import stages


class Control(unittest.TestCase):
    def test_exactly_one_source_is_wrong_and_only_the_flag_shows_it(self):
        a, wrong = pc.world(4, 1, True)
        b, same = pc.world(4, 1, False)
        clean = pc.synthetic.workshop(4, seed=1, missing=0.0, rate=3.0, noise=0.15, spread=0.35)
        self.assertEqual(wrong, same)
        for u in a.events:
            changed = {"F": 0, "I": 0}
            for x, y, z in zip(a.events[u], b.events[u], clean.events[u]):
                if x.key.endswith("/chip"):
                    continue
                kind = "F" if x.query else "I"
                bad = wrong[u][x.key.split("/")[0]] == kind
                p, q, r = (e.raw[0].payload for e in (x, y, z))
                np.testing.assert_array_equal(p["x"], q["x"])
                changed[kind] += bad
                if not bad:
                    np.testing.assert_array_equal(p["x"], r["x"])
                self.assertEqual(p["quality"][0] == 0.4, bad)
                self.assertNotEqual(q["quality"][0], 0.4)
                self.assertIsNone(x.report)
            self.assertEqual(sum(changed.values()), sum(e.query for e in a.events[u]))

    def test_runs_and_marks_damage(self):
        with mock.patch.dict(stages.CEILING, SHORT):
            r = pc.experiment(7, 0, True, draws=2, log=lambda *_: None)
        self.assertEqual(len(r["judged"]), 2)
        for t in r["judged"].values():
            self.assertTrue({"integrity shuffled", "equal weights", "trust force"} <= set(t))
            self.assertTrue(np.isfinite(t["integrity shuffled"]["nll"]))


if __name__ == "__main__":
    unittest.main()
