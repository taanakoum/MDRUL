"""Four copies of a running tool before every release: only time passes, the release as it came, damaged, and what is already known."""
import math
import tempfile
import unittest
from pathlib import Path

import data.source  # noqa: F401
import numpy as np

from objectives.survival import INTERVAL
from tests.test_v3_deployment import course
from v3.evaluation import deployment, limits, responses
from v3.models.mdrul import STATE
from v21.data.events import Spec
from v21.evaluation import records as files


class Copies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.u = course()
        cls.got, cls.natural = responses.copies(cls.c, cls.u, 5)

    def test_releases_are_captures_that_are_not_the_first(self):
        events = self.c.role.source.events(self.u, Spec())
        got = responses.releases(events)
        first = next(i for i, e in enumerate(events) if e.raw and not e.key.endswith("/chip"))
        self.assertNotIn(first, [i for i, _ in got])
        self.assertFalse([i for i, _ in got if events[i].key.endswith("/chip")])
        self.assertEqual([events[i].key for i in responses.packets(events)], [str(e) for e in self.c.item(self.u).stream["events"]])
        for i, q in got:
            self.assertTrue(events[i].raw and events[q].query and not any(e.query for e in events[i:q]))

    def test_a_duplicate_is_the_passage_of_time(self):
        n = responses.numbers(self.got, self.natural)
        self.assertLess(n["worst_dup"], 1e-6)
        self.assertGreater(n["all"]["clean"], 1e-4)                             # while a release does something
        self.assertGreater(abs(self.got["corrupted"]["cdf"] - self.got["clean"]["cdf"]).max(), 1e-6)

    def test_the_copies_leave_the_session_alone(self):
        item = deployment.first(self.c, self.c.item(self.u), len(self.natural["tau_s"]) + 40)
        session, mean = deployment.Online(self.c, item), []
        for on in item.stream["query"]:
            r = session.tell()
            if on:
                mean.append(float(r["laws"]["mix"].mean()))
            if len(mean) == len(self.natural["tau_s"]):
                break
        np.testing.assert_allclose(self.natural["mean_s"], mean, rtol=1e-9)

    def test_all_copies_are_read_at_the_same_moment(self):
        for c in responses.COPIES[1:]:
            self.assertEqual(self.got[c]["events"].tolist(), self.got["clock"]["events"].tolist())
            np.testing.assert_array_equal(self.got[c]["tau_s"], self.got["clock"]["tau_s"])
        self.assertTrue((self.natural["events"][self.got["clean"]["forecast"]] == self.got["clean"]["events"]).all())

    def test_the_file_keeps_what_the_scores_read(self):
        rows = {(self.u, k): r for k, r in dict(self.got, natural=self.natural).items()}
        with tempfile.TemporaryDirectory() as d:
            files.write(Path(d) / "r.npz", dict(arm="x"), rows)
            back = files.read(Path(d) / "r.npz")[1]
        y = {e: 900.0 - t for e, t in zip(self.natural["events"], self.natural["tau_s"])}
        a = responses.scored(self.got["clean"], y)
        np.testing.assert_allclose(responses.scored(back[self.u, "clean"], y), a)
        self.assertEqual(int(np.isfinite(a).sum()), int(sum(y[e] > 0 for e in self.got["clean"]["events"])))

    def test_worth_and_harm_are_differences_of_scores(self):
        y = {e: 5000.0 - t for e, t in zip(self.natural["events"], self.natural["tau_s"])}
        s = {c: responses.scored(self.got[c], y) for c in responses.COPIES}
        got = responses.judged(self.got, self.natural, y)
        self.assertAlmostEqual(got["all"]["worth"], float((s["clock"] - s["clean"]).mean()))
        self.assertAlmostEqual(got["all"]["harm"], float((s["corrupted"] - s["clock"]).mean()))
        self.assertIn("warning_0.3", got)
        self.assertNotIn("near_end", got)                                        # nothing here ends soon
        end = (INTERVAL, math.nan, 4000.0, 6000.0)
        between = responses.judged(self.got, self.natural, limits.Limits(self.natural["events"], {self.u: end}), end)
        self.assertTrue(math.isfinite(between["all"]["worth"]))
        self.assertFalse([k for k in between if k.startswith(("warning", "near"))])


class Definitions(unittest.TestCase):
    def test_half_of_a_lasting_shift(self):
        """The endpoint was seen at 1000 s; from the release at 100 s on it moves by 0, 30, 80, 100, 100."""
        tau, end = 100.0 * np.arange(7), 1000.0 + np.array([0, 0, 30, 80, 100, 100, 0])
        natural = dict(tau_s=tau, mean_s=end - tau)
        at = lambda p: dict(clean=dict(forecast=np.array([p])), clock=dict(tau_s=tau[[p]], mean_s=1000.0 - tau[[p]]))  # noqa: E731
        self.assertEqual(responses.delays(at(1), natural), [(200.0, 80.0)])     # the median of 30, 80, 100 is 80; half of it is reached at 300 s
        self.assertEqual(responses.delays(at(3), natural), [(0.0, 100.0)])
        self.assertEqual(responses.delays(at(4), natural), [(None, None)])      # only two forecasts follow
        flat = dict(tau_s=tau, mean_s=1000.0 - tau)
        self.assertEqual(responses.delays(at(1), flat), [(None, 0.0)])

    def test_the_largest_tenth_are_shocks(self):
        size = np.arange(25.0)
        self.assertEqual(np.flatnonzero(responses.shocks(size)).tolist(), [22, 23, 24])
        self.assertEqual(responses.shocks(np.array([np.nan, 1.0, 2.0])).tolist(), [False, False, True])

    def test_a_fork_shares_nothing_that_changes(self):
        c, u = course()
        item = deployment.first(c, c.item(u), 4)
        a = deployment.Online(c, item)
        a.tell(), a.tell()
        before = {k: a.state[k].clone() for k in STATE}
        b = responses.fork(responses.kept(a), item)
        b.tell(), b.tell()
        self.assertEqual((a.n, b.n), (2, 4))
        self.assertTrue(all((a.state[k] == before[k]).all() for k in STATE))
        self.assertEqual(a.encoded["s"].shape[1], 2)


if __name__ == "__main__":
    unittest.main()
