"""Streams: what each forecast may see, and that nothing looks ahead (handbook 3, 4.2, 6.5, 15.1)."""
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import View

from data.batch import pack
from data.events import deliver
from v21.data import streams, synthetic


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.cases = synthetic.awkward()
        cls.a = cls.w.assets()
        cls.traces = {u: deliver(e, cls.cases[u]) for u, e in cls.w.events.items()}
        cls.s = {u: streams.build(t, cls.a, cls.w.texts) for u, t in cls.traces.items()}

    def test_same_numbers_as_the_earlier_packer(self):
        for u, t in self.traces.items():
            b, s = pack([t], self.a), self.s[u]
            np.testing.assert_array_equal(b["physical"][0].numpy(), s["physical"])
            np.testing.assert_array_equal(b["joint_relative"][0].numpy(), s["joint_relative"])
            np.testing.assert_array_equal(b["times"][0].numpy(), s["time"])
            np.testing.assert_array_equal(b["query"][0].numpy(), s["query"])
            for m, k in enumerate("FIT"):
                np.testing.assert_array_equal([k in p.readings for p in t], s["fresh"][:, m])

    def test_all_awkward_cases_are_present(self):
        a, b = self.s["T101"], self.s["T102"]
        again = [i for i, e in enumerate(a["events"]) if e.endswith("/again")]
        self.assertFalse(a["fresh"][again].any())                       # the repeated delivery carries nothing new
        self.assertTrue((~a["fresh"][:, 0] & a["query"]).any())          # a pass without force
        self.assertTrue((b["capture"][b["fresh"][:, 1], 1] < b["time"][b["fresh"][:, 1]]).any())  # late photos keep their capture time

    def test_prefix_equals_shorter_replay(self):
        for u, t in self.traces.items():
            for n in (1, 5, len(t) - 3):
                short, long = streams.build(t[:n], self.a, self.w.texts), streams.cut(self.s[u], n)
                for k, v in short.items():
                    if k in streams.HEAVY or k == "events":
                        same = lambda x, y: x is y is None or (all(map(same, x, y)) if isinstance(x, list) else np.array_equal(x, y))  # noqa: E731,B023
                        self.assertTrue(same(v, long[k]), k)
                    elif k == "segment":
                        np.testing.assert_array_equal(v, long[k][:, : v.shape[1]])
                        self.assertTrue((long[k][:, v.shape[1]:] == -1).all())
                    else:
                        np.testing.assert_array_equal(v, long[k], k)

    def test_pointers(self):
        for s in self.s.values():
            n = len(s["valid"])
            at = np.arange(n)
            for k in ("latest", "clause_latest", "segment"):
                self.assertTrue((s[k] <= at.reshape(-1, *[1] * (s[k].ndim - 1))).all())
            self.assertTrue((s["last_query"] < at).all())
            self.assertTrue((s["before"] <= s["last_query"][:, None]).all())
            self.assertTrue((s["memory_before"] <= s["last_query"][:, None, None]).all())
            for i in at:
                for m in range(3):
                    mem = [j for j in s["memory"][i, m] if j >= 0]
                    self.assertEqual(len(mem), len(set(mem)))
                    self.assertTrue(all(s["fresh"][j, m] and j < s["latest"][i, m] for j in mem))
                j = s["memory"][i, 1, 2]
                if j >= 0:
                    self.assertEqual(s["block_of"][j, 1], s["block"][i])
                seg = s["segment"][i][s["segment"][i] >= 0]
                self.assertEqual(list(seg), list(range(s["last_query"][i] + 1, i + 1)))
                if s["same_pattern"][i] >= 0:
                    self.assertEqual(s["pattern"][s["same_pattern"][i]], s["pattern"][i])

    def test_delayed_inspection_is_not_known_early(self):
        s = self.s["T102"]
        for i in np.flatnonzero(s["query"]):
            j = s["latest"][i, 1]
            if j >= 0:
                self.assertLessEqual(s["time"][j], s["time"][i])
                self.assertLess(s["capture"][j, 1], s["time"][i])

    def test_settings_are_those_known_when_the_time_began(self):
        s = self.s["T101"]
        q = np.flatnonzero(s["query"])
        for a, b in zip(q[1:], q[2:]):  # at pass n + 1 the known duration is that of pass n
            self.assertAlmostEqual(s["regime"][b, 1], np.log((s["time"][a] - s["time"][q[list(q).index(a) - 1]]) / 100))
        self.assertTrue(np.isnan(s["regime"][s["operation"] <= 4, 2])[: q[3]].all())
        self.assertTrue(np.isnan(s["regime"][:, 0]).all())

    def test_collate_pads_with_nothing(self):
        x = streams.collate(list(self.s.values()))
        n = [len(s["valid"]) for s in self.s.values()]
        self.assertEqual(x["valid"].sum(1).tolist(), n)
        short = int(np.argmin(n))
        tail = {k: v[short, n[short]:] for k, v in x.items()}
        self.assertTrue((tail["segment"] == -1).all() and (tail["latest"] == -1).all() and tail["physical"].isnan().all())
        self.assertFalse(tail["fresh"].any() or tail["query"].any() or tail["force_x"].any())
        y = streams.take(x["time"], x["last_query"])
        self.assertTrue((y[x["last_query"] < 0] == 0).all())

    def test_feed_loss_keeps_the_report(self):
        for policy, there in (("feed", True), ("physical", False)):
            s = streams.stream(self.w.events["T103"], View(policy, "fixed_block", onset=3, length=2, hidden="F"), self.a, self.w.texts)
            i = [j for j in np.flatnonzero(s["query"]) if s["operation"][j] == 3][0]
            self.assertFalse(s["fresh"][i, 0])
            self.assertEqual(bool(s["fresh"][i, 2] and s["slot_mask"][i, 1]), there)


class SecondRecording(unittest.TestCase):
    def test_two_recordings_of_one_pass_share_their_references(self):
        """Handbook 16.6.2 needs two independent recordings of a pass; WP02's replay accepts one."""
        from wp02.features import replay

        rng = np.random.default_rng(0)
        op, a, j, back = np.array([1, 2, 2, 3, 6, 6, 7]), rng.normal(size=(7, 3, 8)), rng.normal(size=(7, 12)), rng.normal(size=(3, 8))
        v, m = streams.descriptors(op, a, j, back)
        one = np.array([0, 1, 3, 4, 6])
        want = replay(op[one], a[one], j[one], back)
        np.testing.assert_array_equal(v[one], want[0])  # nothing changes for the first recordings
        np.testing.assert_array_equal(m[one], want[1].reshape(-1, 3, 3))
        np.testing.assert_array_equal(v[2], replay(op[[0, 2]], a[[0, 2]], j[[0, 2]], back)[0][1])
        rows = np.array([0, 1, 3, 5])
        np.testing.assert_array_equal(v[5], replay(op[rows], a[rows], j[rows], back)[0][3])
        self.assertTrue((v[5] != v[4]).any())


if __name__ == "__main__":
    unittest.main()
