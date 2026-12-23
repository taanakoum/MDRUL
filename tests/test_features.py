"""Damage, chip photos as a source, and the text that survives each loss. Uses the real event lists, no real feature."""
import sys
import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from wp05.replay import View  # noqa: E402

from data import corruption, features  # noqa: E402
from data.batch import Assets, pack  # noqa: E402
from data.events import deliver  # noqa: E402
from data.release import inputs  # noqa: E402
from training import robust  # noqa: E402


class Phrases(dict):
    """A different vector for every phrase, so a test can tell which text was used."""

    def __missing__(self, phrase):
        self[phrase] = dict(tokens=corruption.key(phrase).normal(size=(1, 1024)).astype(np.float32), length=40)
        return self[phrase]


PHRASES = Phrases()
EVENTS = inputs("nonastreda", "wear110")["T2"]


@lru_cache
def fake(name):
    if name == "text":
        return PHRASES
    out = {}
    for e in EVENTS:
        i = features.rid(e)
        rng = corruption.key(name, i)
        if name == "chips":
            out[i] = dict(values=rng.uniform(0.1, 0.9, 4))
        elif name.startswith("image"):
            out[i] = dict(tokens=rng.normal(size=(9, 384)).astype(np.float32), quality=np.zeros(5))
        else:
            out[i] = dict(tokens=rng.normal(size=(3, 4, 256)).astype(np.float32), mask=np.ones((3, 4), bool), quality=np.zeros(5),
                          absolute=rng.normal(3, 1, (3, 8)), joint=rng.normal(size=12), axes=np.ones(3, bool))
    return out


class ChipText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = mock.patch.object(features, "load", fake)
        p.start()
        cls.addClassCleanup(p.stop)
        cls.events = features.events(EVENTS)
        cls.logs = features.logs(EVENTS)

    def texts(self, view, events=None):
        """{event: phrase} actually delivered."""
        by_vector = {v["tokens"].tobytes(): k for k, v in PHRASES.items()}
        return {p.event.removesuffix("/delayed"): by_vector[np.asarray(p.readings["T"].payload["x"]).tobytes()]
                for p in deliver(events or self.events, view) if "T" in p.readings}

    def test_each_loss_leaves_only_the_sentences_whose_source_survives(self):
        natural = self.texts(View("physical"))
        self.assertEqual(set(natural), set(self.logs))
        first = min(natural, key=lambda k: next(e["operation"] for e in EVENTS if e["event_id"] == k))
        for k, t in natural.items():
            self.assertEqual(t, self.logs[k][True, True])
        self.assertTrue(any("Chips" in t for k, t in natural.items() if k != first))
        no_camera = self.texts(View("physical", "permanent", "FT"))
        self.assertTrue(no_camera and all("Chips" not in t and "force RMS" in t for t in no_camera.values()))
        no_force = self.texts(View("physical", "permanent", "IT"))
        self.assertTrue(no_force and all("Chips" in t and "force RMS" not in t for t in no_force.values()))
        feed = self.texts(View("feed", "permanent", "T"))  # both sensors ran, only their own feeds were lost
        self.assertEqual(feed, natural)
        nothing = self.texts(View("physical", "permanent", "T"))
        self.assertEqual(nothing, {})

    def test_chip_acquisitions_leave_no_event_and_make_the_text_an_independent_source(self):
        packets = deliver(self.events, View("physical"))
        self.assertEqual([p.event for p in packets], [e["event_id"] for e in EVENTS])
        with_chips = [p for p in packets if "T" in p.readings and len(p.ancestry["T"]) == 2]
        self.assertTrue(with_chips and all(p.interaction for p in with_chips))
        force_only = deliver(features.events(EVENTS, text="force"), View("physical"))
        self.assertFalse(any(p.interaction for p in force_only))
        self.assertEqual([p.event for p in force_only if "T" in p.readings], [p.event for p in packets if "T" in p.readings])
        self.assertFalse(any("T" in p.readings for p in deliver(features.events(EVENTS, text="none"), View("physical"))))

    def test_chip_numbers_arrive_after_their_photo_and_not_without_a_camera(self):
        chips = fake("chips")
        packets = deliver(self.events, View("physical"))
        self.assertFalse(hasattr(packets[0], "chips"))
        ends = [i for i, p in enumerate(packets) if p.query]
        for a, b in zip(ends, ends[1:]):  # at a pass end, the newest chips are those of the pass before
            np.testing.assert_allclose(packets[b].chips[:4], chips[packets[a].event.split("/")[0]]["values"])
            self.assertEqual(packets[b].chip_time, packets[a].time)
        self.assertTrue(np.isnan(packets[ends[1]].chips[4:]).all())
        want = chips[packets[ends[5]].event.split("/")[0]]["values"] - np.median(
            [chips[packets[i].event.split("/")[0]]["values"] for i in ends[:4]], 0)
        np.testing.assert_allclose(packets[ends[6]].chips[4:], want)
        for v in (View("physical", "permanent", "FT"), View("feed", "permanent", "FT")):
            self.assertFalse(any(hasattr(p, "chips") for p in deliver(self.events, v)))
        late = {p.event: p for p in deliver(self.events, View("feed", delay=3))}
        self.assertFalse(hasattr(late[packets[ends[2]].event], "chips"))  # pass 1's photo is due at pass 4
        self.assertEqual(late[packets[ends[3]].event].chip_time, packets[ends[0]].time)
        self.assertLess(late[packets[ends[6]].event].chip_time, late[packets[ends[4]].event].time)
        b = pack([packets], Assets((), np.zeros((3, 8)), np.zeros(12), 1.0))
        self.assertTrue(torch.isfinite(b["chips"][0, ends[6]]).all() and torch.isnan(b["chips"][0, 0]).all())

    def test_shuffled_text_keeps_the_schedule_and_changes_the_content(self):
        other = features.events(EVENTS[::1])
        mixed = features.shuffled(self.events, [e for e in other if e.op > 3])
        a, b = self.texts(View("physical")), self.texts(View("physical"), mixed)
        self.assertEqual(set(a), set(b))
        self.assertTrue(all(a[k] != b[k] for k in list(a)[:5]))

    def test_damaged_views_mark_exactly_the_damaged_readings(self):
        bank = {e.key: e for e in features.events(EVENTS, force_name="force-noise-severe") if any(r.kind == "F" for r in e.raw)
                and not e.key.endswith("/chip")}
        bad = robust.damage(self.events, bank, 3, 4)
        v = View("physical")
        a, b = deliver(bad, v), deliver(self.events, v)
        flags = robust.damaged_flags([a], [b], len(a))[0]
        for i, p in enumerate(b):
            inside = 3 <= p.op < 7
            self.assertEqual(flags[i].tolist(), [inside and "F" in p.readings, False, inside and "T" in p.readings], p.event)


class Damage(unittest.TestCase):
    def test_damage_is_repeatable_and_grows_with_its_level(self):
        rng = np.random.default_rng(0)
        x = np.cumsum(rng.normal(size=(8192, 3)), 0) / 20 + rng.normal(size=(8192, 3))
        for f in corruption.FORCE:
            a, b = (corruption.force(x, f, "severe", "s1") for _ in range(2))
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(corruption.force(x, f, "moderate", "s1"), a, equal_nan=True))
            size = [np.nansum(abs(np.nan_to_num(corruption.force(x, f, lv, "s1")) - x)) for lv in corruption.LEVELS]
            self.assertLess(size[0], size[1], f)
        self.assertEqual(np.isfinite(corruption.force(x, "dead_axis", "severe", "s")).all(0).sum(), 1)
        im = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
        for f in corruption.IMAGE:
            a, b = (np.asarray(corruption.image(im, f, "severe", "s1")) for _ in range(2))
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(a, np.asarray(im)), f)
        self.assertFalse(np.array_equal(np.asarray(corruption.mild(im, 0, "s")), np.asarray(corruption.mild(im, 1, "s"))))

    def test_training_draws_follow_the_planned_mix_and_leave_some_damage_unseen(self):
        families = [k for k in corruption.bank() if tuple(k[0].split("/")) not in robust.HELD_OUT]
        self.assertEqual(len(corruption.bank()) - len(families), 4)
        draws = [robust.view(0, ("a", "b"), e, u, families) for e in range(5, 205) for u in "ABCDE"]
        share = [np.mean([v.mode != "natural" for v, _, _ in draws]), np.mean([d is not None for _, _, d in draws])]
        self.assertAlmostEqual(share[0], 0.3, delta=0.05)
        self.assertAlmostEqual(share[1], 0.2, delta=0.05)
        self.assertEqual(draws[7][0], robust.view(0, ("a", "b"), 6, "C", families)[0])


if __name__ == "__main__":
    unittest.main()
