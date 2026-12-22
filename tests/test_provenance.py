"""Source graph and synthetic text: every sentence traces to its physical source and nothing comes from the future."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/hmm_model")]
sys.dont_write_bytecode = True
from data.provenance import check_text, chips_only, independent, sources  # noqa: E402
from data.release import inputs  # noqa: E402
from scripts.audit_photos import work_types  # noqa: E402
from scripts.audit_text import generator  # noqa: E402


class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.make = staticmethod(generator().tool_logs)
        rng = np.random.default_rng(0)
        cls.events = inputs("nonastreda", "wear110")["T5"]
        cls.passes = [e for e in cls.events if e["kind"] == "pass_end"]
        cls.ids = [e["event_id"].split("/")[0] for e in cls.passes]
        cls.full = {r: rng.uniform(0.1, 0.9, 7) for r in cls.ids}
        cls.chips = {r: chips_only(v) for r, v in cls.full.items()}
        cls.force = {e["event_id"]: "Measured trailing-window force RMS: Fx from 10 to below 100 N." for e in cls.passes
                     if e["source_id"]}
        cls.text = cls.make(cls.events, cls.force, cls.chips)
        cls.roots = sources(cls.events, cls.ids)

    def test_force_and_its_sentence_are_one_source(self):
        event = next(e for e in self.passes if e["source_id"])
        now = sources([event])[event["event_id"]]
        self.assertEqual(independent(now), {f"force:{event['source_hash']}"})
        self.assertEqual(now["force"], now["text_force"])

    def test_no_force_means_no_report(self):
        for e in self.passes:
            self.assertEqual(e["source_id"] is not None, e["event_id"] in self.text)
            self.assertEqual(e["source_id"] is not None, "text_force" in self.roots[e["event_id"]])

    def test_a_report_never_uses_its_own_or_a_later_photo(self):
        for i, e in enumerate(self.passes):
            earlier = {f"chip:{r}" for r in self.ids[:i]}
            self.assertLessEqual(set(self.roots[e["event_id"]].get("text_chips", ())), earlier)

    def test_changing_a_chip_photo_changes_only_the_texts_that_list_it(self):
        touched = 0
        for r in self.ids:
            other = self.make(self.events, self.force, {**self.chips, r: self.chips[r] * 1.7 + 0.1})
            for k, t in self.text.items():
                if other[k] != t:
                    touched += 1
                    self.assertIn(f"chip:{r}", self.roots[k]["text_chips"])
        self.assertGreater(touched, len(self.text))

    def test_workpiece_images_do_not_reach_the_default_text(self):
        self.assertTrue(any("Workpiece surface" in t for t in self.make(self.events, self.force, self.full).values()))
        self.assertFalse(any("Workpiece surface" in t for t in self.text.values()))
        moved = {r: chips_only(np.r_[v[:4], v[4:] * 3 + 1]) for r, v in self.full.items()}
        self.assertEqual(self.make(self.events, self.force, moved), self.text)

    def test_text_check(self):
        for t in self.text.values():
            check_text(t)
        for bad in ("flank wear 80", "tool T4 log", "after T1R2B1", "RUL is short", "tool is dulled",
                    "Workpiece surface after the previous pass: texture energy +20%."):
            with self.assertRaises(ValueError):
                check_text(bad)

    def test_image_types_are_found_from_pixels(self):
        rng, y = np.random.default_rng(1), np.linspace(-1, 1, 64)
        two, three = np.tile(40 * y, (64, 1)), np.tile(40 * y[:, None], (1, 64))
        images = np.array([70 + rng.normal(0, 20, (64, 64)) for _ in range(4)]
                          + [130 + two + rng.normal(0, 20, (64, 64)) for _ in range(4)]
                          + [130 + three + rng.normal(0, 20, (64, 64)) for _ in range(4)])
        self.assertEqual(work_types(images).tolist(), [1] * 4 + [2] * 4 + [3] * 4)


if __name__ == "__main__":
    unittest.main()
