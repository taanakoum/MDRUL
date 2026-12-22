"""Verified reads: guide counts, no outcome in the inputs, and refusal of changed data."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data import release  # noqa: E402
from scripts.audit_counts import timeline  # noqa: E402
from scripts.audit_raw import validity  # noqa: E402


class Reads(unittest.TestCase):
    def test_counts_match_the_guide(self):
        want = {("nonastreda", "release"): (10, 313, 303, 303, 79, 76, 303), ("matwi", "release"): (17, 1700, 1663, 1683, 0, 0, 1663),
                ("nonastreda", "wear110"): (10, 512, 512, 357, 134, 88, 512)}
        keys = ("pass_ends", "inspections", "valid_queries", "no_force", "valid_no_force", "zero_exposure_inspections")
        for cohort, expected in want.items():
            rows = timeline(*cohort)
            self.assertEqual((len(rows), *(sum(r[k] for r in rows.values()) for k in keys)), expected)

    def test_committed_audit_agrees_with_a_fresh_count(self):
        saved = json.loads((ROOT / "docs/audit/step-01-counts.json").read_text(encoding="utf8"))["per_tool"]
        for name, rows in saved.items():
            self.assertEqual(rows, timeline(*name.split()))

    def test_changed_bytes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            release._checked(b"{}", "0" * 64, "x")
        r = release.Release()
        r.files = {**r.files, "matwi/folds.json": "0" * 64}
        with self.assertRaisesRegex(ValueError, "checksum"):
            r.read("matwi/folds.json")

    def test_an_outcome_among_the_inputs_is_refused(self):
        event = dict.fromkeys(release.INPUT_FIELDS, 0)
        for extra in ("rul_s", "wear_um", "fold", "endpoint_s"):
            with mock.patch.object(release, "_read", return_value=[{**event, extra: 1}]), self.assertRaises(ValueError):
                release.inputs("nonastreda")

    def test_events_are_in_order_and_times_add_up(self):
        for dataset, cohort in (("nonastreda", "release"), ("nonastreda", "wear110"), ("matwi", "release")):
            for events in release.inputs(dataset, cohort).values():
                tau = np.array([e["tau_s"] for e in events])
                self.assertTrue((np.diff(tau) >= 0).all())
                np.testing.assert_allclose(np.cumsum([e["dt_s"] for e in events]), tau, rtol=0, atol=1e-6)

    def test_channel_validity_rule(self):
        t = np.arange(4000) / 1000
        wave = np.round(np.random.default_rng(0).normal(0, 0.3, 4000), 3)
        self.assertEqual(validity(wave), "valid")
        # a pure sine rests at its rounded peak for 2% of the time, so this rule calls it clipped
        self.assertEqual(validity(np.round(np.sin(50 * t), 3)), "clipped")
        self.assertEqual(validity(np.zeros(4000)), "dead")
        self.assertEqual(validity(np.where(t < 2, 0.0, 0.005)), "dead")  # one quantisation step
        self.assertEqual(validity(np.clip(wave, -1, 0.3)), "clipped")
        self.assertEqual(validity(np.full(4000, np.nan)), "dead")


if __name__ == "__main__":
    unittest.main()
