"""Arms at equal numbers of updates and at equal time, from made-up training records."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401

from v3.evaluation import panel
from v3.training import tasks


def record(values, per=10, pace=1.0, **more):
    """One monitored value per epoch; an epoch takes `per` updates and per * pace seconds."""
    h = [dict(epoch=i, updates=per * i, seconds=per * i * pace, monitor=v, accepted=True) for i, v in enumerate(values)]
    return dict(history=h, monitor=min(values), updates=h[-1]["updates"], seconds=h[-1]["seconds"], trained=100, **more)


class Panel(unittest.TestCase):
    def test_equal_updates_and_equal_time_by_hand(self):
        quick, slow = dict(P7b=record([9, 5, 4], pace=1.0)), dict(P7b=record([9, 7, 3, 1], pace=2.0))
        got = panel.equal(dict(quick=quick, slow=slow), "P7b")
        self.assertEqual(got["updates"], dict(limit=20, arms=dict(quick=4, slow=3)))
        self.assertEqual(got["seconds"], dict(limit=20.0, arms=dict(quick=4, slow=7)))       # after 20 s the slow one had judged one epoch
        self.assertIsNone(panel.equal(dict(quick=quick, none=dict(P7c=dict(fit=[1]))), "P7b"))

    def test_refused_epochs_and_records_without_times(self):
        h = record([9, 2, 5])["history"]
        h[1]["accepted"] = False
        self.assertEqual(panel.reached(h, "updates", 20), 5)
        self.assertEqual(panel.reached([dict(monitor=3.0)], "seconds", 0), 3.0)
        self.assertIsNone(panel.reached([dict(h[2], updates=50)], "updates", 20))

    def test_pretraining_is_counted(self):
        text = dict(P3=dict(facts={}, P1=record([3, 2], peak_mb=700), P2=record([3, 2])), P4=record([3, 2], peak_mb=900), P7c=dict(fit=[1]))
        self.assertEqual(sorted(panel.stages(text)), ["P1", "P2", "P4"])
        self.assertEqual(panel.size(text), dict(updates=30, hours=30 / 3600, peak_mb=900, most_trained=100))

    def test_the_table_of_finished_runs(self):
        runs = [tasks.run_of(a, 0, 1, f"inner{k}") for a in ("full", "m_64") for k in (0, 1)]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tasks, "home", lambda: Path(d)), mock.patch.object(tasks, "asked", lambda _: runs), mock.patch("builtins.print"):
            for r in runs[:-1]:
                self.put(d, r)
            self.assertRaises(SystemExit, panel.main)                        # a missing run is said, not averaged away
            self.put(d, runs[-1])
            panel.main()
            got = json.loads((Path(d) / "panel.json").read_text(encoding="utf8"))
        self.assertEqual(got["equal"]["P4"]["seconds"]["m_64"], dict(monitor=2.0, roles=2))
        self.assertEqual(got["devices"], {"cpu": ["full", "m_64"]})
        self.assertEqual(got["packets"], dict(full=dict(v100=dict(latency=dict(think=dict(p50_s=0.1)), weights=7, frozen=3))))

    def put(self, d, r):
        out = tasks.folder(r, d)
        out.mkdir(parents=True)
        (out / "training.json").write_text(json.dumps(dict(P4=record([4, 2]))), encoding="utf8")
        (out / "done.json").write_text(json.dumps(dict(device="cpu")), encoding="utf8")
        if r["arm"] == "full":
            (out / "deployment-v100.json").write_text(json.dumps(dict(latency=dict(think=dict(p50_s=0.1)), panel=dict(total=7, frozen=3))), encoding="utf8")


if __name__ == "__main__":
    unittest.main()
