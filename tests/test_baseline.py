"""The wrapper around WP09: same numbers, nothing written to the submodule, no influence of reported labels.

The fits here use WP09's own synthetic tools and two epochs per phase, so no dataset or feature cache is needed.
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "vendor/hmm_model"
sys.path[:0] = [str(ROOT), str(SUB), str(SUB / "tests/unit")]
sys.dont_write_bytecode = True
import torch  # noqa: E402

import synthetic_wp09 as synthetic  # noqa: E402
from data import events as seen  # noqa: E402
from evaluation import baseline  # noqa: E402


def submodule_state():
    return subprocess.run(["git", "-C", str(SUB), "status", "--porcelain", "--ignored"], capture_output=True, text=True,
                          check=True).stdout


class Wrapper(unittest.TestCase):
    """All five roles of one synthetic A1 configuration, trained through the wrapper."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.before = submodule_state()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.out = Path(folder.name).resolve()
        cls.wp09 = baseline.connect(cls.out, features=cls.out / "features")
        cls.train = cls.wp09.train
        cls.fold, cls.series, tails, labels, cls.events = synthetic.cohort(matwi_like=False, n_pass=10)
        cls.tails = {u: tails[u] for u in cls.fold["train"]}
        own = {u: {e: y for e, y in labels.items() if e.split("/")[0] == u} for u in cls.series}
        cls.labels = {e: y for u in cls.fold["train"] for e, y in own[u].items()}
        cls.reported = {e: y for u in cls.fold["test"] for e, y in own[u].items()}
        import wp07_repair.inputs as ri

        cls.log = []
        for target, name, value in (
                (cls.train, "load_outer", lambda ds, k: (cls.fold, cls.series, cls.tails, cls.labels)),
                (cls.train, "report_labels_for", lambda ds, units, series: cls.reported),
                (cls.train.paths, "use_all_tool_caches", lambda **kw: None),
                (cls.train.trace, "original", lambda task, message: cls.log.append((task, message))),
                (ri, "events_for", lambda ds, series: cls.events)):
            p = mock.patch.object(target, name, value)
            p.start()
            cls.addClassCleanup(p.stop)
        baseline.connect(cls.out, features=cls.out / "features")  # picks up the recording log
        for role in cls.train.ROLES:
            cls.train.run_task("nonastreda", 0, "A1", 0, role, ceilings=synthetic.TINY, skip_freeze=True)
        cls.results = {r: json.loads(cls.train.result_path("nonastreda", 0, "A1", 0, r).read_bytes())
                       for r in cls.train.ROLES}

    def refit(self, reported):
        epochs = {p: 1 for p in synthetic.TINY}
        return self.train.fit_and_forecast("nonastreda", 0, "A1", 0, "refit", self.fold, self.series, self.tails,
                                           self.labels, self.events, epochs, synthetic.TINY,
                                           report_labels=reported)[0]

    def test_reported_labels_change_no_forecast_and_no_weight(self):
        wrong = {e: 7.0 + i for i, e in enumerate(self.reported)}
        true, false = self.refit(self.reported), self.refit(wrong)
        self.assertEqual(true["weights_sha256"], false["weights_sha256"])
        for u in self.fold["test"]:
            for view, a in true["predictions"][u].items():
                b = false["predictions"][u][view]
                self.assertNotEqual(a["y"], b["y"])
                self.assertEqual({k: v for k, v in a.items() if k != "y"}, {k: v for k, v in b.items() if k != "y"})

    def test_a_second_fit_is_identical_and_a_checkpoint_reproduces_it(self):
        first = self.results["inner0"]
        again = self.train.fit_and_forecast("nonastreda", 0, "A1", 0, "inner0", self.fold, self.series, self.tails,
                                            self.labels, self.events, ceilings=synthetic.TINY)[0]
        again = json.loads(json.dumps(again))
        self.assertEqual(baseline.differences({k: first[k] for k in again if k != "history"},
                                              {k: v for k, v in again.items() if k != "history"}), [])
        path = self.train.result_path("nonastreda", 0, "A1", 0, "refit")
        core, conditions = self.wp09.reforecast.rebuild(self.results["refit"], torch.load(
            path.with_suffix(".pt"), weights_only=False), self.series)
        for u in self.fold["test"]:
            stored = self.results["refit"]["predictions"][u]["physical/natural"]
            got = self.wp09.reforecast.forecast(core, conditions, self.events, self.series, u,
                                                self.wp09.reforecast.views()["physical/natural"])
            np.testing.assert_allclose(got["mean"], stored["mean"], rtol=1e-12)
            np.testing.assert_allclose(got["hi"], stored["hi"], rtol=1e-12)

    def test_refit_log_shows_no_test_tool_error(self):
        shown = [m for t, m in self.log if t.endswith("/refit") and "prediction-tool MAE" not in m]
        self.assertTrue(any(baseline.HIDDEN in m for m in shown))
        self.assertFalse([m for t, m in self.log if t.endswith("/refit") and "prediction-tool" in m])
        self.assertTrue([m for t, m in self.log if t.endswith("/inner0") and "prediction-tool MAE" in m])

    def test_every_file_is_outside_the_submodule(self):
        self.assertEqual(submodule_state(), self.before)
        self.assertTrue(self.train.OUT.is_relative_to(self.out))
        self.assertTrue(self.wp09.score.REPORT.is_relative_to(self.out))
        self.assertTrue(self.wp09.recompute.FITS.is_relative_to(self.out))
        with self.assertRaisesRegex(ValueError, "inside the submodule"):
            baseline.connect(SUB / "artifacts/anything")

    def test_forecast_table_lists_sources_ages_and_no_future(self):
        from wp05.replay import View, replay

        u = self.fold["test"][0]
        packets = replay(self.events[u], View("physical"))[0]
        rows = seen.table(packets)
        self.assertEqual([r["event"] for r in rows],
                         self.results["refit"]["predictions"][u]["physical/natural"]["events"])
        self.assertEqual(rows[0]["I_source"], None)
        self.assertEqual((rows[2]["I_source"], rows[2]["arrived"]), (f"img-{u}-2", "FT"))
        self.assertAlmostEqual(rows[2]["I_age_s"], rows[2]["elapsed_s"] - rows[1]["elapsed_s"])
        self.assertEqual({r["independent_sources"] for r in rows if r["arrived"] == "FT"}, {1})
        self.assertFalse(any(r["interaction"] for r in rows))
        self.assertTrue(all(r[f"{k}_age_s"] is None or r[f"{k}_age_s"] >= 0 for r in rows for k in "FIT"))


class Checks(unittest.TestCase):
    def test_differences_find_every_kind_of_change(self):
        a = {"x": [1.0, 2.0, None], "n": {"id": "e1", "ok": True}, "wall_s": 3}
        self.assertEqual(baseline.differences(a, copy.deepcopy(a) | {"wall_s": 9}), [])
        cases = [({"x": [1.0, 2.0 + 1e-7, None]}, "/x/1"), ({"x": [1.0, 2.0]}, "/x"), ({"x": [1.0, 2.0, 0.0]}, "/x/2"),
                 ({"x": [1.0, float("nan"), None]}, "/x/1"), ({"n": {"id": "e2", "ok": True}}, "/n/id"),
                 ({"n": {"id": "e1", "ok": 1}}, "/n/ok"), ({"n": {"id": "e1"}}, "/n/ok"), ({"new": 1}, "/new")]
        for change, where in cases:
            found = baseline.differences(a, copy.deepcopy(a) | change)
            self.assertEqual([p for p, _ in found], [where], change)
            self.assertGreater(found[0][1], 0)

    def test_freeze_detects_changed_code_and_changed_features(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "cache.bin").write_bytes(b"features")
            code = "wp09/score.py"
            good = dict(code_sha256={code: baseline.file_sha(SUB / code)},
                        artifact_sha256={"cache.bin": baseline.file_sha(home / "cache.bin")})
            freeze = home / "freeze.json"
            freeze.write_text(json.dumps(good))
            self.assertEqual(baseline.verify_freeze(freeze, home), baseline.file_sha(freeze))
            (home / "cache.bin").write_bytes(b"other")
            with self.assertRaisesRegex(RuntimeError, "cache.bin"):
                baseline.verify_freeze(freeze, home)
            freeze.write_text(json.dumps(good | dict(code_sha256={code: "0"}, artifact_sha256={})))
            with self.assertRaisesRegex(RuntimeError, "score.py"):
                baseline.verify_freeze(freeze, home)


if __name__ == "__main__":
    unittest.main()
