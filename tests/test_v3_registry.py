"""The program around the training: what a plan costs, what travels between the cluster and the laptop, failures, and the choice of devices."""
import hashlib
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import torch

from experiments import registry
from tests.test_v3_tasks import Pretend, configure, material
from v3 import device
from v3.training import arms, keys, tasks
from v3.training.plan import CEILING, SEQUENCE, TEACHER

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def results(root):
    """A small results folder: one finished run, one that is being written, one failure."""
    a, b = root / "arms/abc/full/seed0/outer0-inner0", root / "arms/abc/full/seed0/outer0-inner1"
    for p in (a, b):
        p.mkdir(parents=True)
        (p / "forecasts.npz").write_bytes(b"numbers of " + p.name.encode())
    (a / "done.json").write_text("{}")
    (root / "failed/abc").mkdir(parents=True)
    (root / "failed/abc/x.txt").write_text("first failure")
    (root / "exposure.md").write_text("| 2026-12-27 10:00 | c | d | a look on the cluster |\n", encoding="utf8", newline="\n")
    (root / "stages/ab").mkdir(parents=True)
    (root / "stages/ab/abcd.pt").write_bytes(b"network")
    return a, b


class Travel(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.there, self.here = Path(self.d.name) / "there", Path(self.d.name) / "here"
        self.a, self.b = results(self.there)
        self.ledger = Path(self.d.name) / "ledger.md"
        self.ledger.write_text("| earlier |\n", encoding="utf8", newline="\n")

    def tearDown(self):
        self.d.cleanup()

    def bring(self, pack):
        return registry.unpack(pack, self.here, self.ledger, log=lambda *_: None)

    def test_finished_results_arrive_once_and_networks_stay(self):
        pack = registry.collect(self.there, log=lambda *_: None)
        self.assertEqual(self.bring(pack), 3)                                  # forecasts, done, failure; the ledger line goes elsewhere
        self.assertEqual((self.here / self.a.relative_to(self.there) / "forecasts.npz").read_bytes(), (self.a / "forecasts.npz").read_bytes())
        self.assertFalse((self.here / self.b.relative_to(self.there)).exists())  # it was being written
        self.assertFalse((self.here / "stages").exists())
        self.assertEqual(self.ledger.read_text(encoding="utf8").count("a look on the cluster"), 1)
        self.assertEqual(self.bring(pack), 0)
        self.assertEqual(self.ledger.read_text(encoding="utf8").count("a look on the cluster"), 1)
        self.assertIsNone(registry.collect(self.there, log=lambda *_: None))
        (self.b / "done.json").write_text("{}")
        with mock.patch.object(registry.time, "strftime", lambda *_: "later"):
            later = registry.collect(self.there, log=lambda *_: None)
        self.assertEqual(self.bring(later), 2)

    def test_damage_and_replacement_are_refused(self):
        pack = registry.collect(self.there, log=lambda *_: None)
        whole = pack.read_bytes()
        pack.write_bytes(whole[:-1] + b"x")
        with self.assertRaises(ValueError):
            self.bring(pack)
        pack.write_bytes(whole)
        to = self.here / self.a.relative_to(self.there) / "forecasts.npz"
        to.parent.mkdir(parents=True)
        to.write_bytes(b"other numbers")
        with self.assertRaises(ValueError):
            self.bring(pack)
        self.assertEqual(to.read_bytes(), b"other numbers")

    def test_a_second_failure_lies_beside_the_first(self):
        self.bring(registry.collect(self.there, log=lambda *_: None))
        (self.there / "failed/abc/x.txt").write_text("second failure")
        with mock.patch.object(registry.time, "strftime", lambda *_: "later"):
            self.bring(registry.collect(self.there, log=lambda *_: None))
        self.assertEqual({p.read_text() for p in (self.here / "failed/abc").iterdir()}, {"first failure", "second failure"})

    def test_names_outside_the_folder_are_refused(self):
        for bad in ("../out.txt", "/out.txt", "a/../../out.txt", "C:/out.txt"):
            pack = Path(self.d.name) / "bad.tar"
            with tarfile.open(pack, "w") as tar:
                for n, text in (("sha256.json", json.dumps({bad: hashlib.sha256(b"x").hexdigest()})),):
                    p = Path(self.d.name) / "one"
                    p.write_text(text)
                    tar.add(p, n)
            Path(f"{pack}.sha256").write_text(hashlib.sha256(pack.read_bytes()).hexdigest() + "  bad.tar\n")
            with self.assertRaises(ValueError):
                self.bring(pack)


class Failures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", configure):
            cls.plan = tasks.plan([tasks.run_of("none", 0, 0, "inner0")], material=material)

    def worker(self, d, raises, times):
        left = [times]

        class Sometimes(Pretend):
            order_of = []

            def do(self, k):
                if left[0]:
                    left[0] -= 1
                    raise raises
                super().do(k)
        return Sometimes(self.plan, d, log=lambda *_: None, look_s=0.0)

    def test_a_full_card_is_no_failure_of_the_stage(self):
        with mock.patch.object(keys, "code", lambda: "test"):
            with tempfile.TemporaryDirectory() as d:
                w = self.worker(d, torch.cuda.OutOfMemoryError("full"), 3)
                self.assertEqual(w.work(), 0)
                self.assertFalse((Path(d) / "failed").exists())
                self.assertEqual(len(w.board.have), len(self.plan))
            with tempfile.TemporaryDirectory() as d:                          # a stage that never fits is one
                w = self.worker(d, torch.cuda.OutOfMemoryError("full"), 10**6)
                self.assertGreater(w.work(), 0)

    def test_failures_can_be_tried_again_and_their_records_stay(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(keys, "code", lambda: "test"):
            self.assertEqual(self.worker(d, ArithmeticError("made to fail"), 1).work(), 1)
            self.assertEqual(self.worker(d, None, 0).work(), 0)               # it stays failed, nothing else is reached
            self.assertEqual(tasks.again(d), 1)
            self.assertEqual(len(list(Path(d).glob("failed/test/tried-*/*.txt"))), 1)
            w = self.worker(d, None, 0)
            self.assertEqual(w.work(), 0)
            self.assertEqual(len(w.board.have), len(self.plan))
            lock = Path(d) / "stages/ab/x.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.touch()
            with self.assertRaises(RuntimeError):
                tasks.again(d)


class Devices(unittest.TestCase):
    def test_a_course_finds_the_stages_of_another_device(self):
        """The study of the policies runs on processors and reads networks that were trained on cards."""
        from v3.training.course import Course

        s, h, _ = configure("full")
        data_, watch, _ = material(0, "inner0", 4, 0, "{}")
        with mock.patch.object(keys, "code", lambda: "test"):
            with mock.patch.object(device, "tag", lambda: "v100"):
                there = Course(data_, watch, s, h, 0, log=lambda *_: None).keys
            places = {k: "v100" for k in there}
            here = Course(data_, watch, s, h, 0, log=lambda *_: None)
            self.assertNotEqual(here.keys, there)
            self.assertEqual(Course(data_, watch, s, h, 0, log=lambda *_: None, places=places).keys, there)

    def test_estimate_by_hand(self):
        run = tasks.run_of("full", 0, 0, "inner0")
        plan = dict(a=dict(stage="P4", needs=[], left=["T1"], run=run, place="v100"), b=dict(stage="P4", needs=["a"], left=[], run=run, place="v100"),
                    c=dict(stage="forecasts", needs=["b"], left=[], run=run, place="cpu"))
        rows, chain = tasks.estimate(plan, dict(P4=3600.0, forecasts=1800.0), dict(v100=2))
        teacher = TEACHER["P4"] / (0.5 * CEILING["P4"])
        self.assertAlmostEqual(rows["v100"]["process_hours"], 1 + teacher)
        self.assertAlmostEqual(rows["v100"]["device_hours"], (1 + teacher) / 2)
        self.assertAlmostEqual(rows["cpu"]["device_hours"], 0.5)
        self.assertAlmostEqual(chain, 1.5 + teacher)

    def test_the_placement_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.yaml"
            self.assertEqual(registry.placement(p)["places"], {})
            p.write_text("places: {P4: v100, forecasts: cpu}\nseconds: {P4: 12.5}\nworkers: {v100: 10}\n")
            got = registry.placement(p)
            self.assertEqual((got["places"], got["seconds"]["P4"], got["seconds"]["P9c"], got["workers"]), (dict(P4="v100", forecasts="cpu"), 12.5, 60.0, dict(v100=10)))
            p.write_text("places: {P44: v100}\n")
            with self.assertRaises(ValueError):
                registry.placement(p)

    def test_what_the_benchmark_concludes(self):
        """Measurements made by hand: a card with four processes does P4 as fast as forty processors and P7b only as fast as four."""
        bench = script("v3_bench")
        stage = lambda update, n: dict(whole=1.0 + 3 * update, loops={}, peak_mb=100.0) | dict(loops={n: dict(per_epoch=4, steps=[update] * 3, monitor=[0.0], ceiling=50, loop=3 * update, updates=3)})  # noqa: E731
        epochs = {k: 10 for k in CEILING}
        row = stage(2.0, "P4")
        self.assertAlmostEqual(bench.stage_seconds(row, epochs), 1.0 + 10 * 4 * 2.0)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(bench, "home", lambda: Path(d)):
            for tag, n, slow, label in (("cpu", 1, dict(P4=40.0, P7b=4.0), "plain"), ("v100", 1, dict(P4=2.0, P7b=4.0), "plain"), ("v100", 4, dict(P4=4.0, P7b=4.0), "mps")):
                place = Path(d) / f"{tag}-{n}"
                place.mkdir()
                for k in range(n):
                    got = dict(arm="full", workers=n, label=label, device=tag, tag=tag, threads=1, code="c" * 64, memory_mb=1.0, stages={s: stage(slow[s], s) for s in ("P4", "P7b")})
                    (place / f"done-{k}.json").write_text(json.dumps(got))
            with mock.patch("builtins.print"):
                bench.choose(None)
            got = registry.placement(Path(d) / "placement.yaml")
        self.assertEqual(got["places"], dict(P4="v100", P7b="cpu", forecasts="cpu"))
        self.assertEqual(got["workers"]["v100"], 4)
        self.assertLess(got["seconds"]["P7b"], got["seconds"]["P4"] * 2)

    def test_a_benchmark_that_is_cut_short_still_counts(self):
        """The time limit ended the measurement with four processes in P7b: P4 counts, and P7b comes from the next best one that has it."""
        bench = script("v3_bench")
        stage = lambda update, n: dict(whole=3 * update, loops={n: dict(per_epoch=4, steps=[update] * 3, monitor=[0.0], ceiling=5, loop=3 * update, updates=3)}, peak_mb=1.0)  # noqa: E731
        with tempfile.TemporaryDirectory() as d, mock.patch.object(bench, "home", lambda: Path(d)):
            def put(tag, n, times, late=()):
                (Path(d) / f"{tag}-{n}").mkdir()
                for k in range(n):
                    stages = {s: stage(v, s) for s, v in times.items() if not (k in late and s == "P7b")}
                    (Path(d) / f"{tag}-{n}" / f"done-{k}.json").write_text(json.dumps(dict(workers=n, label="mps", tag=tag, threads=1, code="c", memory_mb=1.0, stages=stages)))
            put("cpu", 1, dict(P4=40.0, P7b=40.0)), put("v100", 1, dict(P4=2.0, P7b=3.0)), put("v100", 4, dict(P4=4.0, P7b=4.0), late=(1, 3))
            self.assertEqual([sorted(r[0]["stages"]) for r in bench.read(d)], [["P4", "P7b"], ["P4", "P7b"], ["P4"]])
            with mock.patch("builtins.print"):
                bench.choose(None)
            got = registry.placement(Path(d) / "placement.yaml")
            self.assertEqual(got["workers"]["v100"], 4)
            self.assertEqual(set(got["places"]), {"P4", "P7b", "forecasts"})
            (Path(d) / "v100-1" / "done-0.json").unlink()                          # now nobody measured P7b on the card: say so, never guess
            with mock.patch("builtins.print"), self.assertRaises(SystemExit):
                bench.choose(None)

    def test_every_stage_has_a_place_in_the_sequence(self):
        self.assertEqual([s for s in registry.STAGES if s in SEQUENCE], list(SEQUENCE))


if __name__ == "__main__":
    unittest.main()
