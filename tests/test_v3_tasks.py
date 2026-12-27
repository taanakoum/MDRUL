"""The graph of all V3 stages and the program that works through it: who teaches whom, what is shared, what is left to do, what may be removed."""
import json
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import torch

from tests.test_v21_training import labels_of
from v3 import device
from v3.models.mdrul import settings
from v3.training import arms, excluded, keys, tasks
from v3.training.plan import SEQUENCE, How
from v21.data import synthetic
from v21.training.replays import Made, Replays

FIT, WATCH = ("T101", "T102", "T103", "T105", "T106"), ("T104",)
ARMS = dict(full={}, uniform=dict(how=dict(teacher_router="uniform")), spline=dict(set=dict(bins=8)), verified=dict(set=dict(endpoint="verified")),
            latent=dict(set=dict(branch_routing="latent")), none=dict(set=dict(utility="none", branches="N")))
ONE = tuple((n, 1) for n in ("P1", "P2", "P3", *SEQUENCE[1:]))


def configure(name):
    s, h, o = arms.build(ARMS[name])
    return s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8}), o


@lru_cache
def material(fold, role, rotations, seed, options):
    w = synthetic.workshop(7, seed=4, rate=14.0, extra=2)
    k = int(role[5:])
    fit, watch = (FIT, WATCH) if k == 0 else (("T101", "T102", "T103", "T104", "T106", "T107"), ("T105",))
    return Replays(Made(w), list(fit), labels_of(w, [*fit, *watch]), pool=2), watch, ("T107",)


class Graph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", configure):
            cls.whole = tasks.plan([tasks.run_of("full", 0, 0, "inner0")], material=material)
            cls.many = tasks.plan([tasks.run_of(a, 0, 0, f"inner{k}") for a in ARMS for k in (0, 1)], material=material)
            cls.uniform = tasks.plan([tasks.run_of("uniform", 0, 0, "inner0")], material=material)

    def by(self, plan, **k):
        return [t for t in plan.values() if all((t["run"] | t)[n] == v for n, v in k.items())]

    def test_every_teacher_never_saw_the_tool_it_judges(self):
        for name, t in self.whole.items():
            for n in t["needs"]:
                other = self.whole[n]
                self.assertTrue(set(t["left"]) <= set(other["left"]))
                if other["left"] != t["left"]:
                    self.assertEqual(len(other["left"]), len(t["left"]) + 1)
                    self.assertEqual(other["stage"], excluded.UNTIL[t["stage"]])

    def test_each_tool_left_out_once_and_teachers_of_teachers_only_with_enough_tools(self):
        left = {tuple(t["left"]) for t in self.whole.values()}
        self.assertEqual(sorted(left), sorted([(), *((u,) for u in FIT)]))     # five fit tools: a teacher keeps four, too few for teachers of its own
        for stage, until in excluded.UNTIL.items():
            t, = self.by(self.whole, stage=stage, left=[])
            judges = [self.whole[n] for n in t["needs"] if self.whole[n]["left"]]
            self.assertEqual(sorted(j["left"][0] for j in judges), sorted(FIT))
            self.assertEqual({j["stage"] for j in judges}, {until})

    def test_wear_paths_only_where_they_are_read(self):
        """A teacher up to P7c needs none; the teachers for the last router are trained to P9b and need them."""
        side, = self.by(self.whole, stage="P6b", left=[])
        self.assertEqual([self.whole[n]["stage"] for n in side["needs"]], ["P6a"])
        joint, = self.by(self.whole, stage="P9a", left=[])
        self.assertEqual(sorted(self.whole[n]["stage"] for n in joint["needs"]), ["P6b", "P8c"])
        with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", configure):
            f, out = tasks.facts(tasks.run_of("full", 0, 0, "inner0"), material=material).without("T101"), {}
            tasks.grow(f, "P7c", None, ("T101",), out, {})
            self.assertNotIn("P6b", {t["stage"] for t in out.values()})

    def test_equal_stages_of_different_runs_are_one_task(self):
        alone = {a: {k for k, t in self.many.items() if t["run"]["arm"] == a} for a in ARMS}
        self.assertTrue(alone["full"] and alone["spline"])
        first = {self.many[k]["stage"] for k in alone["spline"]}
        self.assertNotIn("P4", first)                                          # another decoder shares everything up to P7a
        self.assertIn("P7b", first)
        for t in self.many.values():
            self.assertTrue(all(n in self.many for n in t["needs"]))

    def test_the_names_are_those_of_the_courses(self):
        from v3.training.course import Course
        with mock.patch.object(keys, "code", lambda: "test"):
            for arm in ("full", "latent"):
                s, h, _ = configure(arm)
                data_, watch, _ = material(0, "inner1", 4, 0, "{}")
                course = Course(data_, watch, s, h, 0, log=lambda *_: None)
                self.assertTrue(set(course.keys.values()) <= set(self.many))

    def test_urgent_work_is_what_most_waits_for(self):
        first = tasks.urgency(self.many)
        for k, t in self.many.items():
            for n in t["needs"]:
                self.assertGreater(first[n], first[k])
        with self.assertRaises(ValueError):
            tasks.urgency(dict(a=dict(stage="P4", needs=["b"], left=[]), b=dict(stage="P4", needs=["a"], left=[])))

    def test_only_what_an_unfinished_run_needs_is_done(self):
        goal = next(k for k, t in self.whole.items() if t["stage"] == "forecasts")
        self.assertEqual(tasks.wanted(self.whole, {goal}), set())
        last = set(self.whole[goal]["needs"])
        self.assertEqual(tasks.wanted(self.whole, last), {goal})               # teachers of finished stages are not trained again
        self.assertEqual(len(tasks.wanted(self.whole, set())), len(self.whole))

    def test_a_plan_of_other_code_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(keys, "code", lambda: "test"):
                a = tasks.write(Path(d) / "plan.json.gz", self.whole)
                self.assertEqual(a, tasks.write(Path(d) / "again.json.gz", self.whole))
                self.assertEqual(tasks.read(Path(d) / "plan.json.gz"), self.whole)
            with mock.patch.object(keys, "code", lambda: "other"), self.assertRaises(ValueError):
                tasks.read(Path(d) / "plan.json.gz")


class Places(unittest.TestCase):
    def test_nothing_is_ever_stored_in_the_submodule(self):
        """On 2026-12-27 a script of ours built its folder from `sys.path[0]`, which is the submodule once `data.source` is imported."""
        from data.release import SUB
        for bad in (SUB, SUB / "store", str(SUB / "a" / ".." / "b")):
            with self.assertRaises(ValueError):
                keys.Disk(bad)
        with tempfile.TemporaryDirectory() as d:
            keys.Disk(d)


class Pretend(tasks.Worker):
    """Does no work but writes a stage file as the real one does."""
    broken, order_of = (), None

    def do(self, k):
        t = self.tasks[k]
        type(self).order_of.append(k)
        if t["stage"] in self.broken and t["left"]:
            raise ArithmeticError("made to fail")
        if t["stage"] == "forecasts":
            out = tasks.folder(t["run"], self.root)
            out.mkdir(parents=True, exist_ok=True)
            (out / "done.json").write_text("{}")
        else:
            with self.disk.lock(k):
                self.disk.save(k, dict(stage=t["stage"], key=k, fit=[], report={t["stage"]: dict(best_epoch=1)}))


class Work(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        for p in (mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", configure)):
            p.start()
            self.addCleanup(p.stop)
        self.plan = tasks.plan([tasks.run_of(a, 0, 0, "inner0") for a in ("full", "spline")], material=material)
        Pretend.order_of, Pretend.broken = [], ()

    def worker(self, **k):
        return Pretend(self.plan, self.folder.name, log=lambda *_: None, look_s=0.01, **k)

    def test_two_workers_finish_everything_once_and_in_order(self):
        a, b = self.worker(), self.worker()
        for _ in range(20):                                                    # turn by turn, as two processes would
            for w in (a, b):
                w.board.look()
                rows, left = w.ready()
                for k in w.order(rows)[:7]:
                    w.attempt(k)
        a.work()
        done = Pretend.order_of
        self.assertEqual(sorted(done), sorted(self.plan))
        for n, k in enumerate(done):
            self.assertTrue(all(done.index(m) < n for m in self.plan[k]["needs"]))
        again = self.worker()
        self.assertEqual(again.ready(), ([], 0))

    def test_a_failure_stops_only_what_depends_on_it(self):
        Pretend.broken = ("P7c",)                                              # the teachers for P8a fail; the student goes on to P7c
        w = self.worker()
        bad = w.work()
        self.assertEqual(bad, sum(t["stage"] == "P7c" and bool(t["left"]) for t in self.plan.values()))
        done = {self.plan[k]["stage"] for k in w.board.have if k in self.plan and not self.plan[k]["left"]}
        self.assertIn("P7c", done)
        self.assertNotIn("P8a", done)
        notes = list((Path(self.folder.name) / "failed").rglob("*.txt"))
        self.assertEqual(len(notes), bad)
        self.assertIn("made to fail", notes[0].read_text())
        before = len(Pretend.order_of)
        self.assertEqual(self.worker().work(), 0)                              # it is recorded and not repeated
        self.assertEqual(len(Pretend.order_of), before)

    def test_another_kind_of_device_leaves_the_task_alone(self):
        for t in self.plan.values():
            t["place"] = "v100"
        w = self.worker()
        rows, left = w.ready()
        self.assertEqual((rows, left > 0), ([], True))

    def test_sweeping_removes_teachers_that_nobody_waits_for_and_keeps_their_reports(self):
        w = self.worker()
        w.work()
        root = Path(self.folder.name)
        done = tasks.folder(tasks.run_of("spline", 0, 0, "inner0"), root) / "done.json"
        done.unlink()                                                          # one run is not finished, but its last stage is
        disk = keys.Disk(root / "stages")
        teachers = [k for k, t in self.plan.items() if t["left"]]
        kept = [k for k, t in self.plan.items() if not t["left"] and t["stage"] != "forecasts"]
        chain, stack = set(), [n for k, t in self.plan.items() if t["stage"] == "forecasts" and t["run"]["arm"] == "spline" for n in t["needs"]]
        while stack:
            k = stack.pop()
            if k not in chain:
                chain.add(k)
                stack.extend(self.plan[k]["needs"])
        number, size = tasks.sweep(self.plan, root)
        self.assertGreater(number, 0)
        self.assertGreater(size, 0)
        self.assertTrue(all(disk.has(k) for k in kept))
        self.assertEqual({k for k in teachers if disk.has(k)}, {k for k in teachers if k in chain})
        import gzip
        rows = [json.loads(x) for p in (root / "swept").glob("*.gz") for x in gzip.open(p, "rt")]
        self.assertEqual(len(rows), number)
        self.assertEqual(rows[0]["report"][rows[0]["stage"]]["best_epoch"], 1)
        again = self.worker()
        rows, left = again.ready()
        self.assertEqual(left, 1)                                              # only the missing forecasts, no teacher again


class Real(unittest.TestCase):
    """The worker trains what one uninterrupted course trains."""

    def test_the_worker_gives_the_numbers_of_one_course(self):
        from v3.training.course import Course

        until = ("P3", "P4", "P5a", "P5b.0")

        def short(name):
            s, h, o = arms.build({})
            return settings(), How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8, "stages": until, "trajectory": "none"}), o
        w_ = material(0, "inner0", 4, 0, "{}")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", short):
            run = tasks.run_of("full", 0, 0, "inner0")
            plan = tasks.plan([run], material=lambda *a: w_)
            self.assertEqual([t["stage"] for t in plan.values()], [*until, "forecasts"])
            goal = next(k for k, t in plan.items() if t["stage"] == "forecasts")
            del plan[goal]
            w = tasks.Worker(plan, d, log=lambda *_: None, material=lambda *a: w_, look_s=0.01)
            for _ in until:
                self.assertEqual(w.attempt(w.order(wanted_rows(w))[0]), "done", [p.read_text() for p in Path(d).rglob("failed/**/*.txt")])
            course = Course(w_[0], w_[1], *short("full")[:2], 0, log=lambda *_: None).run(until[-1])
            for k, v in course.net.state_dict().items():
                if torch.is_tensor(v):
                    self.assertTrue(torch.equal(v, w.course.net.state_dict()[k]), k)


def wanted_rows(w):
    have = w.board.have
    return sorted((-w.first[k], k) for k, t in w.tasks.items() if k not in have and all(n in have for n in t["needs"]))


if __name__ == "__main__":
    unittest.main()
