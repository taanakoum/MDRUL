"""Registry, role runner and job planner on small synthetic tools: sealed refits, resume, median epochs, reload."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import torch  # noqa: E402

from models.fusion import Architecture  # noqa: E402
from tests.test_training import ONE, cohort, quiet  # noqa: E402
from training import jobs, refit  # noqa: E402
from training.arms import Arm, load, waves  # noqa: E402


def setUpModule():
    torch.set_num_threads(1)


class Registry(unittest.TestCase):
    def test_every_arm_has_one_registered_parent_and_one_change(self):
        arms = load()
        self.assertEqual({a.parent for a in arms.values()} - set(arms), {"wp09"})
        fields = ("stages", "joint_hmm_rate", "damaged", "text", "endpoint", "pretrain")
        for name, a in arms.items():
            if a.parent not in arms:
                continue
            p = arms[a.parent]
            changed = {k for k, v in vars(a.architecture).items() if v != getattr(p.architecture, k)}
            changed |= {k for k in fields if getattr(a, k) != getattr(p, k)}
            changed |= {k for k in {*a.weights, *p.weights} if a.w(k) != p.w(k)}
            self.assertEqual(len(changed), 1, (name, changed))  # a head and its own loss share one name

    def test_the_first_arms_are_the_original_controls(self):
        arms = load()
        self.assertEqual(arms["wp09_A1"].architecture, Architecture())
        self.assertEqual(arms["wp09_A0"].architecture, Architecture(fusion="F0"))
        self.assertEqual((arms["m1_physical"].parent, arms["m1_zero"].parent), ("wp09_A1", "wp09_A1"))

    def test_an_arm_is_never_planned_before_its_parent_or_without_approval(self):
        meta, arms = waves(), load()
        for name, a in arms.items():
            if a.parent in arms:
                self.assertLessEqual(meta[a.parent]["wave"], meta[name]["wave"], name)
            self.assertEqual(meta[name]["approval"], bool(a.pretrain), name)
        with self.assertRaises(PermissionError):
            jobs.choose(names=["m7_force"])
        self.assertEqual(jobs.choose(names=["m7_force"], approved=True), ["m7_force"])

    def test_every_architecture_can_be_built_within_the_size_budget(self):
        from models.fusion import Evidence
        from models.mdrul import MDRUL
        from models.observation import fit_standard

        sizes = {}
        for name, a in load().items():
            w = a.architecture.width
            m = fit_standard({"u": {"n": torch.randn(9, w)}}, ["u"])
            sizes[name] = sum(p.numel() for p in MDRUL(a.architecture, Evidence(a.architecture, 100.0), m, 1000.0).parameters())
        self.assertLess(max(sizes.values()), 450_000, sizes)
        self.assertEqual(sizes["m1_zero"], sizes["m1_physical"])
        self.assertEqual(sizes["m4_zero"], sizes["m4_latest"])


class Reach(unittest.TestCase):
    """A part that cannot change the forecast would make its arm a repeat of the parent with another random start."""

    def test_every_added_part_of_every_arm_reaches_the_forecast(self):
        from models.fusion import Evidence
        from tests.fixtures import tools as fx

        data = fx.tools()
        a, views, seen = fx.assets(data), fx.packets(data), set()
        for name, arm in load().items():
            arch = arm.architecture
            if arch in seen or arch.reference:  # the early-reference arm adds no part
                continue
            seen.add(arch)
            torch.manual_seed(0)
            e = Evidence(arch).eval()

            def batch(v):
                b = fx._located(fx.batch(v, a), arch.location == "baseline")
                b["chips"] = torch.randn(b["chips"].shape)
                return b
            e.fit_scales({u: batch([v]) for u, v in views.items()}, sorted(data))
            b = batch(list(views.values()))
            out = e(b, b["c_event"])
            total = out["direct"].square().sum()
            if "observation" in out:
                total = total + out["observation"].square().sum()
            total.backward()
            idle = {m for m in ("physical", "chips", "parts", "trust", "interaction_block", "bottleneck_block")
                    if getattr(e, m) is not None and not any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(e, m).parameters())}
            if arch.bypass == "zero":
                idle.discard("physical")
            if arch.interaction == "zero":
                idle -= {"interaction_block", "parts"}
            self.assertEqual(idle, set(), name)
            if arch.private != "none":
                for m in range(3):  # force, photo and text
                    self.assertGreater(float(e.parts.shared[m][0].weight.grad.abs().sum()), 0, (name, m))


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.lab, _ = cohort(8)
        cls.asked = []

        def labels(dataset, name, tools, events, version="released"):
            cls.asked.append(sorted(tools))
            return cls.lab.only(tools, events)
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        for target, value in (("runs", lambda: Path(cls.folder.name)), ("features_sha256", lambda: "0" * 64)):
            p = mock.patch.object(refit, target, value)
            p.start()
            cls.addClassCleanup(p.stop)
        for module, target, value in ((refit.features, "cohort", lambda k, **_: cls.c), (refit.cohorts, "labels", labels)):
            p = mock.patch.object(module, target, value)
            p.start()
            cls.addClassCleanup(p.stop)
        cls.arms = {"x": Arm("x", "wp09_A1", "test", Architecture(bypass="absolute", wear="level"), dict(wear=0.5))}
        cls.n = len(cls.c.fold["inner"])
        p = mock.patch.dict(refit.wp09.P, phase_ceilings={k: ONE[k] for k in ("fusion", "hmm", "expert", "joint")})
        p.start()
        cls.addClassCleanup(p.stop)

    def go(self, role):
        return refit.run("x", 0, role, rotations=self.n, arms=self.arms, log=quiet)

    def test_a_configuration_from_inner_fits_to_sealed_refit(self):
        test = set(self.c.fold["test"])
        with self.assertRaises(FileNotFoundError):
            self.go("refit")
        for role in refit.inner_roles(self.n):
            self.assertIn("done", self.go(role))
        self.assertEqual(self.go("inner0"), "skipped")
        config = refit.config_sha256(self.arms["x"], 0, self.n)
        inner = refit.inner_results("x", 0, 0, self.n, config)
        self.assertEqual(sorted(u for r in inner for u in r["query_scope"]),
                         sorted(u for v in self.c.fold["inner"] for u in v["validation"]))
        for r in inner:
            self.assertFalse(set(r["query_scope"]) & (set(r["fit_scope"]) | set(r["monitor_scope"])))
            self.assertTrue(all(p["y"] for v in r["predictions"].values() for p in v.values()))
        self.assertIn("done", self.go("refit"))
        self.assertFalse(any(test & set(tools) for tools in self.asked))  # test labels were never requested
        out = json.loads(refit.location("x", 0, 0, "refit", self.n).read_bytes())
        self.assertEqual((set(out["query_scope"]), out["monitor_scope"]), (test, []))
        self.assertEqual(out["epochs"], refit.median_epochs(inner))
        text = json.dumps(out)
        self.assertNotIn('"y"', text)
        self.assertNotIn("wear_truth", text)
        self.assertFalse(test & set(out["diagnostics"]["tools"]))
        self.assertEqual(out["predictions_sha256"], refit.sha(out["predictions"]))
        # the saved checkpoint gives the same forecasts without any training or label
        saved = torch.load(refit.location("x", 0, 0, "refit", self.n).with_suffix(".pt"), weights_only=True)
        again = refit.restore(saved, self.c).predict(large=True)
        self.assertEqual(json.loads(json.dumps(again)), out["predictions"])
        self.assertEqual(list(Path(self.folder.name).rglob("*.lock")), [])
        # a changed setting is a new configuration: old results no longer count
        other = {"x": Arm("x", "wp09_A1", "test", Architecture(bypass="absolute", wear="level"), dict(wear=0.4))}
        with self.assertRaisesRegex(RuntimeError, "another configuration"):
            refit.run("x", 0, "refit", rotations=self.n, arms=other, log=quiet)

    def test_older_results_count_only_when_the_new_code_gave_the_same_bits(self):
        from scripts.check_code_change import compare

        rows = [dict(old_config="a", new_config="b"), dict(old_config="b", new_config="c"), dict(old_config="x", new_config="y")]
        path = Path(self.folder.name) / "equal.json"
        path.write_text(json.dumps(rows))
        with mock.patch.object(refit, "EQUAL", path):
            self.assertEqual([refit.accepted(k) for k in "cbay"], [{"a", "b", "c"}, {"a", "b"}, {"a"}, {"x", "y"}])
            result = Path(self.folder.name) / "r.json"
            result.write_text(json.dumps(dict(config_sha256="a")))
            self.assertTrue(refit.finished(result, "c"))
            self.assertFalse(refit.finished(result, "y"))
        old = dict(weights_sha256="1", predictions_sha256="2", features_sha256="3", fit_scope=[], monitor_scope=[], query_scope=[],
                   history=dict(fusion=dict(curve=[1.0], best_epoch=1, wall_s=5.0)))
        slower = {**old, "history": dict(fusion=dict(curve=[1.0], best_epoch=1, wall_s=9.0))}
        other = {**old, "weights_sha256": "9", "history": dict(fusion=dict(curve=[1.0000001], best_epoch=1, wall_s=5.0))}
        self.assertEqual((compare(old, slower), compare(old, other)), ([], ["weights_sha256", "history"]))

    def test_a_locked_role_is_not_run_twice(self):
        with refit.Lock(refit.location("x", 7, 0, "inner0", self.n)), self.assertRaises(FileExistsError):
            refit.run("x", 7, "inner0", rotations=self.n, arms=self.arms, log=quiet)


class Plan(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        p = mock.patch.object(refit, "runs", lambda: Path(folder.name))
        p.start()
        self.addCleanup(p.stop)

    def test_refits_start_after_their_own_inner_fits_and_a_failure_stops_only_its_own_refit(self):
        p = jobs.plan(["a", "b"], "one", 2, [0], 4, True, folds=[0, 1])
        self.assertEqual((p["fits"], [len(e) for e in p["elements"]]), (20, [2, 2]))
        with self.assertRaises(FileExistsError):
            jobs.plan(["a"], "one", 1, [0], 4, True)
        seen = []

        def call(arm, k, s, role, rotations):
            seen.append((arm, k, role))
            return int((arm, k, role) == ("b", 1, "inner2"))
        failed = [jobs.run("one", i, 3, call) for i in (0, 1)]
        self.assertEqual(sum(failed, []), [("b", 1, 0, "inner2")])
        self.assertNotIn(("b", 1, "refit"), seen)
        self.assertEqual(len(seen), 19)
        for i, (a, k, role) in enumerate(seen):
            if role == "refit":
                self.assertEqual(len([x for x in seen[:i] if x[:2] == (a, k)]), 4)

    def test_medians_round_half_up(self):
        r = [dict(history=dict(fusion=dict(best_epoch=e), pretraining={})) for e in (3, 4, 5, 6)]
        self.assertEqual(refit.median_epochs(r), {"fusion": 5})


if __name__ == "__main__":
    unittest.main()
