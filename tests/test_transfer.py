"""Adaptation reads the support only, changes only the allowed parts, and starts from the unchanged model."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import torch  # noqa: E402

from evaluation import transfer  # noqa: E402
from models.fusion import Architecture  # noqa: E402
from tests.test_training import ONE, cohort, quiet, roles  # noqa: E402
from training import refit  # noqa: E402
from training.arms import Arm  # noqa: E402
from training.trainer import Fit  # noqa: E402


class Adaptation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c, lab, _ = cohort(10)
        arm = Arm("x", "A1", "", Architecture(wear="level", interaction="attention", reliability="source_aware"), dict(wear=0.5))
        fit = Fit(arm, cls.c, lab, roles(cls.c), ceilings=ONE, log=quiet)
        fit.train()
        cls.saved, cls.tool = refit.checkpoint(fit), roles(cls.c)["predict"][0]
        cls.wear = {e: w for e, w in lab.wear.items() if e.split("/")[0] == cls.tool}

    def go(self, level, wear=None, **k):
        return transfer.adapt(self.saved, self.c, self.tool, wear or self.wear, level, 5, **k)

    def test_scored_passes_follow_the_support_after_a_gap(self):
        r = self.go("L0")
        passes = [[int(e.split("/p")[1]) for e in r[k]] for k in ("support", "scored")]
        self.assertEqual(passes, [[1, 2, 3, 4, 5], [8, 9, 10]])
        self.assertEqual((r["after"], r["parameters"]), (r["before"], 0))

    def test_later_readings_never_influence_the_adaptation(self):
        wrong = {e: w if int(e.split("/p")[1]) <= 5 else 9999.0 for e, w in self.wear.items()}
        for level in ("L1", "L2", "L4"):
            a, b = self.go(level, steps=2), self.go(level, wrong, steps=2)
            self.assertEqual(a["after"], b["after"], level)
            self.assertNotEqual(a["after"]["wear"], a["before"]["wear"], level)

    def test_each_level_changes_only_its_own_parts(self):
        sizes = {}
        for level in ("L2", "L3", "L4"):
            fit = refit.restore(self.saved, self.c)
            _, parameters = transfer.trainable(fit, level, 0)
            free = {n for n, p in fit.model.named_parameters() if p.requires_grad}
            sizes[level] = sum(p.numel() for p in parameters)
            allowed = dict(L2=("evidence.adapters.",), L3=("evidence.adapters.", "evidence.trust."), L4=("parametrizations",))[level]
            self.assertTrue(free and all(any(a in n for a in allowed) for n in free), (level, free))
            self.assertEqual(sum(p.numel() for p in fit.model.parameters() if p.requires_grad), sizes[level])
        self.assertLess(sizes["L4"], sizes["L2"])
        self.assertLess(sizes["L2"], sizes["L3"])

    def test_a_low_rank_part_starts_without_any_effect(self):
        same = self.go("L4", steps=0)
        for a, b in zip(same["before"]["mean"], same["after"]["mean"]):
            self.assertAlmostEqual(a, b, delta=1e-6 * abs(a))

    def test_an_infinite_penalty_keeps_the_model(self):
        free, held = (self.go("L2", steps=3, prox=x)["after"]["wear"] for x in (0.0, 1e9))
        start = self.go("L0")["after"]["wear"]
        far = lambda w: sum(abs(a[0] - b[0]) for a, b in zip(w, start))  # noqa: E731
        self.assertLess(far(held), far(free))

    def test_refusals(self):
        with self.assertRaises(PermissionError):
            self.go("L5")
        with self.assertRaisesRegex(ValueError, "trained the model"):
            transfer.choose([(self.saved, self.c, self.saved["roles"]["fit"][0], {})], "L2", 5, [(1, 0.1)])
        best = transfer.choose([(self.saved, self.c, self.tool, self.wear)], "L2", 5, [(0, 1.0), (1, 0.1)])
        self.assertEqual(best["episodes"], 1)


if __name__ == "__main__":
    unittest.main()
