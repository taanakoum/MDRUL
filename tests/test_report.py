"""Tables from made-up forecasts with known errors, and the lock between forecasts and test labels."""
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
import numpy as np  # noqa: E402

from evaluation import metrics, recompute, report, stress  # noqa: E402
from evaluation.metrics import Mixture  # noqa: E402
from tests.test_training import cohort  # noqa: E402
from training import refit  # noqa: E402
from training.arms import load  # noqa: E402

VIEWS = ("physical/natural", "physical/permanent/F", "feed/block/5/3/F")


def record(series, true, factor, truth=True):
    """A forecast that is `factor` times the true value everywhere."""
    ids = [str(e) for e in series.ids]
    y = np.array([true[e] for e in ids])
    mu, sd = np.repeat(np.log(factor * y / 100)[:, None] - 0.02, 4, 1), np.full((len(y), 4), 0.2)
    w = np.full((len(y), 4), 0.25)
    m = Mixture(w, mu, sd)
    p = dict(events=ids, tau_s=series.tau.tolist(), mean=(factor * y).tolist(), passage=(factor * y).tolist(),
             lo=m.quantile(0.05).tolist(), q10=m.quantile(0.1).tolist(), median=m.quantile(0.5).tolist(), hi=m.quantile(0.95).tolist(),
             gamma=w.tolist(), mu=mu.tolist(), sd=sd.tolist(), trust=[[0.8, 0.0, 0.8]] * len(y), realized=["FT"] * len(y))
    return {**p, "y": y.tolist()} if truth else p


class Tables(unittest.TestCase):
    factor = {"wp09_A1": 1.2, "m1_physical": 1.1}

    @classmethod
    def setUpClass(cls):
        cls.c, cls.lab, _ = cohort(10)
        cls.n = len(cls.c.fold["inner"])
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        root = Path(cls.folder.name)
        patches = [(refit, "runs", lambda: root), (refit, "features_sha256", lambda: "0" * 64),
                   (report.features, "cohort", lambda k, **_: cls.c),
                   (report.cohorts, "labels", lambda d, n, tools, events, version="released": cls.lab.only(tools, events)),
                   (report, "FROZEN", root / "frozen.json"), (report, "ROOT", root)]
        for module, name, value in patches:
            p = mock.patch.object(module, name, value)
            p.start()
            cls.addClassCleanup(p.stop)
        (root / "docs").mkdir()
        (root / "docs/EXPOSURE.md").write_text("start\n", encoding="utf8")
        cls.root = root
        for arm, f in cls.factor.items():
            config = refit.config_sha256(load()[arm], 0, cls.n)
            for role in [*refit.inner_roles(cls.n), "refit"]:
                r = refit.roles("nonastreda", cls.c.fold, 0, role)
                pred = {u: {v: record(cls.c.series[u], cls.lab.eligible, f + 0.1 * (v != VIEWS[0]), role != "refit") for v in VIEWS}
                        for u in r["predict"]}
                diag = dict(parameters=dict(all=1), tools={"S": dict(eligible=None, interactions=2)})
                refit.write(refit.location(arm, 0, 0, role, cls.n), dict(
                    run_id=f"{arm}-{role}", config_sha256=config, commit="c", role=role, fit_scope=r["fit"], monitor_scope=r["monitor"],
                    query_scope=r["predict"], predictions=pred, predictions_sha256=refit.sha(pred), device="cpu", wall_s=1.0, warnings=[],
                    diagnostics=diag, history={}, lifetime=dict(mu=3.0, sigma=0.3, longest_s=3000.0)))

    def test_screen_reports_known_errors_and_the_right_parent(self):
        out = report.screen(["wp09_A1", "m1_physical"], rotations=self.n, folds=(0,))
        json.dumps(out)
        a, b = out["arms"]["wp09_A1"], out["arms"]["m1_physical"]
        tools = [u for v in self.c.fold["inner"] for u in v["validation"]]
        true = {u: np.mean([self.lab.eligible[str(e)] for e in self.c.series[u].ids]) for u in tools}
        self.assertAlmostEqual(a["raw"]["mean"], 0.2 * np.mean(list(true.values())), places=6)
        self.assertAlmostEqual(b["raw"]["mean"], 0.1 * np.mean(list(true.values())), places=6)
        self.assertEqual((b["raw"]["tools"], b["parent"]), (len(tools), "wp09_A1"))
        self.assertTrue(b["accuracy_screen"]["passes"])
        self.assertAlmostEqual(b["accuracy_screen"]["relative_mae"], -0.5, places=6)
        self.assertAlmostEqual(b["degradation_s"], 0.1 * np.mean(list(true.values())), places=6)
        self.assertEqual(set(out["controls"]) >= {"constant", "elapsed_life", "age_only"}, True)
        self.assertIn("m1_physical", report.text(out))
        for n, v in out["controls"].items():
            self.assertGreater(v["filter_existing_m3"], 0, n)
        # elapsed life already counts down with time, so the filter cannot change it before it reaches zero
        self.assertAlmostEqual(out["controls"]["elapsed_life"]["filter_existing_m3"], out["controls"]["elapsed_life"]["mean"], places=6)
        self.assertLess(recompute.check(out), 1e-9)
        out["arms"]["wp09_A1"]["scores"]["nll"] += 1e-3
        self.assertGreater(recompute.check(out), 1e-5)

    def test_a_gain_is_compared_with_the_noise_between_seeds(self):
        out = report.screen(["wp09_A1", "m1_physical"], rotations=self.n, folds=(0,))
        self.assertIsNone(out["seed_noise"])
        self.assertIsNone(out["arms"]["m1_physical"]["gain_above_seed_noise"])
        self.assertIn("not measured", report.text(out))
        arm, *extra = refit.settings()["noise"]["arm"], *refit.settings()["noise"]["seeds"]
        for factors, above in (((1.18, 1.22), True), ((1.05, 1.2), False)):  # the arm itself gains half of the error
            for seed, f in zip(extra, factors):
                config = refit.config_sha256(load()[arm], seed, self.n)
                for role in refit.inner_roles(self.n):
                    r = json.loads(refit.location(arm, 0, 0, role, self.n).read_bytes())
                    r["config_sha256"] = config
                    r["predictions"] = {u: {v: record(self.c.series[u], self.lab.eligible, f) for v in VIEWS} for u in r["predictions"]}
                    path = refit.location(arm, 0, seed, role, self.n)
                    refit.write(path, r)
                    self.addCleanup(path.unlink, missing_ok=True)
            out = report.screen(["wp09_A1", "m1_physical"], rotations=self.n, folds=(0,))
            self.assertAlmostEqual(out["seed_noise"]["largest"], max(
                abs(a / b - 1) for b, a in ((0.2, factors[0] - 1), (0.2, factors[1] - 1), (factors[0] - 1, factors[1] - 1))), places=6)
            self.assertIs(out["arms"]["m1_physical"]["gain_above_seed_noise"], above)
            self.assertTrue(out["arms"]["m1_physical"]["accuracy_screen"]["passes"])  # the registered gate is untouched
            json.dumps(out)

    def test_any_two_arms_are_compared_beside_the_seed_noise(self):
        arm, *extra = refit.settings()["noise"]["arm"], *refit.settings()["noise"]["seeds"]
        for seed, f in zip(extra, (1.18, 1.22)):
            for role in refit.inner_roles(self.n):
                r = json.loads(refit.location(arm, 0, 0, role, self.n).read_bytes())
                r["config_sha256"] = refit.config_sha256(load()[arm], seed, self.n)
                r["predictions"] = {u: {v: record(self.c.series[u], self.lab.eligible, f) for v in VIEWS} for u in r["predictions"]}
                path = refit.location(arm, 0, seed, role, self.n)
                refit.write(path, r)
                self.addCleanup(path.unlink, missing_ok=True)
        out = report.pairs(["m1_physical:wp09_A1", "wp09_A1:m1_physical"], rotations=self.n, folds=(0,))
        a, b = out["pairs"].values()
        self.assertAlmostEqual(a["raw"]["relative"], -0.5, places=6)
        self.assertAlmostEqual(b["raw"]["relative"], 1.0, places=6)
        self.assertEqual((a["raw"]["improved"], b["raw"]["improved"]), (a["raw"]["tools"], 0))
        self.assertAlmostEqual(out["seed_noise"]["raw"], 0.04 / 0.18, places=6)
        self.assertIn("`m1_physical` - `wp09_A1`", report.pairs_text(json.loads(json.dumps(out))))

    def test_the_damage_table_gives_known_rises_and_keeps_unfamiliar_damage_apart(self):
        factor = {"force/noise": 1.3, "force/drift": 1.5, "image/blur": 1.1}
        for role in refit.inner_roles(self.n):
            path = refit.location("m1_physical", 0, 0, role, self.n)
            r = json.loads(path.read_bytes())
            hurt = {f"{k}/{lv}": {u: {**record(self.c.series[u], self.lab.eligible, f), "trust": [[0.8 if i < 4 else 0.5, 0.0, 0.8]
                                      for i in range(len(self.c.series[u].ids))]} for u in r["predictions"]}
                    for k, f in factor.items() for lv in ("moderate", "severe")}
            target = path.with_name(f"stress-{role}.json")
            refit.write(target, dict(config_sha256=r["config_sha256"], predictions=hurt))
            self.addCleanup(target.unlink, missing_ok=True)
        out = stress.table(["m1_physical"], rotations=self.n, folds=(0,))
        g = out["m1_physical"]["groups"]
        tools = [u for v in self.c.fold["inner"] for u in v["validation"]]
        true = np.mean([np.mean([self.lab.eligible[str(e)] for e in self.c.series[u].ids]) for u in tools])
        for k, rise in (("force/severe", 0.2), ("unfamiliar/severe", 0.4), ("image/severe", 0.0)):
            self.assertAlmostEqual(g[k]["rise_s"], rise * true, places=6)
        self.assertAlmostEqual(g["force/severe"]["trust_change"], -0.3)
        self.assertIsNone(g["image/severe"]["trust_change"])
        self.assertIn("m1_physical", stress.text(json.loads(json.dumps(out))))
        refit.write(target, dict(config_sha256="another", predictions=hurt))
        with self.assertRaisesRegex(RuntimeError, "another configuration"):
            stress.table(["m1_physical"], rotations=self.n, folds=(0,))

    def test_registered_limits_are_the_ones_applied(self):
        self.assertEqual(refit.settings()["screens"], metrics.LIMITS)

    def test_test_labels_are_joined_only_after_a_committed_freeze(self):
        with self.assertRaises(PermissionError):
            report.final()
        report.freeze(["wp09_A1", "m1_physical"], [0], self.n, (0,))
        with self.assertRaises(FileExistsError):
            report.freeze(["wp09_A1"], [0], self.n, (0,))
        with mock.patch.object(report, "committed", lambda p: False), self.assertRaises(PermissionError):
            report.final()
        self.assertEqual((self.root / "docs/EXPOSURE.md").read_text(), "start\n")
        with mock.patch.object(report, "committed", lambda p: True):
            out = report.final()
            self.assertIn("Outer scores of the frozen comparison", (self.root / "docs/EXPOSURE.md").read_text())
            test = self.c.fold["test"]
            true = np.mean([np.mean([self.lab.eligible[str(e)] for e in self.c.series[u].ids]) for u in test])
            self.assertAlmostEqual(out["arms"]["m1_physical"]["raw"]["mean"], 0.1 * true, places=6)
            self.assertLess(out["arms"]["m1_physical"]["against_parent"]["mean_s"], 0)
            self.assertLess(recompute.check(out, True, self.lab.eligible), 1e-9)
            path = refit.location("wp09_A1", 0, 0, "refit", self.n)
            r = json.loads(path.read_bytes())
            next(iter(r["predictions"].values()))[VIEWS[0]]["mean"][0] += 1
            old = path.read_bytes()
            refit.write(path, r)
            with self.assertRaisesRegex(RuntimeError, "changed after the freeze"):
                report.final()
            path.write_bytes(old)


if __name__ == "__main__":
    unittest.main()
