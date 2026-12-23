"""Metrics, calibration, filters, revisions and decisions on forecasts with known answers."""
import copy
import subprocess
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from wp09 import score as source  # noqa: E402

from evaluation import calibration, decisions, metrics, robustness, stability  # noqa: E402
from models.prognostics import Lifetime  # noqa: E402


def record(rng, n=30, life=2500.0, noise=0.3, shift=0.0):
    tau = np.sort(rng.uniform(50, life - 50, n))
    y = life - tau
    mu = np.log(y / 100)[:, None] + shift + rng.normal(0, noise, (n, 1)) + rng.normal(0, .1, (n, 4))
    sd = np.full((n, 4), 0.35) + rng.uniform(0, .1, (n, 4))
    w = rng.dirichlet(np.ones(4), n)
    p = dict(events=[f"e{i}" for i in range(n)], tau_s=tau.tolist(), gamma=w.tolist(), mu=mu.tolist(), sd=sd.tolist())
    m = metrics.mixture(p)
    p.update(mean=m.mean().tolist(), lo=m.quantile(.05).tolist(), median=m.quantile(.5).tolist(), hi=m.quantile(.95).tolist(),
             passage=(y * 1.1).tolist(), y=y.tolist())
    return p


def result(u, p, role="inner0", fit=("A", "B"), monitor=("C",)):
    return dict(role=role, fit_scope=list(fit), monitor_scope=list(monitor), predictions={u: {"physical/natural": p}})


class Metrics(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.p = record(self.rng)
        self.y = dict(zip(self.p["events"], self.p["y"]))

    def test_base_numbers_are_those_of_the_original_scorer(self):
        out = metrics.forecast(self.p, self.y, 1.2)
        want = source.tool_metrics(self.p, np.array(self.p["y"]), 1.2, {})
        self.assertEqual({k: out[k] for k in want}, {**want, "coverage90": out["coverage90"]})
        self.assertAlmostEqual(out["coverage90"], want["coverage90"], places=12)
        self.assertAlmostEqual(out["nll"], -metrics.mixture(self.p).log_density(np.array(self.p["y"])).mean(), places=10)

    def test_crps_equals_numerical_integration(self):
        p = {k: v[:3] for k, v in self.p.items()}
        y = np.array(p["y"])
        got, m = metrics.crps(p, y), metrics.mixture(p)
        for i in range(3):
            f = lambda r: (m.cdf(r)[i] - (r >= y[i])) ** 2  # noqa: B023,E731
            want = quad(f, 0, y[i], limit=300)[0] + quad(f, y[i], 200 * y[i], limit=300, points=[2 * y[i], 5 * y[i]])[0]
            self.assertAlmostEqual(got[i] / want, 1.0, places=5)

    def test_missing_true_values_are_left_out_and_pairs_need_the_same_queries(self):
        y = dict(self.y, e3=None)
        del y["e7"]
        a = metrics.forecast(self.p, y)
        self.assertEqual(a["n"], 28)
        with self.assertRaisesRegex(ValueError, "different queries"):
            metrics.paired({"u": a}, {"u": metrics.forecast(self.p, self.y)})
        with self.assertRaisesRegex(ValueError, "different tools"):
            metrics.paired({"u": a}, {"v": a})

    def test_summary_weights_tools_equally_and_finds_the_life_slope(self):
        rows = {f"u{i}": dict(n=10 * i + 1, mae_s=float(i), mse_s2=float(i * i), bias_s=-0.5 * (1000 + 100 * i),
                              life_s=1000.0 + 100 * i) for i in range(4)}
        s = metrics.summary(rows)
        self.assertEqual((s["mean"], s["worst"], s["tools"]), (1.5, "u3", 4))
        self.assertAlmostEqual(s["bias_against_life_slope"], -0.5)
        self.assertAlmostEqual(s["group_rmse_s"], np.sqrt(np.mean([0, 1, 4, 9])))

    def test_gates_use_the_agreed_limits(self):
        base = {f"u{i}": dict(n=5, life_s=1000.0, mae_s=100.0, near_over_s=50.0, coverage90=0.9, width_s=9.0,
                                 interval_score_s=9.0) for i in range(5)}
        change = lambda mae, near=50.0: {u: dict(r, mae_s=mae, near_over_s=near) for u, r in base.items()}  # noqa: E731
        self.assertTrue(metrics.gate(change(96.9), base)["passes"])
        self.assertFalse(metrics.gate(change(97.5), base)["passes"])
        self.assertTrue(metrics.gate(change(102.5), base)["flag_natural_worse"])
        self.assertTrue(metrics.gate(change(96.0, 53.0), base)["flag_near_end"])
        views = lambda x: {"physical/natural": base, "physical/subset/F": change(x)}  # noqa: E731
        self.assertTrue(robustness.gate(views(147.0), views(150.0))["passes"])
        self.assertFalse(robustness.gate(views(148.0), views(150.0))["passes"])
        self.assertAlmostEqual(robustness.table(views(150.0))["physical/subset"]["rise_mae_s"], 50.0)


class Calibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.results = [result(f"V{i}", record(rng, life=2000 + 200 * i, noise=.6), f"inner{i}") for i in range(4)]
        self.train = [f"V{i}" for i in range(4)] + ["A", "B", "C"]

    def test_any_external_or_reused_tool_is_refused(self):
        calibration.Pool(self.train, self.results)
        with self.assertRaisesRegex(ValueError, "outside the outer-training"):
            calibration.Pool(self.train[1:], self.results)
        with self.assertRaisesRegex(ValueError, "may not read role refit"):
            calibration.Pool(self.train, [dict(self.results[0], role="refit")])
        with self.assertRaisesRegex(ValueError, "was used to train"):
            calibration.Pool(self.train, [dict(self.results[0], fit_scope=["V0"])])
        with self.assertRaisesRegex(ValueError, "twice"):
            calibration.Pool(self.train, [self.results[0], self.results[0]])

    def test_scale_is_the_smallest_that_reaches_the_target_and_failure_is_reported(self):
        pool = calibration.Pool(self.train, self.results)
        s = calibration.interval_scale(pool)
        self.assertTrue(s["reached"])
        cover = lambda x: np.mean([calibration.coverage(p, y, x) for p, y, _ in pool.rows.values()])  # noqa: E731
        self.assertAlmostEqual(cover(s["scale"]), s["coverage"])
        self.assertGreaterEqual(s["coverage"], 0.9)
        self.assertLess(cover(s["scale"] - 0.05), 0.9)
        bad = copy.deepcopy(self.results)
        for r in bad:
            p = next(iter(r["predictions"].values()))["physical/natural"]
            p["y"] = [v * 50 for v in p["y"]]
        self.assertEqual(calibration.interval_scale(calibration.Pool(self.train, bad))["scale"], None)

    def test_blend_prefers_the_better_forecast(self):
        base = {f"inner{i}": Lifetime(np.log(45.0), 0.3, 6000.0) for i in range(4)}  # lives are 2,000 to 2,600 s
        rng = np.random.default_rng(2)
        sharp = [result(f"V{i}", record(rng, life=2000 + 200 * i, noise=.1), f"inner{i}") for i in range(4)]
        good = calibration.blend_weight(calibration.Pool(self.train, sharp), base)
        poor = [result(f"V{i}", record(rng, life=2000 + 200 * i, noise=.1, shift=3.0), f"inner{i}") for i in range(4)]
        bad = calibration.blend_weight(calibration.Pool(self.train, poor), base)
        self.assertGreater(good["g"], bad["g"])
        self.assertLessEqual(bad["g"], 0.05)
        self.assertLessEqual(good["nll"], min(good["nll_neural"], good["nll_age_only"]))
        self.assertGreaterEqual(good["held_out"], good["nll"] - 1e-12)


class Stability(unittest.TestCase):
    def test_gain_one_keeps_the_forecast_and_gain_zero_counts_down(self):
        p = record(np.random.default_rng(3))
        np.testing.assert_allclose(stability.countdown(p["mean"], p["tau_s"], 1.0), p["mean"], rtol=1e-12)
        down = stability.countdown(p["mean"], p["tau_s"], 0.0)
        np.testing.assert_allclose(down, np.maximum(0, p["mean"][0] - (np.array(p["tau_s"]) - p["tau_s"][0])), atol=1e-9)
        self.assertEqual(stability.countdown([500.0], [10.0], 0.3).tolist(), [500.0])  # each tool starts afresh

    def test_the_filter_is_the_one_in_the_hmm_repository(self):
        from data.release import SUB, manifest

        code = subprocess.run(["git", "-C", str(SUB), "show", manifest()["later_reference"]["commit"]
                               + ":rca_analysis/a1rw_posthoc.py"], capture_output=True, check=True, text=True,
                              encoding="utf8").stdout
        start = code.index("def f_alpha(")
        module = types.ModuleType("m3")
        module.np = np
        exec(code[start: code.index("def f_alpha_warm(")], module.__dict__)
        p = record(np.random.default_rng(4))
        a = dict(mean=np.array(p["mean"]), tau_s=np.array(p["tau_s"]))
        theirs = module.f_alpha(a, stability.GAINS[:, None])[0]
        ours = np.array([stability.countdown(p["mean"], p["tau_s"], g) for g in stability.GAINS])
        np.testing.assert_allclose(ours, theirs, rtol=1e-12)

    def test_gain_rules_agree_and_never_do_worse_than_no_filter_on_their_own_data(self):
        rng = np.random.default_rng(5)
        results = [result(f"V{i}", record(rng, noise=.5), f"inner{i}") for i in range(4)]
        a, b = stability.filter_existing_m3(results), stability.countdown_benchmark(results)
        self.assertLessEqual(a["inner_mae_s"], a["raw_mae_s"])
        self.assertLessEqual(abs(a["gain"] - b["gain"]), 0.1)

    def test_state_and_expert_parts_add_up_to_each_revision(self):
        p = record(np.random.default_rng(6))
        r = stability.revision(p)
        np.testing.assert_allclose(r["state"] + r["expert"], r["total"], atol=1e-8)
        still = dict(p, gamma=[p["gamma"][0]] * len(p["gamma"]))
        self.assertTrue((stability.revision(still)["state"] == 0).all())


class Decisions(unittest.TestCase):
    def test_a_tool_ends_once_and_misses_cost_the_ratio(self):
        p = record(np.random.default_rng(7), noise=.05)
        end = {"u": 2500.0}
        out = decisions.compare({"u": p}, end, {"u": 5000.0})
        self.assertEqual((out["fixed_age/10"]["missed"], out["fixed_age/10"]["cost_per_tool"]), (1, 10.0))
        self.assertEqual((out["mean/10"]["missed"], out["mean/10"]["cost_per_tool"]), (0, 1.0))
        lead = [out[f"risk/{r}"]["median_lead_s"] for r in decisions.RATIOS]
        self.assertEqual(lead, sorted(lead))  # a dearer failure means an earlier replacement
        lead = [out[f"quantile/{r}"]["median_lead_s"] for r in decisions.RATIOS]
        self.assertEqual(lead, sorted(lead))

    def test_keeping_every_forecast_gives_the_plain_error(self):
        p = record(np.random.default_rng(8))
        y = dict(zip(p["events"], p["y"]))
        full = decisions.abstention({"u": p}, y)[-1]
        self.assertAlmostEqual(full["mae_s"], metrics.forecast(p, y)["mae_s"], places=9)


if __name__ == "__main__":
    unittest.main()
