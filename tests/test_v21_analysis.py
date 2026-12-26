"""Calibration, revisions, diagnosis and contrasts from stored records (handbook 9, 12)."""
import itertools
import unittest

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.integrate import quad

from v21.evaluation import analysis, calibration, diagnosis, factorial, revisions, scores
from v21.evaluation.piecewise import Piecewise
from v21.evaluation.records import Remaining, lifetime
from v21.models.lifetime import Lifetime


def one(mu, sd):
    mu = np.asarray(mu, float)
    return Lifetime(torch.zeros(len(mu), 1).double(), torch.from_numpy(mu)[:, None], torch.full((len(mu), 1), float(sd)).double())


def record(seed=0, n=12, tilt=True):
    """36 components at n pass ends."""
    rng = np.random.default_rng(seed)
    gamma = rng.dirichlet(np.ones(4) * 2, n)
    node = rng.dirichlet(np.ones(9) * 3, n)
    r = dict(events=np.array([f"T1R{i // 4 + 1}B{i % 4 + 1}/end" for i in range(n)]), tau_s=np.cumsum(rng.uniform(80, 110, n)), gamma=gamma, node=node,
             log_weight=np.log((node[:, :, None] * gamma[:, None]).reshape(n, 36)), mu=rng.normal(1.5, 0.4, (n, 36)), sd=rng.uniform(0.3, 0.8, (n, 36)), new=rng.random((n, 3)) < 0.5)
    if tilt:
        r.update(eta=rng.normal(0, 0.5, (n, 4)), edges=np.array([100.0, 300, 600]))
    return r


class Calibration(unittest.TestCase):
    def test_scale_finds_the_true_spread_on_other_tools_only(self):
        rng, pool = np.random.default_rng(1), {}
        for u in range(5):
            mu = rng.normal(1.5, 0.5, 400)
            pool[f"T{u}"] = one(mu, 1.0), 100 * np.exp(mu + 0.6 * rng.normal(size=400))
        self.assertAlmostEqual(calibration.best_scale(list(pool.values())), 0.6, delta=0.051)
        seen = []
        calibration.held_out(pool, lambda e: seen.append(len(e)) or 0, lambda e, p: p)
        self.assertEqual(seen, [4] * 5)
        odd = dict(pool, T0=(one(np.zeros(50), 1.0), 100 * np.exp(3 * rng.normal(size=50))))
        chosen = calibration.held_out(odd, calibration.best_scale, lambda e, p: p)
        self.assertLess(chosen["T0"], 0.7)  # its own outcomes did not matter
        self.assertGreater(chosen["T1"], 0.7)
        life = one([1.0, 2.0], 0.5)
        torch.testing.assert_close(life.scaled(1.7, True).mean(), life.mean(), atol=1e-8, rtol=0)

    def test_wp09_rule_reaches_its_coverage(self):
        rng = np.random.default_rng(2)
        mu = rng.normal(1, 0.3, 2000)
        rows = [(one(mu, 0.5), 100 * np.exp(mu + 0.8 * rng.normal(size=2000)))]
        self.assertAlmostEqual(calibration.wp09_scale(rows), 1.6, delta=0.11)
        self.assertIsNone(calibration.wp09_scale([(one([0.0], 0.05), np.array([1e6]))]))

    def test_reshaped_hazard(self):
        life = one([1.0, 2.0], 0.6)
        r = calibration.Reshaped(life, 0.3, 1.4)
        t = torch.tensor([250.0, 900.0]).double()
        s = lambda i, x: float(r.sf(torch.full((2, 1), float(x), dtype=torch.float64))[i, 0])  # noqa: E731
        for i in range(2):
            self.assertAlmostEqual(s(i, float(t[i])), float(torch.exp(-np.exp(0.3) * (-life.log_sf(t[:, None])) ** 1.4)[i, 0]), places=12)
            self.assertAlmostEqual(float(r.log_pdf(t).exp()[i]), (s(i, t[i] - 0.01) - s(i, t[i] + 0.01)) / 0.02, delta=1e-8)
            self.assertAlmostEqual(float(r.mean()[i]), sum(quad(lambda x: s(i, x), a, b, limit=200)[0] for a, b in ((0, 300), (300, 1500), (1500, 2e4))), delta=0.05)
        q = torch.tensor([0.05, 0.5, 0.95, 1 - 1e-9]).double()
        torch.testing.assert_close(1 - r.sf(r.quantile(q)), q.expand(2, -1), atol=1e-9, rtol=0)
        same = calibration.Reshaped(life, 0.0, 1.0)
        torch.testing.assert_close(same.log_pdf(t), life.log_pdf(t), atol=1e-10, rtol=0)
        rng = np.random.default_rng(3)
        mu = rng.normal(1.5, 0.4, 3000)
        wrong = [(one(mu, 0.5), 100 * np.exp(mu - 0.4 + 0.5 * rng.normal(size=3000)))]
        a, b = calibration.best_shape(wrong)
        fixed = calibration.Reshaped(wrong[0][0], a, b)
        self.assertLess(calibration.nll(fixed, wrong[0][1]), calibration.nll(*wrong[0]) - 0.2)

    def test_blend_of_different_kinds(self):
        a, b = one([1.0, 2.0], 0.6), Remaining(torch.tensor([3.0, 3.2]).double(), torch.tensor([0.3, 0.3]).double(), torch.tensor([200.0, 900.0]).double())
        c = Piecewise(torch.zeros(2, 4).double() - 1.5, (100, 300, 600))
        m = calibration.Blend([a, b, c], [0.5, 0.3, 0.2])
        q = torch.tensor([0.05, 0.5, 0.95]).double()
        torch.testing.assert_close(1 - m.sf(m.quantile(q)), q.expand(2, -1), atol=1e-9, rtol=0)
        self.assertAlmostEqual(float(m.mean()[0]), float(m._integral(lambda s, r: s)[0]), delta=0.5)
        self.assertEqual(len(calibration.simplex(3)), 231)
        rng = np.random.default_rng(4)
        mu = rng.normal(1.5, 0.4, 800)
        good, bad = one(mu, 0.4), one(np.full(800, 1.5), 0.6)
        w = calibration.best_stack([([bad, good], 100 * np.exp(mu + 0.4 * rng.normal(size=800)))])
        self.assertGreater(w[1], 0.85)

    def test_conformal_index_over_tools(self):
        self.assertEqual(calibration.conformal(list(range(1, 10))), (9.0, 9, True))
        factor, index, ok = calibration.conformal(list(range(1, 9)))
        self.assertEqual((np.isinf(factor), index, ok), (True, 9, False))
        life, t = one([1.0, 1.0], 0.5), np.array([100 * np.exp(1.0), 100 * np.exp(1.0 + 2 * 1.6448536 * 0.5)])
        self.assertAlmostEqual(calibration.excess(life, t), 2.0, places=6)
        self.assertAlmostEqual(float(calibration.widened(life, 2.0)[1, 1]), t[1], delta=1e-3)

    def test_everything_at_once(self):
        pool, partner = {}, {}
        for u in range(4):
            r = record(u)
            r["events"] = np.array([e.replace("T1", f"T{u}") for e in r["events"]])
            y = {e: float(2000 - t) for e, t in zip(r["events"][:-2], r["tau_s"])}
            pool[f"T{u}"], partner[f"T{u}"] = (r, y), dict(events=r["events"], tau_s=r["tau_s"], age_mu=np.full(12, 3.0), age_sd=np.full(12, 0.3))
        got = calibration.corrected(pool, [partner])
        self.assertEqual(set(got), {"raw", "scaled", "scaled, mean kept", "smooth hazard", "stack"})
        for name, (lives, params) in got.items():
            self.assertEqual(set(lives), set(pool))
            self.assertTrue(all(np.isfinite(v.mean().numpy()).all() and np.isfinite(v.quantile([0.05, 0.95]).numpy()).all() for v in lives.values()), name)


class Revisions(unittest.TestCase):
    def test_parts_add_up_with_time_bands(self):
        r = record()
        for macro in (True, False):
            s = revisions.split(r, macro)
            np.testing.assert_allclose(s["weights"] + s["inside"], np.diff(lifetime(r).mean().numpy()), atol=1e-7)
        same = {k: np.repeat(v[:1], 3, 0) if k not in ("edges", "events", "tau_s") else v for k, v in record().items()}
        same["events"], same["tau_s"] = same["events"][:3], same["tau_s"][:3]
        self.assertLess(abs(revisions.split(same)["total"]).max(), 1e-9)

    def test_steps_with_and_without_news(self):
        r = record()
        end = np.array([1000.0, 1000, 1010, 1000, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200])
        r["new"][:] = False
        r["new"][4, 1] = True
        r["new"][2, 2] = True  # a report alone is no measurement
        s = revisions.stability(r, end - r["tau_s"])
        self.assertEqual((s["news_n"], s["quiet_n"]), (1, 10))
        self.assertAlmostEqual(s["news_p50_s"], 200, places=6)
        self.assertAlmostEqual(s["quiet_p90_s"], 10, places=6)

    def test_deadlines_of_a_perfect_forecaster(self):
        """An exponential life: no news, so the probability of a fixed deadline follows from survival alone."""
        rng, rows = np.random.default_rng(5), {}
        for u in range(60):
            t = np.arange(1, 9) * 60.0
            end = 480 + rng.exponential(400)
            r = dict(events=np.array([f"{u}-{i}" for i in range(8)]), tau_s=t, log_hazard=np.full((8, 4), np.log(0.25)), edges=np.array([100.0, 300, 600]))
            rows[u] = revisions.deadlines(r, {f"{u}-{i}": end - v for i, v in enumerate(t)})
        d = rows[0]
        np.testing.assert_allclose(d["before"], d["now"], atol=1e-12)  # memoryless: transport and forecast agree
        self.assertTrue(np.allclose(d["before"][0, 0], 1 - np.exp(-0.25 * 0.4)))
        s = revisions.sequence(rows)
        self.assertTrue(all(abs(x["drift"]) < 1e-12 and x["squared_change"] < 1e-20 for x in s))
        jumpy = {u: dict(r, now=np.clip(r["now"] + rng.choice([-0.05, 0.05], r["now"].shape), 0, 1)) for u, r in rows.items()}
        self.assertGreater(revisions.sequence(jumpy)[1]["excess"], 0.001)  # noise moves without earning anything

    def test_warnings(self):
        r = dict(events=np.array(list("abcde")), tau_s=np.arange(5) * 100.0, log_weight=np.zeros((5, 1)), mu=np.log([[20.0], [2.0], [20.0], [2.0], [1.0]]), sd=np.full((5, 1), 0.2))
        w = revisions.warning(r, dict(zip("abcde", (600.0, 500.0, 300.0, 200.0, 100.0))), 0.5)
        self.assertEqual((w["false_alarms"], w["early_queries"], w["missed"], w["delay_s"], w["lead_s"]), (1, 2, False, 100.0, 500.0))
        self.assertTrue(revisions.warning(r, dict(zip("abc", (900.0, 800.0, 250.0))), 0.99)["missed"])


class Diagnosis(unittest.TestCase):
    def test_next_reading_at_the_same_position(self):
        n, truth, r = 12, {}, record()
        wear = 30 + 5.0 * r["tau_s"] / 100
        r["block"] = np.array([i % 4 + 1 for i in range(n)])
        shift = np.array([0, -4.0, 1.0, 3.0, 0.0])[r["block"]]
        for e, v in zip(r["events"], wear + shift):
            truth[e.replace("/end", "/image")] = v  # a reading belongs to the pass, whatever event carries it
        r.update(wear=wear + shift, mean_rate=np.full(n, 5.0))
        a = diagnosis.ahead(r, truth)
        self.assertEqual(a["n"], 8)
        self.assertLess(a["mae_um"], 1e-9)
        self.assertAlmostEqual(a["no_change_mae_um"], np.mean([5.0 * (r["tau_s"][i + 4] - r["tau_s"][i]) / 100 for i in range(8)]))
        self.assertEqual(diagnosis.ahead(r, truth, 2)["n"], 4)
        self.assertEqual(diagnosis.wear(dict(r, wear=r["wear"] + 2), truth)["bias_um"], 2)

    def test_classes(self):
        r = record(n=4)
        r["used"] = np.array([0.1, 0.4, 0.6, 0.9])
        c = diagnosis.classes(r, dict(zip(r["events"], (0, 1, 1, 1))))
        self.assertAlmostEqual(c["balanced_accuracy"], (1 + 2 / 3) / 2)
        self.assertEqual(c["used"], 3)


class Contrasts(unittest.TestCase):
    def test_known_effects_come_back(self):
        rng, values = np.random.default_rng(6), {}
        tools = [f"T{i}" for i in range(1, 11)]
        level = rng.normal(500, 100, 10)
        for bits, name in factorial.CELLS.items():
            a, b, c, d = bits
            values[name] = dict(zip(tools, level - 40 * a + 10 * b - 25 * c * d))
        e = factorial.effects(values)
        self.assertAlmostEqual(e["A"]["mean"], -40, places=9)
        self.assertAlmostEqual(e["B"]["mean"], 10, places=9)
        self.assertAlmostEqual(e["C"]["mean"], -12.5, places=9)  # active in half of the pairs
        self.assertAlmostEqual(e["CD"]["mean"], -25, places=9)
        self.assertAlmostEqual(e["AB"]["mean"], 0, places=9)
        self.assertEqual((e["A"]["wins"], e["A"]["pairs"], e["CD"]["pairs"]), (10, 8, 4))
        by_hand = np.mean([values[factorial.name((1, *rest))]["T3"] - values[factorial.name((0, *rest))]["T3"] for rest in itertools.product((0, 1), repeat=3)])
        self.assertAlmostEqual(e["A"]["per_tool"]["T3"], by_hand)
        del values["f0110"]
        with self.assertRaises(ValueError):
            factorial.effects(values)

    def test_influence_and_adjustment(self):
        p = factorial.paired(dict(a=1.0, b=1.0, c=31.0), dict(a=2.0, b=2.0, c=1.0))
        self.assertEqual((p["most_influential"], p["mean_without_it"], p["wins"], p["sign_changes"]), ("c", -1.0, 2, True))
        self.assertEqual(factorial.holm(dict(x=0.01, y=0.04, z=0.03)), dict(x=0.03, z=0.06, y=0.06))
        self.assertAlmostEqual(factorial.sign_flip(np.ones(10)), 2 / 1024)


class Batches(unittest.TestCase):
    def test_all_views_at_once_give_the_same_scores(self):
        rng, rows = np.random.default_rng(3), {}
        for k in range(3):
            rows[f"T{k}", "natural"] = record(k, 9 + k)
            rows[f"T{k}", "other"] = record(k + 10, 9 + k, tilt=False)
            r = record(k + 20, 9 + k)
            rows[f"T{k}", "moved"] = dict(r, edges=np.array([80.0, 240, 480]))
            rows[f"T{k}", "age"] = dict(events=r["events"], tau_s=r["tau_s"], age_mu=rng.normal(3.3, 0.1, 9 + k), age_sd=np.full(9 + k, 0.3))
            rows[f"T{k}", "hazard"] = dict(events=r["events"], tau_s=r["tau_s"], log_hazard=rng.normal(-7, 0.5, (9 + k, 4)), edges=np.array([100.0, 300, 600]))
        got = scores.prepared(rows)
        self.assertEqual(list(got), list(rows))
        for key, r in rows.items():
            y = dict(zip(r["events"], rng.uniform(20, 2000, len(r["events"]))))
            one, all_ = scores.tool(r, y), scores.tool(got[key], y)
            self.assertNotIn("quantiles_s", r)
            for k in one:
                self.assertAlmostEqual(one[k], all_[k], delta=1e-8 * max(1, abs(one[k])), msg=f"{key} {k}")


class Measures(unittest.TestCase):
    """The table of V21-F1 from stored forecasts."""

    @staticmethod
    def arm(shift=0.0, views=("natural", "no_force_8x5", "late_1", "feed/subset/I")):
        folds, y, wear = {}, {}, {}
        for f in range(2):
            folds[f] = []
            for k in range(2):
                u, rows = f"T{2 * f + k}", {}
                for j, v in enumerate(views):
                    r = record(10 * f + k)
                    r["events"] = np.array([e.replace("T1R", f"{u}R") for e in r["events"]])
                    r["mu"] = r["mu"] + shift + 0.1 * j
                    r["block"], r["wear"], r["mean_rate"] = np.arange(12) % 4 + 1, 30 + r["tau_s"] / 50, np.full(12, 2.0)
                    rows[u, v] = r
                y.update({e: float(1300 - t) for e, t in zip(r["events"], r["tau_s"]) if t < 1300})
                wear.update({e: 30 + t / 50 for e, t in zip(r["events"], r["tau_s"])})
                folds[f].append(rows)
        return folds, y, wear

    def test_numbers_by_hand(self):
        folds, y, wear = self.arm()
        t = analysis.measures(folds, y, wear)
        self.assertEqual(sorted(t), ["T0", "T1", "T2", "T3"])
        r = folds[1][0]["T2", "natural"]
        on = np.array([e in y for e in r["events"]])
        truth = np.array([y[e] for e in r["events"][on]])
        self.assertAlmostEqual(t["T2"]["mae_s"], abs(lifetime(r).mean().numpy()[on] - truth).mean(), places=9)
        nll = -lifetime(r)[torch.from_numpy(on)].log_pdf(torch.from_numpy(truth)).numpy()
        self.assertAlmostEqual(t["T2"]["early_nll"], nll[: int(np.ceil(on.sum() / 3))].mean(), places=9)
        self.assertLess(t["T2"]["wear_next_um"], 1e-9)
        hidden = [scores.tool(folds[1][0]["T2", v], y)["mae_s"] for v in ("no_force_8x5", "feed/subset/I")]
        self.assertAlmostEqual(t["T2"]["outage_mae_s"], np.mean(hidden), places=9)
        altered = [scores.tool(folds[1][0]["T2", v], y)["nll"] for v in ("no_force_8x5", "late_1")]
        self.assertAlmostEqual(t["T2"]["criterion"], 0.5 * nll.mean() + 0.5 * np.mean(altered), places=9)
        gains = scores.held_out_gains(folds[1], y)
        self.assertAlmostEqual(t["T2"]["filter_gain"], gains[0, "T2"])

    def test_one_tool_in_two_roles_counts_once(self):
        folds, y, wear = self.arm()
        twice = {**folds, 2: [{("T0", "natural"): dict(folds[0][0]["T0", "natural"], mu=folds[0][0]["T0", "natural"]["mu"] + 1)}]}
        a, b = analysis.measures(folds, y, wear), analysis.measures(twice, y, wear)
        self.assertEqual(len(b), 4)
        self.assertNotEqual(a["T0"]["mae_s"], b["T0"]["mae_s"])
        self.assertEqual(a["T1"], b["T1"])

    def test_screens(self):
        base = {u: dict(mae_s=500.0, interval_score_s=2000.0, near_over_s=100.0, outage_mae_s=600.0, outage_rise_s=100.0) for u in "abc"}
        change = lambda **k: {u: dict(r, **k) for u, r in base.items()}  # noqa: E731
        self.assertEqual(analysis.screen(change(mae_s=484.0), base), dict(accuracy=True, robustness=False, flags=[]))
        self.assertEqual(analysis.screen(change(outage_rise_s=94.0, near_over_s=106.0), base), dict(accuracy=False, robustness=True, flags=["near_over_s +6.0%"]))
        small = change(outage_rise_s=10.0, outage_mae_s=510.0)
        self.assertTrue(analysis.screen(change(outage_rise_s=2.0, outage_mae_s=499.0), small)["robustness"])
        self.assertFalse(analysis.screen(change(outage_rise_s=5.0, outage_mae_s=505.0), small)["robustness"])
        self.assertEqual(len(analysis.screen(change(mae_s=511.0, interval_score_s=2041.0), base)["flags"]), 2)

    def test_sixteen_cells(self):
        folds, y, wear = self.arm()
        t = analysis.measures(folds, y, wear)
        cells = {n: {u: {k: v - 30 * bits[0] for k, v in r.items()} for u, r in t.items()} for bits, n in factorial.CELLS.items()}
        e = analysis.factors(cells)
        self.assertAlmostEqual(e["mae_s"]["A"]["mean"], -30, places=9)
        self.assertAlmostEqual(e["criterion"]["D"]["mean"], 0, places=9)
        final = analysis.finalists(cells)
        self.assertEqual((final[0], final[-1]), ("full", "f0000"))


if __name__ == "__main__":
    unittest.main()
