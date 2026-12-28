"""Where the published risk and the risk of simulated wear differ: the weak term of the agreement arms, and what the distance is worth."""
import math
import unittest
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from objectives.survival import CENSORED, INTERVAL
from tests.test_v3_structural import NEW, WATCH, course, passed
from tests.test_v3_tasks import ONE, How
from v3.dynamics import structural
from v3.evaluation import disagreement as dis
from v3.evaluation import records
from v3.training import arms, keys, tasks
from v3.training.course import Course
from v3.training.plan import SEQUENCE
from v21.data.events import NATURAL, Spec


def how(name="s_agreement", **more):
    s, h, _ = arms.configure(name)
    return s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8, "structural_paths": 32, **more})


class Term(unittest.TestCase):
    def agreeing(self, **more):
        c = course(False)
        c.how = how(**more)[1]
        return c

    def test_by_hand(self):
        c = self.agreeing()
        x, on, o = passed(c)
        laws = c.laws(o, x, on)
        counts = torch.tensor([[1.0, 0, 3, 0, 0, 4, 24]] * int(on.sum()), dtype=torch.float64)
        counts[0] = 0                                                              # every path is over the limit: nothing to agree with
        with mock.patch.object(structural, "crossings", return_value=(counts, None)) as asked:
            value, known = structural.disagreement(c, laws, o, on)
        self.assertEqual(asked.call_args.args[-1], 6)                              # 600 s and not one step further
        mine = laws["mix"].cdf(torch.tensor([100.0, 300.0, 600.0], dtype=torch.float64).expand(len(counts), -1))
        torch.testing.assert_close(value[1:], (mine - torch.tensor([1 / 32, 4 / 32, 8 / 32], dtype=torch.float64)).square().mean(-1)[1:])
        self.assertEqual(known.tolist(), [False] + [True] * (len(counts) - 1))

    def test_the_simulated_risk_is_that_of_the_branch(self):
        c = self.agreeing(structural_paths=64)
        x, on, o = passed(c)
        few, _ = structural.crossings(c, o, on, 110.0, 64, 6)
        many, _ = structural.crossings(c, o, on, 110.0, 64)
        self.assertEqual(few.sum(1).tolist(), many.sum(1).tolist())
        self.assertTrue(few.shape[1] == 7 and many.shape[1] == structural.BINS + 1)

    def test_it_moves_the_published_forecast_and_not_the_wear_paths(self):
        c = self.agreeing()
        items = [c.item("T101"), c.item("T102")]
        terms, weights = c.joint_terms(items, 0, "P8b", False, True)
        self.assertEqual(weights["agreement"], 0.01)
        got = torch.autograd.grad(terms["agreement"], [p for n, p in c.net.named_parameters() if n.startswith("experts.")], allow_unused=True)
        self.assertGreater(sum(float(g.abs().sum()) for g in got if g is not None), 0)
        self.assertTrue(all(p.grad is None for p in c.wear.parameters()))
        self.assertNotIn("agreement", c.joint_terms(items, 0, "P8c", False, True)[0])   # in P8b only
        self.assertNotIn("agreement", course(False).joint_terms(items, 0, "P8b", False, True)[0])

    def test_horizons_are_steps_of_the_paths(self):
        c = self.agreeing(agree_at=(150.0,))
        x, on, o = passed(c)
        self.assertRaises(ValueError, structural.disagreement, c, c.laws(o, x, on), o, on)
        s, h = how(trajectory="none")
        self.assertRaises(ValueError, Course, c.role, WATCH, s, h, 0, log=lambda *_: None)

    def test_the_paths_come_first(self):
        """The stage waits for the wear paths, and its name knows them; everything before it is that of the parent."""
        c = course(False)
        s, h = how()
        a, b = (tasks.Facts(c.role, WATCH, s, k, 0) for k in (h, how("full")[1]))
        x, y = keys.names(a), keys.names(b)
        cut = SEQUENCE.index("P8b")
        self.assertTrue(all(x[k] == y[k] for k in x if SEQUENCE.index(k) < cut))
        self.assertTrue(all(x[k] != y[k] for k in x if SEQUENCE.index(k) >= cut))
        for f, want in ((a, True), (b, False)):
            graph = {}
            tasks.grow(f, "P9c", {}, (), graph, {})
            names = keys.names(f)
            self.assertEqual(names[keys.SIDE] in graph[names["P8b"]]["needs"], want)
        self.assertNotEqual(x["P8b"], keys.names(tasks.Facts(c.role, WATCH, s, how("s_agreement_600")[1], 0))["P8b"])


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = course(False)
        cls.rec = records.forecasts(c, [NEW], {"natural": Spec(NATURAL)})[NEW, "natural"]

    def test_risks_of_a_stored_forecast(self):
        r = dis.risks(self.rec)
        self.assertEqual({k: v.shape for k, v in r.items()}, dict.fromkeys(("published", "simulated", "age"), (len(self.rec["tau_s"]), 3)))
        self.assertTrue(all((np.diff(v, axis=1) >= 0).all() and (v >= 0).all() and (v <= 1).all() for v in r.values()))
        counts = np.exp(self.rec["s_log_mass"].astype(float))
        np.testing.assert_allclose(r["simulated"], np.stack([counts[:, :k].sum(1) for k in (1, 3, 6)], 1) / counts.sum(1, keepdims=True), atol=1e-6)

    def test_what_came_and_how_far_off(self):
        end = float(self.rec["tau_s"][-1]) + 250.0
        y = {str(e): end - t for e, t in zip(self.rec["events"][:-1], self.rec["tau_s"])}
        got = dis.of_tool(self.rec, y)
        self.assertEqual(len(got["far"]), len(y))                                    # the last forecast does not count here
        left = np.array(list(y.values()))
        np.testing.assert_allclose(got["far"], abs(self.rec["mean_s"][:-1] - left))
        np.testing.assert_array_equal(got["hit"], left[:, None] <= np.array([100, 300, 600]))
        from v3.evaluation import limits
        some = limits.Limits(list(y), {})
        t = self.rec["tau_s"]
        got = dis.of_tool(self.rec, some, (INTERVAL, math.nan, float(t[-1]), float(t[-1]) + 200.0))
        away = float(t[-1]) - t[:-1]
        np.testing.assert_array_equal(got["hit"][:, 1], away + 200 <= 300)
        np.testing.assert_array_equal(got["told"][:, 1], (away + 200 <= 300) | (away >= 300))
        self.assertTrue(np.isfinite(got["far"]).all())
        none = dis.of_tool(self.rec, some, (CENSORED, math.nan, float(t[-1]), math.inf))
        self.assertFalse(none["hit"].any())

    def made(self, clue, tools=6, n=60, seed=0):
        """Tools whose far-off forecasts are those where the two risks differ (clue 1), or are far off for no reason that is stored (clue 0)."""
        out = {}
        for k in range(tools):
            rng = np.random.default_rng([seed, k])
            apart = rng.uniform(0, 1, n)
            hit = rng.random((n, 3)) < 0.4
            out[f"T{k}"] = dict(far=clue * apart + (1 - clue) * rng.uniform(0, 1, n) + 0.05 * rng.normal(size=n), entropy=rng.uniform(0, 1, n), log_width=rng.normal(size=n),
                                apart100=apart, apart300=apart + 0.1 * rng.normal(size=n), apart600=rng.uniform(0, 1, n), hit=hit, told=np.ones((n, 3), bool),
                                risk_published=0.5 * np.ones((n, 3)), risk_simulated=np.c_[1 - hit[:, 0], 0.2 + 0.6 * hit[:, 1], hit[:, 2]].astype(float), risk_age=0.4 * np.ones((n, 3)))
        return out

    def test_a_clue_is_found_and_a_missing_one_is_not(self):
        good, bad = dis.worth(self.made(1.0)), dis.worth(self.made(0.0))
        self.assertTrue(all(r["gain"] > 0.1 and r["both"]["auc"] > 0.9 for r in good.values()))
        self.assertLess(np.mean([r["gain"] for r in bad.values()]), 0.02)
        self.assertEqual(dis.worth({k: v for k, v in list(self.made(1.0).items())[:2]}), {})

    def test_only_horizons_with_skill_are_eligible(self):
        got = dis.summary(self.made(1.0))
        self.assertLess(got["skill"]["100"]["skill"], 0)
        self.assertGreater(got["skill"]["300"]["skill"], 0)
        self.assertEqual(got["skill"]["600"]["simulated"], 0.0)
        self.assertEqual((got["eligible_horizons"], got["eligible_arm"]), ([300.0, 600.0], "s_agreement_300"))
        none = {k: dict(v, risk_simulated=1.0 - v["hit"]) for k, v in self.made(1.0).items()}
        self.assertEqual(dis.eligible(dis.skill(none)), ((), None))
        text = "\n".join(dis.lines(dict(got, arm="full")))
        self.assertIn("s_agreement_300", text)


if __name__ == "__main__":
    unittest.main()
