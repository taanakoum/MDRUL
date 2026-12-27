"""The model beside a machine: packet by packet it says what the ordinary pass says, and a trace tells the whole story of one tool."""
import tempfile
import unittest
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v3_tasks import ONE, How, arms, material
from v3.evaluation import deployment, trace
from v3.training.course import Course
from v3.uncertainty.calibrate import KNOTS
from v21.training.replays import monitor_views


def course(**given):
    """An untrained network with every part switched on and moved away from its neutral start."""
    role, watch, tools = material(0, "inner0", 4, 0, "{}")
    s, h, _ = arms.build(dict(set=given))
    return shaken(Course(role, watch, s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8}), 0, log=lambda *_: None)), tools[0]


def shaken(c):
    net = c.net
    net.filtering.fill_(True), net.personal.fill_(True), net.valuing.fill_(c.settings.utility != "none")
    torch.manual_seed(5)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.startswith(("adjust.", "memory.", "experts.", "routing.", "router.", "graph.", "utility.", "ref.progression.", "ref.state_wear.")):
                p.add_(0.02 * torch.randn_like(p))
    return c


class Sessions(unittest.TestCase):
    def agrees(self, which=(0,), **given):
        """Packet by packet the model says what the ordinary pass says."""
        c, u = course(**given)
        for v in which:
            item = c.item(u, monitor_views()[v])
            with self.subTest(view=item.spec.family):
                got = deployment.replayed(c, deployment.first(c, item, 7))
                self.assertLess(max(got.values()), 2e-6, got)

    def test_streaming_of_undamaged_missing_and_delayed_evidence(self):
        self.agrees((0, 2, 6))

    def test_streaming_with_refusals(self):
        self.agrees(rejection="hard")

    def test_streaming_without_the_physical_branch(self):
        self.agrees(anchored=False)

    def test_streaming_with_a_sampled_speed(self):
        self.agrees(susceptibility="flow", shown=8)

    def test_a_session_never_sees_what_comes_later(self):
        c, u = course()
        item = c.item(u)
        early = [deployment.first(c, item, k + 1) for k in range(4)]
        self.assertEqual([len(i.stream["time"]) for i in early], [1, 2, 3, 4])
        a, b = deployment.Online(c, item), deployment.Online(c, deployment.first(c, item, 5))
        for _ in range(4):
            x, y = a.tell(), b.tell()
            self.assertTrue(torch.equal(x["laws"]["mix"].mean(), y["laws"]["mix"].mean()))

    def test_times_and_weights(self):
        c, u = course()
        got = deployment.latency(c, [deployment.first(c, c.item(u), 4)], warm=3, asked=6)
        self.assertEqual(got["packets"], 6)
        self.assertGreater(got["think"]["p95_s"], 0)
        self.assertGreater(got["carried"]["state"], 8 * 9 * 8)
        p = deployment.panel(c)
        self.assertEqual(p["total"] + p["frozen"], sum(v.numel() for v in c.net.parameters()))


EVEN = np.full(len(KNOTS) - 1, 1.0) / (len(KNOTS) - 1)


class Told(unittest.TestCase):
    kinds, photos = trace.CHANGES[: 1], False

    @classmethod
    def setUpClass(cls):
        cls.c, cls.u = course()
        cls.stories, cls.at = trace.follow(cls.c, cls.u, at=2, packets=5, correction=EVEN, photos=cls.photos, kinds=(trace.CHANGES[0], *(k for k in cls.kinds if k != trace.CHANGES[0])), log=lambda *_: None)

    def agree(self):
        for kind in self.kinds:
            self.assertLess(max(self.stories[kind]["difference"].values()), 2e-6, kind)


class Whole(Told):
    photos = True

    def test_the_whole_story_is_there(self):
        a = self.stories["as it came"]["arrays"]
        n = len(self.stories["as it came"]["roots"])
        for k, shape in dict(slow_before=(96,), slow_after=(96,), mass=(9, 8), states=(4,), experts_mean_s=(9, 4), expert_weight=(9, 4), may_answer=(3,), branch_weight=(3,), behind=(1,), gain=(96,),
                             cdf=(6,), cdf_corrected=(6,), wear_paths_um=(4, 3), photo_value=(3,), action_cost=(3,)).items():
            self.assertEqual(a[k].shape, (n, *shape), k)
        np.testing.assert_allclose(a["mass"].sum((1, 2)), 1, atol=1e-10)
        np.testing.assert_allclose(a["states"].sum(1), 1, atol=1e-10)
        np.testing.assert_allclose(a["expert_weight"].sum((1, 2)), 1, atol=1e-10)
        np.testing.assert_allclose(a["branch_weight"].sum(1), 1, atol=1e-10)
        self.assertTrue((np.diff(a["cdf"], axis=1) >= 0).all() and (np.diff(a["cdf_corrected"], axis=1) >= 0).all())
        self.assertTrue((~a["may_answer"][:, 2]).all())                          # the endpoint of this data set is no crossing that paths can show
        self.assertTrue((a["slow_before"][1:] == a["slow_after"][:-1]).all())

    def test_it_equals_the_ordinary_pass(self):
        self.agree()

    def test_the_page_and_its_file(self):
        with tempfile.TemporaryDirectory() as d:
            trace.write(d, self.stories, self.at, dict(tool=self.u, arm="full", seed=0, fold=0, role="inner0", code="c" * 64))
            text = (Path(d) / "trace.md").read_text(encoding="utf8")
            self.assertEqual(text.count("## "), 1)
            with np.load(Path(d) / "trace.npz") as f:
                self.assertIn("as_it_came/mass", f.files)


class Repeats(Told):
    kinds = trace.EXTRA

    def test_repeats_and_second_questions_leave_no_trace(self):
        """Handbook, numerical acceptance: an empty, a repeated and a derivative-only packet give the state and the forecast of the clock alone."""
        self.agree()
        plain, clock = self.stories["as it came"], self.stories["asked twice"]["arrays"]
        for kind in trace.EXTRA:
            s = self.stories[kind]
            i = next(k for k, r in enumerate(s["roots"]) if r["packet"].endswith("/again"))
            self.assertEqual(s["roots"][i]["accepted"], [])
            self.assertEqual(bool(s["roots"][i]["repeated"]), kind == "repeated")
            for k in ("fast_after", "slow_after", "mass", "states", "wear_um"):
                np.testing.assert_allclose(s["arrays"][k][i], s["arrays"][k][i - 1], rtol=0, atol=1e-8, err_msg=f"{kind} {k}")
            for k in ("mass", "mean_s", "cdf", "branch_weight", "experts_mean_s", "expert_weight", "behind"):
                np.testing.assert_allclose(s["arrays"][k][i], clock[k][i], rtol=1e-8, atol=1e-8, err_msg=f"{kind} {k} beside the clock alone")
                np.testing.assert_allclose(s["arrays"][k][i + 1], plain["arrays"][k][i], rtol=2e-6, atol=1e-7, err_msg=f"{kind} {k} afterwards")


class Losses(Told):
    kinds = ("missing", "delayed")

    def test_absent_and_late_evidence_changes_the_forecast(self):
        self.agree()
        plain = self.stories["as it came"]["arrays"]["mean_s"]
        for kind in self.kinds:
            s = self.stories[kind]["arrays"]["mean_s"]
            self.assertFalse(len(s) == len(plain) and np.allclose(s, plain, rtol=1e-9), kind)
        lost = {k for r in self.stories["as it came"]["roots"] for k in r["accepted"]} - {k for r in self.stories["missing"]["roots"] for k in r["accepted"]}
        self.assertTrue(lost)
        late = self.stories["delayed"]["roots"]
        self.assertTrue(any(r["packet"].endswith("/delayed") and r["accepted"] for r in late))


class Damage(Told):
    kinds = ("mislabelled", "damaged")

    def test_false_words_and_damaged_signals_are_told_as_they_came(self):
        self.agree()
        plain = self.stories["as it came"]
        for kind in self.kinds:
            s = self.stories[kind]
            self.assertEqual([r["packet"] for r in s["roots"]], [r["packet"] for r in plain["roots"]])   # nothing is lost, only changed
            self.assertFalse(np.allclose(s["arrays"]["mean_s"], plain["arrays"]["mean_s"], rtol=1e-9), kind)
            self.assertTrue(np.array_equal(s["arrays"]["mean_s"][0], plain["arrays"]["mean_s"][0]), kind)  # and nothing before it happens


if __name__ == "__main__":
    unittest.main()
