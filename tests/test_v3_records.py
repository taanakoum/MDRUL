"""Forecasts of V3 on disk: scores come from the file alone, the file holds no outcome, and reading it gives back the published law."""
import tempfile
import unittest
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from v3.distributions.law import Blend, Lognormal, Mixture
from v3.distributions.table import NODES, Table, grid, tabulate
from v21.evaluation import records as files
from v21.evaluation import scores


def mixture(n, parts=3, seed=0, spread=(0.05, 1.4)):
    g = np.random.default_rng(seed)
    w = torch.from_numpy(g.dirichlet(np.ones(parts), n)).log()
    return Mixture(w, Lognormal(torch.from_numpy(g.uniform(0.5, 4.5, (n, parts))), torch.from_numpy(g.uniform(*spread, (n, parts)))))


class Tables(unittest.TestCase):
    def test_both_tails_are_kept_at_every_node(self):
        law = mixture(6)
        t, r = Table(**tabulate(law)), grid()[None, 1:].expand(6, -1)
        for name in ("log_sf", "log_cdf"):
            a, b = getattr(law, name)(r), getattr(t, name)(r)
            on = a > -600
            self.assertLess(float(((a - b).abs() / a.abs().clamp_min(1e-3))[on].max()), 2e-5, name)      # stored in single precision

    def test_it_is_a_law_and_close_to_the_one_it_stands_for(self):
        law = mixture(5, seed=1)
        t = Table(**tabulate(law))
        r = torch.cat((torch.tensor([0.0]), torch.logspace(-1, 6.5, 4000, dtype=torch.float64)))[None].expand(5, -1)
        s, f = t.sf(r), t.cdf(r)
        self.assertTrue((s[:, 1:] <= s[:, :-1] + 1e-12).all())
        torch.testing.assert_close(s + f, torch.ones_like(s), atol=1e-9, rtol=0)
        self.assertLess(float((s - law.sf(r)).abs().max()), 2e-3)
        torch.testing.assert_close(t.mean(), law.mean(), rtol=3e-3, atol=0)
        torch.testing.assert_close(t.variance().sqrt(), law.variance().sqrt(), rtol=2e-2, atol=0)
        y = torch.tensor([80.0, 300.0, 1500.0, 20.0, 4000.0], dtype=torch.float64)
        torch.testing.assert_close(t.log_pdf(y), law.log_pdf(y), atol=2e-2, rtol=0)
        # the density belongs to the same law as the cdf, whatever the original was
        h = 1e-3
        slope = (t.cdf((y + h)[:, None]) - t.cdf((y - h)[:, None]))[:, 0] / (2 * h)
        torch.testing.assert_close(t.log_pdf(y).exp(), slope, rtol=1e-4, atol=0)

    def test_its_own_quantiles_and_crps_agree_with_the_general_ones(self):
        from v3.distributions.law import Law
        for seed in range(3):
            t, q = Table(**tabulate(mixture(8, 3, seed))), torch.tensor([1e-4, 0.05, 0.2, 0.4999, 0.5, 0.5001, 0.95, 0.9999], dtype=torch.float64)
            torch.testing.assert_close(t.quantile(q), Law.quantile(t, q), rtol=1e-9, atol=1e-6)
            y = torch.tensor([3.0, 90.0, 100.0, 299.0, 800.0, 2500.0, 9000.0, 40000.0], dtype=torch.float64)
            torch.testing.assert_close(t.crps(y), Law.crps(t, y, points=160), rtol=2e-4, atol=1e-3)

    def test_nothing_to_store(self):
        self.assertEqual(tabulate(mixture(3)[torch.arange(0)])["tail"].shape, (0, NODES))


class Files(unittest.TestCase):
    def test_a_record_gives_back_the_law_and_its_scores(self):
        from v3.evaluation import records

        n = 7
        neural, physical = mixture(n, 4, 2), Lognormal(torch.linspace(1.5, 3.5, n)[:, None], torch.full((n, 1), 0.4))
        w = torch.log(torch.tensor([[0.3, 0.7]], dtype=torch.float64)).expand(n, 2)
        whole = Blend([Mixture(torch.zeros(n, 1, dtype=torch.float64), physical), neural], w)
        r = {f"n_{k}": v for k, v in tabulate(neural).items()}
        r.update(p_mu=physical.mu[:, 0].numpy(), p_sd=physical.sd[:, 0].numpy(), log_branch=w.numpy(), tau_s=np.arange(n) * 60.0, events=np.array([f"P{i}/end" for i in range(n)]))
        with tempfile.TemporaryDirectory() as d:
            files.write(Path(d) / "f.npz", dict(arm="made"), {("T1", "natural"): r})
            header, rows = files.read(Path(d) / "f.npz")
        got, sure = files.lifetime(rows["T1", "natural"]), records.law(rows["T1", "natural"], "exact")
        torch.testing.assert_close(got.log_pdf(torch.linspace(50, 3000, n, dtype=torch.float64)), sure.log_pdf(torch.linspace(50, 3000, n, dtype=torch.float64)), atol=2e-3, rtol=0)
        y = torch.linspace(100, 2500, n, dtype=torch.float64)
        torch.testing.assert_close(got.mean(), whole.mean(), rtol=3e-3, atol=0)
        torch.testing.assert_close(got.log_pdf(y), whole.log_pdf(y), atol=2e-2, rtol=0)
        torch.testing.assert_close(got.crps(y), whole.crps(y), rtol=3e-3, atol=0.05)
        torch.testing.assert_close(records.law(r, "P").mean(), whole.laws[0].mean(), rtol=1e-12, atol=0)
        self.assertIsNone(records.endpoint(r))

    def test_a_file_with_outcomes_is_refused(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            files.write(Path(d) / "f.npz", {}, {("T1", "natural"): dict(y=np.zeros(2))})

    def test_the_levels_are_those_of_the_scores(self):
        from v3.evaluation import records
        self.assertEqual(tuple(records.LEVELS), tuple(scores.QUANTILES))

    def test_a_real_pass_gives_what_the_scores_read(self):
        """The names of V2.1 keep their meaning: `wear` belongs to the position of the pass, not to the tool as a whole."""
        from tests.test_v3_tasks import configure, material
        from v3.evaluation import records
        from v3.training.course import Course
        from v21.data.events import Spec
        from v21.training.stages import resting

        role, watch, _ = material(0, "inner0", 4, 0, "{}")
        course = Course(role, watch, *configure("full")[:2], 0, log=lambda *_: None)
        with torch.no_grad():
            course.net.ref.progression.offset.copy_(torch.linspace(-3, 3, course.net.ref.progression.offset.numel()).view_as(course.net.ref.progression.offset)) \
                if hasattr(course.net.ref.progression, "offset") else None
        r = records.forecasts(course, ["T107"], {"natural": Spec()})["T107", "natural"]
        item = course.item("T107")
        with resting(course.net), torch.no_grad():
            x = course.batch([item])
            o = course.net(x["b"], keep_tasks=True)
            on = x["b"]["valid"] & x["b"]["query"]
            here = course.net.ref.progression.at_block(o["state"]["common"], x["b"]["block"])[on]
        np.testing.assert_allclose(r["wear"], here.numpy(), atol=1e-5)
        np.testing.assert_allclose(r["common"], o["state"]["common"][on].numpy(), atol=1e-5)
        self.assertEqual(r["new"].shape, (len(r["tau_s"]), 3))
        for name in ("s_tail", "moves", "x", "parts_weight", "alone_mu", "log_pi"):
            self.assertEqual(len(r[name]), len(r["tau_s"]), name)
        np.testing.assert_allclose(r["moves"].sum(-1), 1, atol=1e-9)
        with self.assertRaises(AssertionError):
            records.forecasts(course, ["T101"], {"natural": Spec()})               # the role holds its outcomes


if __name__ == "__main__":
    unittest.main()
