"""Pretraining losses against known answers, and proof that nothing temporary remains in the model."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from models.fusion import Architecture  # noqa: E402
from objectives import contrastive, vicreg  # noqa: E402
from objectives.masked_features import MaskedForce, hide, revealing  # noqa: E402
from objectives.temporal import NextPass, Teacher  # noqa: E402
from tests.fixtures import tools as fx  # noqa: E402
from tests.test_training import cohort, quiet, roles  # noqa: E402
from training.arms import Arm  # noqa: E402
from training import probes  # noqa: E402
from training.pretrain import CEILING, Pretrain, flat, pool  # noqa: E402
from training.trainer import Fit  # noqa: E402


def setUpModule():
    torch.set_num_threads(1)


class Masking(unittest.TestCase):
    def test_hidden_values_never_reach_the_visible_side(self):
        data = fx.tools()
        net, a = fx.model(Architecture(), data)
        b = fx.batch([fx.packets(data)["A"]], a)
        b = flat(b, b["mask"]["F"][0].any(-1).any(-1).nonzero().flatten())
        torch.manual_seed(0)
        part = MaskedForce()
        hidden = torch.zeros_like(b["mask"]["F"])
        hidden[:, 1] = True  # a complete axis
        lost = revealing(hidden)
        self.assertEqual(sorted(set(lost.nonzero()[:, 1].tolist())), [*range(16, 32), 48, 50, 51, 53, 55, 58])
        changed = {**b, "x": {**b["x"], "F": b["x"]["F"].clone()}, "physical": b["physical"].clone()}
        changed["x"]["F"][:, 1] = 1e4
        changed["physical"][lost] = -1e4
        for x, y in zip(part.encode(net.evidence, b, hidden), part.encode(net.evidence, changed, hidden)):
            self.assertTrue(torch.equal(x, y))
        visible = {**b, "x": {**b["x"], "F": b["x"]["F"].clone()}}
        visible["x"]["F"][:, 0] += 1
        self.assertFalse(torch.equal(part.encode(net.evidence, b, hidden)[0], part.encode(net.evidence, visible, hidden)[0]))
        loss, zero = part(net.evidence, pool, b, hidden)
        loss.backward()
        self.assertTrue(float(loss) > 0 and float(zero) > 0)
        self.assertAlmostEqual(float(loss) / float(zero), 1.0, delta=0.01)  # training starts from the training-mean guess
        self.assertGreater(float(net.evidence.adapters.proj["force"][0].weight.grad.abs().sum()), 0)

    def test_masks_hide_about_40_percent_only_valid_tokens_and_leave_something(self):
        rng = torch.Generator().manual_seed(0)
        valid = torch.ones(400, 3, 4, dtype=torch.bool)
        valid[200:, 2] = False
        h = hide(valid, rng)
        self.assertFalse((h & ~valid).any())
        self.assertTrue((valid & ~h).flatten(1).any(1).all())
        self.assertAlmostEqual(float(h.sum() / valid.sum()), 0.4, delta=0.05)
        whole = float((h.all(-1)).any(-1).float().mean())
        self.assertAlmostEqual(whole, 0.15, delta=0.06)
        single = torch.zeros(1, 3, 4, dtype=torch.bool)
        single[0, 0, 0] = True
        self.assertFalse(hide(single, rng).any())


class Losses(unittest.TestCase):
    def test_visual_loss_punishes_a_constant_answer(self):
        torch.manual_seed(0)
        z = torch.randn(200, 32)
        self.assertAlmostEqual(float(vicreg.loss(z * 0, z * 0)), 25 * 0.99, places=4)
        self.assertLess(float(vicreg.loss(z, z)), 5)
        moved = float(vicreg.loss(z, z + 1)) - float(vicreg.loss(z, z))
        self.assertAlmostEqual(moved, 25.0, places=3)
        self.assertGreater(vicreg.effective_rank(z), 25)
        self.assertLess(vicreg.effective_rank(z[:, :1].expand(-1, 32)), 1.01)

    def test_alignment_prefers_true_pairs_and_keeps_every_candidate(self):
        torch.manual_seed(0)
        z, t = torch.randn(12, 32), torch.arange(12.0) * 100
        tau = contrastive.temperature(torch.zeros(()))
        self.assertAlmostEqual(float(tau), 0.1, places=6)
        self.assertTrue(float(torch.tensor(0.03)) <= float(contrastive.temperature(torch.tensor(-99.0))) < float(
            contrastive.temperature(torch.tensor(99.0))) <= 0.5)
        good, bad = contrastive.loss(z, z, t, tau)[0], contrastive.loss(z, z.roll(5, 0), t, tau)[0]
        self.assertLess(float(good), 0.1)
        self.assertGreater(float(bad), 1.0)  # not the trivial zero of a masked-out table
        rows = contrastive.soft_targets(t, 300.0)
        self.assertTrue(torch.allclose(rows.sum(-1), torch.ones(12)))
        self.assertTrue((rows.argmax(-1) == torch.arange(12)).all())
        self.assertEqual(contrastive.loss(z[:1], z[:1], t[:1], tau)[1], False)
        self.assertEqual((contrastive.retrieval(z, z), contrastive.retrieval(z, z.roll(1, 0))), (1.0, 0.0))

    def test_next_pass_prediction_is_causal_and_its_teacher_is_not_trained(self):
        torch.manual_seed(0)
        net, s = NextPass(), torch.randn(8, 32)
        other = s.clone()
        other[5:] += 3
        a, b = (net.predict(x, x) for x in (s, other))
        self.assertTrue(torch.equal(a[:5], b[:5]))
        x = s.clone().requires_grad_()
        y = s.clone().requires_grad_()
        net(x, y)[0].backward()
        self.assertIsNone(y.grad)
        self.assertGreater(float(x.grad.abs().sum()), 0)
        self.assertEqual(float(net(torch.ones(5, 32), torch.ones(5, 32))[1]), 0.0)
        with torch.no_grad():
            net.order.weight.fill_(1.0)
        up = torch.arange(6.0)[:, None].expand(6, 32)
        t = torch.arange(6.0) * 100
        self.assertEqual(float(net.ordering(up, t, 200)), 0.0)
        self.assertGreater(float(net.ordering(-up, t, 200)), 1.0)
        layer = torch.nn.Linear(2, 2)
        teacher = Teacher(layer)
        before = teacher.module.weight.clone()
        with torch.no_grad():
            layer.weight += 1
        teacher.update(layer)
        self.assertTrue(torch.allclose(teacher.module.weight, before + 0.01))
        self.assertFalse(teacher.module.weight.requires_grad)


    def test_next_pass_prediction_starts_at_repeating_and_learns_a_change(self):
        torch.manual_seed(0)
        way = torch.randn(32) / 4
        tools = [torch.randn(32) + torch.arange(20.0)[:, None] * way * (1 + i / 4) for i in range(5)]
        net = NextPass()
        loss, still = net(tools[4], tools[4])
        self.assertLess(abs(float(loss / still) - 1), 0.02)  # a random predictor began 2.65 times worse than repeating
        opt = torch.optim.AdamW(net.parameters(), 3e-3)
        for _ in range(60):
            opt.zero_grad()
            sum(net(s, s)[0] for s in tools[:4]).backward()
            opt.step()
        loss, still = net(tools[4], tools[4])
        self.assertLess(float(loss / still), 0.5)

    def test_moving_away_from_the_teacher_is_not_charged_to_the_prediction(self):
        torch.manual_seed(0)
        net, t = NextPass(), torch.randn(9, 32)
        with torch.no_grad():
            for p in net.head.parameters():
                p.zero_()
        ahead, still = net(t + 0.5, t)
        self.assertEqual(float(ahead), float(still))
        noise = 5 + torch.randn(200, 32) / 2
        self.assertLess(float(net.average(noise) / net(noise, noise)[1]), 0.6)  # smoothing alone beats repeating noisy passes
        rising = torch.arange(20.0)[:, None].expand(20, 32) / 5
        self.assertGreater(float(net.average(rising)), float(net(rising, rising)[1]))

    def test_repeating_the_current_pass_gives_the_encoder_no_gradient(self):
        net, s = NextPass(), torch.randn(6, 32, requires_grad=True)
        with torch.no_grad():
            for p in net.head.parameters():
                p.zero_()
        net(s, torch.randn(6, 32))[0].backward()
        self.assertEqual(float(s.grad.abs().sum()), 0.0)

    def test_alignment_loss_lies_between_its_bounds(self):
        torch.manual_seed(0)
        t = torch.arange(12.0) * 100
        for width in (None, 300.0):
            uniform, floor = contrastive.bounds(t, width)
            self.assertAlmostEqual(uniform, float(contrastive.loss(torch.ones(12, 4), torch.ones(12, 4), t, 0.1, width)[0]), places=5)
            self.assertLess(floor, uniform)
            self.assertGreaterEqual(float(contrastive.loss(torch.randn(12, 32), torch.randn(12, 32), t, 0.1, width)[0]), floor)
        p = contrastive.soft_targets(t.double(), 300.0)
        self.assertAlmostEqual(contrastive.bounds(t, 300.0)[1], float(torch.distributions.Categorical(p).entropy().mean()), places=10)


class Probes(unittest.TestCase):
    def test_wear_is_found_when_present_and_a_tool_only_by_its_own_mark(self):
        rng = np.random.default_rng(0)
        wear = {u: np.linspace(20, 120, 40) + rng.normal(0, 1, 40) for u in "ABCDEF"}
        wear["B"][3] = np.nan
        plain = {u: rng.normal(size=(40, 8)) for u in wear}
        told = {u: np.c_[x[:, :7], np.nan_to_num(wear[u], nan=0.0) + 0.0] for u, x in plain.items()}
        marked = {u: x + 5 * i * np.eye(8)[i] for i, (u, x) in enumerate(plain.items())}
        good, bad = (probes.wear(x, wear, list("ABCDE"), ["F"]) for x in (told, plain))
        self.assertLess(good["mae_um"], 3)
        self.assertGreater(good["ranking"], 0.99)
        self.assertGreater(bad["mae_um"], 15)
        self.assertLess(abs(bad["ranking"]), 0.6)
        self.assertGreater(probes.identity(marked)["accuracy"], 0.8)
        self.assertLess(probes.identity(plain)["accuracy"], 0.35)
        self.assertIsNone(probes.wear(plain, {u: v * np.nan for u, v in wear.items()}, list("ABCDE"), ["F"]))

    def test_ranking_is_the_spearman_correlation(self):
        from scipy.stats import spearmanr

        a, b = np.random.default_rng(1).integers(0, 9, (2, 50))
        self.assertAlmostEqual(probes.ranking(a, b), float(spearmanr(a, b)[0]), places=12)
        self.assertIsNone(probes.ranking(a, a * 0))


class Stages(unittest.TestCase):
    def fit(self, stages, role="inner0", epochs=None):
        c, lab, _ = cohort(8)
        mild = {e.key: [e.raw[0].payload["x"] * (1 + 0.01 * i) for i in range(4)] for v in c.events.values() for e in v
                if e.key.endswith("/image")}
        hook = Pretrain(stages, mild)
        return hook, Fit(Arm("x", "p", "", Architecture(private="split"), pretrain=stages), c, lab, roles(c, role),
                         ceilings=dict(fusion=1, hmm=1, expert=1, joint=1), epochs=epochs, log=quiet, init=hook)

    def test_all_stages_run_in_a_row_without_a_monitor_and_are_probed(self):
        order = ("S1a", "S1b", "S2", "S3")
        hook, f = self.fit(order, "refit", dict.fromkeys(order, 1))
        f.prepare()
        report = f.history["pretraining"]
        self.assertEqual(list(report), ["before", *order])
        for x in (report["before"], *(report[s]["after"] for s in order)):
            self.assertIsNone(x["force"]["wear"])  # no tool is held out here
            self.assertTrue(0 <= x["photo"]["identity"]["accuracy"] <= 1)

    def test_next_pass_prediction_cannot_win_by_making_every_pass_the_same(self):
        hook, f = self.fit(("S3",))
        f.init = None
        f.prepare()
        hook.fit, hook.evidence, hook.extra = f, f.evidence, NextPass()
        hook.teacher = Teacher(f.evidence)
        hook.teacher.module.evidence = hook.teacher.module
        u = f.monitor_tools[0]
        honest = hook.criterion("S3", u)
        with torch.no_grad():
            for net in (f.evidence, hook.teacher.module):
                for p in net.parts.shared.parameters():
                    p.zero_()
            for p in hook.extra.head.parameters():
                p.zero_()
        b = hook.tool(u)
        same = [hook.summary(e, b)[0] for e in (f.evidence, hook.teacher.module)]
        self.assertEqual(float(hook.extra(*same)[0]), 0.0)  # the raw loss calls this perfect
        self.assertEqual(hook.criterion("S3", u), 1.0)
        self.assertTrue(honest > 0)

    def test_alignment_is_judged_by_alignment_alone(self):
        hook, f = self.fit(("S2",))
        f.prepare()
        u = f.monitor_tools[0]
        from training.pretrain import Aligner
        hook.extra = Aligner().eval()
        f.evidence.eval()
        with torch.no_grad():
            value = hook.criterion("S2", u)
            self.assertAlmostEqual(value, float(hook.aligned(u, hook.tool(u), "S2", penalty=False)), places=12)
            self.assertNotAlmostEqual(value, float(hook.loss("S2", u, -1)), places=3)

    def test_every_stage_runs_and_the_model_keeps_its_ordinary_shape(self):
        c, lab, _ = cohort(8)
        arch = Architecture(private="split", interaction="attention")
        one = dict(fusion=1, hmm=1, expert=1, joint=1)
        mild = {e.key: [e.raw[0].payload["x"] * (1 + 0.01 * i) for i in range(4)] for v in c.events.values() for e in v
                if e.key.endswith("/image")}
        plain = Fit(Arm("p", "A1", "", arch), c, lab, roles(c), ceilings=one, log=quiet)
        plain.prepare()
        keep = dict(CEILING)
        try:
            CEILING.update(dict.fromkeys(CEILING, 1))
            for stage in CEILING:
                hook = Pretrain((stage,), mild)
                f = Fit(Arm(stage, "p", "", arch, pretrain=(stage,)), c, lab, roles(c), ceilings=one, log=quiet, init=hook)
                f.prepare()
                self.assertEqual({k: getattr(v, "shape", None) for k, v in f.evidence.state_dict().items()},
                                 {k: getattr(v, "shape", None) for k, v in plain.evidence.state_dict().items()})
                a, b = (x.evidence.adapters.proj["force"][0].weight for x in (f, plain))
                self.assertEqual(torch.equal(a, b), stage == "S1b", stage)  # S1b trains the photo side only
                self.assertTrue(f.history["pretraining"][stage]["checks"])
                self.assertEqual(f.history[stage]["best_epoch"], 1)
        finally:
            CEILING.update(keep)
        f.run_stage("fusion")
        self.assertIsNone(hook.extra)


if __name__ == "__main__":
    unittest.main()
