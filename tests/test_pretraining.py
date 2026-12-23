"""Pretraining losses against known answers, and proof that nothing temporary remains in the model."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import torch  # noqa: E402

from models.fusion import Architecture  # noqa: E402
from objectives import contrastive, vicreg  # noqa: E402
from objectives.masked_features import MaskedForce, hide, revealing  # noqa: E402
from objectives.temporal import NextPass, Teacher  # noqa: E402
from tests.fixtures import tools as fx  # noqa: E402
from tests.test_training import cohort, quiet, roles  # noqa: E402
from training.arms import Arm  # noqa: E402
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
        a, b = (net.head(net.gru(x[None])[0][0]) for x in (s, other))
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


class Stages(unittest.TestCase):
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
