"""Pretraining P1 to P3 (handbook 5, 15.1): nothing hidden leaks, targets by hand, labels stay where they belong."""
import copy
import math
import unittest

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_training import labels_of
from v21.data import synthetic
from v21.models.network import Design
from v21.objectives import pretrain as loss
from v21.training import pretrain, stages
from v21.training.replays import Made, Replays

FIT, MONITOR = ["T101", "T102", "T103", "T105"], ["T104"]


def equal(a, b):
    return torch.equal(a, b) if torch.is_tensor(a) else a == b  # a scaler also keeps the names of its fit tools


def role(change=None, **k):
    w = synthetic.workshop(5, seed=4, rate=6.0, extra=2)
    y = labels_of(w, [*FIT, *MONITOR])
    if change:
        change(y)
    return Replays(Made(w), FIT, y, pool=2, **k)


class Losses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = role()
        cls.net = stages.build(cls.r, Design(), 0)
        cls.table = pretrain.Passes(cls.r, FIT)
        x = cls.table.at(cls.table.everything())
        on = x["fresh"][..., 0]
        cls.x = {k: x[k][on] for k in ("force_x", "force_mask", "physical", "reference", "axes")}
        torch.manual_seed(1)
        cls.heads = loss.Decoders()
        for p in cls.heads.parameters():  # a decoder that starts at zero could not show a leak
            torch.nn.init.normal_(p, std=0.1)

    def test_hidden_force_leaves_no_trace(self):
        """Changing the hidden tokens and every descriptor that depends on them changes no reconstruction."""
        x, rng = self.x, lambda: torch.Generator().manual_seed(3)
        hidden = loss.hide(x["force_mask"] & x["axes"][..., None], rng())
        gone = loss.revealing(hidden)
        self.assertTrue((hidden & ~x["force_mask"]).sum() == 0 and hidden.flatten(1).any(-1).float().mean() > 0.9)
        other = {**x, "force_x": x["force_x"] + 5.0 * hidden[..., None], "physical": torch.where(gone, x["physical"] + 3.0, x["physical"])}
        got = [loss.force(self.net, z, gone, torch.cat((hidden.flatten(1), torch.zeros(len(hidden), 4, dtype=torch.bool)), -1)) for z in (x, other)]
        self.assertEqual(float((got[0][2] - got[1][2]).abs().max()), 0.0)
        self.assertGreater(float((loss.force(self.net, x)[2] - loss.force(self.net, other)[2]).abs().max()), 1e-3)
        share = hidden.flatten(1).sum(-1) / (x["force_mask"] & x["axes"][..., None]).flatten(1).sum(-1)
        self.assertAlmostEqual(float(share.mean()), 0.4, delta=0.05)

    def test_hidden_kind_leaves_no_trace(self):
        for name in loss.KINDS:
            gone, tokens = loss.kind_mask(name)
            n = len(self.x["axes"])
            gone, tokens = gone.expand(n, -1), tokens.expand(n, -1)
            other = {**self.x, "physical": torch.where(gone, self.x["physical"] * 2 + 1, self.x["physical"])}
            a, b = (loss.force(self.net, z, gone, tokens)[2] for z in (self.x, other))
            self.assertEqual(float((a - b).abs().max()), 0.0, name)
        self.assertEqual(sum(int(loss.kind_mask(k)[0].sum()) for k in loss.KINDS), 60)  # every descriptor has one kind

    def test_absent_axis_is_no_target(self):
        x = {**self.x, "axes": self.x["axes"].clone()}
        x["axes"][:, 2] = False
        rng = torch.Generator().manual_seed(0)
        hidden = loss.hide(x["force_mask"] & x["axes"][..., None], rng)
        self.assertFalse(hidden[:, 2].any())
        x2 = {**x, "force_x": x["force_x"].clone()}
        x2["force_x"][:, 2] = 9.0
        a, b = (loss.masked(self.net, self.heads, z, torch.Generator().manual_seed(0)) for z in (x, x2))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[2], b[2]))

    def test_matching_by_hand(self):
        score = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
        d = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        every = torch.ones(2, 2, dtype=torch.bool)
        got = loss.matching(score, d, every, 1.0)
        p = 1 / (1 + math.exp(-1))
        row = lambda a, b: -(p * math.log(math.exp(a) / (math.exp(a) + math.exp(b))) + (1 - p) * math.log(math.exp(b) / (math.exp(a) + math.exp(b))))  # noqa: E731
        self.assertAlmostEqual(float(got), (row(2, 0) + row(1, 0)) / 2, places=6)
        self.assertAlmostEqual(float(loss.matching(torch.zeros(5, 5), torch.rand(5, 5), torch.ones(5, 5, dtype=torch.bool), 1.0)), math.log(5), places=6)
        self.assertIsNone(loss.matching(score, d, torch.eye(2, dtype=torch.bool), 1.0))  # one candidate each: nothing to compare

    def test_cross_pairs_never_stay_in_one_tool(self):
        g = torch.Generator().manual_seed(0)
        sf, si = torch.randn(8, 32, generator=g).requires_grad_(), torch.randn(8, 32, generator=g)
        unit = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        wear = torch.tensor([10.0, 40, 70, 100, 12, 41, 69, 101])
        base = loss.crossed(sf, si, wear, unit, 20.0)
        alone = loss.crossed(sf[:4], si[:4], wear[:4], unit[:4], 20.0)
        self.assertIsNone(alone)
        # by hand: one direction over the other tool's rows only
        s = loss.similarity(sf, si) / loss.TAU
        want = []
        for q in (s, s.T):
            for i in range(8):
                js = [j for j in range(8) if unit[j] != unit[i]]
                t = torch.softmax(torch.tensor([-abs(float(wear[i] - wear[j])) / 20 for j in js]), -1)
                want.append(-(t * torch.log_softmax(q[i, js], -1)).sum())
        self.assertAlmostEqual(float(base), float(torch.stack(want).mean()), places=5)

    def test_intervals_sharing_a_capture_do_not_compete(self):
        heads = loss.Heads(3)
        g = torch.Generator().manual_seed(0)
        x = [torch.randn(3, 32, generator=g) for _ in range(4)]
        rate, gap = torch.tensor([1.0, 2.0, 5.0]), torch.ones(3)
        chained = torch.tensor([[0, 1], [1, 2], [7, 8]])  # the first two share capture 1
        a = loss.increments(heads, x[:2], x[2:], gap, rate, chained, 1.0)
        z = loss.similarity(heads.change[0](x[2] - x[0]), heads.change[1](x[3] - x[1])) / loss.TAU
        want, near = [], {0: [0, 2], 1: [1, 2], 2: [0, 1, 2]}
        for q in (z, z.T):
            for i, js in near.items():
                t = torch.softmax(-(rate[js] - rate[i]).abs(), -1)
                want.append(-(t * torch.log_softmax(q[i, js], -1)).sum())
        self.assertAlmostEqual(float(a), float(torch.stack(want).mean()), places=5)
        self.assertIsNone(loss.increments(heads, x[:2], x[2:], gap, torch.ones(3), chained, 1.0))  # equal rates: nothing to tell apart

    def test_reversal_touches_the_input_only(self):
        heads = loss.Heads(2)
        s = torch.randn(8, 32, requires_grad=True)
        c, unit, level = torch.zeros(8, 16), torch.tensor([0, 1] * 4), torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
        got = {}
        for strength in (0.05, 0.0, -1.0):  # -1 gives the ordinary gradient
            v, used, _ = loss.identity(heads, s, c, level, unit, strength)
            got[strength] = torch.autograd.grad(v, [s, heads.who[0].weight])
        self.assertLess(float((got[0.05][0] + 0.05 * got[-1.0][0]).abs().max()), 1e-9)
        self.assertEqual(float(got[0.0][0].abs().max()), 0.0)
        self.assertTrue(torch.equal(got[0.05][1], got[-1.0][1]))
        self.assertEqual(loss.identity(heads, s, c, level, torch.zeros(8, dtype=torch.long), 0.1)[0], None)
        only = torch.tensor([0, 1, 0, 1, 0, 0, 0, 1])  # the middle third holds one tool
        self.assertAlmostEqual(loss.identity(heads, s, c, level, only, 0.1)[1], 6 / 8)

    def test_clock_and_horizons(self):
        t = torch.arange(1, 11).double()[None].repeat(2, 1) * 100
        gap, valid = torch.full((2, 10), 100.0).double(), torch.ones(2, 10, dtype=torch.bool)
        valid[1, 7:] = False
        s = (t.log()[..., None] * torch.linspace(-1, 1, 32).double()).float()
        clock = loss.Clock(s, t, gap, valid, penalty=1e-9)
        x = torch.stack([s.roll(-h, 1) - s for h in loss.HORIZONS], 2)
        self.assertTrue(torch.isfinite(clock(t, gap)).all())
        for h, count in ((1, (9, 6)), (2, (8, 5)), (4, (6, 3))):
            self.assertEqual(tuple(loss.ahead(valid, h).sum(1).tolist()), count)
        got = loss.future(x, s, torch.zeros_like(x), valid, valid)
        self.assertLess(float(got[0]), 1e-9)          # the true change leaves no error
        self.assertAlmostEqual(float(got[1]), float(got[2]), places=6)  # a silent clock equals "nothing changes"
        self.assertLess(float(loss.future(torch.zeros_like(x), s, clock(t, gap), valid, valid)[0]), float(got[1]))
        zero = loss.Clock(s, t, gap, valid, adjusted=False)
        self.assertEqual(float(zero(t, gap).abs().max()), 0.0)

    def test_order(self):
        t, keep = torch.tensor([[0.0, 100, 200]]), torch.ones(1, 3, dtype=torch.bool)
        self.assertAlmostEqual(float(loss.ordered(torch.tensor([[0.0, 0.05, 0.5]]), t, keep, 100.0)), 0.05 / 3, places=6)
        self.assertIsNone(loss.ordered(torch.zeros(1, 3), t, keep, 500.0))

    def test_every_pass_is_an_anchor_once(self):
        for counts in ([40, 60, 52], [8, 9]):
            plan = pretrain.epoch_plan(counts, 0, 3)
            self.assertEqual(plan.shape[0], max(math.ceil(c / 8) for c in counts))
            for u, c in enumerate(counts):
                got = plan[:, u][plan[:, u] >= 0]
                self.assertEqual(sorted(got.tolist()), list(range(c)))
            for row in plan[:, 0]:
                x = np.sort(row[row >= 0].numpy())
                self.assertTrue((np.diff(x) >= 1).all())
        self.assertFalse(torch.equal(pretrain.epoch_plan([40], 0, 1), pretrain.epoch_plan([40], 0, 2)))


class Stages(unittest.TestCase):
    def train(self, plan, change=None, design=Design()):
        r = role(change)
        net = stages.build(r, design, 0)
        before = copy.deepcopy(net.state_dict())
        small = dict(P1=2, P2=2, P3=1)
        kept, pretrain.CEILING = pretrain.CEILING, small
        try:
            out = pretrain.Pretraining(net, r, MONITOR, plan).run(log=lambda *_: None)
        finally:
            pretrain.CEILING = kept
        return net, before, out

    def test_whole_course(self):
        net, before, out = self.train(pretrain.Plan())
        moved = {k for k, v in net.state_dict().items() if not equal(v, before[k])}
        self.assertTrue(moved)
        self.assertTrue(all(k.startswith(("adapters.", "factors.")) for k in moved))
        self.assertFalse([k for k in moved if k.startswith(pretrain.TEXT)])
        h = out["P2"]["history"][-1]
        for k in ("align", "cross", "change", "who", "fact_recon", "fact_private", "fact_context", "fact_settings", "token", "photo", "kind", "words"):
            self.assertTrue(h[k] is not None and math.isfinite(h[k]), k)
        for stage in ("P1", "P2", "P3"):
            self.assertTrue(math.isfinite(out[stage]["monitor"]))
            self.assertGreater(out[stage]["probe"]["rank_photo"], 1)

    def test_label_free_course_ignores_wear(self):
        def scramble(y):
            for k in y.wear:
                y.wear[k] = 200 - y.wear[k]
        plan = pretrain.Plan(labelled=False)
        a, b = self.train(plan)[0], self.train(plan, scramble)[0]
        c, d = self.train(pretrain.Plan(stages=("P1", "P2")))[0], self.train(pretrain.Plan(stages=("P1", "P2")), scramble)[0]
        same = lambda x, y: all(equal(v, y.state_dict()[k]) for k, v in x.state_dict().items() if k.startswith(("adapters", "factors")))  # noqa: E731
        self.assertTrue(same(a, b))
        self.assertFalse(same(c, d))  # the labelled version does use it

    def test_monitor_wear_never_matters(self):
        def scramble(y):
            for k in y.wear:
                if k.startswith("T104"):
                    y.wear[k] = 200 - y.wear[k]
        plan = pretrain.Plan(stages=("P2",))
        a, b = self.train(plan)[0], self.train(plan, scramble)[0]
        self.assertTrue(all(equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
