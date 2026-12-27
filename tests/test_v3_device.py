"""The training code on a card: nothing of the processor meets anything of the card, results can be read anywhere, and the numbers are the same."""
import contextlib
import tempfile
import unittest
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from tests import pretend
from tests.test_v3_tasks import ONE, configure, labels_of
from v3 import device
from v3.training import keys, loop
from v3.training.plan import How
from v21.data import synthetic
from v21.training.replays import Made, Replays


class Card(unittest.TestCase):
    @staticmethod
    def update():
        """Parameters after two clipped steps of the optimizer that every stage uses."""
        torch.manual_seed(3)
        net = torch.nn.Sequential(torch.nn.Linear(40, 64), torch.nn.LayerNorm(64), torch.nn.GELU(), torch.nn.Linear(64, 9))
        x, opt = torch.randn(17, 40), torch.optim.AdamW(net.parameters(), 1e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            net(x).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
        return [p.detach() for p in net.parameters()]

    def test_the_pretended_card_objects_like_a_real_one(self):
        with pretend.card():
            a, b = torch.ones(3), torch.from_numpy(np.ones(3))
            self.assertTrue(pretend.marked(a) and pretend.marked(b) and pretend.marked(a + b))
            with torch.device("cpu"):
                c = torch.ones(3)
            self.assertFalse(pretend.marked(c))
            for bad in (lambda: a + c, lambda: torch.cat((a, c)), lambda: torch.stack([a, c]), lambda: torch.where(c > 0, a, a), lambda: np.asarray(a), lambda: c[a.long()]):
                with self.assertRaises(pretend.Mixed):
                    bad()
            self.assertTrue(pretend.marked(a * c.sum()) and pretend.marked(a[c.long()]))   # single numbers and indices may come from anywhere
            self.assertEqual(a.numpy().tolist(), [1, 1, 1])
            net = torch.nn.Linear(3, 2)
            self.assertTrue(pretend.marked(net(a)))
            net(a).sum().backward()
            self.assertTrue(pretend.marked(net.weight.grad))
            with torch.device("cpu"):
                away = torch.nn.Linear(3, 2)
            with self.assertRaises(pretend.Mixed):
                away(a)
            self.assertTrue(pretend.marked(away.to(torch.get_default_device())(a)))
            self.assertFalse(pretend.marked(device.on_cpu(dict(x=[a]))["x"][0]))
            self.assertTrue(pretend.marked(device.here(dict(x=[c]))["x"][0]))
            self.assertEqual(device.tag(), "cuda/pretended")
            got = self.update()
            self.assertTrue(isinstance(torch.Generator(), torch.Generator) and isinstance(torch.default_generator, torch.Generator))
            self.assertIsNotNone(torch.Generator | None)       # torch writes this in modules that it imports late
            self.assertEqual(torch.rand(3, generator=torch.Generator().manual_seed(4)).tolist(), torch.rand(3, generator=device.ORIGINAL["generator"]().manual_seed(4)).tolist())
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(got, self.update())))
        self.assertEqual(device.tag(), "cpu")
        self.assertIs(torch.from_numpy, device.ORIGINAL["from_numpy"])


def course(until, disk=None, rate=26.0, log=lambda *_: None, **more):
    """A short course on a small workshop, without teachers inside teachers, one epoch per stage."""
    from v3.training.course import Course

    w = synthetic.workshop(6, seed=4, rate=rate, extra=2)
    fit, watch = ("T101", "T102", "T103", "T105", "T106"), ("T104",)
    s, h, _ = configure("uniform")
    how = How(**{**h.__dict__, "ceilings": ONE, "paths": 8, **more})
    with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(device, "batch", lambda cpu, card: cpu):
        return Course(Replays(Made(w), list(fit), labels_of(w, [*fit, *watch]), pool=2), watch, s, how, 0, log=log, disk=disk).run(until)


def numbers(c):
    return {k: v.detach() for k, v in c.net.state_dict().items() if torch.is_tensor(v)}


class Training(unittest.TestCase):
    """Stages of one epoch on the processor and on the pretended card. `python -m tests.test_v3_device P9c processor FILE STORE` and the same with
    `card` run the later stages with their teachers and compare them; each takes about ten minutes."""

    def test_the_first_gradients_are_equal(self):
        class Stop(Exception):
            pass

        def first():
            seen = {}

            def norms(named):
                seen.update({n: p.grad.detach().clone() for n, p, _ in named if p.grad is not None})
                raise Stop
            with mock.patch.object(loop, "norms", norms), self.assertRaises(Stop):
                course("P3")
            return seen
        plain = first()
        with pretend.card():
            got = first()
        self.assertGreater(len(plain), 50)
        for k, v in plain.items():
            self.assertTrue(torch.equal(v, got[k]), k)

    def test_nothing_is_mixed_and_the_stages_agree(self):
        """From the second update on, single-precision sums run in another order, because every copy to the card adds a node to the graph of the
        gradients. The monitors of finished stages therefore agree closely, not exactly."""
        plain = course("P5c").report
        with pretend.card() as watch:
            c = course("P5c")
            self.assertGreater(watch.count, 1000)
            self.assertTrue(all(pretend.marked(p) for p in c.net.parameters()))
        judged = [k for k, r in plain.items() if isinstance(r, dict) and r.get("monitor") is not None]
        self.assertEqual(judged, ["P1", "P2", "P3", "P4", "P5a", "P5b.0", "P5b.1", "P5c"])
        for k in judged:
            self.assertAlmostEqual(c.report[k]["monitor"] / plain[k]["monitor"], 1.0, delta=1e-4, msg=k)

    def test_pretraining_goes_on_after_an_interruption(self):
        """What P1 left was read back to the processor and then met numbers of the card."""
        from v3.training.pretrain import Pretraining

        with tempfile.TemporaryDirectory() as d, pretend.card():
            with mock.patch.object(Pretraining, "P3", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                course("P3", keys.Disk(d))
            c = course("P3", keys.Disk(d))
            self.assertTrue(all(pretend.marked(v) for v in pretend.tensors(c.after_first)))


def whole(until, where, file, store):
    """The longer chain on one place, on a workshop whose tools live long enough for every stage. Each place writes its numbers; the second
    one compares. store: finished stages, so that an interrupted run goes on."""
    import time
    from pathlib import Path

    begun = time.time()
    with pretend.card() if where == "card" else contextlib.nullcontext():
        c = course(until, keys.Disk(Path(store) / where), rate=18.0, log=lambda m: print(f"{time.time() - begun:7.1f} {where} {m}", flush=True))
        torch.save(device.on_cpu(numbers(c)), Path(file).with_suffix(f".{where}.pt"))
    both = {w: torch.load(p) for w in ("processor", "card") if (p := Path(file).with_suffix(f".{w}.pt")).exists()}
    if len(both) < 2:
        return print(f"{until} reached on the {where}")
    bad = {k: float((v.double() - both["card"][k].double()).abs().max()) for k, v in both["processor"].items()}
    print(f"{until}: largest differences of {len(bad)} parameters and buffers", dict(sorted(bad.items(), key=lambda r: -r[1])[:8]))
    return max(bad.values()) > 1e-2


if __name__ == "__main__":
    import sys
    sys.exit(whole(*sys.argv[1:5])) if len(sys.argv) == 5 else unittest.main()
