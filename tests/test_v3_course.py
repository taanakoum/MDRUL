"""The stages of a course against the handbook's table: who learns, how fast, for how long; interruptions; losses that are weighed anew."""
import copy
import math
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch
from torch import nn

from tests.test_v3_deployment import shaken
from tests.test_v3_tasks import ONE, How
from tests.test_v21_training import labels_of
from v3.training import arms, balance, keys, loop, pretrain, tasks
from v3.training.course import Course
from v3.training.plan import CEILING, SEQUENCE, Weights
from v21.data import synthetic
from v21.training import loop as audited
from v21.training.pretrain import Plan
from v21.training.replays import Made, Replays

FIT, WATCH = ("T101", "T102", "T103", "T104"), ("T105",)


def course(ready=True, disk=None, ceilings=ONE, how=None, **given):
    w = synthetic.workshop(5, seed=11, rate=6.0, extra=1)
    s, h, _ = arms.build(dict(set=given))
    c = Course(Replays(Made(w), FIT, labels_of(w), pool=1), WATCH, s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ceilings, "paths": 8, **(how or {})}), 0,
               log=lambda *_: None, disk=disk)
    if ready:
        shaken(c).centre()
        c.paths_ready = True
    return c


class Contract(unittest.TestCase):
    """Handbook 10, "Executable stage contract"."""
    RATES = {  # stage: {a part: its rate}
        "P4": {"graph.": 1e-4, "memory.": 1e-4, "ref.attention.": 1e-4, "ref.adapters.": 1e-4, "early.": 3e-4, "ref.provisional.": 3e-4},
        "P5b.0": {"ref.generator.alpha": 1e-3, "ref.emission.": 1e-3, "ref.grid.": 1e-3},
        "P5b.1": {"adjust.net.": 1e-4, "emission.": 1e-4, "ref.generator.alpha": 3e-5},
        "P5c": {"adjust.personal.": 1e-4, "ref.grid.": 1e-4},
        "P6a": {"ref.progression.": 3e-4, "ref.classes.": 3e-4},
        "P7a": {"ref.experts.": 3e-4},
        "P7b": {"trunk.": 2e-4, "experts.": 2e-4, "routing.": 2e-4, "endpoint.": 2e-4},
        "P8b": {"ref.attention.": 1e-4, "memory.gain.": 1e-4, "trunk.": 1e-4, "experts.": 1e-4},
        "P8c": {"memory.": 1e-4},
        "P9a": {"adjust.net.": 1e-4, "emission.": 1e-4, "ref.progression.": 2e-4, "experts.": 2e-4},
        "P9b": {"adjust.net.": 1e-4, "ref.adapters.": 3e-5, "graph.": 1e-4, "memory.": 1e-4, "ref.attention.": 1e-4, "experts.": 2e-4}}
    SHUT = {"P5b.1": ("ref.adapters.", "graph.", "memory.", "experts."), "P5c": ("adjust.net.", "ref.generator.alpha", "emission.", "memory."),
            "P7b": ("ref.adapters.", "memory.", "ref.attention.", "adjust."), "P8b": ("router.", "utility.", "ref.adapters.", "graph.", "adjust."),
            "P8c": ("router.", "utility.", "experts."), "P9a": ("router.", "utility.", "ref.adapters.", "memory.", "graph."), "P9b": ("router.", "utility.")}

    def test_lengths(self):
        table = "P1 50 P2 40 P3 30 P4 50 P5a 40 P5b.0 60 P5b.1 40 P5c 25 P6a 35 P6b 50 P7a 50 P7b 60 P7c 25 P8a 25 P8b 25 P8c 20 P9a 15 P9b 15 P9c 25".split()
        self.assertEqual(CEILING, dict(zip(table[::2], map(int, table[1::2]))))

    def test_rates_of_the_encoders(self):
        self.assertEqual(pretrain.RATES["low_rank"], dict(P1=1e-5, P2=5e-6))
        self.assertEqual(pretrain.RATES["opened"]["P1"], 2e-6)

    def test_coefficients(self):
        w = Weights()
        self.assertEqual((w.neural, w.risk, w.moments, w.routing), (0.5, 0.2, 0.1, 0.01))                               # L_new
        self.assertEqual((w.progression, w.classes, w.integrity, w.robust, w.diversity, w.sequence, w.state_wear, w.order, w.path, w.innovation, w.divergence),
                         (0.3, 0.1, 0.1, 0.05, 0.01, 0.1, 0.05, 0.01, 0.1, 0.05, 0.001))                                 # L_joint
        self.assertEqual((w.innovation_first, w.revision, w.agreement), (0.1, 0.0, 0.0))

    def test_who_learns_and_how_fast(self):
        c, seen = course(), {}

        def spy(self, name, rates, step, monitor=None, **more):
            seen[name] = {n: r for n, _ in c.net.named_parameters() for starts, r in rates.items() if n.startswith(starts)}
            c.report[name] = dict(history=[], stage=name)
            return c.report[name]
        with mock.patch.object(Course, "stage", spy):
            for name in self.RATES:
                try:
                    getattr(c, name.replace(".", "_"))()
                except Exception:   # what follows the training may miss its numbers
                    if name not in seen:
                        raise
        for name, parts in self.RATES.items():
            for part, rate in parts.items():
                got = {r for n, r in seen[name].items() if n.startswith(part)}
                self.assertEqual(got, {rate}, (name, part))
            for part in self.SHUT.get(name, ()):
                self.assertFalse([n for n in seen[name] if n.startswith(part)], (name, part))


class Steps(unittest.TestCase):
    def moved(self, name, may, must, **given):
        c = course(**given)
        before = copy.deepcopy(c.net.state_dict())
        c.do(name)
        moved = {n for n, v in c.net.state_dict().items() if not keys.same(v, before[n])}
        self.assertEqual({n for n in moved if not n.startswith(may)}, set(), name)
        for part in must:
            self.assertTrue(any(n.startswith(part) for n in moved), (name, part))
        self.assertTrue(math.isfinite(c.report[name]["monitor"]))
        return c

    def test_first_corrected_forecast(self):
        self.moved("P8b", ("ref.attention.", "memory.gain.", "trunk.", "experts.", "routing.", "endpoint."), ("trunk.", "experts."))

    def test_other_decoders_learn_in_their_stage(self):
        for given in (dict(decoder="hazard"), dict(decoder="lognormal"), dict(sharing="shared", state_routing="posterior")):
            with self.subTest(**given):
                self.moved("P7b", ("trunk.", "experts.", "routing.", "endpoint."), ("trunk.", "experts."), **given)

    def test_other_wear_paths_learn_in_their_stage(self):
        for kind in ("ar", "flow", "deterministic"):
            with self.subTest(kind=kind):
                c = course(how=dict(trajectory=kind))
                parts = [m for m in (c.wear, c.sampler) if m is not None]
                before = [copy.deepcopy(m.state_dict()) for m in parts]
                net = copy.deepcopy(c.net.state_dict())
                c.do("P6b")
                for m, old in zip(parts, before):
                    self.assertTrue(any(not torch.equal(v, old[n]) for n, v in m.state_dict().items()))
                self.assertTrue(all(keys.same(v, net[n]) for n, v in c.net.state_dict().items()))              # the paths branch off: the network stays


class Interrupted(unittest.TestCase):
    def test_a_stopped_stage_goes_on_where_it_was(self):
        two = tuple((n, 2) for n, _ in ONE)

        def made(folder):
            disk = keys.Disk(Path(folder))
            return course(ready=False, disk=disk, ceilings=two, how=dict(pretrain=Plan(stages=())))     # P1 to P3 have a test of their own (test_v3_device)

        def go(c):
            return c.run(until="P4")
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            whole = go(made(a))
            try:
                loop.Saver.halt = True
                self.assertRaises(loop.Halt, go, made(b))
            finally:
                loop.Saver.halt = False
            later = go(made(b))
        self.assertEqual({n for n, v in whole.net.state_dict().items() if not keys.same(v, later.net.state_dict()[n])}, set())
        strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
        x, y = strip(whole.report["P4"]["history"]), strip(later.report["P4"]["history"])
        self.assertEqual(len(x), 2)
        np.testing.assert_equal(x, y)

    def test_the_loop_gives_the_numbers_of_the_audited_one(self):
        x, y = torch.randn(40, 3, generator=torch.Generator().manual_seed(1)), torch.randn(40, 1, generator=torch.Generator().manual_seed(2))

        def fit(run):
            torch.manual_seed(0)
            net = nn.Sequential(nn.Linear(3, 8), nn.Dropout(0.2), nn.Tanh(), nn.Linear(8, 1))

            def step(update, planned):
                some = slice(4 * (update % 10), 4 * (update % 10) + 4)
                value = (net(x[some]) - y[some]).square().mean()
                return value, dict(raw=float(value.detach()))
            out = run("toy", net, {n: 1e-2 for n, _ in net.named_parameters() if n.startswith("3") or n.startswith("0.w")}, step, 10, 6,
                      lambda: float((net(x) - y).square().mean()), log=lambda *_: None)
            return net.state_dict(), out
        (a, one), (b, two) = fit(loop.run), fit(audited.run)
        self.assertTrue(all(torch.equal(a[n], b[n]) for n in a))
        self.assertEqual((one["best_epoch"], one["monitor"], one["updates"]), (two["best_epoch"], two["monitor"], two["updates"]))
        self.assertEqual([r["loss"] for r in one["history"]], [r["loss"] for r in two["history"]])


class Unfreezing(unittest.TestCase):
    """E2: the last block after ten epochs, the one before after twenty, and only if the monitor got better since the tenth."""

    def test_blocks_open_one_after_the_other(self):
        last, early = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
        tail = SimpleNamespace(adapt=True, original=lambda k: [last] if k == 1 else [early, last])
        shut = SimpleNamespace(adapt=False, original=lambda k: self.fail("the frozen family was touched"))
        me = SimpleNamespace(model=SimpleNamespace(encoders=SimpleNamespace(level="E2", tails=dict(a=tail, b=shut))), per_epoch=lambda: 3, watch=True, epoch_scores=[])

        def opened(epoch, scores):
            me.epoch_scores = scores
            pretrain.Pretraining.gradual(me, 3 * epoch)
            return last.requires_grad, early.requires_grad
        flat, better = [1.0] * 20, [1.0] * 15 + [0.5] + [1.0] * 4
        self.assertEqual(opened(9, flat[:9]), (False, False))
        self.assertEqual(opened(10, flat[:10]), (True, False))
        self.assertEqual(opened(20, flat), (True, False))
        self.assertEqual(opened(19, better[:19]), (True, False))
        self.assertEqual(opened(20, better), (True, True))
        me.watch = False                                                          # without a monitor nobody can tell that it got better
        self.assertEqual(opened(25, better), (True, False))


class Balance(unittest.TestCase):
    """GradNorm and the projection of conflicting gradients (handbook 10, "Adaptive optimization experiment")."""

    def test_every_term_belongs_to_one_group(self):
        c = course(how=dict(weights=replace(Weights(), revision=0.1, agreement=0.01), structural_paths=16))
        items = [c.item("T101"), c.altered("T101", 0), c.item("T102")]
        for name, everything in (("P8b", False), ("P9b", True)):
            terms, weights = c.joint_terms(items, 0, name, everything, True)
            self.assertTrue(balance.grouped(terms, weights))
        listed = [k for m in balance.GROUPS.values() for k in m]
        self.assertEqual(len(listed), len(set(listed)))
        self.assertLessEqual({f.name for f in fields(Weights)} - {"unimodal", "factors", "innovation_first"}, set(listed))      # those are terms of P4

    def test_projection_by_hand(self):
        g = dict(a=[torch.tensor([1.0, 0.0])], b=[torch.tensor([-1.0, 1.0])])
        torch.testing.assert_close(balance.project(g, np.random.default_rng(0))[0], torch.tensor([0.25, 0.75]))
        calm = dict(a=[torch.tensor([1.0, 0.0])], b=[torch.tensor([1.0, 1.0])])
        torch.testing.assert_close(balance.project(calm, np.random.default_rng(0))[0], torch.tensor([1.0, 0.5]))

    def toy(self, how):
        net = nn.ModuleDict(dict(memory=nn.Linear(2, 1, bias=False), trunk=nn.Linear(1, 1, bias=False)))
        with torch.no_grad():
            net["memory"].weight.copy_(torch.tensor([[1.0, 1.0]])), net["trunk"].weight.fill_(1.0)
        c = SimpleNamespace(net=net, how=SimpleNamespace(combine=how), seed=0, weighing={})
        m, t = net["memory"].weight[0], net["trunk"].weight[0, 0]
        terms = dict(mix=m[0] * t, sequence=-m[0] + m[1])                          # shared gradients (1, 0) and (-1, 1), as above
        return c, net, terms, dict(mix=1.0, sequence=1.0)

    def test_only_shared_parts_are_projected(self):
        c, net, terms, weights = self.toy("project")
        value, record = balance.combine(c, terms, weights, "P9b", {})
        self.assertAlmostEqual(float(value), 1.0 * 1.0 + 0.0)                       # the value stays that of the sum
        value.backward()
        torch.testing.assert_close(net["memory"].weight.grad, torch.tensor([[0.25, 0.75]]))
        self.assertAlmostEqual(float(net["trunk"].weight.grad), 1.0)                # outside, the gradient of the sum
        self.assertAlmostEqual(record["cosine_state_prognosis"] if "cosine_state_prognosis" in record else record["cosine_prognosis_state"], -1 / math.sqrt(2))

    def test_weights_move_towards_equal_progress(self):
        state = {}
        first = balance.balance(state, dict(a=1.0, b=1.0), dict(a=4.0, b=1.0))
        self.assertAlmostEqual(sum(first.values()), 2.0)
        self.assertLess(first["a"], 1.0)                                            # the louder group is turned down
        self.assertAlmostEqual(first["b"] - first["a"], 2e-3, places=6)            # one step of 1e-3 each
        for _ in range(200):
            last = balance.balance(state, dict(a=1.0, b=1.0), dict(a=4.0, b=1.0))
        self.assertLess(4 * last["a"] / last["b"], 4 * first["a"] / first["b"])
        lag = {}
        balance.balance(lag, dict(a=1.0, b=1.0), dict(a=1.0, b=1.0))
        for _ in range(20):
            got = balance.balance(lag, dict(a=1.0, b=0.1), dict(a=1.0, b=1.0))      # b has made progress, a has not
        self.assertGreater(got["a"], got["b"])

    def test_a_negative_score_does_not_break_the_ratio(self):
        got = balance.balance({}, dict(a=-5.0, b=2.0), dict(a=1.0, b=1.0))
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in got.values()))

    def test_gradnorm_weighs_the_groups(self):
        c, net, terms, weights = self.toy("gradnorm")
        value, record = balance.combine(c, terms, weights, "P9b", {})
        self.assertAlmostEqual(float(value), record["weight_prognosis"] * 1.0 + record["weight_state"] * 0.0, places=6)
        self.assertEqual(c.weighing["P9b"]["t"], 1)


class Leases(unittest.TestCase):
    def test_one_owner_at_a_time_and_the_dead_are_replaced(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.lock"
            with keys.Lease(path):
                self.assertTrue(path.exists())
                with self.assertRaises(keys.Busy):
                    keys.Lease(path).__enter__()
            self.assertFalse(path.exists())
            path.write_text("{}")
            old = path.stat().st_mtime - keys.Lease.STALE - 60                     # nobody has renewed it for a long time
            os.utime(path, (old, old))
            with keys.Lease(path):
                self.assertIn("process", path.read_text())


class Provenance(unittest.TestCase):
    def test_a_run_says_what_it_was_made_with(self):
        """Handbook 11, "Run manifest": command line, package lock, commit, dirty diff, versions, input hashes, device, deterministic flags."""
        import hashlib
        got = tasks.provenance()
        for k, name in (("lock_sha256", "requirements.lock"), ("manifest_sha256", "manifest.json")):
            self.assertEqual(got[k], hashlib.sha256((tasks.ROOT / name).read_bytes()).hexdigest())
        self.assertEqual(got["torch"], torch.__version__)
        self.assertTrue({"command", "python", "numpy", "cuda", "deterministic", "threads", "changes_sha256", "job"} <= set(got))
        self.assertNotIn("@", str(got))                                                # nobody's address


class Order(unittest.TestCase):
    def test_the_sequence_is_that_of_the_handbook(self):
        self.assertEqual(SEQUENCE, ("P3", "P4", "P5a", "P5b.0", "P5b.1", "P5c", "P6a", "P6b", "P7a", "P7b", "P7c", "P8a", "P8b", "P8c", "P9a", "P9b", "P9c"))


if __name__ == "__main__":
    unittest.main()
