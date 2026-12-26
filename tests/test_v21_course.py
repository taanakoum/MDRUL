"""The supervised course P4 to P9 (handbook 10, 15.1): who changes when, resuming, label isolation, usefulness targets."""
import copy
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_pretrain import FIT, MONITOR, equal, role
from v21.models import phase_generator, prognosis
from v21.models.network import Design
from v21.objectives import supervised, treatments
from v21.training import gradient_audit, loop, pretrain, stages, store, usefulness

SHORT = dict(P4=1, P5a=1, P5b=1, P6=1, P6w=1, P7=1, P8a=1, P8b=1, P9a=1, P9b=1)


def quick(limit=1):
    """Every stage for one epoch."""
    return (mock.patch.dict(stages.CEILING, SHORT), mock.patch.dict(pretrain.CEILING, dict(P1=limit, P2=limit, P3=limit)), mock.patch.object(usefulness, "CEILING", 1),
            mock.patch.dict(usefulness.TEACHER, {k: 1 for k in usefulness.TEACHER}))


def course(design=Design(), r=None, **k):
    how = k.pop("how", stages.Training(pretrain=pretrain.Plan(stages=())))
    return stages.Course(r or role(), MONITOR, design, 0, how, log=lambda *_: None, **k)


def borrowed(c):
    """Usefulness rows without training teachers: the network itself, on the monitor tool. Only for tests of other things."""
    return mock.patch.object(usefulness, "excluded_rows", lambda c, u: usefulness.monitor_rows(c, MONITOR[0]))


class Short(unittest.TestCase):
    def setUp(self):
        for p in quick():
            p.start()
            self.addCleanup(p.stop)
        p = borrowed(None)
        p.start()
        self.addCleanup(p.stop)


class Ownership(Short):
    ALLOWED = dict(P4=("provisional.", "bottleneck.", "unimodal.", "progression.", "adapters.", "factors.", "operating.", "bypass.", "gates.", "attention."),
                   P5a=("generator.alpha", "emission."), P5b=("generator.alpha", "grid.", "emission."), P6=("progression.", "state_wear.", "classes."),
                   P7=("experts.",), P8a=("gates.value.",), P8b=("experts.", "tilt.", "attention.", "gates.integrity.", "gates.fast."),
                   P9a=("generator.alpha", "grid.", "emission.", "progression.", "state_wear.", "classes.", "experts.", "tilt."),
                   P9b=("adapters.", "factors.", "operating.", "bypass.", "gates.", "attention.", "bottleneck.", "generator.alpha", "grid.", "emission.",
                        "progression.", "state_wear.", "classes.", "experts.", "tilt."))
    REFIT = dict(P4=("experts.trunk.net.0.",), P5a=("provisional.trunk.net.0.", "experts.trunk.net.0.", "progression.cell.", "state_wear.trunk.0."),
                 P5b=("gates.integrity.", "gates.fast."), P7=("provisional.trunk.net.0.",))  # rewritten with a scale, or zeroed on purpose

    def test_each_stage_changes_only_its_own_parts(self):
        c = course()
        for s in c.keys:
            if s == "P3":
                c.do(s)
                continue
            before = {n: p.detach().clone() for n, p in c.net.named_parameters()}
            with mock.patch.object(loop, "run", side_effect=lambda *a, real=loop.run, **k: real(*a, **{**k, "start": False})):  # keep the trained epoch
                c.do(s)
            moved = {n for n, p in c.net.named_parameters() if not torch.equal(p, before[n])}
            self.assertTrue(moved, s)
            wrong = [n for n in moved if not n.startswith((*self.ALLOWED[s], *self.REFIT.get(s, ())))]
            self.assertEqual(wrong, [], s)
            if s == "P8b":  # only the columns that read the prior state
                for p, columns in c.net.gates.state_columns():
                    name = next(n for n, q in c.net.named_parameters() if q is p)
                    same = torch.ones(p.shape[1], dtype=torch.bool)
                    same[columns] = False
                    self.assertTrue(torch.equal(p[:, same], before[name][:, same]))
            if s == "P9b":
                self.assertFalse([n for n in moved if n.startswith("gates.value.")])  # the usefulness networks stay a fixed judge
        self.assertTrue(all(p.requires_grad for n, p in c.net.named_parameters() if n.startswith("adapters.")))


class States(Short):
    def test_chain_starts_with_the_length_of_a_life(self):
        """The rates once started 100 times too fast (a life in units of 100 s taken for seconds): every tool was in its last
        state before the first pass ended, and no training could bring it back."""
        for design in (Design(), Design(proportional=True), Design(phases=(1, 1, 1, 1), nodes=1)):
            c = course(design)
            lives = c.role.lives
            self.assertTrue(min(lives) < c.facts["life_s"] < max(lives), (c.facts["life_s"], lives))
            rates = c.net.generator.rates(torch.zeros(3).double(), torch.tensor(0.0).double())
            self.assertAlmostEqual(float((100 / rates).sum()), c.facts["life_s"], delta=0.01 * c.facts["life_s"])
            x = c.batch([c.role.item(u) for u in FIT])
            c.net.filtering.fill_(True)
            gamma = c.net(x["b"], x["base"])["state"]["gamma"][x["b"]["valid"]]
            self.assertGreater(float(gamma[0].argmax() == 0), 0)
            self.assertTrue((gamma.mean(0) > 0.02).all(), gamma.mean(0))

    def test_p5_refuses_a_model_with_one_state(self):
        """Exit rule of P5b (handbook 10.2, 15.5): one state for nearly every pass is no state model."""
        c = course()
        c.run(until="P5a")
        with mock.patch.object(phase_generator.PhaseGenerator, "rates", lambda g, controls, speed, real=phase_generator.PhaseGenerator.rates: 100 * real(g, controls, speed)), \
                self.assertRaisesRegex(ArithmeticError, "P5b"):
            c.do("P5b")
        c = course().run(until="P5b")
        self.assertEqual(len(c.report["P5b"]["occupancy"]), 4)
        self.assertAlmostEqual(sum(c.report["P5b"]["occupancy"]), 1, places=6)


class Resuming(Short):
    def test_interrupted_run_ends_the_same(self):
        whole = course().run()
        with tempfile.TemporaryDirectory() as d:
            disk = store.Store(d)
            course(disk=disk).run(until="P5b")
            again = course(disk=disk)
            with mock.patch.object(stages.Course, "P4", side_effect=AssertionError("P4 should come from disk")):
                again.run()
            for k, v in whole.net.state_dict().items():
                self.assertTrue(equal(v, again.net.state_dict()[k]), k)
            loaded = course(disk=disk)
            with mock.patch.object(stages.Course, "do", side_effect=AssertionError("everything should come from disk")):
                loaded.run()
            i = loaded.role.item(MONITOR[0])
            a, b = (x.predictions([x.role.item(MONITOR[0])])[1]["life"].mean() for x in (whole, loaded))
            self.assertTrue(torch.equal(a, b) and i is loaded.role.item(MONITOR[0]))

    def test_arms_share_exactly_what_they_have_in_common(self):
        a = course().keys
        for design, first in ((Design(tilt="none"), "P8b"), (Design(experts="single"), "P7"), (Design(nodes=1), "P5b"), (Design(gate="quality"), "P4")):
            b = course(design).keys
            for s in a:
                self.assertEqual(a[s] == b[s], store.SEQUENCE.index(s) < store.SEQUENCE.index(first), (s, first))
        for other, design in ((role(noise="median"), Design()), (role(anchor="age"), Design(anchor="age"))):  # what the role itself supplies
            b = course(design, other).keys
            self.assertEqual([s for s in a if a[s] == b[s]], ["P3"])
        with self.assertRaises(ValueError):
            course(Design(), role(anchor="age"))
        off = course(Design(value=False)).keys
        self.assertNotIn("P8a", off)
        self.assertEqual(off["P7"], a["P7"])
        self.assertEqual(store.settings_covered(Design, stages.Training, stages.Weights), [])

    def test_other_design_continues_from_a_shared_stage(self):
        with tempfile.TemporaryDirectory() as d:
            disk = store.Store(d)
            course(disk=disk).run(until="P4")
            for design in (Design(nodes=1, phases=(1, 1, 1, 1)), Design(tilt="none", experts="single")):
                c = course(design, disk=disk)
                with mock.patch.object(stages.Course, "P4", side_effect=AssertionError("shared")):
                    c.run(until="P7")
                self.assertEqual(c.done, "P7")

    def test_usefulness_snapshot_survives_a_restart(self):
        """What P8a fitted besides the network, the sizes of change, was lost when a run continued from disk; and an arm whose
        later parts have another shape could not continue from the shared P8a at all."""
        with tempfile.TemporaryDirectory() as d:
            disk = store.Store(d)
            first = course(disk=disk)
            first.run(until="P8a")
            first.scorer.support.fill_(30.0)  # these few made-up passes would be too few to use, and one epoch gives little trust
            for n in first.scorer.net.gates.integrity:
                n[-1].bias.data.fill_(9.0)
            first.disk.save(first.keys["P8a"], dict(first.disk.load(first.keys["P8a"]), scorer=first.scorer.state_dict()))
            again, other = course(disk=disk), course(Design(tilt="single"), disk=disk)
            with mock.patch.object(stages.Course, "do", side_effect=AssertionError("shared")):
                again.run(until="P8a"), other.run(until="P8a")
            i = first.role.item(FIT[0])
            first.valued = again.valued = other.valued = True
            want = first.frozen(i, "value")
            self.assertGreater(float(want["surprise"].max()), 0)
            for c in (again, other):
                got = c.frozen(c.role.item(FIT[0]), "value")
                for k in want:
                    self.assertTrue(torch.equal(got[k], want[k]), k)
            other.run(until="P8b")
            self.assertEqual(course(Design(tilt="single"), disk=disk).run(until="P8b").done, "P8b")

    def test_one_worker_per_stage(self):
        with tempfile.TemporaryDirectory() as d:
            disk = store.Store(d)
            c = course(disk=disk)
            with disk.lock(c.keys["P4"]), self.assertRaises(store.Busy):
                c.run(until="P4")
            c.run(until="P4")


class Isolation(Short):
    def test_teacher_knows_nothing_of_the_tool_it_judges(self):
        r = role()
        rest = [u for u in FIT if u != "T102"]
        y = usefulness.restrict(r.labels, rest, r.source.series)
        self.assertEqual(sorted(y.tails), sorted(rest))
        for part in (y.eligible, y.wear, y.classes):
            self.assertTrue(part)
            self.assertFalse([k for k in part if str(k).startswith(("T102", *MONITOR))])

    def test_generative_loss_cannot_shape_the_observation(self):
        c = course()
        c.run(until="P5b")
        x = c.batch([c.role.item(u) for u in FIT[:2]])
        o = c.net(x["b"], x["base"])
        weight = c.net.bottleneck.net[0].weight
        s = c.net.state(o["v"].detach(), o["now"], x["b"])
        generative = supervised.sequence(s, x["b"], x["end"], c.net, 4)[0]
        grads = torch.autograd.grad(generative, [weight, c.net.emission.mean], retain_graph=True, allow_unused=True)
        self.assertIsNone(grads[0])
        self.assertGreater(float(grads[1].abs().max()), 0)
        keep = supervised.usable(x["b"], x["y"])
        task = supervised.reduce(supervised.observed(o["life"], x["y"], keep), keep, x["weight"])
        with torch.no_grad():
            c.net.provisional.heads[0].weight.add_(0.1)
        o = c.net(x["b"], x["base"])
        task = supervised.reduce(supervised.observed(o["life"], x["y"], keep), keep, x["weight"])
        self.assertGreater(float(torch.autograd.grad(task, weight, retain_graph=True)[0].abs().max()), 0)
        self.assertGreater(float(torch.autograd.grad(task, c.net.emission.mean)[0].abs().max()), 0)  # the filter is differentiable


class Prospective(Short):
    """The arm that does not assume survival to the present (handbook 9.7)."""

    def ready(self, moments=0.0):
        c = course(Design(prospective=True, value=False), how=stages.Training(pretrain=pretrain.Plan(stages=()), weights=stages.Weights(moments=moments)))
        c.net.filtering.fill_(True), c.net.experts_on.fill_(True)
        return c

    def test_only_the_arms_own_heads_learn(self):
        c = self.ready(0.1)
        self.assertEqual(list(c.keys)[-1], "PA")
        self.assertNotIn("PA", course().keys)
        i = c.role.item(FIT[0])
        before, was = copy.deepcopy(c.net.state_dict()), c.predictions([i])[1]["life"].mean()
        c.do("PA")
        changed = {k for k, v in c.net.state_dict().items() if not equal(v, before[k])}
        self.assertTrue(changed and all(k.startswith("prospective.") for k in changed))
        self.assertTrue(torch.equal(was, c.predictions([i])[1]["life"].mean()))
        self.assertGreater(c.report["PA"]["measurements_past_endpoint"], 0)
        self.assertGreater(c.report["PA"]["history"][0]["past"], 0)  # queries after the endpoint take part

    def test_eight_states_reduce_to_the_filter_given_survival(self):
        c = self.ready()
        items = [c.role.item(u, whole=True) for u in FIT[:2]]
        x, o = c.predictions(items)
        with torch.no_grad():  # an endpoint state that no measurement can support: only time feeds it
            c.net.prospective.mean.fill_(1e3)
            e = c.net.eight(o["state"], o["v"], o["now"], x["b"])
            on = x["b"]["valid"]
            torch.testing.assert_close(e["macro"][on], o["state"]["macro"][on], atol=1e-9, rtol=0)
            c.net.prospective.mean.zero_()
            e = c.net.eight(o["state"], o["v"], o["now"], x["b"])
        torch.testing.assert_close(e["node"].sum(-1)[on], torch.ones(int(on.sum()), dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertTrue(((e["reached"][on] >= 0) & (e["reached"][on] <= 1)).all())

    def test_without_measurements_reaching_the_end_is_the_chain_probability(self):
        c = self.ready()
        x, o = c.predictions([c.role.item(FIT[0], whole=True)])
        now = {**o["now"], "any": torch.zeros_like(o["now"]["any"])}
        with torch.no_grad():
            e = c.net.eight(o["state"], o["v"], now, x["b"])
            t = x["b"]["time"][0]
            speeds = c.net.grid.speeds()
            q = c.net.generator.transient(torch.zeros(3, dtype=torch.float64), speeds)
            alone = [1 - float((o["state"]["start"][0] * phase_generator.kernel(q, s).sum(-1)).sum()) for s in t]
        np.testing.assert_allclose(e["reached"][0].numpy(), alone, atol=1e-10)

    def test_density_counts_every_outcome_once(self):
        c = self.ready()
        x, _, o = c.absolute([c.role.item(FIT[0], whole=True)])
        k = int(torch.nonzero(x["b"]["valid"][0])[-1])
        one = {n: o[n][0, k] for n in ("log_pi", "log_not", "alpha", "beta")}
        with torch.no_grad():
            life, t = o["life"][(torch.tensor(0), torch.tensor(k))], x["b"]["time"][0, k]
            d = torch.tensor([0.0, float(t) / 2, float(t), float(t) + 300, 1e40], dtype=torch.float64)
            p = prognosis.absolute_cdf(one, life, d, t)
            self.assertTrue((p.diff() >= 0).all(), p)
            self.assertEqual(float(p[0]), 0.0)
            self.assertAlmostEqual(float(p[2]), float(one["log_pi"].exp()), places=6)
            self.assertAlmostEqual(float(p[-1]), 1.0, places=9)
            h = 1e-3
            for at in (d[1], d[3]):
                slope = (prognosis.absolute_cdf(one, life, at + torch.tensor([h, -h], dtype=torch.float64), t) @ torch.tensor([1.0, -1.0], dtype=torch.float64)) / (2 * h)
                self.assertAlmostEqual(float(prognosis.absolute_nll(one, life, at, t)), float(-slope.log()), places=4)

    def test_moments_by_hand(self):
        d, phi = torch.tensor([[[0.2], [0.4]], [[-0.1], [9.0]]], dtype=torch.float64), torch.ones(2, 2, 1, 1, dtype=torch.float64)
        on = torch.tensor([[[True], [True]], [[True], [False]]])
        self.assertAlmostEqual(float(treatments.tool_moments(d, phi, on, torch.tensor([0, 1]))), ((0.3 - 0.1) / 2) ** 2)
        self.assertIsNone(treatments.tool_moments(d, phi, on, torch.tensor([0, 0])))


class Arithmetic(unittest.TestCase):
    def test_shares_add_up(self):
        rng = np.random.default_rng(0)
        cost = {s: torch.tensor(rng.normal(size=4)) for s in usefulness.SUBSETS}
        g = usefulness.shapley(cost)
        torch.testing.assert_close(g.sum(-1), cost[(False,) * 3] - cost[(True,) * 3])
        a = torch.tensor([0.5, -0.2, 0.1], dtype=torch.float64)  # independent sources: each keeps its own gain
        alone = {s: -(a * torch.tensor(s)).sum()[None] for s in usefulness.SUBSETS}
        torch.testing.assert_close(usefulness.shapley(alone)[0], a)
        same = {s: torch.tensor([0.0 if any(s[:2]) else 1.0]) for s in usefulness.SUBSETS}  # two copies of one message share
        torch.testing.assert_close(usefulness.shapley(same)[0], torch.tensor([0.5, 0.5, 0.0]))

    def test_weights_split_natural_and_altered(self):
        rows = dict(on=torch.tensor([[True, False, True]] * 3 + [[True, True, False]]), stream=torch.tensor([0, 0, 1, 2]))
        w = usefulness.weights(rows)
        self.assertEqual(w[:, 0].tolist(), [0.25, 0.25, 0.25, 0.25])
        self.assertEqual(w[:, 1].tolist(), [0, 0, 0, 0.5])

    def test_projected_gradient_reaches_the_parameters(self):
        """The zero-valued term turns the summed gradient of shared parameters into the averaged projections."""
        net = torch.nn.ModuleDict(dict(body=torch.nn.Linear(3, 2, bias=False), experts=torch.nn.Linear(2, 1)))
        x, v = torch.randn(5, 3), torch.randn(5, 2)
        def made():
            h = net["body"](x)
            return dict(progression=(h * v).sum(), nll=-(h * v).sum() * 0.5 + net["experts"](h).sum() ** 2, sequence=h.sum()), dict(progression=1.0, nll=2.0, sequence=0.1)
        t, w = made()
        g = {k: g for k, g in gradient_audit.gradients(net, t, w).items()}
        want = gradient_audit.project({k: g[k] for k in ("wear", "prognosis")}, dict(wear=["prognosis"], prognosis=["wear"])) + g["transition"]
        value = supervised.total(t, w)[0]
        extra = gradient_audit.projected(net, t, w)
        self.assertEqual(float(extra), 0.0)
        head = torch.autograd.grad(value, net["experts"].weight, retain_graph=True)[0]
        (value + extra).backward()
        torch.testing.assert_close(net["body"].weight.grad.double().flatten(), want, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(net["experts"].weight.grad, head)

    def test_projection_removes_only_opposition(self):
        g = dict(a=torch.tensor([1.0, 0.0], dtype=torch.float64), b=torch.tensor([-1.0, 1.0], dtype=torch.float64))
        out = gradient_audit.project(g, dict(a=["b"], b=["a"]))
        torch.testing.assert_close(out, torch.tensor([0.25, 0.75], dtype=torch.float64))  # ([.5, .5] + [0, 1]) / 2
        kind = dict(a=torch.tensor([1.0, 0.0]), b=torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(gradient_audit.project(kind, dict(a=["b"], b=["a"])), torch.tensor([1.0, 0.5]))


class Treatments(Short):
    def test_each_term_by_hand(self):
        w = stages.Weights(clock=0.02, monotone=0.02, late=0.05, brier=1.0, huber=1.0, agreement=0.01, moments=0.1, wider=0.05)
        c = course(how=stages.Training(pretrain=pretrain.Plan(stages=()), weights=w)).run(until="P7")
        items = [c.role.item("T101"), c.role.item("T102"), c.role.altered("T102", 0)]
        x = c.batch(items)
        o = c.net(x["b"], x["base"])
        keep = supervised.usable(x["b"], x["y"])
        out, weights = treatments.terms(c, x, o, keep)
        self.assertEqual(set(out), {"clock", "monotone", "late", "brier", "huber", "agreement", "moments", "wider"})
        r, y = o["life"].mean().detach().numpy() / 100, x["y"]["exact"].numpy() / 100
        clock, late, brier = [], [], []
        p300 = (1 - o["life"].sf(torch.full((*r.shape, 1), 300.0, dtype=torch.float64)))[..., 0].detach().numpy()
        for k in range(3):
            q = [i for i in range(r.shape[1]) if x["b"]["valid"][k, i] and x["b"]["query"][k, i]]
            t = x["b"]["time"][k].numpy() / 100
            d = [r[k, j] - r[k, i] + t[j] - t[i] for i, j in zip(q, q[1:])]
            clock.append(np.mean([0.5 * v * v if abs(v) < 1 else abs(v) - 0.5 for v in d]))
            on = [i for i in q if keep[k, i] and np.isfinite(y[k, i])]
            late.append(np.mean([(3 if y[k, i] <= 6 else 1) * max(0, r[k, i] - y[k, i]) ** 2 for i in on]))
            brier.append(np.mean([(p300[k, i] - (y[k, i] <= 3)) ** 2 for i in on]))
        mean = lambda v: float(np.average(v, weights=[1.0, 0.5, 0.5]))  # noqa: E731
        self.assertAlmostEqual(float(out["clock"]), mean(clock), places=5)
        self.assertAlmostEqual(float(out["late"]), mean(late), places=4)
        self.assertAlmostEqual(float(out["brier"]), mean(brier), places=6)
        self.assertGreaterEqual(float(out["moments"]), 0)
        self.assertEqual(weights["wider"], 0.05)

    def test_reference_model_has_no_treatment(self):
        c = course()
        x = c.batch([c.role.item("T101")])
        o = c.net(x["b"], x["base"])
        self.assertEqual(treatments.terms(c, x, o, supervised.usable(x["b"], x["y"])), ({}, {}))


if __name__ == "__main__":
    unittest.main()
