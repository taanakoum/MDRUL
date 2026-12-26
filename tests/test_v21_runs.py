"""Registered arms and the runner (handbook 12.4, 15.1): one change per arm, resumable jobs, forecasts without outcomes."""
import ast
import json
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_course import Short, course
from tests.test_v21_pretrain import FIT, MONITOR, role
from tests.test_v21_training import labels_of
from v21.data import synthetic
from v21.data.events import Spec
from v21.evaluation import records
from v21.models.network import Design
from v21.objectives import supervised
from v21.training import arms, pretrain, roles, runs, stages, store, usefulness
from v21.training.replays import Made, Replays, collate


def flat(name):
    d, h, r = arms.configure(name)
    out = {f"design.{f.name}": getattr(d, f.name) for f in fields(d)} | {f"weights.{f.name}": getattr(h.weights, f.name) for f in fields(h.weights)}
    out |= {f"plan.{f.name}": getattr(h.pretrain, f.name) for f in fields(h.pretrain)} | {f"how.{f.name}": getattr(h, f.name) for f in fields(h) if f.name not in ("weights", "pretrain")}
    return out | {f"role.{k}": v for k, v in r.items()}


class Arms(unittest.TestCase):
    def test_every_arm_says_what_it_changes(self):
        rows, full, seen = arms.load(), flat("full"), {}
        self.assertEqual(flat("full"), {**{k: v for k, v in full.items() if not k.startswith("role.")}})
        for name, r in rows.items():
            self.assertTrue(name == "full" or r["parent"] in rows, name)
            self.assertTrue(r["change"] and r["section"] and r["wave"] in (1, 2, 3, 4), name)
            mine = flat(name)
            declared = {f"{p}.{k}" for p in arms.PARTS for k in (r.get(p) or {})}
            self.assertEqual({k for k in {*mine, *full} if mine.get(k) != full.get(k)}, declared, name)
            sha = arms.config_sha(name)
            self.assertNotIn(sha, seen, f"{name} equals {seen.get(sha)}")
            seen[sha] = name

    def test_factorial_is_complete(self):
        cells = [n for n in arms.load() if len(n) == 5 and n[0] == "f" and n[1:].isdigit()]
        self.assertEqual(len(cells), 15)
        d, h, r = arms.configure("f0000")
        self.assertEqual((d.anchor, r["anchor"], d.progression, d.nodes, d.value, h.weights.revision, d.tilt), ("age", "age", False, 1, False, 0.0, "none"))

    def test_cells_share_what_they_have_in_common(self):
        def of(name):
            d, h, r = arms.configure(name)
            return course(d, role(**r), how=h).keys
        a, no_tilt, no_value = of("full"), of("f1110"), of("f1101")
        self.assertEqual([s for s in a if a[s] == no_tilt[s]], ["P3", "P4", "P5a", "P5b", "P6", "P7", "P8a"])
        self.assertEqual([s for s in no_value if a[s] == no_value[s]], ["P3", "P4", "P5a", "P5b", "P6", "P7"])
        self.assertEqual([s for s in a if a[s] == of("f0111")[s]], ["P3"])


class Surprise(Short):
    def test_percentile_of_change(self):
        c = course()
        s = usefulness.Scorer(c.net)
        batches = [collate([c.role.item(u)])["b"] for u in FIT]
        s.fit_change(batches)
        b = batches[0]
        with torch.no_grad():
            e = s.net.encode(b)
            size, _ = s.change(b, e)
            full = s.surprise(b, e, torch.ones(*b["valid"].shape, 3))
            self.assertEqual(float(s.surprise(b, e, torch.full((*b["valid"].shape, 3), 0.79)).max()), 0.0)
        self.assertTrue(((full >= 0) & (full <= 1)).all())
        self.assertEqual(float(full[~size.isfinite().any(-1)].abs().max()), 0.0)  # no fresh pair of captures, no surprise
        first = int(torch.nonzero(b["fresh"][0, :, 0])[0])
        self.assertTrue(size[0, first, 0].isnan())
        m0 = torch.cat([s.change(x, s.net.encode(x))[0][..., 0].flatten() for x in batches])
        m0 = m0[m0.isfinite()]
        self.assertEqual(int(s.support[0, 0]), len(m0))
        self.assertAlmostEqual(float(s.levels[0, 0, 50]), float(m0.median()), delta=float(m0.std()) / 5)

    def test_strongest_source_alone(self):
        u, r, new = torch.tensor([[1.0, 0.5, -3.0]]), torch.tensor([[1.0, 0.8, 1.0]]), torch.tensor([[True, True, True]])
        g = [1 - np.exp(-1.0), 0.8 * (1 - np.exp(-0.5))]
        self.assertAlmostEqual(float(supervised.evidence(u, r, new, 1.0)), 1 - (1 - g[0]) * (1 - g[1]), places=6)
        self.assertAlmostEqual(float(supervised.evidence(u, r, new, 1.0, largest=True)), g[0], places=6)


def small(fold, k, count=4, report="clauses", version="released", **options):
    """A synthetic stand-in for roles.inner: the validation tool's outcomes stay out of the role."""
    w = synthetic.workshop(6, seed=4, rate=6.0, extra=2)
    options.pop("seed", None)
    return Replays(Made(w), FIT, labels_of(w, [*FIT, *MONITOR]), pool=2, **options), tuple(MONITOR), ("T106",)


class Runner(Short):
    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(roles, "inner", small), mock.patch.object(runs, "SUITES", ("natural",)), mock.patch.object(runs, "commit", lambda: "test")):
            p.start()
            self.addCleanup(p.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def test_job_ends_with_forecasts_and_is_not_repeated(self):
        with mock.patch.object(arms, "configure", bare):
            out = runs.job("full", 0, 0, "inner0", root=self.dir.name, log=lambda *_: None)
            head, rows = records.read(out / "forecasts.npz")
            self.assertEqual((head["arm"], head["validation"], head["fit"]), ("full", ["T106"], FIT))
            r = rows["T106", "natural"]
            self.assertFalse(set(r) & set(records.FORBIDDEN))
            self.assertTrue(np.isfinite(records.lifetime(r).mean().numpy()).all() and r["gamma"].shape[1] == 4)
            self.assertEqual((r["new"].dtype, r["new"].shape), (np.dtype(bool), (len(r["events"]), 3)))
            self.assertTrue((r["new"][:, 0] == (r["pattern"] % 2 == 1)).all())  # force arrives with its own pass end
            self.assertTrue((np.isfinite(r["distance"]) == (r["pattern"] > 0)).all() and (r["distance"][r["pattern"] > 0] > 0).all())
            done = json.loads((out / "done.json").read_text())
            self.assertEqual(done["keys"].keys(), head["keys"].keys())
            with mock.patch.object(stages, "Course", side_effect=AssertionError("finished jobs are not repeated")):
                runs.job("full", 0, 0, "inner0", root=self.dir.name)

    def test_refit_takes_the_median_of_its_rotations(self):
        def rows(v):
            return {"facts": {}, "P7": dict(best_epoch=v), "P8b": dict(best_epoch=0)}
        for k, v in enumerate((3, 4, 9, 6)):  # median 5; of 3, 4, 9, 7 it is 5.5, rounded up
            out = runs.place("full", 0, 0, f"inner{k}", 4, "c" * 40, Path(self.dir.name))
            out.mkdir(parents=True)
            (out / "training.json").write_text(json.dumps(rows(v)))
        self.assertEqual(runs.medians("full", 0, 0, 4, "c" * 40, Path(self.dir.name)), dict(P7=5, P8b=0))
        (out / "training.json").write_text(json.dumps(rows(7)))
        self.assertEqual(runs.medians("full", 0, 0, 4, "c" * 40, Path(self.dir.name))["P7"], 6)
        (out / "training.json").write_text(json.dumps({"facts": {}, "P7": dict(best_epoch=7)}))
        with self.assertRaises(ValueError):
            runs.medians("full", 0, 0, 4, "c" * 40, Path(self.dir.name))

    def test_refit_waits_for_its_rotations_and_predicts_the_test_tool(self):
        order, root, code = [], Path(self.dir.name), "c" * 40

        def fake(arm, seed, fold, r, rotations, *_, **__):
            order.append(r)
            out = runs.place(arm, seed, fold, r, rotations, code, root)
            out.mkdir(parents=True, exist_ok=True)
            (out / "done.json").write_text("{}")
        with mock.patch.object(runs, "home", lambda: root), mock.patch.object(runs.store, "code", lambda: code), mock.patch.object(runs, "job", fake), \
                mock.patch.object(runs.resources, "free_memory_gb", lambda: 9):
            self.assertEqual(runs.work(["full"], [0], [0], 4, log=lambda *_: None, refit=True), 0)
        self.assertEqual(order, ["inner0", "inner1", "inner2", "inner3", "refit"])
        w = synthetic.workshop(6, seed=4, rate=6.0, extra=2)
        nine = lambda fold, seed=0, **o: (Replays(Made(w), [*FIT, *MONITOR], labels_of(w, [*FIT, *MONITOR]), pool=2, **o), (), ("T106",))  # noqa: E731
        epochs = {s: 1 for s in ("P4", "P5a", "P5b", "P6", "P7", "P8a", "P8b", "P9a", "P9b")}
        with mock.patch.object(arms, "configure", bare), mock.patch.object(roles, "refit", nine), mock.patch.object(runs, "medians", lambda *_: epochs):
            out = runs.job("full", 0, 0, "refit", root=self.dir.name, log=lambda *_: None)
        head, got = records.read(out / "forecasts.npz")
        self.assertEqual((head["validation"], head["monitor"], head["epochs"]), (["T106"], [], epochs))
        self.assertEqual(set(got), {("T106", "natural")})

    def test_failure_is_kept_and_busy_work_comes_back(self):
        calls = []

        def fake(arm, seed, fold, r, *_, **__):
            calls.append((arm, r))
            if arm == "f0000":
                raise ArithmeticError("no")
            if calls.count((arm, r)) == 1 and r == "inner1":
                raise store.Busy("x")
        with mock.patch.object(runs, "home", lambda: Path(self.dir.name)), mock.patch.object(runs, "job", fake), mock.patch.object(runs.resources, "free_memory_gb", lambda: 9):
            self.assertEqual(runs.work(["f0000", "full"], [0], [0], 4, log=lambda *_: None), 4)
        self.assertEqual(calls.count(("full", "inner1")), 2)
        self.assertEqual(sum(a == "f0000" for a, _ in calls), 4)
        self.assertEqual(len(list(Path(self.dir.name).glob("arms/*/f0000/seed0/*/failed.txt"))), 4)

    def test_without_a_state_model(self):
        d, h, _ = bare("d_no_state")
        c = course(d, how=h)
        c.run()
        self.assertFalse(bool(c.net.filtering))
        self.assertEqual(list(c.keys), ["P3", "P4", "P7", "P8a", "P8b", "P9b"])


class Distance(unittest.TestCase):
    def test_typical_is_one_and_far_is_far(self):
        rng, mix = np.random.default_rng(0), np.random.default_rng(1).normal(size=(16, 16))
        rows = {u: torch.from_numpy(rng.normal(size=(n, 16)) @ mix + 3) for u, n in (("A", 400), ("B", 300), ("C", 900))}

        def predictions(items):
            v = rows[items[0]]
            return None, dict(v=v, now=dict(any=torch.ones(len(v), dtype=torch.bool)))
        course = SimpleNamespace(role=SimpleNamespace(fit=tuple(rows), item=lambda u: u), predictions=predictions)
        far = runs.Familiar(course)
        new = torch.from_numpy(rng.normal(size=(2000, 16)) @ mix + 3)
        d = far(new, torch.ones(2000, dtype=torch.bool))
        self.assertAlmostEqual(float((d**2).mean()), float(np.trace(far.inverse @ mix.T @ mix) / 16), delta=0.03)  # shrinking keeps it below one
        self.assertTrue(0.7 < float((d**2).mean()) <= 1.03)
        self.assertGreater(far(new[:1] + torch.from_numpy(5 * mix[0]), torch.ones(1, dtype=torch.bool))[0], d.max() * 0.9)
        self.assertTrue(np.isnan(far(new[:2], torch.tensor([True, False]))[1]))


class Standalone(unittest.TestCase):
    def test_every_module_finds_the_vendor_code_by_itself(self):
        """The runner once failed outside the tests, which had set the path to the vendor code before it."""
        late = []
        for path in sorted(store.ROOT.glob("v21/**/*.py")):
            ready = False
            for node in ast.parse(path.read_text(encoding="utf8")).body:
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                ready |= "data.source" in names
                if any(n.startswith("wp0") for n in names) and not ready:
                    late.append(path.name)
        self.assertEqual(sorted(set(late)), [])


class Sharing(Short):
    def test_untrained_parts_stay_the_arm_s_own(self):
        """A stored P3 result once brought along the untrained attention of the arm that had stored it."""
        with tempfile.TemporaryDirectory() as d:
            first = course(Design(time_code="time2vec"), disk=store.Store(d))
            first.run(until="P3")
            c = course(disk=store.Store(d))
            fresh = {n: p.clone() for n, p in c.net.named_parameters()}
            self.assertEqual(c.keys["P3"], first.keys["P3"])
            c.run(until="P3")
            for n, p in c.net.named_parameters():
                if n.split(".")[0] not in ("adapters", "factors"):
                    self.assertTrue(torch.equal(p, fresh[n]), n)

    def test_decoders_join_after_the_memory_of_wear(self):
        with tempfile.TemporaryDirectory() as d:
            a = course(disk=store.Store(d))
            a.run(until="P6")
            for kind in ("wear", "factored"):
                c = course(Design(decoder=kind), disk=store.Store(d))
                self.assertEqual([s for s in c.keys if c.keys[s] == a.keys.get(s)], ["P3", "P4", "P5a", "P5b", "P6"])
                before = c.net.emission.slope.clone()
                c.run()
                self.assertTrue(bool(c.net.expecting) and c.report["P6w"]["best_epoch"] in (0, 1))
                self.assertFalse(torch.equal(before, c.net.emission.slope))
                again = course(Design(decoder=kind), disk=store.Store(d))
                again.run()
                i = [c.role.item(MONITOR[0])]
                self.assertTrue(torch.equal(c.predictions(i)[1]["life"].mean(), again.predictions(i)[1]["life"].mean()))

    def test_refit_without_a_single_epoch_of_some_stage(self):
        """Medians of best epochs can be zero; P9b used to look for the first row of an empty history."""
        c = stages.Course(role(), (), Design(), 0, stages.Training(pretrain=NO_PRETRAINING), epochs=dict(P4=1, P5a=1, P5b=1, P6=1, P7=0, P8a=1, P8b=0, P9a=0, P9b=1), log=lambda *_: None)
        c.run()
        self.assertEqual((c.report["P9a"]["epochs_run"], c.report["P9b"]["epochs_run"]), (0, 1))


NO_PRETRAINING = stages.Training(pretrain=pretrain.Plan(stages=())).pretrain


def bare(name, real=arms.configure):
    d, h, r = real(name)
    return d, replace(h, pretrain=NO_PRETRAINING), r


class Switches(Short):
    """Small variants whose effect can be stated exactly."""

    def test_force_inputs_can_be_split_without_touching_the_physical_forecast(self):
        whole, tokens, numbers = (role(inputs=i).item(FIT[0]) for i in ("all", "descriptors", "embeddings"))
        for other in (tokens, numbers):
            np.testing.assert_array_equal(whole.base["log_a"], other.base["log_a"])
        self.assertFalse(tokens.stream["force_mask"].any())
        np.testing.assert_array_equal(tokens.stream["physical"], whole.stream["physical"])
        self.assertTrue(np.isnan(numbers.stream["physical"]).all() and np.isnan(numbers.stream["joint_relative"]).all())
        np.testing.assert_array_equal(numbers.stream["force_mask"], whole.stream["force_mask"])

    def test_moments_replace_the_nodes(self):
        a, b = course(), course(Design(speeds="moments"))
        for c in (a, b):
            c.net.filtering.fill_(True), c.net.experts_on.fill_(True)
        i = [a.role.item(FIT[0])]
        _, o = b.predictions(i)
        self.assertEqual(o["life"].mu.shape[-1], 4)
        self.assertEqual(a.predictions(i)[1]["life"].mu.shape[-1], 36)
        torch.testing.assert_close(o["life"].log_weight.exp()[0], o["state"]["gamma"][0], atol=1e-9, rtol=0)
        self.assertEqual([s for s in a.keys if a.keys[s] == b.keys[s]], ["P3", "P4", "P5a", "P5b", "P6"])

    def test_principal_directions_of_the_fit_tools(self):
        c = course(Design(compress="pca"))
        rows = [c.measured(u) for u in FIT]
        c.net.bottleneck.fit_directions(rows)
        mean = torch.stack([v.mean(0) for v in rows]).mean(0)
        cov = sum((v - mean).T @ (v - mean) / len(v) for v in rows).double() / len(rows)
        w = c.net.bottleneck.net.weight.double()
        torch.testing.assert_close(w @ w.T, torch.eye(16, dtype=torch.float64), atol=1e-5, rtol=0)
        kept, spectrum = torch.trace(w @ cov @ w.T), torch.linalg.eigvalsh(cov).flip(0)
        self.assertAlmostEqual(float(kept / spectrum[:16].sum()), 1.0, places=5)
        before = c.net.bottleneck.net.weight.clone()
        c.do("P3"), c.do("P4")
        fitted = c.net.bottleneck.net.weight
        self.assertFalse(fitted.requires_grad)
        self.assertTrue(torch.equal(before, fitted))  # P3 is empty here, and P4 may not train it

    def test_mild_damage_can_count_as_redundant(self):
        spec = Spec(family="degraded", onset=4, length=3, force="force-hbnoise-moderate")
        for how, sure in (("wording", False), ("mild", True)):
            c = course(how=stages.Training(pretrain=NO_PRETRAINING, redundant=how))
            items = [c.role.item(FIT[0]), c.role.item(FIT[0], spec), c.role.item(FIT[0], replace(spec, force="force-hbnoise-severe"))]
            x, o = c.predictions(items)
            self.assertEqual(x["mild"].tolist(), [False, True, False])
            got = c.redundant(o, x)
            self.assertEqual(got is not None and float(got) > 0, sure)

    def test_likelihood_and_order_variants_by_hand(self):
        c = course()
        c.net.filtering.fill_(True)
        x, o = c.predictions([c.role.item(FIT[0])])
        s, n = o["state"], int(x["b"]["valid"].sum())
        a, b = (supervised.sequence(s, x["b"], x["end"], c.net, 4, exact=e)[1]["sequence"] for e in (False, True))
        self.assertAlmostEqual(float(b - a), float(-s["filtered"].log_step.sum() * (1 - 1 / n)), places=8)
        w = c.net.state_wear
        with torch.no_grad():
            w.level.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        self.assertEqual(float(w.order_penalty()), 0.0)
        self.assertAlmostEqual(float(w.order_penalty(torch.tensor([[0.0, 0, 0, 0], [2.0, 0, 0, 0]])).sum()), 1.05 / 3, places=6)

    def test_collapse_is_refused(self):
        """An epoch whose observations keep fewer than half of their directions cannot be chosen."""
        c = course()
        for s in ("P3", "P4", "P5a", "P5b", "P6", "P7", "P8a", "P8b"):
            c.do(s)
        real, seen = c.score, []

        def worse(parts=()):
            v, r = real(parts)
            seen.append(r["rank"])
            return (v, r) if len(seen) == 1 else (v - 100, {**r, "rank": 0.4 * seen[0]})  # far better score, collapsed
        c.score = worse
        with mock.patch.dict(stages.CEILING, dict(P9a=2)):
            c.do("P9a")
        self.assertEqual(c.report["P9a"]["best_epoch"], 0)
        self.assertEqual([h["accepted"] for h in c.report["P9a"]["history"]], [True, False, False])


class Teacher(unittest.TestCase):
    def test_compact_teacher_runs_and_keeps_the_tool_out(self):
        with mock.patch.dict(usefulness.TEACHER, {k: 1 for k in usefulness.TEACHER}):
            w, five = synthetic.workshop(6, seed=4, rate=6.0, extra=2), [*FIT, "T106"]  # excluding one must leave four
            c = course(r=Replays(Made(w), five, labels_of(w, [*five, *MONITOR]), pool=2), how=stages.Training(pretrain=NO_PRETRAINING, teacher="light"))
            t = usefulness.teacher(c, FIT[0])
            self.assertEqual((t.design.experts, t.design.nodes, t.role.fit), ("single", 1, tuple(sorted(set(five) - {FIT[0]}))))
            self.assertNotIn(FIT[0], t.role.labels.tails)
            rows = usefulness.excluded_rows(c, FIT[0])
            self.assertEqual(rows["x"].shape[-1], 28)
            self.assertTrue(rows["gain"].isfinite().all())


if __name__ == "__main__":
    unittest.main()
