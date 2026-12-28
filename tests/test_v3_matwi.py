"""MATWI under V3: the same training on other captures, folds and endpoints; a wear limit known as an interval; nothing mixed with Nonastreda.

The files are made up in the release's own format (tests.test_v21_matwi), with more tools."""
import copy
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch
from PIL import Image

from data.cohort import Labels
from experiments import registry
from objectives.survival import CENSORED, EXACT, INTERVAL
from tests import test_v21_matwi as base
from tests.test_v3_records import mixture
from tests.test_v3_tasks import ONE, How
from v3 import device
from v3.decisions import study
from v3.distributions.table import tabulate
from v3.dynamics import structural
from v3.encoders import adaptive, matwi, releases
from v3.evaluation import adaptation, compare, limits, locked
from v3.training import arms, cohorts, course, keys, tasks
from v21.data.events import Spec
from v21.matwi import features, roles, source
from v21.training import crossfit

TOOLS = {"Set01": 9, "Set02": 8, "Set04": 7, "Set05": 9, "Set06": 8, "Set09": 7, "Set17": 5}     # recordings
FIT, WATCH, NEW = ("Set01", "Set02", "Set04", "Set05", "Set17"), ("Set06",), ("Set09",)
LIMIT = 90.0


def release():
    out = {}
    for n, (u, many) in enumerate(TOOLS.items()):
        t, rows = 0.0, []
        for op in range(1, many + 1):
            t += 60.0 + 4 * n + op
            row = lambda kind, name: dict(dataset="matwi", tool=u, event_id=f"{name}/{'end' if kind == 'pass_end' else 'image'}", kind=kind, operation=op, tau_s=t, source_id=name,  # noqa: E731,B023
                                          source_hash=f"{u}{name}")
            rows.append(row("pass_end", f"{u}/s{op}"))
            if u not in ("Set17", "Set04") or op < 5:                          # Set04 is photographed too rarely to be seen beyond the limit
                rows += [row("inspection", f"{u}/i{op}-{k}") for k in range(2 if u == "Set17" else 1)]
        out[u] = rows
    return out


class Shop(unittest.TestCase):
    """Made-up feature files of seven tools, and roles that name them."""
    clear = classmethod(base.Files.clear.__func__)

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(base, "release", release):
            base.Files.setUpClass.__func__(cls)
        cls.end = {u: rows[-1]["tau_s"] + 40 for u, rows in cls.world.items()}
        left = lambda d, c, asked: {e["event_id"]: cls.end[u] - e["tau_s"] for u, rows in cls.world.items() for e in rows if e["event_id"] in asked}  # noqa: E731
        cls.more = [mock.patch.object(roles, "tails", lambda d, c, tools, *a: {u: (EXACT, cls.end[u], 0.0, math.inf) for u in tools}), mock.patch.object(roles, "valid_queries", left),
                    mock.patch.object(roles, "LIMIT_UM", LIMIT), mock.patch.object(roles, "rotations", lambda fold: [(FIT, WATCH, NEW)] * 4),
                    mock.patch.object(roles, "released_folds", lambda: {0: dict(train=[*FIT, *WATCH, *NEW], test=[])}), mock.patch.object(matwi, "tools", lambda: sorted(cls.world))]
        for p in cls.more:
            p.start()
        cls.forget()

    @staticmethod
    def forget():
        for f in (matwi.held, matwi.places, tasks.material):
            f.cache_clear()

    @classmethod
    def tearDownClass(cls):
        for p in cls.more:
            p.stop()
        cls.forget()
        base.Files.tearDownClass.__func__(cls)

    def role(self, version="released", **more):
        return cohorts.material(0, "inner0", 4, 0, dataset="matwi", version=version, **more)


class Endpoint(Shop):
    def test_the_physical_forecast_learns_the_time_to_the_limit(self):
        """The release counts down to the end of the recording, which is another endpoint than the 200 um."""
        role = self.role("wear200")[0]
        kinds = {u: role.labels.tails[u][0] for u in FIT}
        self.assertEqual(set(kinds.values()), {INTERVAL, CENSORED})
        self.assertTrue(all(math.isnan(v) for v in role.labels.eligible.values()))
        for u, kind in kinds.items():
            got, (_, _, lower, upper) = role.anchors.targets(u), role.labels.tails[u]
            at = dict(zip(role.source.series[u].ids, role.source.series[u].tau))
            if kind == CENSORED:
                self.assertEqual(got, {})
                continue
            self.assertEqual(set(got), {e for e, t in at.items() if t <= lower})
            for e, v in got.items():
                self.assertAlmostEqual(v, (lower + upper) / 2 - at[e], places=9)
        trace = role.item("Set09").base
        self.assertTrue(np.isfinite(trace["log_a"]).all() and np.isfinite(trace["s"]).all())

    def test_an_endpoint_that_is_counted_down_to_stays_as_it_was(self):
        role = self.role()[0]
        plain = crossfit.Anchors(role.source.series, role.labels, role.fit, role.kind, role.noise)
        for u in FIT:
            self.assertEqual(role.anchors.targets(u), plain.targets(u))
            self.assertTrue(role.anchors.targets(u))

    def test_scales_come_from_the_lives_of_the_tools(self):
        """A tool is called Set02 and its events T02R5B1/end: the names do not begin alike."""
        for version in ("released", "wear200"):
            role = self.role(version)[0]
            s, h, _ = arms.configure("matwi_e0")
            net = course.build(role, s, h, 0)
            rows = [np.log(np.array(list(role.anchors.targets(u).values())) / 100) for u in FIT if role.anchors.targets(u)]
            self.assertAlmostEqual(float(net.experts.m0), float(np.mean([r.mean() for r in rows])), places=9)
            self.assertAlmostEqual(net.ref.start_life, float(np.mean([r.mean() for r in rows])), places=9)

    def test_only_a_declared_limit_opens_the_third_branch(self):
        s, h, _ = arms.configure("matwi_wear200")
        here = lambda role, **k: SimpleNamespace(role=role, settings=SimpleNamespace(**{**s.__dict__, **k}), how=h)  # noqa: E731
        self.assertEqual(structural.limit(self.role("wear200")[0]), LIMIT)
        self.assertIsNone(structural.limit(self.role()[0]))
        role = self.role("wear200")[0]
        self.assertEqual([structural.answering(here(role, branches=b)) for b in ("PNS", "NS", "PS", "S")], ["PNS", "NS", "PS", "S"])
        self.assertEqual([structural.answering(here(self.role()[0], branches=b)) for b in ("PNS", "NS", "S")], ["PN", "N", ""])
        self.assertEqual(structural.answering(here(role, anchored=False)), "N")

    def test_a_teacher_gets_the_same_kind_of_role(self):
        role = self.role("wear200")[0]
        less = course.apart(role, FIT[1:])
        self.assertIsInstance(less, roles.Cutting)
        self.assertNotIn(FIT[0], less.labels.tails)
        self.assertIsInstance(less.anchors, roles.Toward)

    def test_readings_of_a_running_tool_speak_about_a_limit_only(self):
        labels = roles.outcomes(NEW, "wear200")
        for version, said in (("released", False), ("wear200", True)):
            role = self.role(version)[0]
            c = SimpleNamespace(role=role, item=lambda u, r=role: r.item(u, whole=True), dress=lambda i: i)
            with mock.patch.object(adaptation, "with_outcomes", lambda course, cut, wear, record: record), mock.patch.object(adaptation.deployment, "first", lambda c, i, n: i):
                record, = adaptation.prefix(c, adaptation.Reader(labels), NEW[0], budget=2).items
            self.assertEqual(record != adaptation.NOTHING, said)


class Reference(Shop):
    def test_the_audited_network_starts_at_the_typical_life(self):
        """The same correction under V2.1, outside its frozen training code."""
        from v21.matwi import network
        from v21.models.network import Design
        from v21.training import stages

        for version in ("released", "wear200"):
            role = self.role(version)[0]
            want = float(np.mean([np.log(np.array(list(role.anchors.targets(u).values())) / 100).mean() for u in FIT if role.anchors.targets(u)]))
            with network.used("x"):
                net = stages.build(role, Design(), 0)
            self.assertAlmostEqual(net.start_life, want, places=9)
            self.assertAlmostEqual(float(net.experts.start.flatten()[0]), want, places=5)
            self.assertNotAlmostEqual(stages.build(role, Design(), 0).start_life, want, places=2)      # what it would have been


class Captures(Shop):
    def test_every_array_of_a_stream_is_found_again(self):
        store, role, said = matwi.Store(), self.role("released", window="cut")[0], list(source.store().values())
        for spec, force, image in ((Spec(), "cut-force-clean", "image-clean"), (Spec(family="degraded", onset=2, length=2, force="force-hbgap-severe", image="image-hbcover-moderate"),
                                                                                 "cut-force-hbgap-severe", "image-hbcover-moderate")):
            s = releases.annotate(role.item("Set01", spec, whole=True).stream, store.places)
            for i, e in enumerate(s["events"]):
                hit = spec.family != "natural" and spec.hit(int(s["operation"][i]))
                for j, kind, name in ((0, "force", force if hit else "cut-force-clean"), (1, "image", image if hit else "image-clean")):
                    r = int(s["release"][i, j])
                    self.assertEqual(r >= 0, bool(s["fresh"][i, j]))
                    if r >= 0:
                        b, k = divmod(r, len(store.ids(kind)))
                        self.assertEqual((store.banks(kind)[b], store.ids(kind)[k]), (name, e))
                for j in range(4):
                    r = int(s["release"][i, 2 + j])
                    if r >= 0:
                        self.assertTrue(np.array_equal(s["slots"][i][j], said[r]))
        self.assertTrue((releases.passes(role, ["Set01", "Set17"], 9, store.places)[:, :4, :2] >= 0).all())

    def test_the_store_of_a_source(self):
        self.assertIsInstance(releases.store_of(self.role()[0].source), matwi.Store)
        self.assertNotIsInstance(releases.store_of(SimpleNamespace()), matwi.Store)
        self.assertEqual(matwi.Store().key("force", "last-force-clean")[1]["dataset"], features.VERSION)
        self.assertEqual(len(matwi.Store().banks("force")), 2 * (1 + len(features.bank.names("force"))))

    def test_trained_blocks_start_at_the_stored_features(self):
        """One recording at MATWI's rate with a failed axis, and one photo, through the packed files."""
        from tests.test_v3_encoders import backbone

        rng, n = np.random.default_rng(0), 13361
        x = np.cumsum(rng.normal(0, 1, (n, 5)), 0).astype(np.float32)
        x[:, 4] = 0.0                                                      # a dead channel
        name, h = features.names("Set02")["Set02/s1/end"], "Set02Set02/s1"
        encode = backbone("force")
        row = {"ids": [name], "hashes": [h], "0|x": x, "0|ns": np.round(np.arange(n) / 1631 * 1e9).astype(np.int64), "0|last": np.array([0, n]), "0|cut": np.array([100, n - 300]), "0|fs": 1631.0,
               "0|cut_stop_s": 8.0, "0|cutting_s": 7.0, "0|recorded_s": 8.2, "0|told": 1}
        features.save("windows-Set02", **row)
        store = matwi.Store(dict(force=encode.backbone))
        (_, sha, both, _), = features.windows("Set02")
        for bank, variant in (("last-force-clean", None), ("cut-force-hbnoise-severe", ("hbnoise", "severe"))):
            got, = store.compute_force(bank, [name])
            v, t, fs, ok = both[bank.split("-")[0]]
            f = v[:, 2:] if variant is None else features.bank.force(v[:, 2:], *variant, sha)
            want = features.describe(f, t, fs, encode)
            tokens, mask = adaptive.ForceTail(copy.deepcopy(encode.backbone)).eval()(*releases.assemble("force", {k: torch.from_numpy(a) for k, a in got.items()}))
            self.assertGreater(int((got["place"] >= 0).sum()), releases.CHUNKS)
            self.assertTrue(torch.equal(mask[0], torch.from_numpy(want["mask"]).flatten()))
            torch.testing.assert_close(tokens[0, -1].detach(), torch.from_numpy(want["tokens"]).flatten(0, 1), atol=1e-5, rtol=0)
        photo, out = features.names("Set02")["Set02/i1-0/image"], io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (120, 120, 3), np.uint8)).save(out, "PNG")
        with zipfile.ZipFile(self.folder / "squares-Set02.zip", "w") as z:
            z.writestr(f"{photo}|Set02Set02/i1-0.png", out.getvalue())
        encode = backbone("image")
        from wp04.encoders import image_tokens, image_transform
        got, = matwi.Store(dict(image=encode.backbone)).compute_image("image-clean", [photo])
        want = image_tokens(encode, image_transform(Image.open(io.BytesIO(out.getvalue())).convert("RGB"))[0][None])
        tokens, _ = adaptive.ImageTail(copy.deepcopy(encode.backbone)).eval()(torch.from_numpy(got["first"]), torch.from_numpy(got["x"]))
        torch.testing.assert_close(tokens[:, -1].detach(), want, atol=2e-5, rtol=0)


class Training(Shop):
    HELPERS = 2

    @staticmethod
    def finish(root, look_s):
        """One worker of the small run in a shared folder; every process that calls this makes the same plan from its own copy of the made-up files."""
        s, h, o = arms.configure("matwi_wear200_ns@light")
        small = (s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8, "structural_paths": 32}), dict(o, pool=1))
        one = tasks.run_of("matwi_wear200_ns@light", 0, 0, "inner0")
        with mock.patch.object(keys, "code", lambda: "test"), mock.patch.object(arms, "configure", lambda _: small), mock.patch.object(tasks, "SUITES", ("monitor",)):
            return tasks.Worker(tasks.plan([one]), root, log=lambda *_: None, look_s=look_s).work(), tasks.folder(one, root)

    def test_a_whole_run_on_the_wear_limit(self):
        """Every stage for one epoch, with teachers, the wear paths under the router, and a forecast file in which S has its column: 98 tasks, finished
        by three processes that share a folder, as on the cluster."""
        with tempfile.TemporaryDirectory() as d:
            helpers = [subprocess.Popen([sys.executable, "-W", "ignore", "-m", "tests.test_v3_matwi", "help", d], cwd=keys.ROOT) for _ in range(self.HELPERS)]
            try:
                bad, out = self.finish(d, 1.0)
                self.assertEqual([bad, *(p.wait(60) for p in helpers)], [0] * (1 + self.HELPERS))
                self.check(out)
            finally:
                for p in helpers:
                    if p.poll() is None:
                        p.kill()
                    p.wait()

    def check(self, out):
        done = json.loads((out / "done.json").read_text(encoding="utf8"))
        report = json.loads((out / "training.json").read_text(encoding="utf8"))
        rows = compare.files.read(out / "forecasts.npz")[1]
        self.assertEqual((tuple(done["fit"]), tuple(done["validation"])), (tuple(sorted(FIT)), NEW))
        self.assertIn("fit", report["P7c"])                                # two branches are weighed, N against S
        r = rows["Set09", "natural"]
        self.assertEqual(r["log_branch"].shape[1], 3)
        self.assertTrue(np.isneginf(r["log_branch"][:, 0]).all())
        self.assertTrue((np.exp(r["log_branch"][:, 1:]).sum(1) > 0.999).all())
        labels = roles.outcomes(NEW, "wear200")
        y = limits.Limits(labels.eligible, labels.tails)
        got = compare.measured({0: [rows]}, y, labels.wear, {}, labels.tails)
        self.assertTrue({"nll", "outage_nll", "altered_nll", "criterion", "wear_next_um", "behind_brier"} <= set(got["mix"]["Set09"]), sorted(got["mix"]["Set09"]))
        self.assertEqual(set(got), {"mix", "N", "P", "A", "S"})


class Scores(unittest.TestCase):
    def record(self, n=6):
        law = mixture(n, 3, 5)
        return law, dict(events=np.array([f"T09R{i + 1}B1/end" for i in range(n)]), tau_s=100.0 * np.arange(1, n + 1), **{f"n_{k}": v for k, v in tabulate(law).items()}, mean_s=law.mean().numpy(),
                         quantiles_s=law.quantile(torch.tensor([0.05, 0.2, 0.5, 0.95])).numpy())

    def test_intervals_and_open_ends_by_hand(self):
        law, r = self.record()
        y = limits.Limits(r["events"], {})
        t = torch.from_numpy(r["tau_s"])
        got = limits.tool(r, (INTERVAL, math.nan, 400.0, 500.0), y)
        want = -(law.sf((400 - t)[:, None].clamp_min(0)) - law.sf((500 - t)[:, None].clamp_min(0)))[:4, 0].log()
        self.assertEqual(got["n"], 4)                                      # after 400 s nobody knows on which side a moment lies
        self.assertAlmostEqual(got["nll"], float(want.mean()), delta=2e-3)
        risk = 1 - law.sf(torch.tensor([100.0, 300.0]).expand(6, 2)).numpy()
        # at 100 s and 200 s the endpoint is later than 300 s ahead or possibly so; 100 + 300 = 400: safe; 200 + 300 = 500: it came
        self.assertAlmostEqual(got["brier300"], float(np.mean([risk[0, 1] ** 2, *((risk[1:4, 1] - 1) ** 2)])), delta=1e-3)
        # 100 s ahead: safe from 100, 200 and 300 s; from 400 s it came by 500 s
        self.assertAlmostEqual(got["brier100"], float(np.mean([*(risk[:3, 0] ** 2), (risk[3, 0] - 1) ** 2])), delta=1e-3)
        open_ = limits.tool(r, (CENSORED, math.nan, 550.0, math.inf), y)
        self.assertAlmostEqual(open_["nll"], float(-law[torch.arange(5)].log_sf((550 - t)[:5, None])[:, 0].mean()), delta=2e-3)
        self.assertNotIn("mae_s", got)

    def test_exact_ends_agree_with_the_ordinary_scores(self):
        from v21.evaluation import scores

        _, r = self.record()
        left = {e: 700.0 - t for e, t in zip(r["events"], r["tau_s"])}
        a, b = limits.tool(r, (EXACT, 700.0, 0.0, math.inf), limits.Limits(left, {})), scores.tool(r, left)
        for k in ("nll", "brier100", "brier300", "brier600", "width90_s"):
            self.assertAlmostEqual(a[k], b[k], places=9, msg=k)

    def test_moments_inside_an_interval_are_left_out(self):
        ahead, behind = limits.sides((INTERVAL, math.nan, 200.0, 400.0), [100, 200, 300, 400, 500])
        self.assertEqual((ahead.tolist(), behind.tolist()), ([True, True, False, False, False], [False, False, False, True, True]))
        rec = dict(tau_s=np.array([100.0, 300.0, 500.0]), log_pi=np.log([0.1, 0.5, 0.8]), log_not=np.log([0.9, 0.5, 0.2]), alpha=np.ones(3), beta=np.ones(3))
        got = compare.passed({0: [{("a", "natural"): rec}]}, {"a": (INTERVAL, math.nan, 200.0, 400.0)})["a"]
        self.assertAlmostEqual(got["behind_brier"], (0.1**2 + 0.2**2) / 2)
        self.assertAlmostEqual(got["false_reassurance"], 0.2)
        self.assertAlmostEqual(got["false_alarm"], 0.1)

    def test_seconds_that_nobody_knows_are_never_scored(self):
        y = limits.Limits(["a"], {})
        self.assertTrue(math.isnan(y["a"]))
        self.assertRaises(SystemExit, locked.seconds, (y, {}, {}, {}))

    def test_an_arm_is_compared_with_its_parent_without_seconds(self):
        tables = {n: dict(mix={u: dict(nll=v + i, criterion=v + i, brier300=0.1) for i, u in enumerate(("Set01", "Set02", "Set04"))}) for n, v in
                  dict(matwi_wear200=6.0, matwi_wear200_pn=5.5).items()}
        got = compare.against_parent(tables)["matwi_wear200_pn"]
        self.assertAlmostEqual(got["differences"]["criterion"]["mean"], -0.5)
        self.assertIsNone(got["differences"]["mae_s"])
        self.assertIsNone(got["screen"])                                       # its rules are about seconds of error

    def test_updates_are_chosen_by_likelihood_where_nobody_knows_the_seconds(self):
        law, r = self.record()
        worse = dict(r, **{k: v[::-1].copy() for k, v in r.items() if k.startswith("n_")})
        labels = Labels({"T09": (INTERVAL, math.nan, 400.0, 500.0)}, {e: math.nan for e in r["events"]}, {})
        c = SimpleNamespace(monitor=("T09",), net=None, role=SimpleNamespace(labels=labels))
        made = {1: worse, 5: r, 20: worse}
        with mock.patch.object(adaptation, "supports", lambda *a, **k: ["one"]), mock.patch.object(adaptation, "adapt", lambda c, n, s, steps: {k: (k, None) for k in steps}), \
                mock.patch.object(adaptation, "forecasts", lambda c, net, s: {"T09": made[net]}):
            scores = {k: adaptation.judged({"T09": v}, labels)["T09"]["nll"] for k, v in made.items()}
            best, rows = adaptation.rehearse(c, "adapters", "prefix", 5, steps=(1, 5, 20))
        self.assertNotEqual(scores[1], scores[5])
        self.assertEqual(best, min(scores, key=lambda k: (scores[k], k)))
        self.assertTrue(all(q["mae_s"] is None for q in rows))


class Apart(unittest.TestCase):
    """Two datasets never meet in a run, a table or a comparison."""

    def test_folds_and_rotations_belong_to_the_dataset(self):
        rows = registry.runs(["full", "matwi"], "finalist", [0])
        self.assertEqual({(r["arm"], r["rotations"]) for r in rows}, {("full", 9), ("matwi", 4)})
        self.assertEqual({r["fold"] for r in rows if r["arm"] == "matwi"}, set(range(5)))
        self.assertEqual(sum(r["role"] == "refit" for r in registry.runs(["matwi"], "locked", [0, 1])), 10)

    def test_a_wave_means_one_dataset(self):
        main, other = registry.chosen(3), registry.chosen(3, dataset="matwi")
        self.assertFalse(set(main) & set(other))
        held = {n for n in arms.load() if cohorts.of(n)[0] in cohorts.HOLDOUTS}
        self.assertFalse(held & {*main, *other})
        self.assertEqual(set(main) | set(other) | held, set(arms.load()))
        self.assertTrue(other and all(n.startswith("matwi") for n in other))

    def test_arms_are_judged_on_the_endpoint_of_their_parent(self):
        for name, row in arms.load().items():
            if row["parent"]:
                self.assertEqual(cohorts.of(name), cohorts.of(row["parent"]), name)
        self.assertRaises(ValueError, cohorts.shared, ["full", "matwi"])
        self.assertRaises(ValueError, cohorts.shared, ["matwi", "matwi_wear200"])
        self.assertEqual(cohorts.shared(["matwi_wear200", "matwi_wear200_s@light"]), ("matwi", "wear200"))

    def test_eligibility_is_said_where_the_third_branch_is_silent(self):
        self.assertIn("no limit", registry.eligibility("full"))
        self.assertIn("no wear limit", registry.eligibility("matwi"))
        self.assertEqual((registry.eligibility("matwi_wear200"), registry.eligibility("b_neural")), ("", ""))

    def test_studies_take_the_folds_of_their_dataset(self):
        for module in (study, adaptation):
            for arm, folds in (("matwi", 5), ("full", 10)):
                done = []
                with mock.patch.object(module, "run", lambda one: done.append(one["fold"])), mock.patch("sys.argv", ["x", arm, "--only", "0"]), mock.patch("builtins.print"):
                    module.main()
                self.assertEqual(done, list(range(folds)), (module.__name__, arm))

    def test_locks_do_not_share_a_file(self):
        self.assertEqual(len({locked.lock_of([n]) for n in ("full", "matwi", "matwi_wear200")}), 3)
        self.assertRaises(ValueError, locked.lock_of, ["full", "matwi"])


if device.kind() != "cpu":
    raise unittest.SkipTest("these tests are for processors")


if __name__ == "__main__":
    if sys.argv[1:2] == ["help"]:
        Training.setUpClass()
        try:
            sys.exit(Training.finish(sys.argv[2], 1.0)[0])
        finally:
            Training.doClassCleanups()
    unittest.main()
