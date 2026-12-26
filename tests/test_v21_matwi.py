"""MATWI: names, windows, photos, wear readings, and cutting conditions inside the network (handbook 2.3, 7.2)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch
from PIL import Image

from tests.test_v21_course import SHORT
from v21.data import clauses, synthetic
from v21.data.events import Spec
from v21.matwi import features, network, roles, runs, source
from v21.models.network import Design, Network
from v21.training import pretrain, replays, stages, usefulness

SETS = """,Vc,n,fz,Vf,Ae,Ap,material,crop,Coating,z
Set 1,?,?,?,?,1,1,CK45,"10, 10, 60, 40",,1
Set 2,120,2547,0.08,203,1,1,CK45,"10, 10, 60, 40",,1
Set 6,174,3705,0.04,185/148,1,1,CK45,"10, 10, 60, 40",other,1
Set 9,174,3705,0.048,178,1,0.5,CK45,"10, 10, 60, 40",,1
Set 17,150,3184,0.03,191,1,1,RVS304,"10, 10, 60, 40",,2
"""
LABELS = """ImageName,SensorName,Set,ImageID,SensorID,wear,type,ImageDateTime,SensorDateTime,ImageFile,SensorFile
"""


def release():
    """Three small tools in the release's own format: two photos once after pass 2 of Set02, pairs in Set17, one lone photo."""
    out = {}
    for u, n, photos in (("Set02", 6, {1: 1, 2: 2, 3: 1, 5: 1}), ("Set09", 5, {k: 1 for k in range(1, 5)}), ("Set17", 5, {1: 1, 2: 2, 3: 2, 4: 2})):
        t, rows = 0.0, []
        for op in range(1, n + 1):
            t += 50.0 + op
            row = lambda kind, name: dict(dataset="matwi", tool=u, event_id=f"{name}/{'end' if kind == 'pass_end' else 'image'}", kind=kind, operation=op, tau_s=t, source_id=name,  # noqa: E731,B023
                                          source_hash=f"{u}{name}")
            rows.append(row("pass_end", f"{u}/s{op}"))
            rows += [row("inspection", f"{u}/i{op}-{k}") for k in range(photos.get(op, 0))]
        out[u] = rows
    return out


class Files(unittest.TestCase):
    """The replay source on made-up feature files."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.world = release()
        cls.patches = [mock.patch.object(features, "folder", lambda: cls.folder), mock.patch.object(features, "released", lambda: cls.world)]
        for p in cls.patches:
            p.start()
        cls.clear()
        rng = np.random.default_rng(0)
        (cls.folder / "sets.csv").write_text(SETS, encoding="utf8")
        lines, said = [], {clauses.status(f, p, c, o) for f in clauses.FORCE_STATES for p in clauses.STATES for c in clauses.STATES for o in (False, True)}
        for u, events in cls.world.items():
            called, rows, damaged = features.names(u), {}, {}
            ends = [e for e in events if e["kind"] == "pass_end"]
            for w in features.WINDOWS:
                for kinds, into in ((["force-clean"], rows), (features.bank.names("force"), damaged)):
                    for k in kinds:
                        axes = np.ones((len(ends), 3), bool)
                        if u == "Set09":
                            axes[1] = False  # a recording without one working channel
                            axes[2, 2] = False
                        a = np.where(axes[:, :, None], rng.normal(2, 1, (len(ends), 3, 8)), np.nan)
                        into.update({f"{w}|{k}|{n}": v for n, v in dict(tokens=rng.normal(0, 1, (len(ends), 3, 4, 256)).astype(np.float32), mask=np.repeat(axes[:, :, None], 4, 2), absolute=a,
                                                                       joint=rng.normal(0, 1, (len(ends), 12)), quality=np.zeros((len(ends), 5)), axes=axes).items()})
                        said |= {clauses.force(x, o) for x in a for o in (False, True)}
            ids = [called[e["event_id"]] for e in ends]
            features.save(f"force-{u}", ids=ids, **rows)
            features.save(f"damage-{u}", ids=ids, **damaged)
            photos = [e for e in events if e["kind"] == "inspection"]
            pictures = {f"{k}|{n}": v for k in ["image-clean", *features.bank.names("image"), *(f"image-mild-{i}" for i in range(4))]
                        for n, v in dict(tokens=rng.normal(0, 1, (len(photos), 9, 384)).astype(np.float32), quality=np.zeros((len(photos), 5))).items()}
            features.save(f"image-{u}", ids=[called[e["event_id"]] for e in photos], **pictures)
            for e in ends:
                said |= {source.clock(e["operation"], e["tau_s"], o) for o in (False, True)}
            for n, e in enumerate(photos):
                kind = "adhesion" if u == "Set02" and n == 0 else "flank_wear+adhesion" if n % 2 else "flank_wear"
                lines.append(f"x,y,1,0,0,{20.0 * (n + 1)},{kind},a,b,MATWI/{e['source_id']},c")
        said = sorted(said - {""})
        features.save("text", ids=said, tokens=rng.normal(0, 1, (len(said), 1024)).astype(np.float32))
        (cls.folder / "labels.csv").write_text(LABELS + "\n".join(lines) + "\n", encoding="utf8")
        cls.nothing = mock.patch.object(clauses, "store", lambda *a, **k: {})
        cls.nothing.start()

    @classmethod
    def clear(cls):
        for f in (features.names, features.load, source.settings_of, source.store, source.rows, source.force, roles.table):
            f.cache_clear()

    @classmethod
    def tearDownClass(cls):
        cls.nothing.stop()
        for p in cls.patches:
            p.stop()
        cls.clear()
        shutil.rmtree(cls.folder)

    def test_names(self):
        n = list(features.names("Set02").values())
        self.assertEqual(n[:4], ["T02R1B1/end", "T02R2B1/end", "T02R3B1/end", "T02R4B1/end"])
        self.assertTrue({"T02R2B1/image", "T02R2B1/again/image"} <= set(n))
        two = features.names("Set17")
        self.assertEqual([two[f"Set17/i{i}/image"] for i in ("1-0", "2-0", "2-1")], ["T17R1B0/image", "T17R2B2/image", "T17R2B1/image"])

    def test_wear_keeps_inserts_and_mechanisms_apart(self):
        w = roles.wear(["Set02", "Set17"])
        self.assertEqual(w["Set02"], {"T02R2B1/end": 60.0, "T02R3B1/end": 80.0, "T02R5B1/end": 100.0})  # the later photo of pass 2; pass 1 was adhesion
        self.assertEqual(w["Set17"], {"T17R2B2/end": 40.0, "T17R2B1/end": 60.0, "T17R3B2/end": 80.0, "T17R3B1/end": 100.0, "T17R4B2/end": 120.0, "T17R4B1/end": 140.0})
        self.assertIn("T02R1B1/end", roles.wear(["Set02"], (*roles.FLANK, "adhesion"))["Set02"])

    def test_settings(self):
        s = source.settings_of()
        np.testing.assert_allclose(s["Set09"], np.log([174, 0.048, 0.5]))
        np.testing.assert_allclose(s["Set17"], np.log([150, 0.03, 1]))  # two edges
        self.assertEqual(np.isfinite(s["Set06"]).tolist(), [True, False, True])
        self.assertEqual(np.isfinite(s["Set01"]).tolist(), [False, False, True])

    def test_streams(self):
        s = source.Recorded(["Set02", "Set09"])
        fallback = replays.fit_assets(s.series, ("Set02", "Set17"), 300.0)
        from v21.data import streams
        for u in s.tools:
            for spec in (Spec(), *replays.monitor_views()):
                b = streams.stream(s.events(u, spec), spec.view, fallback, s.texts)
                self.assertTrue((np.diff(b["time"]) >= 0).all())
        b = streams.stream(s.events("Set09", Spec()), Spec().view, fallback, s.texts)
        ends = np.flatnonzero(b["query"])
        self.assertEqual(b["fresh"][ends, 0].tolist(), [True, False, True, True, True])  # no working channel counts as missing
        self.assertEqual(b["axes"][ends[2]].tolist(), [True, True, False])
        self.assertFalse(b["slot_mask"][:, 2].any())  # no chip clause
        self.assertTrue(b["slot_mask"][ends[0], [0, 1, 3]].all())
        two = streams.stream(s.events("Set17", Spec()), Spec().view, fallback, s.texts)
        self.assertEqual(two["block_of"][two["fresh"][:, 1], 1].tolist(), [0, 2, 1, 2, 1, 2, 1])
        words = s.other_words("Set02")
        self.assertFalse(np.allclose(words["T02R1B1/end"][0], next(iter(s.events("Set02")[0].report.variants.values())).payload["slots"]))
        self.assertEqual(len(s.mild("Set02")["T02R2B1/again/image"]), 4)

    def test_window_is_part_of_the_name_and_of_the_numbers(self):
        a, b = source.Recorded(["Set02"]), source.Recorded(["Set02"], window="cut")
        self.assertNotEqual(a.name, b.name)
        self.assertFalse(np.allclose(a.series["Set02"].absolute, b.series["Set02"].absolute))

    def test_threshold_endpoint(self):
        ends = lambda *a: [dict(tool=u, endpoint_kind="exact", endpoint_s=900.0) for u in ("Set02", "Set17")]  # noqa: E731
        with mock.patch.object(roles, "tails", lambda d, c, tools, *a: {r["tool"]: (1, r["endpoint_s"], 0, 0) for r in ends() if r["tool"] in tools}), \
                mock.patch.object(roles, "valid_queries", lambda *a: {}), mock.patch.object(roles, "LIMIT_UM", 90.0):
            y = roles.outcomes(["Set02", "Set17"], "wear200")
        t = {features.names(u)[e["event_id"]]: e["tau_s"] for u in self.world for e in self.world[u] if e["kind"] == "pass_end"}
        self.assertEqual(y.tails["Set02"][2:], (t["T02R3B1/end"], t["T02R5B1/end"]))
        self.assertEqual(y.tails["Set17"][2:], (t["T17R2B1/end"], t["T17R3B1/end"]))  # insert 1 decides


class Windows(unittest.TestCase):
    def signal(self, fs=1600.0):
        rng, n = np.random.default_rng(1), int(60 * fs)
        t = np.arange(n) / fs
        x = rng.normal(0, 0.02, (n, 5))
        x[(t >= 10) & (t < 40)] += rng.normal(0, 1, (((t >= 10) & (t < 40)).sum(), 5))
        return np.round(x, 3), fs

    def test_end_of_the_cut(self):
        x, fs = self.signal()
        stop, cutting, told = features.last_cut(x, fs)
        self.assertEqual((stop / fs, cutting, told), (40.0, 30.0, "accelerometer"))
        x[:, 0] = 5.0  # dead accelerometer: Fy decides
        self.assertEqual(features.last_cut(x, fs)[2], "Fy")
        x[:, 3] = 0.0
        self.assertEqual(features.last_cut(x, fs)[0], len(x))
        self.assertEqual(features.last_cut(self.signal()[0][:-37], fs)[0] % 1, 0)

    def test_validity(self):
        rng = np.random.default_rng(0)
        x = np.round(rng.normal(0, 1, 5000), 3)
        self.assertEqual(features.validity(x), "valid")
        self.assertEqual(features.validity(np.clip(x, -1, 1)), "clipped")
        self.assertEqual(features.validity(x * 0), "dead")

    def test_square_keeps_the_pixels_of_the_encoder(self):
        from wp04.encoders import image_transform
        im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 420, 3), dtype=np.uint8))
        for roi in ((100, 80, 260, 150), (0, 0, 90, 90), (330, 210, 420, 300)):
            try:
                want = image_transform(im, roi)[0]
            except ValueError:  # the published transform refuses a region it would cut
                continue
            torch.testing.assert_close(image_transform(features.square(im, roi))[0], want, atol=0, rtol=0)


class Released(unittest.TestCase):
    def test_every_event_has_one_name(self):
        for u, events in features.released().items():
            self.assertEqual(len(set(features.names(u).values())), len(events))

    def test_roles(self):
        for f in range(5):
            self.assertEqual(len(roles.rotations(f)), roles.ROTATIONS)
            for fit, monitor, validation in roles.rotations(f):
                self.assertEqual(set(fit) | set(monitor) | set(validation) | set(roles.test_tools(f)), set(features.released()))


class World(replays.Made):
    known = True


CONDITIONS = {f"T{101 + k}": np.log([120.0 + 10 * k, 0.03 + 0.01 * (k % 3), 1.0]) for k in range(8)}
CONDITIONS["T103"] = np.full(3, np.nan)


class Conditions(unittest.TestCase):
    """The network with settings: same as before when unused, and really reading them when used."""

    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.object(roles, "settings_of", lambda: CONDITIONS)
        cls.patch.start()
        cls.w = synthetic.workshop(6, seed=3, rate=3.0)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    def role(self):
        from v21.evaluation.positive_control import labels
        tools = sorted(self.w.events)
        return roles.Cutting(World(self.w), tools[:5], labels(self.w, tools), pool=2), tools[5:]

    def batch(self, role, tools):
        return replays.collate([role.item(u) for u in tools])

    def test_without_settings_nothing_changes(self):
        role, _ = self.role()
        with network.used("x"):
            a = stages.build(role, Design(), 0)
        b = stages.build(role, Design(), 0)
        self.assertIsInstance(a, network.Settled)
        self.assertNotIsInstance(b, network.Settled)
        x = self.batch(role, role.fit)
        with stages.resting(a), stages.resting(b):
            p, q = a(x["b"], x["base"]), b(x["b"], x["base"])
            torch.testing.assert_close(p["life"].mu, q["life"].mu, atol=0, rtol=0)
            torch.testing.assert_close(p["x"], q["x"], atol=0, rtol=0)

    def test_settings_reach_context_and_rates(self):
        role, _ = self.role()
        with network.used("x"):
            net = stages.build(role, Design(controls="regime"), 0)
        self.assertLess(float(net.regime_sd[2]), 0.02)  # depth is the same for all: it says nothing and stays unknown
        x = self.batch(role, role.fit)
        b = x["b"]
        with stages.resting(net):
            m = net(b, x["base"])["read"]["measured"]
            known = torch.tensor([u != "T103" for u in role.fit])
            unknown = net.operating.unknown.expand_as(m)
            torch.testing.assert_close(m[~known], unknown[~known], atol=0, rtol=0)
            self.assertTrue(((m - unknown).abs().amax((-1, -2)) > 1e-3)[known].all())
            net.generator.beta.data = torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64)
            rate = net.moves(b)[0].diagonal(dim1=-2, dim2=-1)[:, 0, 0, 0]  # minus the rate of leaving the first phase
            order = [k for k, u in enumerate(role.fit) if u != "T103"]
            self.assertTrue((torch.diff(rate[order]) < 0).all())  # faster cutting, faster wear
            o = net(b, x["base"])
            same = net.branch(b, o, (True, True, True), x["base"])
            q = b["query"] & b["valid"]
            torch.testing.assert_close(same["life"].mu[q], o["life"].mu[q], atol=1e-5, rtol=1e-5)

    def test_settings_of_another_batch_are_refused(self):
        role, _ = self.role()
        with network.used("x"):
            net = stages.build(role, Design(controls="regime"), 0)
        x = self.batch(role, role.fit)
        net(x["b"], x["base"])
        y = self.batch(role, role.fit[:2])
        with self.assertRaises(ValueError):
            net.score(net.encode(y["b"]), y["b"]["time"], dict(latest=y["b"]["latest"], clause=y["b"]["clause_latest"]), torch.full((*y["b"]["valid"].shape, 4), 0.25))
        z = {**x["b"], "regime": x["b"]["regime"].clone()}
        z["regime"][:, 3, 0] += 1
        with self.assertRaises(ValueError):
            net.index(z)

    def test_whole_course_with_teachers(self):
        role, monitor = self.role()
        teachers = []
        own = usefulness.teacher
        with mock.patch.dict(stages.CEILING, SHORT), mock.patch.dict(pretrain.CEILING, dict(P1=1, P2=1, P3=1)), mock.patch.object(usefulness, "CEILING", 1), \
                mock.patch.dict(usefulness.TEACHER, {k: 1 for k in usefulness.TEACHER}), \
                mock.patch.object(usefulness, "teacher", lambda c, u: teachers.append(own(c, u)) or teachers[-1]), network.used("x"):
            c = stages.Course(role, monitor, Design(controls="regime"), 0, stages.Training(), log=lambda *_: None)
            c.run()
        self.assertEqual(len(teachers), 5)
        self.assertTrue(all(isinstance(t.net, network.Settled) and isinstance(t.role, roles.Cutting) for t in teachers))
        self.assertGreater(float(c.net.generator.beta.abs().max()), 0)
        self.assertNotIsInstance(stages.build(role, Design(), 0), network.Settled)


class Arms(unittest.TestCase):
    def test_every_arm_can_be_built(self):
        for name in runs.ARMS:
            design, how, options = runs.configure(name)
            self.assertEqual(design.controls == "regime", options.get("known", False))
        self.assertEqual(type(Network(Design(), dict(life_s=3000.0, gap_s=97.0, first_wear=30.0, rate=2.0, step=10.0, wear_sd=30.0, wear_mean=60.0))), Network)


if __name__ == "__main__":
    unittest.main()
