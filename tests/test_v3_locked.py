"""Scoring of finished runs from files alone: the order P10, lock, P12 cannot be turned round, and every look at outcomes leaves a line."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from v3.distributions.law import Blend, Lognormal, Mixture
from v3.distributions.table import tabulate
from v3.evaluation import compare, locked, records
from v3.training import keys, tasks
from v21.evaluation import records as files

TOOLS = [f"T{i}" for i in range(1, 7)]
LIFE = {u: 1500.0 + 300 * i for i, u in enumerate(TOOLS)}
STEP = 150.0


def truth():
    y, wear = {}, {}
    for u in TOOLS:
        for i in range(1, 14):
            t = i * STEP
            wear[f"{u}R{i}"] = 110 * t / LIFE[u]
            if t < LIFE[u]:
                y[f"{u}R{i}/end"] = LIFE[u] - t
    return y, {f"{e}/end": w for e, w in wear.items()}, {}, dict(LIFE)


def forecast(u, bias, seed, view="natural"):
    g = np.random.default_rng([seed, TOOLS.index(u), len(view)])
    t = np.arange(1, 14) * STEP
    left = np.maximum(LIFE[u] - t, 60.0) * bias * np.exp(g.normal(0, 0.1, 13))
    one = lambda mu, sd: Mixture(torch.zeros(13, 1), Lognormal(torch.from_numpy(mu)[:, None], torch.full((13, 1), sd)))  # noqa: E731
    neural, physical = one(np.log(left / 100), 0.5), one(np.log(left / 100) + 0.3, 0.6)
    w = np.log(np.tile([0.3, 0.7], (13, 1)))
    law = Blend([physical, neural], torch.from_numpy(w))
    pi = np.clip((t - LIFE[u] + 300) / 600, 0.02, 0.98)
    return dict(events=np.array([f"{u}R{i}/end" for i in range(1, 14)]), tau_s=t, **{f"n_{k}": v for k, v in tabulate(neural).items()}, p_mu=physical.part.mu[:, 0].numpy(), p_sd=physical.part.sd[:, 0].numpy(),
                log_branch=w, mean_s=law.mean().numpy(), quantiles_s=law.quantile(torch.tensor(records.LEVELS)).numpy(), alone_mu=np.full(13, 3.0), alone_sd=np.full(13, 0.4),
                log_pi=np.log(pi), log_not=np.log1p(-pi), alpha=np.ones(13), beta=np.ones(13), wear=110 * t / LIFE[u], mean_rate=np.full(13, 110 * 100 / LIFE[u]), rate_sd=np.ones(13), block=1 + np.arange(13) % 3,
                new=np.tile([True, False, False], (13, 1)))


class Made(unittest.TestCase):
    """Two arms, two seeds, one fold with nine rotations and a refit."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.code = "c" * 64
        with mock.patch.object(keys, "code", lambda: cls.code):
            for arm, bias in (("full", 1.05), ("strict", 1.5)):
                for s in (0, 1):
                    for role in (*(f"inner{k}" for k in range(9)), "refit"):
                        u = "T6" if role == "refit" else TOOLS[int(role[5:]) % 5]
                        out = tasks.folder(tasks.run_of(arm, s, 0, role, 9), cls.root)
                        seed = s * 100 + (9 if role == "refit" else int(role[5:]))
                        sha = files.write(out / "forecasts.npz", dict(arm=arm), {(u, v): forecast(u, bias, seed, v) for v in ("natural", "no_photo_16x5", "gap_16x5")})
                        (out / "done.json").write_text(json.dumps(dict(sha256=sha, fit=TOOLS[:3], held=[], monitor=[], validation=[u])))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.y, self.wear, self.classes, self.ends = truth()
        for p in (mock.patch.object(keys, "code", lambda: self.code), mock.patch.object(compare, "commit", lambda: "none")):
            p.start()
            self.addCleanup(p.stop)

    def test_every_forecast_is_scored_beside_its_halves(self):
        got = compare.load("full", [0], 9, 0, self.root)
        m = compare.measured(got, self.y, self.wear, None, self.ends)
        self.assertEqual(set(m), {"mix", "N", "P", "A"})
        self.assertEqual(sorted(m["mix"]), TOOLS[:5])                           # nine roles, five tools: a tool counts once
        r = got[0][0]["T1", "natural"]
        keep = np.array([e in self.y for e in r["events"]])
        t = np.array([self.y[e] for e in r["events"][keep]])
        by_hand = np.mean([np.abs(rec["T1", "natural"]["mean_s"][keep] - t).mean() for rec in got[0] if ("T1", "natural") in rec])
        self.assertAlmostEqual(m["mix"]["T1"]["mae_s"], by_hand, places=6)
        self.assertNotEqual(m["mix"]["T1"]["nll"], m["N"]["T1"]["nll"])
        self.assertLess(m["mix"]["T1"]["behind_brier"], 0.25)
        self.assertGreater(m["mix"]["T1"]["false_reassurance"], 0)
        self.assertLess(m["mix"]["T1"]["wear_next_um"], 1e-6)                # the made-up tools wear in straight lines

    def test_an_arm_is_compared_with_its_parent(self):
        known = (self.y, self.wear, None, self.ends)
        tables = {a: compare.table(a, [0], known, 9, (0, 1), self.root) for a in ("full", "strict")}
        c = compare.against_parent(tables)
        self.assertEqual(c["strict"]["parent"], "full")
        self.assertGreater(c["strict"]["differences"]["mae_s"]["mean"], 0)
        again = compare.table("full", [0], None, 9, (0, 1), self.root)          # from disk: no outcome is needed any more
        self.assertEqual(again, tables["full"])
        self.assertIsNone(compare.cells(tables))
        got = compare.claims(tables["strict"]["mix"], tables["full"]["mix"])
        self.assertFalse(got["guards"]["mae_s"]["kept"])
        self.assertTrue(all(v["p_holm"] >= v["p"] for v in got["contrasts"].values()))

    def test_a_changed_file_is_refused(self):
        place = tasks.folder(tasks.run_of("strict", 1, 0, "inner3", 9), self.root)
        old = (place / "done.json").read_text()
        self.addCleanup(lambda: (place / "done.json").write_text(old))
        (place / "done.json").write_text(json.dumps(dict(json.loads(old), sha256="0" * 64)))
        with self.assertRaises(ValueError):
            compare.load("strict", [0], 9, 1, self.root)

    def test_no_look_without_a_line(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Path(d) / "ledger.md"
            with self.assertRaises(FileNotFoundError):
                compare.exposed("a look", ledger)
            ledger.write_text("x\n")
            compare.exposed("a look", ledger)
            self.assertIn("| a look |", ledger.read_text().splitlines()[-1])

    def test_the_locked_order(self):
        path, place = self.root / "locked.json", self.root / "locked" / self.code[:12] / "full-uncertainty.json"
        with self.assertRaises(SystemExit):
            locked.opened(path, self.root)                                        # nothing is locked
        with self.assertRaises(FileNotFoundError):
            locked.lock(["full"], "a reason", self.root, path, (0, 1), 9, [0])     # no corrections yet
        got = locked.uncertainty("full", self.y, [0], 9, (0, 1), self.root)
        self.assertEqual({"raw", "map", "smooth hazard", "ensemble, raw", "ensemble, map", "ensemble, smooth hazard"}, set(got["scores"]))
        self.assertNotIn("T6", got["frozen"]["0/all"]["tools"])                    # the outer test tool has no say
        self.assertTrue(all(v["interval"] is None if "interval" in v else v["reason"] for v in got["conformal"]["0/0"].values()))
        locked.write(place, got)
        data = locked.lock(["full"], "a reason", self.root, path, (0, 1), 9, [0])
        self.assertEqual(locked.opened(path, self.root)["arms"], data["arms"])
        with self.assertRaises(FileExistsError):
            locked.lock(["strict"], "second thoughts", self.root, path)
        out = locked.outside(data, self.y, self.wear, self.classes, self.ends, self.root)["full"]
        self.assertEqual(list(out["mix"]), ["T6"])
        self.assertEqual(set(out["seeds"]), {"0", "1"})
        self.assertEqual(set(out["corrected"]["T6"]), {"raw", "map", "filtered", "gain"})
        self.assertEqual(set(out["claims"]), {"P", "A"})
        locked.write(place, dict(got, frozen={}))
        with self.assertRaises(SystemExit):
            locked.opened(path, self.root)                                        # a correction changed after the lock

    def test_costs_of_policies(self):
        out = tasks.folder(tasks.run_of("full", 0, 0, "inner0", 9), self.root)
        plays = [dict(policy="none", ratio=10.0, price=0.05, late=0, limit=None, photos=[], op=None, time=None),
                 dict(policy="all", ratio=10.0, price=0.05, late=0, limit=None, photos=[1, 2, 3], op=3, time=3 * STEP)]
        judged = [dict(ratio=10.0, price=0.05, reversals=0.1, difference=0.02, noise={"0.5": 0.0}, regret=dict(learned=[0.1, 0.3]))]
        (out / "study.json").write_text(json.dumps(dict(tools=dict(T1=dict(times={str(i): i * STEP for i in range(1, 14)}, simulated=plays, judged=judged)))))
        self.addCleanup((out / "study.json").unlink)
        got = locked.costs("full", self.y, self.ends, [0], 9, (0,), self.root, unused=(0.0,))
        cost = {p["policy"]: p["per_tool"]["T1"] for p in got["policies"]}
        self.assertEqual(cost["none"], 10.0)                                       # never replaced: one failure
        self.assertAlmostEqual(cost["all"], 1.15)
        self.assertAlmostEqual(got["quality"][0]["regret"]["learned"], 0.2)


if __name__ == "__main__":
    unittest.main()
