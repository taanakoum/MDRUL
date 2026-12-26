"""Changing the gate, the deliveries and the information of a finished network (experiments V21-N1 to N3)."""
import json
import tempfile
import unittest
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from tests.test_v21_course import course
from tests.test_v21_pretrain import MONITOR
from v21.evaluation import interventions as iv
from v21.evaluation import records, studies
from v21.training import crossfit, stages
from v21.training.usefulness import Scorer

U = MONITOR[0]


def ready():
    """An untrained network whose parts all answer: the filter is on, the experts read, usefulness is not zero."""
    c = course()
    torch.manual_seed(3)
    for n, p in c.net.named_parameters():
        if p.ndim and (n.startswith(("gates.", "attention.")) or not p.any()):
            p.data.add_(0.05 * torch.randn_like(p))
    c.net.emission.mean.data.add_(torch.randn_like(c.net.emission.mean))
    c.net.filtering.fill_(True), c.net.experts_on.fill_(True)
    c.scorer = Scorer(c.net)
    for p in c.scorer.net.gates.value.parameters():
        p.data.add_(0.3 * torch.randn_like(p))
    c.valued = True
    return c


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = ready()
        cls.item = cls.c.role.item(U, whole=True)
        cls.x, cls.o = iv.run(cls.c, cls.item)

    def mean(self, o):
        return o["life"].mean()[0][self.x["b"]["query"][0]]

    def test_gate_is_changed_only_inside(self):
        c, net = self.c, self.c.net
        design = net.design
        self.assertGreater(float(self.x["value"].abs().max()), 1e-3)
        torch.testing.assert_close(self.mean(iv.run(c, self.item, integrity=lambda r: r)[1]), self.mean(self.o), atol=1e-2, rtol=1e-6)
        zero, none = iv.run(c, self.item, self.x["value"] * 0)[1], iv.run(c, self.item, None)[1]
        torch.testing.assert_close(self.mean(zero), self.mean(none), atol=1e-9, rtol=0)
        self.assertGreater(float((self.mean(zero) - self.mean(self.o)).abs().max()), 1e-3)
        with self.assertRaises(RuntimeError), iv.gate(net, weights=iv.equal, kind="quality"):
            raise RuntimeError("a failure inside")
        self.assertNotIn("score", net.__dict__)
        self.assertIs(net.design, design)
        self.assertTrue(torch.equal(self.mean(iv.run(c, self.item)[1]), self.mean(self.o)))

    def test_a_new_integrity_is_the_gate_with_that_score(self):
        """Against the network's own arithmetic: the integrity networks replaced by a constant."""
        got = iv.run(self.c, self.item, integrity=lambda r: torch.full_like(r, 0.5))[1]
        kept = [n[-1].weight.data.clone() for n in self.c.net.gates.integrity], [n[-1].bias.data.clone() for n in self.c.net.gates.integrity]
        try:
            for n in self.c.net.gates.integrity:
                n[-1].weight.data.zero_()
                n[-1].bias.data.zero_()
            own = iv.run(self.c, self.item, self.x["value"])[1]
        finally:
            for n, w, b in zip(self.c.net.gates.integrity, *kept):
                n[-1].weight.data.copy_(w)
                n[-1].bias.data.copy_(b)
        torch.testing.assert_close(got["read"]["w"], own["read"]["w"], atol=2e-5, rtol=0)
        torch.testing.assert_close(self.mean(got), self.mean(own), atol=0.05, rtol=1e-5)

    def test_shuffling_stays_within_groups(self):
        b, value = self.x["b"], self.x["value"][0]
        group, valid, rng = iv.strata(b), b["valid"][0], np.random.default_rng(0)
        got = iv.shuffled(value, group, valid, rng)
        self.assertFalse(torch.equal(got, value))
        for m in range(3):
            for g in torch.unique(group[valid, m]):
                at = valid & (group[:, m] == g)
                self.assertTrue(torch.equal(got[at, m].sort().values, value[at, m].sort().values))
        new = b["latest"][0] > b["last_query"][0][:, None]
        self.assertTrue(((got != 0) <= new).all())  # a source that brought nothing never receives a usefulness
        self.assertTrue(torch.equal(got[~valid], value[~valid]))

    def test_trust_in_one_source(self):
        for m in range(2):
            r = iv.run(self.c, self.item, weights=iv.trust_one(m))[1]["read"]
            on = r["available"][..., m]
            self.assertTrue((r["w"][on][:, m] == 1).all() and (r["w"][on].sum(-1) == 1).all())
            torch.testing.assert_close(r["gate"][on], r["s"][on][:, m])
        w = iv.run(self.c, self.item, weights=iv.equal)[1]["read"]
        torch.testing.assert_close(w["w"].sum(-1), w["available"].any(-1).float())

    def test_all_interventions_give_forecasts(self):
        rows = iv.usefulness(self.c, self.item, draws=2)
        self.assertEqual(len(rows["usefulness shuffled"]), 2)
        self.assertEqual({len(r["events"]) for v in rows.values() for r in v}, {int(self.x["b"]["query"].sum())})
        y = {e: 5000.0 - t for e, t in zip(rows["own"][0]["events"], rows["own"][0]["tau_s"])}
        t = torch.tensor(list(y.values()), dtype=torch.float64)
        single = [float(-records.lifetime(rows[f"trust {n}"][0]).log_pdf(t).mean()) for n in ("force", "photo", "report")]
        self.assertLessEqual(iv.bound(rows, y), min(single) + 1e-9)

    def test_paths_of_the_force_recording(self):
        rows, new = iv.paths(self.c, self.item)
        own = {k: records.lifetime(r).mean().numpy() for k, r in rows.items()}
        np.testing.assert_allclose(own["neural"][~new], own["own"][~new], rtol=1e-5)  # nothing came, nothing to lose
        for k in ("neural", "physical", "both"):
            self.assertGreater(abs(own[k][new] - own["own"][new]).max(), 1e-3, k)
        with stages.resting(self.c.net):
            same = self.c.net.rebase(self.o, self.x["base"])
            both = self.c.net.branch(self.x["b"], self.o, (False, True, True), crossfit.without_force(self.x["base"]), self.x["value"])
        torch.testing.assert_close(self.mean(same), self.mean(self.o), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(own["both"], self.mean(both).numpy())

    def test_repeats_and_second_recordings(self):
        ops = [e.op for e in self.c.role.source.events(U, iv.Spec()) if e.query and e.raw and e.report]
        op = ops[len(ops) // 2]
        got = iv.deliveries(self.c, U, op)
        self.assertEqual(set(got), set(iv.KINDS) - {"report reworded"})
        move = iv.movement(got, op)
        for k in ("report repeated", "recording repeated"):
            self.assertLess(max(abs(v) for row in move[k].values() for v in row), 1e-2, k)  # of some thousand seconds
        self.assertLess(max(map(abs, move["second recording"]["same pass"])), 1e-2)  # it came after that forecast
        for k, when in (("second recording", "next pass"), ("recording deleted", "same pass"), ("delivery lost", "same pass")):
            self.assertGreater(abs(move[k][when][0]), 1e-2, k)
        i = {k: list(got[k][0]["operation"]).index(op) for k in got}
        slots = {k: got[k][0]["slot_mask"][next(j for j in range(len(got[k][0]["query"])) if got[k][0]["query"][j] and got[k][0]["operation"][j] == op)] for k in i}
        self.assertEqual((bool(slots["delivery lost"][1]), bool(slots["recording deleted"][1])), (True, False))  # the clause outlives only a lost delivery
        s = got["second recording"][0]
        self.assertEqual(int(s["fresh"][:, 0].sum()), int(got["as recorded"][0]["fresh"][:, 0].sum()) + 1)

    def test_speed_from_survival_alone(self):
        s = iv.speeds(self.c, U)
        own = self.o["state"]["speed_mean"][0][self.x["b"]["query"][0]].numpy()
        np.testing.assert_allclose(s["both"][:, 0], own, atol=1e-6)
        self.assertTrue((np.diff(s["survival"][:, 0]) < 1e-9).all())  # having survived longer can only speak for a slower tool
        self.assertGreater(abs(s["force"] - s["survival"]).max(), 1e-6)
        self.assertGreater(abs(s["photo"] - s["force"]).max(), 1e-6)


class Studies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = ready()
        cls.c.role.labels = None  # as for a validation tool: the role holds no outcome of it
        cls.rows, cls.more = studies.study(cls.c, [U], draws=2, passes=(4,))

    def test_files_and_scores(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.npz"
            records.write(path, {}, self.rows)
            _, rows = records.read(path)
        own = rows[U, "own#0"]
        y = {e: 1500.0 - t for e, t in zip(own["events"], own["tau_s"])}
        got = studies.gate_effect(rows, U, y)
        nll, mae = studies.losses(own, y)
        two = [studies.losses(rows[U, f"usefulness shuffled#{i}"], y) for i in range(2)]
        self.assertAlmostEqual(got["usefulness shuffled"]["nll"], np.mean([v[0].mean() for v in two]) - nll.mean(), places=9)
        self.assertAlmostEqual(got["usefulness shuffled"]["mae_s"], np.mean([v[1].mean() for v in two]) - mae.mean(), places=6)
        d = got["force recording lost"]
        self.assertAlmostEqual(d["interaction"], d["both"] - d["neural"] - d["physical"])
        self.assertEqual({k for k in got if k.startswith("usefulness of")} >= {"usefulness of force", "usefulness of photo"}, True)
        table = studies.over_tools([{U: got}, {U: got}])
        self.assertAlmostEqual(table["equal weights"]["nll"]["mean"], got["equal weights"]["nll"])
        self.assertEqual(table["equal weights"]["nll"]["tools"], 1)

    def test_photos_on_request(self):
        c = ready()
        got = studies.photos(c, U, ratios=(5,), prices=(0.02,))
        by = {(s["policy"], s["late"], s["limit"]): s for s in got["simulated"]}
        self.assertEqual(by["none", 0, None]["photos"], [])
        done = by["all", 0, None]
        self.assertEqual(done["photos"], [op for op in got["times"] if done["op"] is None or op <= done["op"]])
        self.assertLessEqual(len(by["width", 0, 5]["photos"]), 5)
        np.testing.assert_allclose(np.sum(got["before"]["chance"], 1), 1)
        # averaging over what a photo may show gives the forecast before it
        np.testing.assert_allclose((np.array(got["before"]["chance"]) * got["before"]["risk_if"]).sum(1), got["before"]["risk"], atol=1e-9)
        # with every photo this is the ordinary replay
        o = iv.run(c, c.role.item(U, whole=True))[1]
        q = c.role.item(U, whole=True).stream["query"]
        risk = 1 - o["life"][0].sf(torch.tensor([300.0], dtype=torch.float64))[:, 0].numpy()[q]
        np.testing.assert_allclose(got["before"]["risk"], risk, atol=1e-9)
        end = {U: list(got["times"].values())[-3] + 1.0}
        t = studies.photo_table({U: json.loads(json.dumps(got))}, end, {U: [1000.0, 1200.0]})
        self.assertEqual(t["bound", None, None, 0, None, 0.0]["cost"], 1)
        self.assertEqual(t["none", 5, 0.05, 0, None, 0.0]["photos"], 0)
        k = studies.photo_check(got, {op: 50.0 + 3 * op for op in got["times"]})
        self.assertEqual(k["n"], len(got["times"]))

    def test_repeats(self):
        r = studies.repeated(self.more)
        self.assertGreater(r["second recording"]["next pass"]["mean_s"]["max"], 1e-2)
        self.assertIn("unchanged", r["report repeated"])

    def test_ranking_by_speed(self):
        rng, readings, numbers = np.random.default_rng(0), {}, {}
        for i in range(8):
            t, b, v = np.arange(1, 25) * 100.0, np.arange(24) % 4 + 1, np.exp(0.3 * (i - 4))
            readings[f"T{i}"] = t, b, 30 + v * t / 100 + 5 * (b == 2)
            speeds = np.stack([np.linspace(0, 0.3 * (i - 4), 24), np.ones(24)], 1)
            numbers[f"T{i}"] = dict(speeds={k: (speeds if k == "force" else rng.normal(size=(24, 2))).tolist() for k in iv.INFORMATION})
        r = studies.speed_ranks([numbers], readings)
        self.assertAlmostEqual(r["force at 50%"]["rank_correlation"], 1)
        self.assertLess(r["force at 50%"]["p_one_sided"], 0.01)
        self.assertAlmostEqual(r["force at 50%"]["later_um_per_100s"]["T4"], 1.0)
        self.assertLess(abs(r["survival at 50%"]["rank_correlation"]), 0.9)

    def test_network_wear_against_readings(self):
        t, b = np.arange(1, 25) * 100.0, np.arange(24) % 4 + 1
        w = 30 + 2 * t / 100 + 5 * (b == 2)
        r = dict(tau_s=t, wear=w, mean_rate=np.full(24, 2.0))
        rows = studies.network_wear(r, (t, b, w))
        self.assertLess(max(abs(x["error"]) for x in rows), 1e-9)
        table = studies.wear_table(dict(T1=rows, T2=[dict(x, error=x["error"] + 3) for x in rows]))
        self.assertAlmostEqual(table["network without readings", False, 0.5, "1-4"]["mean"], 1.5)


if __name__ == "__main__":
    unittest.main()
