"""Training on some datasets and forecasting another one, on three made-up datasets that use the same names for their tools and events."""
import math
import unittest
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from data.endpoints import WEAR_UM
from experiments import registry
from objectives.survival import CENSORED, INTERVAL
from tests.test_v3_deployment import shaken
from tests.test_v3_tasks import ONE, How
from v3.evaluation import compare, limits, records, transfer
from v3.training import arms, cohorts, domains
from v3.training.course import Course, apart
from v21.data import synthetic
from v21.data.events import NATURAL, Spec
from v21.training.replays import Made

SIZES = dict(nonastreda=6, matwi=9, qit=4)


@lru_cache
def shops():
    return {n: synthetic.workshop(k, seed=20 + i, rate=5.5, extra=2) for i, (n, k) in enumerate(SIZES.items())}


def dataset(name, number, report="clauses", looks=None):
    w = shops()[name]

    def wear(tools):
        if looks is not None:
            looks.extend((name, u) for u in tools)
        return {u: w.wear[u] for u in tools}
    made = Made(w)
    made.name = f"made-{name}"
    return domains.Domain(name, number, made, wear, w.events)


def material(holdout, role="inner0", weighting="tool", looks=None, **more):
    with mock.patch.object(domains, "dataset", lambda n, i, report: dataset(n, i, report, looks)):
        return domains.material(holdout, role, weighting, seed=0, pool=2, **more)


def course(holdout="to_qit", weighting="domain", **given):
    role, monitor, new = material(holdout, weighting=weighting)
    s, h, _ = arms.build(dict(set=given))
    return Course(role, monitor, s, How(**{**h.__dict__, "encoder": "E0", "ceilings": ONE, "paths": 8}), 0, log=lambda *_: None), new


class Names(unittest.TestCase):
    def test_equal_names_stay_apart(self):
        role, _, new = material("to_qit")
        u = role.source
        self.assertEqual(len(u.series), sum(SIZES.values()))
        ids = [i for s in u.series.values() for i in s.ids]
        self.assertEqual(len(ids), len(set(ids)))
        for n in ("nonastreda:T101", "matwi:T101", "qit:T101"):
            events = {e.key for e in u.events(n, Spec(NATURAL))}
            self.assertTrue(set(u.series[n].ids) <= events)
            self.assertEqual(sum(events & set(u.series[m].ids) != set() for m in u.series), 1)
        self.assertIn("T101R1B1/end", u.series["nonastreda:T101"].ids)
        self.assertIn("T2101R1B1/end", u.series["qit:T101"].ids)
        self.assertEqual(new, tuple(f"qit:T{101 + k}" for k in range(4)))

    def test_a_replay_is_that_of_its_dataset(self):
        role, _, _ = material("to_qit")
        for n in ("matwi:T103", "qit:T102"):
            name, tool = n.split(":")
            from tests.test_v21_training import labels_of
            from v21.training.replays import Replays
            w = shops()[name]
            others = [f"T{101 + k}" for k in range(4) if f"T{101 + k}" != tool]
            alone = Replays(Made(w), others, labels_of(w, others), pool=2).item(tool, whole=True)
            here = role.item(n, whole=True)
            for k in ("time", "query", "fresh", "force_x", "image_x", "slots", "block_of"):
                a, b = here.stream[k], alone.stream[k]
                same = all((x is None) == (y is None) and (x is None or np.array_equal(x, y, equal_nan=True)) for x, y in zip(a, b)) if isinstance(a, list) else np.array_equal(a, b)
                self.assertTrue(same, (n, k))

    def test_two_domains_of_one_number_are_refused(self):
        self.assertRaises(ValueError, domains.Union, [dataset("matwi", 0), dataset("qit", 0)])


class Roles(unittest.TestCase):
    def test_nothing_is_read_about_the_held_out_dataset(self):
        for holdout, (sources, held) in domains.HOLDOUTS.items():
            for r in ("inner0", "inner3", "refit"):
                looks = []
                role, monitor, new = material(holdout, r, looks=looks)
                self.assertEqual({n for n, _ in looks}, set(sources))
                self.assertEqual({u.split(":")[0] for u in (*role.fit, *monitor)}, set(sources))
                self.assertEqual({u.split(":")[0] for u in new}, {held})
                self.assertFalse(set(role.fit) & set(monitor))
                self.assertEqual(set(role.labels.tails), {*role.fit, *monitor})
                self.assertIsNone(role.item(new[0]).target)
                self.assertEqual(bool(monitor), r != "refit")

    def test_every_tool_chooses_epochs_at_most_once_per_dataset(self):
        watch = [u for k in range(4) for u in material("to_qit", f"inner{k}")[1]]
        self.assertEqual(max(Counter(watch).values()), 1)

    def test_the_endpoint_is_the_first_reading_over_the_limit(self):
        role = material("to_qit", "refit")[0]
        kinds = set()
        for u in role.fit:
            kind, _, lower, upper = role.labels.tails[u]
            rows = [(t, role.labels.wear[e]) for e, t in zip(role.source.series[u].ids, role.source.series[u].tau)]
            over = [t for t, v in rows if v >= WEAR_UM]
            kinds.add(kind)
            if kind == INTERVAL:
                self.assertEqual(upper, over[0])
                self.assertEqual(lower, max(t for t, _ in rows if t < upper))
            else:
                self.assertEqual((kind, over), (CENSORED, []))
        self.assertIn(INTERVAL, kinds)

    def test_a_tool_that_starts_over_the_limit_is_left_out(self):
        w = shops()["matwi"]
        worn = {**w.wear["T102"], "T102R1B1/end": 150.0}
        with mock.patch.dict(w.wear, T102=worn):
            role, monitor, _ = material("to_nonastreda", "refit")
        self.assertNotIn("matwi:T102", role.fit)
        self.assertEqual(len(role.fit), SIZES["matwi"] - 1)
        self.assertFalse(set(role.labels.wear) & {dataset("matwi", 0).event(e) for e in worn})

    def test_a_teacher_is_a_mixed_role_too(self):
        role = material("to_qit", weighting="domain")[0]
        less = apart(role, role.fit[1:])
        self.assertIsInstance(less, domains.Mixed)
        self.assertEqual(less.source.weighting, "domain")
        self.assertNotIn(role.fit[0], less.labels.tails)

    def test_other_endpoints_are_refused(self):
        self.assertRaises(ValueError, material, "to_qit", version="released")


class Weighting(unittest.TestCase):
    def drawn(self, weighting, holdout="to_qit"):
        role = material(holdout, "refit", weighting)[0]
        rng = np.random.default_rng(3)
        return role, [role.deal(rng) for _ in range(60)]

    def test_first_the_dataset_then_the_tool(self):
        role, epochs = self.drawn("domain")
        flat = [u for e in epochs for u in e]
        of = Counter(u.split(":")[0] for u in flat)
        self.assertEqual(of["nonastreda"], of["matwi"])
        for name in of:                                                            # inside a dataset every tool the same, but for chance
            each = Counter(u for u in flat if u.startswith(name))
            self.assertLess(max(each.values()) / min(each.values()), 1.35)
        self.assertEqual(len(role.fit), 15)
        self.assertTrue(all(len(e) == 16 for e in epochs))                         # no pair stays half
        self.assertTrue(all(e[i].split(":")[0] != e[i + 1].split(":")[0] for e in epochs for i in range(0, len(e) - 1, 2)))

    def test_every_tool_the_same(self):
        role, epochs = self.drawn("tool")
        self.assertTrue(all(sorted(e) == sorted(role.fit) for e in epochs))

    def test_with_one_source_both_are_the_same(self):
        a, b = (self.drawn(w, "to_matwi")[1] for w in ("domain", "tool"))
        self.assertEqual(a, b)

    def test_pretraining_takes_as_many_tools_of_every_dataset(self):
        for weighting in domains.WEIGHTINGS:
            role = material("to_qit", "refit", weighting)[0]
            plan = torch.from_numpy(np.where(np.random.default_rng(0).random((12, len(role.fit), 1)) < 0.8, 1, -1).repeat(8, 2))
            got, name = role.thin(plan, np.random.default_rng(1)), [u.split(":")[0] for u in role.fit]
            if weighting == "tool":
                self.assertTrue(torch.equal(got, plan))
                continue
            for row, old in zip(got, plan):
                on = Counter(name[i] for i in range(len(name)) if row[i, 0] >= 0)
                self.assertEqual(on["nonastreda"], on["matwi"])
                self.assertEqual(on["nonastreda"], min(Counter(name[i] for i in range(len(name)) if old[i, 0] >= 0).values()))

    def test_the_weighting_is_part_of_the_name(self):
        from v3.training import keys
        a, b = (keys.names(course(weighting=w)[0]) for w in domains.WEIGHTINGS)
        self.assertFalse(set(a.values()) & set(b.values()))


class Training(unittest.TestCase):
    def test_a_course_on_two_datasets_forecasts_the_third(self):
        c, new = course()
        c.run(until="P4")
        self.assertEqual({u.split(":")[0] for u in c.role.fit}, {"nonastreda", "matwi"})
        rows = records.forecasts(c, new, {"natural": Spec(NATURAL)})
        self.assertEqual({u for u, _ in rows}, set(new))
        self.assertTrue(all(np.isfinite(r["wear"]).all() and np.isfinite(r["z"]).all() for r in rows.values()))       # life comes with the filter of P5b.0


class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c, cls.new = course()
        c = shaken(c)
        cls.role, cls.rows = c.role, records.forecasts(c, cls.new, {"natural": Spec(NATURAL)})
        y = c.role.source.labels(cls.new)
        cls.y, cls.wear = limits.Limits(y.eligible, y.tails), y.wear
        cls.known = transfer.controls(c.role)

    def test_controls_know_the_source_tools_only(self):
        per = [np.mean([self.role.labels.wear[e] for e in self.role.source.series[u].ids]) for u in self.role.fit]
        self.assertAlmostEqual(self.known["mean"], float(np.mean(per)))
        t = np.array([1.0, 2.0, 4.0, 8.0])
        series = {u: SimpleNamespace(ids=[f"{u}{i}" for i in range(4)], tau=t) for u in "ab"}
        wear = {f"{u}{i}": 3.0 * v**0.5 for u in "ab" for i, v in enumerate(t)}
        np.testing.assert_allclose(transfer.by_clock(series, wear, "ab")([16.0, 100.0]), [12.0, 30.0])

    def test_wear_by_hand(self):
        rec = dict(events=["a", "b", "c", "d"], tau_s=np.array([1.0, 2.0, 3.0, 4.0]), wear=np.array([10.0, 30.0, 20.0, 99.0]))
        got = transfer.wear_of(rec, dict(a=12.0, b=20.0, c=40.0), dict(mean=24.0, clock=lambda t: 10 * np.asarray(t)))
        self.assertAlmostEqual(got["model_mae_um"], 32 / 3)
        self.assertAlmostEqual(got["model_bias_um"], -4.0)
        self.assertAlmostEqual(got["mean_mae_um"], 32 / 3)
        self.assertAlmostEqual(got["clock_mae_um"], 4.0)
        self.assertAlmostEqual(got["model_rank"], 0.5)
        self.assertEqual((got["n"], got["clock_rank"]), (3, 1.0))
        self.assertIsNone(transfer.wear_of(rec, {}, self.known))

    def test_states_keep_their_meaning(self):
        rec = dict(events=list("abcd"), gamma=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1.0, 0]]))
        got = transfer.states_of(rec, dict(a=10.0, b=20.0, c=30.0, d=40.0))
        self.assertEqual((got["wear_um"], got["rises"]), ([10.0, 25.0, 40.0, None], True))
        back = transfer.states_of(rec, dict(a=40.0, b=30.0, c=20.0, d=10.0))         # upside down stays upside down
        self.assertFalse(back["rises"])
        self.assertAlmostEqual(back["rank"], -got["rank"])

    def test_probes_never_learn_from_the_tool_they_are_judged_on(self):
        got = transfer.probes(self.rows, self.wear, budgets=(5, 10))
        self.assertEqual(set(got["5"]), set(self.new))
        u = self.new[0]
        with mock.patch.object(transfer, "ridge", side_effect=lambda x, y, new: np.full(len(new), y.mean())) as spy:
            transfer.probes(self.rows, self.wear, budgets=(5,))
        mine = {round(self.wear[str(e)], 9) for e in self.rows[u, "natural"]["events"]}
        first = [c.args[1] for c in spy.call_args_list[: 4 * transfer.DRAWS]]        # the first tool in order
        self.assertTrue(all(len(y) == 5 and not {round(v, 9) for v in y} & mine for y in first))

    def test_a_probe_finds_what_a_feature_knows(self):
        rng = np.random.default_rng(0)
        rows, wear = {}, {}
        for u in "abc":
            y = np.linspace(20, 120, 12)
            wear.update({f"{u}{i}": v for i, v in enumerate(y)})
            rows[u, "natural"] = dict(events=[f"{u}{i}" for i in range(12)], tau_s=rng.uniform(1, 9, 12), x=np.c_[y / 50, rng.normal(size=12)], z=rng.normal(size=(12, 3)), wear=0 * y)
        got = transfer.probes(rows, wear, budgets=(10,))["10"]
        for u in "abc":
            self.assertLess(got[u]["direct"], 0.3 * got[u]["mean"])

    def test_the_whole_study(self):
        s = transfer.study(self.rows, self.y, self.wear, self.known)
        self.assertEqual(set(s["wear"]), set(self.new))
        self.assertTrue(set(s["life"]) <= set(self.new))
        for r in s["life"].values():
            self.assertTrue({"mix", "N", "P", "A"} <= set(r) and all(math.isfinite(v["nll"]) for v in r.values()))
        got = transfer.summary([s, s])
        self.assertAlmostEqual(got["wear"]["model_mae_um"]["mean"], float(np.mean([r["model_mae_um"] for r in s["wear"].values()])))
        self.assertEqual(got["wear"]["against"]["mean"]["tools"], len(self.new))
        text = "\n".join(transfer.lines(dict(arm="to_qit", held_out="to_qit", seeds=[0], summary=got)))
        self.assertIn("probe with 5 readings", text)

    def test_one_line_in_the_ledger_after_the_forecasts_are_there(self):
        order = []
        y = (self.y, self.wear, {}, {})
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, mock.patch.object(compare, "load", lambda *a: order.append("load") or {0: [self.rows] * 4}), \
                mock.patch.object(compare, "truth", lambda what, cohort: order.append(cohort) or y), \
                mock.patch.object(transfer.tasks, "material", lambda *a: (self.role, (), ())):
            out = transfer.run("to_matwi", (0,), Path(d))
            self.assertTrue((Path(d) / "scores/transfer-to_matwi-s0.json").exists())
        self.assertEqual(order, ["load", ("to_matwi", "wear110")])
        self.assertEqual(len(out["runs"]), 4)
        self.assertRaises(ValueError, transfer.run, "full")


class Registered(unittest.TestCase):
    def test_every_holdout_has_its_arms(self):
        rows = arms.load()
        mine = {n: cohorts.of(n) for n in rows if cohorts.of(n)[0] in cohorts.HOLDOUTS}
        self.assertEqual({d for d, _ in mine.values()}, set(domains.HOLDOUTS))
        self.assertEqual(set(cohorts.HOLDOUTS), set(domains.HOLDOUTS))
        self.assertEqual({v for _, v in mine.values()}, {"wear110"})
        for n in mine:
            self.assertEqual(arms.configure(n)[1].encoder, "E0", n)                # features fixed per record
            waits = registry.waits(n)
            self.assertEqual(waits, ["qit"] if "qit" in n or "of3" in n else [])
            self.assertEqual("waits for" in registry.eligibility(n), bool(waits))
        both = {n for n in mine if "weighting" in (rows[n]["role"])}
        self.assertEqual({(cohorts.of(n)[0], rows[n]["role"]["weighting"]) for n in both},
                         {(h, w) for h, (s, _) in domains.HOLDOUTS.items() if len(s) > 1 for w in domains.WEIGHTINGS})

    def test_an_arm_without_its_data_is_not_queued(self):
        self.assertRaises(SystemExit, registry.chosen, 1, None, False, "to_qit")
        self.assertRaises(SystemExit, registry.chosen, None, ["to_matwi_of3"])
        self.assertEqual(registry.chosen(1, None, False, "to_matwi"), ["to_matwi", "to_matwi_n0000"])
        self.assertRaises(FileNotFoundError, domains.dataset, "qit", 2)


if __name__ == "__main__":
    unittest.main()
