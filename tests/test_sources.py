"""Where evidence comes from: duplicates, lost parents, unknown quality, single sources, early references, attention."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from wp05.replay import View, replay  # noqa: E402

from data.batch import pack  # noqa: E402
from models.decomposition import Decomposition, redundancy  # noqa: E402
from evaluation.attention import likeness, watched  # noqa: E402
from models.fusion import Architecture, Evidence, HistoricalAttention, written_from_present  # noqa: E402
from models.memory import Memory, recall  # noqa: E402
from models.reliability import Reliability  # noqa: E402
from objectives.robustness import quality_order  # noqa: E402
from tests.fixtures import tools as fx  # noqa: E402

FULL = Architecture(fusion="F0", bypass="relative", interaction="attention", private="split",
                    reliability="source_aware", observation="supervised")


def setUpModule():
    torch.set_num_threads(1)


class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fx.tools()
        cls.net, cls.assets = fx.model(FULL, cls.data)

    def run_tool(self, u, view=fx.NATURAL, change=None):
        packets = replay(self.data[u][0], view)[0]
        b = fx.batch([packets], self.assets)
        if change:
            change(b)
        with torch.no_grad():
            return packets, b, self.net(b)

    def test_a_copied_recording_and_its_report_count_once(self):
        packets, _, out = self.run_tool("A")
        i = [p.event for p in packets].index("A/p4")
        self.assertEqual(packets[i].readings, {})
        self.assertEqual(float(out["filtered"].log_b[0, i].abs().sum()), 0.0)
        self.assertFalse(bool(out["evidence"]["active"][0, i]))

    def test_losing_the_force_source_removes_everything_derived_from_it(self):
        natural = {p.event: p for p in self.run_tool("B")[0]}
        packets, b, _ = self.run_tool("B", View("physical", "permanent", "IT"))
        self.assertEqual(natural["B/p5"].ancestry["T"], ("B-f5",))  # its photo was already used through the image itself
        self.assertFalse(b["physical"].isfinite().any() or b["joint_relative"].isfinite().any())
        self.assertEqual([p.event for p in packets if "T" in p.readings], [])
        # with the photo never delivered but taken, only the part about the photo survives
        only_text = replay(self.data["B"][0], View("feed", "permanent", "T"))[0]
        self.assertEqual(next(p for p in only_text if p.event == "B/p5").ancestry["T"], ("B-f5", "B-i2"))

    def test_unknown_quality_is_not_poor_quality(self):
        packets, b, out = self.run_tool("C")
        i = [p.event for p in packets].index("C/p5")
        self.assertTrue(b["quality"][0, i, 0].isnan().all())
        self.assertFalse(bool(out["evidence"]["quality_known"][0, i, 0].any()))
        self.assertEqual(float(out["evidence"]["emission_quality"][0, i, 0].abs().sum()), 0.0)

        def worst(b):
            b["quality"][0, i, 0] = 1.0
        bad = self.run_tool("C", change=worst)[2]
        self.assertTrue(bool(bad["evidence"]["quality_known"][0, i, 0].all()))
        self.assertNotEqual(float(bad["mean"][0, i]), float(out["mean"][0, i]))

    def test_a_single_source_has_weight_one_and_its_trust_still_matters(self):
        view = View("physical", "permanent", "F")
        packets, _, good = self.run_tool("A", view)

        def degrade(b):
            b["quality"][0, :, 0] = 5.0
        bad = self.run_tool("A", view, degrade)[2]
        fresh = good["evidence"]["fresh"][0, :, 0]
        for o in (good, bad):
            self.assertTrue(torch.allclose(o["evidence"]["share"][0, fresh, 0], torch.ones(int(fresh.sum()))))
        self.assertTrue((good["evidence"]["trust"][0, fresh, 0] != bad["evidence"]["trust"][0, fresh, 0]).all())
        self.assertTrue((good["within"][0, fresh] != bad["within"][0, fresh]).all())

    def test_operation_four_changes_no_earlier_reference_and_the_reference_then_freezes(self):
        events = copy.deepcopy(self.data["B"][0])
        base = pack([replay(events, fx.NATURAL)[0]], self.assets)
        ops = [p.op for p in replay(events, fx.NATURAL)[0]]

        def shifted(op):
            e = copy.deepcopy(events)
            for x in e:
                if x.op == op and x.raw and x.raw[0].kind == "F":
                    x.raw[0].payload["absolute"] += 9
                    x.raw[0].payload["joint"] += 9
            return pack([replay(e, fx.NATURAL)[0]], self.assets)
        four, five = shifted(4), shifted(5)
        early, late = np.array(ops) <= 3, np.array(ops) >= 6
        for k in ("physical", "joint_relative", "reference"):
            self.assertTrue(torch.equal(torch.nan_to_num(four[k][0, early]), torch.nan_to_num(base[k][0, early])), k)
            self.assertTrue(torch.equal(torch.nan_to_num(five[k][0, late]), torch.nan_to_num(base[k][0, late])), k)
        for k in ("physical", "joint_relative"):
            self.assertFalse(torch.equal(torch.nan_to_num(four[k][0, late]), torch.nan_to_num(base[k][0, late])), k)

    def test_a_missing_axis_removes_every_descriptor_that_uses_it(self):
        b = fx.batch([replay(self.data["B"][0], fx.NATURAL)[0]], self.assets)
        x, on = self.net.evidence.physical.inputs(b, self.net.evidence.adapters.scales["physical"])
        lost = torch.zeros(60, dtype=torch.bool)
        lost[32:48] = True
        lost[[49, 50, 52, 53, 56, 59]] = True  # pairs xz, yz twice; entropy and band share of z
        self.assertTrue(on.any())
        for part in range(3):
            self.assertEqual(float(x[0][:, 60 * part: 60 * part + 60][:, lost].abs().sum()), 0.0)
        self.assertGreater(float(x[0][:, 120:180][:, ~lost].sum()), 0.0)

    def test_interaction_is_eligible_only_with_two_physical_sources(self):
        for u in self.data:
            packets, _, out = self.run_tool(u)
            seen = 0
            for i, p in enumerate(packets):
                expected = bool(p.readings) and (seen > 0 or p.interaction)
                self.assertEqual(bool(out["evidence"]["eligible"][0, i]), expected, p.event)
                seen += len(p.readings)


class Attention(unittest.TestCase):
    def test_unreadable_keys_change_nothing(self):
        torch.manual_seed(0)
        for balance, repaired in ((False, False), (True, False), (False, True)):
            net = HistoricalAttention(balance, repaired=repaired).eval()
            copies = torch.rand(6, 12) > 0.5
            mask = torch.rand(6, 12) > 0.5
            mask[:, 0] = True
            q, key, kind = torch.randn(6, 32), torch.randn(6, 12, 32), torch.randint(0, 3, (6, 12))
            status, age, trust = torch.randint(0, 2, (6, 12)), 100 * torch.rand(6, 12), torch.rand(6, 12)
            a = net.attend(q, key, kind, status, age, trust, mask, copies)
            off = ~mask
            b = net.attend(q, torch.where(off[..., None], 1e8, key), torch.where(off, (kind + 1) % 3, kind) if not balance
                           else kind, status, torch.where(off, 1e8, age), torch.where(off, 1e8, trust), mask, copies ^ off)
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(float(net.last_weight.masked_select(off[:, None, None].expand_as(net.last_weight)).sum()), 0)

    def test_the_first_version_has_one_query_four_times_and_the_repaired_one_has_four(self):
        spread, alike = {}, {}
        for repaired in (False, True):
            torch.manual_seed(0)
            net = HistoricalAttention(repaired=repaired).eval()
            q, key = (torch.nn.functional.layer_norm(torch.randn(*n, 32), (32,)) for n in ((64,), (64, 12)))
            kind, status = torch.arange(3).repeat_interleave(2).repeat(2).expand(64, -1), (torch.arange(12) >= 6).long().expand(64, -1)
            on = torch.ones(64, 12, dtype=torch.bool)
            with torch.no_grad(), watched(net) as seen:
                net.attend(q, key, kind, status, 100.0 * status, 0.5 * on, on, ~on)
            alike[repaired] = likeness(seen["queries"])
            w = net.last_weight.mean(1)  # [event, query, key]
            spread[repaired] = float((w - w.mean(1, keepdim=True)).abs().max())
        self.assertGreater(alike[False], 0.99)
        self.assertLess(alike[True], 0.6)
        self.assertGreater(spread[True], 20 * spread[False])

    def test_a_report_written_from_a_recording_that_is_present_is_marked_and_not_counted(self):
        fresh = torch.tensor([[[True, False, True], [False, False, True], [True, True, True], [True, True, False]]])
        other = torch.zeros(1, 4, 3, 3, dtype=torch.bool)
        other[0, 2, 0, 1] = other[0, 2, 1, 0] = other[0, 2, 2, 1] = other[0, 2, 1, 2] = True
        copies = written_from_present(fresh, other)
        self.assertEqual(copies[0].tolist(), [[False, False, True], [False] * 3, [False, False, True], [False] * 3])
        torch.manual_seed(0)
        net = HistoricalAttention(repaired=True).eval()
        s, tokens, times = torch.randn(1, 4, 32), torch.randn(1, 4, 3, 2, 32), torch.tensor([[0.0, 10, 20, 30]])
        capture, trust = times[..., None].expand(1, 4, 3), 0.5 * fresh
        memory = recall(tokens.mean(-2), capture, trust, fresh, None, copies)[0]
        self.assertEqual(memory.derived[0, 3].tolist(), [[False, False], [False, False], [True, False]])
        seen = []
        hook = net.mix.register_forward_hook(lambda m, x, y: seen.append(x[0][:, -1].expm1()))
        both = torch.tensor([[False, False, True, True]])
        out = net(tokens, fresh, s, trust, memory, both, times, capture, torch.ones(1, 4, dtype=torch.bool), copies)[0]
        hook.remove()
        # event 2: force and photo now, force of event 0 and the report of event 1 before; event 3 likewise, photo added
        self.assertEqual([round(float(v)) for v in seen[0]], [2, 4, 6])
        plain = net(tokens, fresh, s, trust, memory, both, times, capture, torch.ones(1, 4, dtype=torch.bool), copies & False)[0]
        self.assertFalse(torch.equal(out[0, 2], plain[0, 2]))

    def test_memory_holds_only_strictly_earlier_deliveries(self):
        torch.manual_seed(0)
        n = 9
        fresh = torch.rand(2, n, 3) > 0.4
        value, capture, trust = torch.randn(2, n, 3, 32), torch.arange(n).expand(2, n)[..., None].expand(2, n, 3) * 10.0, \
            torch.rand(2, n, 3)
        copies = fresh & (torch.rand(2, n, 3) > 0.5)
        before, after = recall(value, capture, trust, fresh, None, copies)
        for b in range(2):
            for m in range(3):
                for i in range(n + 1):
                    past = [j for j in range(i) if fresh[b, j, m]][::-1][:2]
                    mem, row = (before, i) if i < n else (after, 0)
                    self.assertEqual(int(mem.seen[b, row, m].sum()), len(past))
                    for s, j in enumerate(past):
                        self.assertTrue(torch.equal(mem.value[b, row, m, s], value[b, j, m]))
                        self.assertEqual(float(mem.capture[b, row, m, s]), 10.0 * j)
                        self.assertEqual(bool(mem.derived[b, row, m, s]), bool(copies[b, j, m]))
        first = recall(value[:, :4], capture[:, :4], trust[:, :4], fresh[:, :4], None, copies[:, :4])
        second = recall(value[:, 4:], capture[:, 4:], trust[:, 4:], fresh[:, 4:], first[1], copies[:, 4:])
        for k in vars(Memory(None, None, None, None, None)):
            on = after.seen if k != "value" else after.seen[..., None]
            self.assertTrue(torch.equal(getattr(second[1], k) * on, getattr(after, k) * on), k)

    def test_the_summary_wins_when_no_second_source_exists_and_nothing_seen_is_finite(self):
        torch.manual_seed(0)
        net = HistoricalAttention().eval()
        fresh = torch.tensor([[[False] * 3, [True, False, False], [False] * 3, [True, False, False]]])
        s, tokens = torch.randn(1, 4, 32), torch.randn(1, 4, 3, 2, 32)
        times = torch.tensor([[0.0, 10, 20, 30]])
        capture = times[..., None].expand(1, 4, 3)
        trust = 0.5 * fresh
        memory, _ = recall(tokens.mean(-2), capture, trust, fresh)
        out, both = net(tokens, fresh, s, trust, memory, torch.zeros(1, 4, dtype=torch.bool), times, capture,
                        torch.ones(1, 4, dtype=torch.bool))
        self.assertTrue(out.isfinite().all())
        self.assertEqual(both[0].tolist(), [False, False, False, True])
        self.assertTrue(torch.equal(out[0, 1], net.norm(s[0, 1])))
        self.assertTrue(torch.equal(out[0, 0], net.norm(net.none)))
        beta = net.mix(torch.zeros(1, 68)).sigmoid()
        self.assertAlmostEqual(float(beta), 0.9, delta=0.01)  # attention starts with a 10% share


class HealthClasses(unittest.TestCase):
    def test_every_state_row_sums_to_one_and_only_the_given_posterior_counts(self):
        from models.state_mapping import StateToLabel

        torch.manual_seed(0)
        m = StateToLabel()
        with torch.no_grad():
            m.rest.copy_(torch.randn(3, dtype=torch.float64))
        rows = m.matrix()
        self.assertTrue(torch.allclose(rows.sum(-1), torch.ones(4, dtype=torch.float64), atol=1e-12))
        self.assertTrue((rows[:, 1].diff() > 0).all())  # later stages are never less likely to be used
        g = torch.rand(5, 4, dtype=torch.float64).softmax(-1)
        self.assertTrue(torch.allclose(m(g), torch.stack([sum(g[i, s] * rows[s] for s in range(4)) for i in range(5)]), atol=1e-12))
        self.assertTrue(torch.equal(m(torch.eye(4, dtype=torch.float64)), rows))


class Parts(unittest.TestCase):
    def test_trust_reads_agreement_only_from_other_physical_sources(self):
        torch.manual_seed(0)
        net = Reliability(100.0)
        q, known = torch.zeros(1, 1, 3, 5), torch.ones(1, 1, 3, 5, dtype=torch.bool)
        fresh, age = torch.ones(1, 1, 3, dtype=torch.bool), torch.zeros(1, 1, 3)
        s = torch.randn(1, 1, 3, 32)
        same = torch.zeros(1, 1, 3, 3, dtype=torch.bool)
        other = same.clone()
        other[..., 0, 1] = other[..., 1, 0] = True
        moved = s.clone()
        moved[0, 0, 1] += 5
        a, b = net(q, known, s, fresh, same, age)[0], net(q, known, moved, fresh, same, age)[0]
        self.assertTrue(torch.equal(a, b))
        c, d = net(q, known, s, fresh, other, age)[0], net(q, known, moved, fresh, other, age)[0]
        self.assertNotEqual(float(c[0, 0, 0]), float(d[0, 0, 0]))
        x = s.clone().requires_grad_()
        net(q, known, x, fresh, other, age)[0][0, 0, 0].backward()
        self.assertEqual(float(x.grad[0, 0, 1:].abs().sum()), 0.0)  # other sources are a fixed reference

    def test_the_ranking_penalty_can_teach_distrust_of_a_dead_axis(self):
        """In units of the clean spread a dead axis was 6,667 standard deviations: trust stuck at 0 or 1 without gradient (D-027)."""
        data = fx.tools()
        assets = fx.assets(data)
        clean = {u: fx.batch([p], assets) for u, p in fx.packets(data).items()}
        for b in clean.values():  # as in the real clean recordings: nothing missing, no dead axis
            b["quality"][..., 0, 0] = b["quality"][..., 0, 3] = 0.0
        u = sorted(clean)[0]
        dead = {k: v.clone() if torch.is_tensor(v) else v for k, v in clean[u].items()}
        dead["quality"][..., 0, 0] = dead["quality"][..., 0, 3] = 2 / 3
        gap = {}
        for scale in ("spread", "share"):
            torch.manual_seed(0)
            net = Evidence(Architecture(reliability="source_aware", quality=scale))
            net.fit_scales(clean, sorted(clean))
            net.eval()
            with torch.no_grad():
                far = float(net(dead)["emission_quality"].abs().max())
            self.assertLessEqual(far, 10.0) if scale == "share" else self.assertGreater(far, 1000.0)
            step = torch.optim.Adam(net.trust.parameters(), 1e-2)
            for _ in range(60):
                a, b = net(clean[u]), net(dead)
                keep = a["fresh"] & b["fresh"]
                keep[..., 1:] = False
                step.zero_grad()
                quality_order(a["trust"].detach(), b["trust"], keep).backward()  # the clean version is held, so only distrust helps
                step.step()
            with torch.no_grad():
                gap[scale] = float((net(clean[u])["trust"] - net(dead)["trust"])[keep].mean())
        self.assertGreaterEqual(gap["share"], 0.08)
        self.assertLess(gap["spread"], 0.0)

    def test_weights_sum_to_one_even_when_every_source_is_extremely_old(self):
        net = Reliability(1.0)
        fresh = torch.tensor([[[True, True, False]], [[False, False, False]]])
        age = torch.full((2, 1, 3), 1e7)
        share = net(torch.zeros(2, 1, 3, 5), torch.ones(2, 1, 3, 5, dtype=torch.bool), torch.randn(2, 1, 3, 32), fresh,
                    torch.zeros(2, 1, 3, 3, dtype=torch.bool), age)[1]
        self.assertAlmostEqual(float(share[0].sum()), 1.0, places=6)
        self.assertEqual(float(share[1].abs().sum() + share[..., 2].abs().sum()), 0.0)

    def test_redundancy_is_the_squared_covariance_and_ignores_tools_with_few_readings(self):
        torch.manual_seed(0)
        s, v = torch.randn(2, 6, 3, 32), torch.randn(2, 6, 3, 16)
        fresh = torch.zeros(2, 6, 3, dtype=torch.bool)
        fresh[0, :, 0] = fresh[1, :2, 0] = True
        a, b = s[0, :, 0] - s[0, :, 0].mean(0), v[0, :, 0] - v[0, :, 0].mean(0)
        self.assertAlmostEqual(float(redundancy(s, v, fresh)), float((a.T @ b / 5).square().sum() / 512), places=5)
        self.assertEqual(float(redundancy(s, v, fresh & False)), 0.0)
        self.assertIsNone(Decomposition(False).separate(torch.zeros(1, 1, 3, 64), fresh[:1, :1]))


if __name__ == "__main__":
    unittest.main()
