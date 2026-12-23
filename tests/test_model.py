"""The assembled model: equality with WP09's own model, and the same answer in every way of feeding the events."""
import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import torch  # noqa: E402
from wp05.fusion import Fusion, losses  # noqa: E402
from wp05.replay import View  # noqa: E402
from wp06.model import Integrated, objective, quantiles  # noqa: E402

from data.batch import pack, pad  # noqa: E402
from models import mdrul  # noqa: E402
from models.fusion import Architecture, Evidence  # noqa: E402
from models.mdrul import MDRUL, QUANTILES, State  # noqa: E402
from tests.fixtures import tools as fx  # noqa: E402

FULL = Architecture(fusion="F1", bypass="relative", interaction="attention", private="split", reliability="source_aware",
                    observation="supervised", width=16, wear="increment", classes=True)
ARMS = {"parent": Architecture(), "bypass": Architecture(bypass="relative"),
        "latest": Architecture(interaction="latest"), "attention": Architecture(fusion="F0", interaction="attention"),
        "repaired": Architecture(interaction="repaired", reliability="source_aware"),
        "trust": Architecture(reliability="source_aware"), "split": Architecture(private="split"),
        "full": FULL, "compact": Architecture(bypass="relative", interaction="attention", private="split",
                                              observation="supervised", readout="compact", wear="level"),
        "single": Architecture(experts="single"), "features": Architecture(experts="features", regimes=2)}
KEYS = ("gamma", "D", "mu", "sd", "mean", "within", "between", "passage_mean")


def setUpModule():
    torch.set_num_threads(1)


def close(test, a, b, where, tol=1e-8):
    test.assertEqual(a.shape, b.shape, where)
    gap = (a.double() - b.double()).abs() / b.double().abs().clamp_min(1)
    test.assertLessEqual(float(gap.max()) if gap.numel() else 0.0, tol, where)


class Parity(unittest.TestCase):
    """With every option off, the new code is WP05 fusion plus WP06 model: same weights, outputs, losses, gradients."""

    def test_default_architecture_equals_the_original_bit_for_bit(self):
        data = fx.tools()
        views, a = list(fx.packets(data).values()), fx.assets(data)
        for arm in ("F0", "F1"):
            torch.manual_seed(3)
            old = Fusion(arm)
            after = torch.rand(3)
            torch.manual_seed(3)
            new = Evidence(Architecture(fusion=arm))
            self.assertTrue(torch.equal(after, torch.rand(3)), "random numbers drawn in a different order")
            self.assertEqual(list(old.state_dict()), list(new.state_dict()))
            scales = {u: fx.batch([v], a) for u, v in fx.packets(data).items()}
            for f in (old, new):
                f.fit_scales(scales, sorted(data))
            b = fx.batch(views, a)
            y = torch.where(b["query"], 1500 - b["times"], torch.nan).float()
            grads = []
            for f in (old, new):
                f.train()
                torch.manual_seed(5)
                losses(f(b, b["c_event"].float()), y, b["query"]).backward()
                grads.append({n: p.grad for n, p in f.named_parameters()})
                f.eval()
            for n, g in grads[0].items():
                self.assertTrue(g is grads[1][n] is None or torch.equal(g, grads[1][n]), n)
            base, _ = fx.model(Architecture(fusion=arm), data)
            for regimes in (1, 3):
                torch.manual_seed(7)
                ref = Integrated(1000.0, a.force, arm=arm, regimes=regimes, source_components=(old, base.map))
                torch.manual_seed(7)
                net = MDRUL(Architecture(fusion=arm, regimes=regimes), new, base.map, 1000.0)
                self.assertEqual(list(ref.state_dict()), [k.replace("evidence.", "fusion.").replace("experts.", "")
                                                          for k in net.state_dict()])
                got = []
                for m in (ref, net):
                    m.train()
                    torch.manual_seed(9)
                    o = m.forward_sequence(b) if m is ref else m(b)
                    gap = torch.tensor([50.0, 60.0, 400.0], dtype=torch.float64)
                    loss = objective(o, y.double(), b["query"], gap, "joint",
                                     ["exact", "exact", "right_censored"])[0]
                    loss.backward()
                    got.append((o, loss, [p.grad for p in m.parameters() if p.grad is not None]))
                for k in ("gamma", "mu", "sd", "mean", "passage_mean", "q"):
                    self.assertTrue(torch.equal(got[0][0][k][b["valid"]], got[1][0][k][b["valid"]]), k)
                self.assertTrue(torch.equal(got[0][1], got[1][1]))
                self.assertEqual(len(got[0][2]), len(got[1][2]))
                self.assertTrue(all(map(torch.equal, got[0][2], got[1][2])))

    def test_added_parts_leave_the_original_initial_weights_alone(self):
        torch.manual_seed(3)
        old = Fusion("F1").state_dict()
        for name, arch in ARMS.items():
            torch.manual_seed(3)
            new = Evidence(Architecture(**{**vars(arch), "fusion": "F1"})).state_dict()
            self.assertTrue(all(torch.equal(v, new[k]) if torch.is_tensor(v) else v == new[k] for k, v in old.items()), name)


class Fed(unittest.TestCase):
    """Shared set-up; holds no test of its own."""

    @classmethod
    def setUpClass(cls):
        cls.data = fx.tools()
        cls.views = {n: fx.packets(cls.data, v) for n, v in dict(
            natural=View("physical"), no_force=View("physical", "permanent", "IT"), delayed=View("feed", delay=1),
            nothing=View("physical", "permanent", ""), block=View("feed", "fixed_block", onset=3, length=3, hidden="FIT")
        ).items()}

    def stream(self, net, a, packets, tool, cuts=()):
        state = State(tool)
        for i, p in enumerate(packets):
            state = net.step(state, p, a, fx.condition())
            if i in cuts:  # save, reload, continue
                state = copy.deepcopy(state)
        return state

    def compare(self, net, a, packets, where):
        with torch.no_grad():
            out = net(_double(fx.batch(list(packets.values()), a)))
        for row, (u, ps) in enumerate(packets.items()):
            end = self.stream(net, a, ps, u, cuts=(2, 7))
            asked = [j for j, p in enumerate(ps) if p.query]
            self.assertEqual(list(end.forecasts), [ps[j].event for j in asked])
            q = quantiles(out["filtered"].log_gamma[row, asked], out["mu"][row, asked], out["sd"][row, asked], QUANTILES)
            for i, j in enumerate(asked):
                one = end.forecasts[ps[j].event]
                for k in KEYS + tuple(k for k in ("wear", "used") if k in out):
                    close(self, one[k], out[k][row, j], f"{where} {u} {j} {k}")
                close(self, one["quantiles"], q[i], f"{where} {u} {j} quantiles")

    def check(self, names):
        for name in names:
            net, a = fx.model(ARMS[name], self.data)
            net.double()
            with mock.patch.object(torch.Tensor, "float", torch.Tensor.double), \
                    mock.patch.object(mdrul, "pack", lambda views, assets: _double(pack(views, assets))):  # all float64
                for view, packets in self.views.items():
                    self.compare(net, a, packets, f"{name} {view}")


class StreamingOriginal(Fed):
    def test_batch_single_events_and_resumed_streams_agree(self):
        self.check(["parent", "bypass", "single", "features"])


class StreamingFusion(Fed):
    def test_batch_single_events_and_resumed_streams_agree(self):
        self.check(["latest", "attention", "repaired", "trust"])


class StreamingFull(Fed):
    def test_batch_single_events_and_resumed_streams_agree(self):
        self.assertEqual(len(ARMS), 11, "add new configurations to one of the streaming classes")
        self.check(["split", "full", "compact"])


class Feeding(Fed):
    def answers(self, net, b, n, valid):
        """Every output, the loss and every gradient, on the real events only."""
        net.zero_grad()
        o = net.predict(net.encode(b, grad=True))
        y = torch.where(b["query"], 1500 - b["times"], torch.nan)
        value = objective(o, y, b["query"], torch.full((3,), 50.0, dtype=torch.float64), "joint")[0]
        value.backward()
        return {**{k: o[k][:, :n][valid].detach() for k in KEYS}, "loss": value.detach(),
                **{f"grad {k}": p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}}

    def test_padded_events_change_no_output_no_loss_and_no_gradient(self):
        """float32: the values in the padding must not matter at all. float64: nor may its length; in float32 another
        length alone rounds differently by about 1e-8 (docs/PROBLEMS.md P10)."""
        for name, arch in ARMS.items():
            net, a = fx.model(arch, self.data)
            b = fx.batch(list(self.views["natural"].values()), a)
            n, valid = b["valid"].shape[1], b["valid"]
            one, two = (self.answers(net, pad(b, 3, v), n, valid) for v in (1e6, -7.5))
            for k in one:
                self.assertTrue(one[k].isfinite().all() and torch.equal(one[k], two[k]), f"{name} {k}")
            net.double()
            with mock.patch.object(torch.Tensor, "float", torch.Tensor.double):
                plain, padded = (self.answers(net, _double(x), n, valid) for x in (b, pad(b, 3, 1e6)))
            self.assertEqual(set(plain), set(padded))
            for k in plain:
                close(self, padded[k], plain[k], f"{name} {k}", 1e-12)

    def test_an_event_with_nothing_new_moves_the_state_only_when_time_passes(self):
        for name in ("parent", "full"):
            net, a = fx.model(ARMS[name], self.data)
            with torch.no_grad():
                b = fx.batch([self.views["nothing"]["A"]], a)
                o = net(b)
            self.assertTrue(all(o[k].isfinite().all() for k in KEYS))
            self.assertEqual(float(o["filtered"].log_b.abs().sum()), 0.0)
            dt = b["times"][0].diff()
            step = o["gamma"][0].diff(dim=0).abs().sum(-1)
            self.assertTrue((step[dt == 0] == 0).all() and (dt == 0).any())
            self.assertTrue((step[dt > 0] > 0).all())
            survival = o["filtered"].log_c[0]
            self.assertTrue((survival[1:][dt > 0] < 0).all() and (survival[1:][dt == 0] == 0).all())

    def test_changing_the_future_changes_no_earlier_answer(self):
        cut = 6
        for name, arch in ARMS.items():
            net, a = fx.model(arch, self.data)
            b = fx.batch(list(self.views["natural"].values()), a)
            other = {k: ({q: v.clone() for q, v in x.items()} if isinstance(x, dict) else x.clone()) for k, x in b.items()}
            for x in (*other["x"].values(), other["physical"], other["quality"], other["joint_relative"]):
                x[:, cut:] = -3 * x[:, cut:] + 1
            for x in other["mask"].values():
                x[:, cut:] = x[:, cut:].flip(1)
            other["times"][:, cut:] += 77
            with torch.no_grad():
                one, two = net(b), net(other)
            for k in KEYS:
                close(self, two[k][:, :cut], one[k][:, :cut], f"{name} {k}")
                self.assertFalse(torch.equal(two[k][:, cut:], one[k][:, cut:]), f"{name} {k}: the change had no effect")

    def test_a_later_photo_of_the_same_pass_leaves_the_issued_forecast(self):
        net, a = fx.model(FULL, self.data)
        packets = self.views["natural"]["A"]
        i = next(i for i, p in enumerate(packets) if not p.query)
        before = self.stream(net, a, packets[:i], "A")
        after = net.step(before, packets[i], a, fx.condition())
        self.assertEqual(packets[i].time, packets[i - 1].time)
        self.assertIs(after.forecasts[packets[i - 1].event], before.forecasts[packets[i - 1].event])
        self.assertFalse(torch.equal(after.posterior, before.posterior))
        with self.assertRaisesRegex(ValueError, "repeats or goes back"):
            net.step(after, packets[i], a, fx.condition())


def _double(b):
    return {k: _double(v) if isinstance(v, dict) else (v.double() if v.dtype == torch.float32 else v) for k, v in b.items()}


if __name__ == "__main__":
    unittest.main()
