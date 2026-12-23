"""The trainer on small synthetic tools: equality with WP09, separation of labels, and every optional arm runs."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/hmm_model"), str(ROOT / "vendor/hmm_model/tests/unit")]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import synthetic_wp09 as synthetic  # noqa: E402
import torch  # noqa: E402
from wp09 import train as wp09  # noqa: E402

from data.cohort import Cohort, Labels  # noqa: E402
from models.fusion import Architecture  # noqa: E402
from objectives.survival import CENSORED, EXACT, INTERVAL  # noqa: E402
from training.arms import Arm  # noqa: E402
from training.trainer import Fit  # noqa: E402

TINY = dict(synthetic.TINY, tune=1)
ONE = dict(fusion=1, hmm=1, expert=1, joint=1, tune=1)


def setUpModule():
    torch.set_num_threads(1)


def cohort(n_pass=10):
    fold, series, tails, rul, events = synthetic.cohort(matwi_like=False, n_pass=n_pass)
    wear = {e: 20.0 + 8 * int(e.split("/p")[1]) for e in rul}
    lab = Labels({u: (EXACT, t["endpoint_s"], t["endpoint_s"], t["endpoint_s"]) for u, t in tails.items()}, rul, wear,
                 {e: int(w > 60) for e, w in wear.items()})
    return Cohort("nonastreda", fold, series, events), lab, tails


def roles(c, role="inner0"):
    return wp09.roles_split(c.dataset, 0, c.fold, role)


def quiet(message):
    pass


class Parity(unittest.TestCase):
    arms = (("A1", Architecture()), ("A0", Architecture(fusion="F0")))

    def test_an_arm_without_changes_gives_the_original_weights_and_forecasts(self):
        c, lab, tails = cohort()
        for name, arch in self.arms:
            old = wp09.fit_and_forecast("nonastreda", 0, name, 0, "inner0", c.fold, c.series,
                                        {u: tails[u] for u in c.fold["train"]},
                                        {e: y for e, y in lab.eligible.items() if e.split("/")[0] in c.fold["train"]},
                                        c.events, ceilings=synthetic.TINY)[0]
            fit = Fit(Arm(name, None, "", arch), c, lab, roles(c), ceilings=synthetic.TINY, log=quiet)
            fit.train()
            self.assertEqual(fit.weights_sha256(), old["weights_sha256"], name)
            for stage, h in old["history"].items():
                self.assertEqual(fit.history[stage]["curve"], h["curve"], stage)
                self.assertEqual(fit.history[stage]["monitor"], h["monitor"], stage)
                self.assertEqual(fit.history[stage]["best_epoch"], h["best_epoch"], stage)
            new = fit.predict(large=False)
            for u, views in old["predictions"].items():
                for view, p in views.items():
                    for k in ("events", "tau_s", "mean", "passage", "lo", "median", "hi", "realized"):
                        self.assertEqual(new[u][view][k], p[k], f"{u} {view} {k}")


class ParityOther(Parity):
    """WP09's remaining controls: relative embeddings and three operating regimes."""
    arms = (("A1r", Architecture(reference=True)), ("A2", Architecture(regimes=3)))

    def test_hidden_settings_match_the_original_rule(self):
        c, lab, _ = cohort()
        fit = Fit(Arm("A1c", "A1", "", condition_dropout=0.3), c, lab, roles(c), log=quiet)
        hidden = [fit.contexts(["S00"], e)[0] is wp09.UNKNOWN_CONTEXT for e in range(200)]
        self.assertEqual(hidden, [wp09.condition_hidden(0, e, "S00", 0.3) for e in range(200)])
        self.assertAlmostEqual(sum(hidden) / 200, 0.3, delta=0.1)
        self.assertIsNot(fit.contexts(["S00"])[0], wp09.UNKNOWN_CONTEXT)


class Separation(unittest.TestCase):
    def test_labels_of_other_tools_never_reach_the_fit(self):
        c, lab, _ = cohort()
        r = roles(c)
        hidden = set(c.events) - set(r["fit"]) - set(r["monitor"])
        self.assertTrue(set(r["predict"]) <= hidden and set(c.fold["test"]) <= hidden)
        noise = np.random.default_rng(0)
        other = lambda e: e.split("/")[0] in hidden  # noqa: E731
        wrong = Labels({u: (EXACT, 1.0, 1.0, 1.0) if u in hidden else t for u, t in lab.tails.items()},
                       {e: float(noise.uniform(1, 9)) if other(e) else y for e, y in lab.eligible.items()},
                       {e: 999.0 if other(e) else w for e, w in lab.wear.items()}, lab.classes)
        arm = Arm("x", "A1", "", Architecture(wear="increment", bypass="relative"), dict(wear=0.5))
        out = []
        for labels in (lab, wrong):
            f = Fit(arm, c, labels, r, ceilings=ONE, log=quiet)
            f.train()
            self.assertFalse(hidden & set(f.labels.tails))
            out.append((f.weights_sha256(), {s: h["best_epoch"] for s, h in f.history.items()}, f.predict(False)))
        self.assertEqual(out[0], out[1])

    def test_overlapping_roles_are_refused(self):
        c, lab, _ = cohort()
        r = roles(c)
        with self.assertRaisesRegex(ValueError, "overlap"):
            Fit(Arm("x", None, ""), c, lab, {**r, "predict": r["fit"][:1]})


class Gradients(unittest.TestCase):
    def test_the_density_term_cannot_move_the_encoder_but_the_forecast_can(self):
        from objectives.survival import sequence_loss
        from training import stages

        c, lab, _ = cohort()
        arm = Arm("x", "A1", "", Architecture(private="split", observation="supervised", bypass="relative", wear="level",
                                              interaction="attention"), dict(wear=0.5), stages=("fusion", "hmm", "expert", "tune"))
        f = Fit(arm, c, lab, roles(c), ceilings=ONE, log=quiet)
        f.train()
        stages.modules(f, "tune")
        _, x = next(iter(f.training_batches(0)))
        f.model.train(True, evidence=True)
        e = f.model.encode(x.batch, grad=True)
        still = f.model.predict(e, detached=True)
        f.model.zero_grad(set_to_none=True)
        sequence_loss(still["filtered"], still["q"], still["regularizer"], x.tail)[0].backward(retain_graph=True)
        self.assertEqual([n for n, p in f.evidence.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0], [])
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in f.model.hmm.named_parameters()
                            if "embed" not in n))
        f.model.zero_grad(set_to_none=True)
        stages._expert(f.model.predict(e), x).backward()
        for part in ("bottleneck_block", "adapters", "physical", "parts"):
            total = sum(float(p.grad.abs().sum()) for p in getattr(f.evidence, part).parameters() if p.grad is not None)
            self.assertGreater(total, 0, part)
        self.assertTrue(all(not p.requires_grad for p in f.conditions.parameters()))


class ArmsA(unittest.TestCase):
    """Each optional part trains, forecasts and reports for one tiny schedule."""

    def check(self, arm, labels=None, c=None):
        base, lab, _ = cohort(8)
        c = c or base
        f = Fit(arm, c, labels or lab, roles(c), ceilings=ONE, log=quiet)
        f.train()
        out = f.predict(False)
        d = f.diagnostics()
        self.assertEqual(set(out), set(roles(c)["predict"]))
        self.assertTrue(np.isfinite(d["observation_effective_rank"]))
        return f, out, d

    def test_wear_classes_attention_and_supervised_observation(self):
        arch = Architecture(bypass="relative", interaction="attention", private="split", reliability="source_aware",
                            observation="supervised", wear="increment", classes=True, readout="compact")
        f, out, d = self.check(Arm("full", "A1", "", arch, dict(wear=.5, classes=.1, redundancy=.05), ("fusion", "hmm",
                                                                                                      "expert", "tune")))
        p = next(iter(out.values()))["physical/natural"]
        self.assertEqual((len(p["wear"][0]), len(p["used"][0])), (2, 2))
        self.assertGreater(sum(p["interacts"]), 0)
        self.assertTrue(all(abs(sum(u) - 1) < 1e-9 for u in p["used"]))
        self.assertLess(d["parameters"]["all"], 450_000)

    def test_baseline_location_and_single_head(self):
        for arch in (Architecture(location="baseline"), Architecture(experts="single"), Architecture(experts="features")):
            self.check(Arm("x", "A1", "", arch))


class ArmsB(ArmsA):
    test_wear_classes_attention_and_supervised_observation = None
    test_baseline_location_and_single_head = None

    def test_each_trajectory_and_risk_term(self):
        for name in ("clock", "rising", "optimism", "risk"):
            f, _, _ = self.check(Arm(name, "A1", "", Architecture(), {name: 0.02}))
            base, _, _ = self.check(Arm("base", "A1", "", Architecture()))
            self.assertNotEqual(f.weights_sha256(), base.weights_sha256(), name)

    def test_mixed_exact_interval_and_censored_tools(self):
        c, lab, _ = cohort(8)
        kinds = [EXACT, INTERVAL, CENSORED]
        tails = {}
        for i, (u, (_, t, _, _)) in enumerate(lab.tails.items()):
            k = kinds[i % 3]
            tails[u] = {EXACT: (EXACT, t, t, t), INTERVAL: (INTERVAL, float("nan"), 0.8 * t, 1.1 * t),
                        CENSORED: (CENSORED, float("nan"), 0.7 * t, float("inf"))}[k]
        f, _, _ = self.check(Arm("mixed", "A1", "", Architecture(wear="level"), dict(wear=.5)),
                             Labels(tails, lab.eligible, lab.wear))
        self.assertTrue(all(np.isfinite(h["curve"]).all() for h in f.history.values()))


if __name__ == "__main__":
    unittest.main()
