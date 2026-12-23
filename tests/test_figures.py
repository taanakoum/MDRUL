"""Every report figure is drawn from made-up forecasts; damage reaches the forecast only from the chosen pass on."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from wp05.replay import View  # noqa: E402

from data.events import deliver  # noqa: E402
from evaluation import figures, metrics, stress  # noqa: E402
from tests.test_evaluation import record  # noqa: E402
from tests.test_training import ONE, cohort, quiet, roles  # noqa: E402
from training import refit  # noqa: E402
from training.arms import Arm  # noqa: E402
from training.trainer import Fit  # noqa: E402


class Figures(unittest.TestCase):
    def test_all_ten_are_written(self):
        rng, records, truth, um = np.random.default_rng(0), {}, {}, {}
        c, _, _ = cohort(10)
        tools = sorted(c.events)
        for i, u in enumerate(tools):
            p = record(rng, life=1500.0 + 200 * i)
            p["events"] = [f"{u}/{e}" for e in p["events"]]
            t, end = np.array(p["tau_s"]), 1500.0 + 200 * i
            p["wear"] = [[20 + 90 * x / end] for x in t]
            p["stage"] = np.c_[p["gamma"], np.zeros(len(t))].tolist()
            records[u], truth[u] = p, dict(zip(p["events"], p["y"]))
            um[u] = {e: 20 + 90 * x / end + rng.normal(0, 8) for e, x in zip(p["events"], t)}
        views = ("physical/natural", "physical/subset/F", "feed/natural", "feed/block/5/3/F", "feed/delay/1")
        per_view = {v: {u: metrics.forecast(p, truth[u]) for u, p in records.items()} for v in views}
        rows = [{k: 100.0 * (i + 1) for k in ("mae_s",)} for i in range(3)]
        curves = {n: rows for n in ("force/noise", "force/drift", "image/blur", "image/obstruction")}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(os.environ.get("KEEP_FIGURES", d))
            out = figures.every(folder, records, truth, um, {u: deliver(v, View("physical")) for u, v in c.events.items()},
                                {u: 400.0 for u in tools}, ("model", "elapsed life"), {u: 1.5 for u in tools},
                                {u: 1500.0 + 200 * i for i, u in enumerate(tools)}, {u: 2000.0 for u in tools}, per_view, curves)
            self.assertEqual([p.name[:2] for p in out], [f"{i:02d}" for i in range(1, 11)])
            self.assertTrue(all(p.stat().st_size > 10_000 for p in out))


class Stress(unittest.TestCase):
    def test_damage_starts_at_pass_five_and_leaves_the_inputs_untouched(self):
        from dataclasses import replace

        torch.set_num_threads(1)
        c, lab, _ = cohort(8)
        f = Fit(Arm("x", "A1", ""), c, lab, roles(c), ceilings=ONE, log=quiet)
        f.train()
        fit = refit.restore(refit.checkpoint(f), c)
        u = roles(c)["predict"][0]
        broken = {e.key: replace(e, raw=tuple(replace(r, payload={**r.payload, "x": r.payload["x"] + 5}) for r in e.raw))
                  for e in c.events[u] if any(r.kind == "F" for r in e.raw)}
        before, clean = c.events[u], fit.forecast(u, View("physical"))
        out = stress.forecasts(fit, {("force/noise", "severe"): {u: broken}}, [u])["force/noise/severe"][u]
        self.assertIs(c.events[u], before)
        self.assertEqual(out["mean"][:4], clean["mean"][:4])
        self.assertNotEqual(out["mean"][4:], clean["mean"][4:])
        truth = {u: {e: lab.eligible[e] for e in clean["events"]}}
        rows = stress.curve({u: clean}, {f"force/noise/{lv}": {u: out} for lv in ("moderate", "severe")}, truth, "force")
        self.assertEqual(len(rows["force/noise"]), 3)
        self.assertEqual(fit.forecast(u, View("physical")), clean)


if __name__ == "__main__":
    unittest.main()
