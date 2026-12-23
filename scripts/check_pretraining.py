"""Setup check of the pretraining stages on real data: a few epochs in one role, no forecast, no registered arm.

  python -B scripts/check_pretraining.py [--fold 0] [--epochs 5, default full length] [--stages S1a S1b S2 S3]

Every stage starts from the same untrained model. Printed: its monitor score per epoch, its loss next to the trivial answer,
and small probes of the features before and after. Reads wear of the fit and monitor tools only.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import torch  # noqa: E402

from data import cohort as cohorts  # noqa: E402
from data import features  # noqa: E402
from scripts.run_local import lowest_priority  # noqa: E402
from training import pretrain, refit  # noqa: E402
from training.arms import load  # noqa: E402
from training.trainer import Fit  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--epochs", type=int, default=0, help="0: the full ceiling of each stage")
    a.add_argument("--stages", nargs="+", default=["S1a", "S1b", "S2", "S3"], choices=list(pretrain.CEILING))
    x = a.parse_args()
    torch.set_num_threads(2)
    lowest_priority()
    s, arm = refit.settings(), load()["m6_split"]
    c = features.cohort(x.fold, text=arm.text)
    r = refit.roles(s["dataset"], c.fold, x.fold, "inner0")
    lab, mild = cohorts.labels(s["dataset"], s["cohort"], [*r["fit"], *r["monitor"]], c.events), features.mild(c)
    out = {}
    for stage in x.stages:
        start = time.monotonic()
        with mock.patch.dict(pretrain.CEILING, {stage: x.epochs or pretrain.CEILING[stage]}):
            fit = Fit(arm, c, lab, r, init=pretrain.Pretrain((stage,), mild), log=lambda m: None)
            fit.prepare()
        v = fit.history["pretraining"]
        out[stage] = dict(monitor=v[stage]["monitor"], checks=v[stage]["checks"], before=v["before"], after=v[stage]["after"],
                          warnings=fit.warnings, wall_s=round(time.monotonic() - start))
        print(stage, json.dumps(out[stage]), flush=True)
    path = ROOT / "docs/audit/pretraining-check-{}-{}.json".format("-".join(x.stages), f"{x.epochs}-epochs" if x.epochs else "full")
    path.write_text(json.dumps(dict(fold=x.fold, role="inner0", epochs=x.epochs, fit=r["fit"], monitor=r["monitor"], commit=refit.git_commit(),
                                    stages=out), indent=1) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
