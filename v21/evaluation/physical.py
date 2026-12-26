"""Registered experiment V21-B0: which way of turning the ridge point into a distribution is the fair baseline?
(handbook 8.5, 8.6, 12.1). No network is involved; the same cross-fitted ridge is used throughout."""
import argparse
import json
import math

import numpy as np
import torch

from v21.evaluation import records, scores
from v21.models.lifetime import Lifetime
from v21.training import crossfit, roles

ARMS = {"ridge/none": ("ridge", "none"), "ridge/median": ("ridge", "median"), "ridge/mean": ("ridge", "mean"), "ridge/seconds": ("ridge", "seconds"),
        "age/median": ("age", "median"), "age/seconds": ("age", "seconds"), "age/lifetime": ("age", "median")}


def one(x):
    return torch.from_numpy(np.asarray(x, float))[:, None]


def life(base):
    return Lifetime(torch.zeros(len(base["log_a"]), 1, dtype=torch.float64), one(base["log_a"] + base["m"] - math.log(100)), one(np.clip(base["s"], 0.02, 4)))


def forecasts(fold, k, out, count=4, suite="monitor"):
    """Writes the forecasts of all arms for the validation tools of one role."""
    role, monitor, validation = roles.inner(fold, k, count, report="none", pool=1)  # the ridge reads no report
    views = records.views(suite)
    streams_ = {(u, v): role.item(u, s, whole=True).stream for u in validation for v, s in views.items()}
    for name, (kind, noise) in ARMS.items():
        path = out / name.replace("/", "-") / f"outer{fold}-inner{k}.npz"
        if path.exists():
            continue
        a = crossfit.Anchors(role.source.series, role.labels, role.fit, kind, noise)
        traces = {key: a.trace(key[0], s) for key, s in streams_.items()}
        rows = {key: records.age_only(s, traces[key]) if name == "age/lifetime" else records.record(s, life(traces[key])) for key, s in streams_.items()}
        records.write(path, dict(experiment="V21-B0", arm=name, fold=fold, role=f"inner{k}", fit=role.fit, monitor=monitor, validation=validation,
                                 residuals=a.residuals(role.fit)), rows)


def load(folder, name, folds):
    out = {}
    for f in folds:
        files = sorted((folder / name.replace("/", "-")).glob(f"outer{f}-inner*.npz"))
        if files:
            out[f] = [records.read(p)[1] for p in files]
    return out


def main():
    from data.features import settings
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("forecast", "score"))
    p.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    a = p.parse_args()
    out = Path(settings()["cache_root"]) / "runs-v21" / "B0"
    if a.what == "forecast":
        for f in a.folds:
            for k in range(4):
                forecasts(f, k, out)
            print("fold", f, "written", flush=True)
        return
    y = roles.outcomes([u for f in range(10) for u in roles.test_tools(f)]).eligible
    result = {}
    for name in ARMS:
        got = scores.arm(load(out, name, a.folds), y)
        result[name] = dict(raw=scores.summary(got["raw"]), filtered=scores.summary(got["filtered"]), views={v: scores.summary(r) for v, r in got["views"].items()}, per_tool=got["raw"],
                            per_tool_filtered=got["filtered"])
        r, s = result[name]["raw"], result[name]["filtered"]
        worst = np.mean([v["nll"] for v in result[name]["views"].values()])
        print(f"{name:15s} nll {r['nll']:.3f} (altered {worst:.3f}) mae mean {r['mae_s']:.0f} median {r['median_mae_s']:.0f} filtered {s['mae_s']:.0f} crps {r['crps_s']:.0f} "
              f"is90 {r['interval_score_s']:.0f} cover {r['coverage90']:.2f} width {r['width90_s']:.0f} late+ {r['near_over_s']:.0f} worst {r['worst']} {r['worst_value']:.0f}", flush=True)
    (out / "scores.json").write_text(json.dumps(result, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
