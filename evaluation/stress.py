"""Forecasts of a trained role when recordings or photos are damaged from the fifth pass on (guide 6.4, 12.2).

  python -B -m evaluation.stress ARM FOLD ROLE [--seed 0] [--rotations 4]

Works from the saved checkpoint, so nothing is trained again. Two kinds of damage never appear in training.
Inner roles keep the true values already stored with their forecasts; a refit result still holds no test label.
"""
import argparse
import json

import torch
from wp05.replay import View

from data import features
from data.corruption import LEVELS
from evaluation import metrics
from training import refit, robust

FIRST = 5  # the early reference stays clean, so the effect is that of the damage itself


def forecasts(fit, damaged, tools):
    """{family/level: {tool: forecast record}}"""
    out = {}
    for (family, level), bank in sorted(damaged.items()):
        out[f"{family}/{level}"] = {}
        for u in tools:
            events = robust.damage(fit.cohort.events[u], bank[u], FIRST, 10**6)
            keep = fit.cohort.events[u]
            fit.cohort.events[u] = events
            try:
                out[f"{family}/{level}"][u] = fit.forecast(u, View("physical"))
            finally:
                fit.cohort.events[u] = keep
    return out


def run(name, k, role, seed=0, rotations=4):
    path = refit.location(name, k, seed, role, rotations)
    result = json.loads(path.read_bytes())
    saved = torch.load(path.with_suffix(".pt"), weights_only=True)
    if saved["config_sha256"] != result["config_sha256"]:
        raise RuntimeError("checkpoint and forecasts belong to different configurations")
    c = features.cohort(k, text=result["arm"]["text"], damaged=True, rotations=rotations)
    fit = refit.restore(saved, c)
    clean = {u: fit.forecast(u, View("physical")) for u in result["query_scope"]}
    for u, p in clean.items():  # the rebuilt model must be the one that was scored
        if p["mean"] != result["predictions"][u]["physical/natural"]["mean"]:
            raise RuntimeError(f"the checkpoint does not reproduce the stored forecast of {u}")
    out = dict(run_id=result["run_id"], config_sha256=result["config_sha256"], predictions=forecasts(fit, c.damaged, result["query_scope"]))
    refit.write(path.with_name(f"stress-{role}.json"), out)
    return out


def curve(clean, stressed, truth, kind):
    """Mean error, coverage and width per damage family at no, moderate and severe damage. All dicts are per tool."""
    def point(records):
        rows = [metrics.forecast(p, truth[u]) for u, p in records.items()]
        return {k: sum(r[k] for r in rows) / len(rows) for k in ("mae_s", "coverage90", "width_s", "interval_score_s")}
    families = sorted({n.rsplit("/", 1)[0] for n in stressed if n.startswith(kind)})
    return {f: [point(clean), *(point(stressed[f"{f}/{level}"]) for level in LEVELS)] for f in families}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("arm")
    a.add_argument("fold", type=int)
    a.add_argument("role")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rotations", type=int, default=4)
    x = a.parse_args()
    run(x.arm, x.fold, x.role, x.seed, x.rotations)
