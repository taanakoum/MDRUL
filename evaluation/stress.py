"""Forecasts of a trained role when recordings or photos are damaged from the fifth pass on (guide 6.4, 12.2).

  python -B -m evaluation.stress run ARM [ARM ...] [--folds 0 1 ...] [--seed 0] [--rotations 4]
  python -B -m evaluation.stress table ARM [ARM ...] --name wave3-damage

Works from the saved checkpoint, so nothing is trained again. Two kinds of damage never appear in training.
Inner roles keep the true values already stored with their forecasts; a refit result still holds no test label.
"""
import argparse
import json

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import View

from data import features
from data.corruption import LEVELS
from data.release import ROOT
from evaluation import metrics
from scripts.run_local import lowest_priority
from training import refit, robust
from training.arms import load

FIRST = 5  # the early reference stays clean, so the effect is that of the damage itself
NATURAL = "physical/natural"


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


def run(name, k, role, seed=0, rotations=4, c=None):
    path = refit.location(name, k, seed, role, rotations)
    result = json.loads(path.read_bytes())
    target = path.with_name(f"stress-{role}.json")
    if target.exists():
        done = json.loads(target.read_bytes())
        if done["config_sha256"] == result["config_sha256"]:
            return done
    saved = torch.load(path.with_suffix(".pt"), weights_only=True)
    if saved["config_sha256"] != result["config_sha256"]:
        raise RuntimeError("checkpoint and forecasts belong to different configurations")
    torch.set_num_threads(result["environment"]["threads"])  # with another number the last digits differ
    c = c or features.cohort(k, text=result["arm"]["text"], damaged=True, rotations=rotations)
    fit = refit.restore(saved, c)
    clean = {u: fit.forecast(u, View("physical")) for u in result["query_scope"]}
    for u, p in clean.items():  # the rebuilt model must be the one that was scored
        if p["mean"] != result["predictions"][u][NATURAL]["mean"]:
            raise RuntimeError(f"the checkpoint does not reproduce the stored forecast of {u}")
    out = dict(run_id=result["run_id"], config_sha256=result["config_sha256"], predictions=forecasts(fit, c.damaged, result["query_scope"]))
    refit.write(target, out)
    return out


def curve(clean, stressed, truth, kind):
    """Mean error, coverage and width per damage family at no, moderate and severe damage. All dicts are per tool."""
    def point(records):
        rows = [metrics.forecast(p, truth[u]) for u, p in records.items()]
        return {k: sum(r[k] for r in rows) / len(rows) for k in ("mae_s", "coverage90", "width_s", "interval_score_s")}
    families = sorted({n.rsplit("/", 1)[0] for n in stressed if n.startswith(kind)})
    return {f: [point(clean), *(point(stressed[f"{f}/{level}"]) for level in LEVELS)] for f in families}


def force_trust(p):
    """Mean stored trust in the fresh force readings from the first damaged pass on. Tool photos are never fresh when a
    forecast is made, so there is no such number for them."""
    v = [t[0] for t, seen in list(zip(p["trust"], p["realized"]))[FIRST - 1:] if "F" in seen]
    return float(np.mean(v)) if v else None


def table(names, seed=0, rotations=4, folds=tuple(range(10))):
    """Per arm: error without damage and its rise per group of damage, tool by tool first. Unfamiliar kinds are kept apart."""
    out = {}
    for name in names:
        rows, config = {}, set()
        for k in folds:
            for role in refit.inner_roles(rotations):
                path = refit.location(name, k, seed, role, rotations)
                result, hurt = json.loads(path.read_bytes()), json.loads(path.with_name(f"stress-{role}.json").read_bytes())
                if hurt["config_sha256"] != result["config_sha256"]:
                    raise RuntimeError(f"{path}: the damage test belongs to another configuration")
                config.add(result["config_sha256"])
                for u, views in result["predictions"].items():
                    p = views[NATURAL]
                    truth = {e: y for e, y in zip(p["events"], p["y"]) if y}
                    clean = metrics.forecast(p, truth)
                    for condition, by_tool in hurt["predictions"].items():
                        kind, family, level = condition.split("/")
                        q = metrics.forecast(by_tool[u], truth)
                        group = "unfamiliar" if (kind, family) in robust.HELD_OUT else kind
                        a, b = (force_trust(x) if kind == "force" else None for x in (p, by_tool[u]))
                        rows.setdefault((group, level), {}).setdefault(u, []).append(dict(
                            clean_s=clean["mae_s"], rise_s=q["mae_s"] - clean["mae_s"], coverage90=q["coverage90"],
                            width_change=q["width90_s"] / clean["width90_s"] - 1, trust_change=None if a is None or b is None else b - a))

        def mean(cells, key):
            tools = [[r[key] for r in v if r[key] is not None] for v in cells.values()]
            return float(np.mean([np.mean(v) for v in tools if v])) if any(tools) else None
        out[name] = dict(config_sha256=sorted(config), groups={
            f"{g}/{level}": dict({key: mean(cells, key) for key in ("clean_s", "rise_s", "coverage90", "width_change", "trust_change")},
                                 per_tool_rise_s={u: float(np.mean([r["rise_s"] for r in v])) for u, v in sorted(cells.items())})
            for (g, level), cells in sorted(rows.items())})
    return out


def text(result):
    groups = list(next(iter(result.values()))["groups"])
    rows = ["Rise of the error in seconds when a source is damaged from pass 5 on (in brackets: change of the 90% width, change of the trust "
            "in fresh force readings).\n",
            "| Arm | Undamaged | " + " | ".join(groups) + " |", "|---" * (len(groups) + 2) + "|"]
    for n, r in result.items():
        cells = [f"{g['rise_s']:+.0f} ({g['width_change']:+.0%}" + ("" if g["trust_change"] is None else f", {g['trust_change']:+.2f}") + ")"
                 for g in (r["groups"][k] for k in groups)]
        rows.append(f"| {n} | {r['groups'][groups[0]]['clean_s']:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=("run", "table"))
    a.add_argument("arms", nargs="+")
    a.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rotations", type=int, default=4)
    a.add_argument("--name", default="damage")
    x = a.parse_args()
    if x.action == "table":
        out = table(x.arms, x.seed, x.rotations, tuple(x.folds))
        refit.write(ROOT / f"docs/results/{x.name}.json", out)
        (ROOT / f"docs/results/{x.name}.md").write_text(text(out) + "\n", encoding="utf8", newline="\n")
        print(text(out))
        return
    lowest_priority()
    for k in x.folds:
        by_text = {}  # arms with the same text share one set of damaged readings
        for name in x.arms:
            t = load()[name].text
            by_text[t] = by_text.get(t) or features.cohort(k, text=t, damaged=True, rotations=x.rotations)
            for role in refit.inner_roles(x.rotations):
                run(name, k, role, x.seed, x.rotations, by_text[t])
        print(f"fold {k} done", flush=True)


if __name__ == "__main__":
    main()
