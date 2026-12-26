"""Experiment V21-K1: generic sequence models, heads and trees on the roles, replays and criterion of the full model.

  python -m v21.controls.runs --folds 0 1            writes forecasts; finished ones are skipped, so it can be stopped"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from training import resources
from v21.controls import inputs, networks, trees
from v21.evaluation import records
from v21.objectives import supervised as loss
from v21.training import loop, roles, runs, stages
from v21.training.replays import collate, monitor_views
from v21.training.store import digest

NETWORKS = {f"{b}/{k}": dict(body=b, kind=k) for k in ("numbers", "tokens") for b in networks.BODIES} | {
    "hazard/numbers": dict(body="feedforward", kind="numbers", head="hazard"), "refine/numbers": dict(body="feedforward", kind="numbers", head="refine")}
ARMS = (*NETWORKS, "trees/numbers")
CEILING, RATE = 50, 3e-4


def prepared(item, kind):
    """The input matrix of one replay, kept with the item so that all controls share it."""
    if kind not in item.memo:
        item.memo[kind] = torch.from_numpy(inputs.rows(item.stream, kind))
    return item.memo[kind]


def light(item):
    """Drops the frozen tokens of a replay once every input form is computed: 200 replays would not fit in memory."""
    for kind in ("numbers", "tokens"):
        prepared(item, kind)
    for k in ("force_x", "image_x", "slots", "alt_status"):
        item.stream[k] = [None] * len(item.stream["time"])
    return item


def batch(items, kind):
    x = collate(items)
    n = x["b"]["valid"].shape[1]
    return dict(x, x=torch.stack([torch.nn.functional.pad(prepared(i, kind), (0, 0, 0, n - len(prepared(i, kind))), value=torch.nan) for i in items]))


class Trainer:
    """One control in one role. Batches, altered copies and their share are those of the full model's P4."""
    draw = stages.Course.draw

    def __init__(self, role, monitor, seed, **design):
        self.role, self.monitor, self.seed, self.how, self.design = role, monitor, seed, stages.Training(), design
        lives = {u: np.array([v for e, v in role.labels.eligible.items() if v > 0 and str(e).split("R")[0] == u]) for u in role.fit}
        start = networks.hazard_start(lives) if design.get("head") == "hazard" else None if design.get("head") == "refine" else \
            [float(np.mean([np.log(v / 100).mean() for v in lives.values()])), 0.0]
        scale = inputs.Scale([prepared(role.item(u), design["kind"]).numpy() for u in role.fit])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = networks.Control(design["body"], design["kind"], scale, design.get("head", "life"), start).eval()

    def life(self, x):
        return self.net(x["x"], x["b"]["valid"], x["base"])

    def step(self, items):
        x = batch(items, self.design["kind"])
        keep, life = loss.usable(x["b"], x["y"]), self.life(x)
        terms = dict(nll=loss.reduce(loss.observed(life, x["y"], keep), keep, x["weight"]))
        if self.design.get("head") == "refine":  # the same price of leaving the ridge's own band masses as in the full model
            terms["tilt"] = loss.tilt_cost(life, keep, x["weight"])
        return loss.total(terms, dict(nll=1.0, tilt=0.01))

    def score(self):
        """The criterion that chooses the full model's epochs: half undamaged, half the mean over eight altered views."""
        rows = []
        for u in self.monitor:
            each = []
            for v in monitor_views():
                x = batch([light(self.role.item(u, v))], self.design["kind"])
                keep = loss.usable(x["b"], x["y"])
                each.append(float(loss.observed(self.life(x), x["y"], keep)[keep].mean()) if keep.any() else math.nan)
            rows.append(0.5 * each[0] + 0.5 * float(np.nanmean(each[1:])))
        return float(np.mean(rows))

    def train(self, log):
        per = math.ceil(len(self.role.fit) / 2)
        plans = {}

        def go(update, planned):
            epoch, i = divmod(update, per)
            if epoch not in plans:
                plans.clear()
                plans[epoch] = [[light(i) for i in items] for items in self.draw("P4", epoch, lambda u: min(1.0, max(0.0, (u / planned - 0.1) / 0.3)))]
            return self.step(plans[epoch][i])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5000 + self.seed)
            return loop.run("K1", self.net, {n: RATE for n, _ in self.net.named_parameters()}, go, per, CEILING, self.score, log=log)


def forest(role, seed):
    """Rows: pass ends of the undamaged replay and of six altered ones, half of the weight each, as elsewhere."""
    x, life, unit, weight = [], [], [], []
    scale = inputs.Scale([prepared(role.item(u), "numbers").numpy() for u in role.fit])
    for n, u in enumerate(role.fit):
        for k, item in enumerate([role.item(u), *(role.altered(u, j) for j in range(6))]):
            y = role.item(u, item.spec).target
            on = np.asarray(item.stream["query"]) & (np.asarray(y["kind"]) == loss.EXACT) & (np.nan_to_num(np.asarray(y["exact"])) > 0)
            if (np.asarray(y["kind"])[np.asarray(item.stream["query"])] == loss.CENSORED).any():
                raise NotImplementedError("this control has no treatment of censored outcomes")
            x.append(scale(prepared(light(item), "numbers"))[0].numpy()[on]), life.append(np.asarray(y["exact"], float)[on])
            unit.append(np.full(on.sum(), n)), weight.append(np.full(on.sum(), 0.5 / on.sum() if k == 0 else 0.5 / 6 / max(1, on.sum())))
    model = trees.Forest(*(np.concatenate(v) for v in (x, life, unit, weight)), seed=seed)
    return lambda matrix: model(scale(matrix)[0].numpy()), dict(width=model.width, rows=sum(map(len, life)))


def job(fold, k, rotations=4, seed=0, arms=ARMS, root=None, log=print):
    root = runs.home() / "K1" if root is None else Path(root)
    out = {a: root / a.replace("/", "-") / f"seed{seed}" / f"outer{fold}-inner{k}.npz" for a in arms}
    if all(p.exists() for p in out.values()):
        return
    role, monitor, validation = roles.inner(fold, k, rotations, seed=seed)
    whole = {(u, v): light(role.item(u, s, whole=True)) for u in validation for v, s in runs.views().items()}
    if any(i.target is not None for i in whole.values()):
        raise AssertionError("the role holds outcomes of its validation tool")
    for name in arms:
        if out[name].exists():
            continue
        begun, report = time.time(), {}
        if name in NETWORKS:
            t = Trainer(role, monitor, seed, **NETWORKS[name])
            report = t.train(lambda m, name=name: log(f"{name} outer{fold}-inner{k} {m}"))
            t.net.eval()

            def life(item, t=t):
                with torch.no_grad():
                    return t.life(batch([item], t.design["kind"]))[0]
        else:
            for u in role.fit:
                light(role.item(u))
            predict, report = forest(role, seed)

            def life(item, predict=predict):
                return predict(prepared(item, "numbers"))
        rows = {key: records.record(item.stream, life(item)) for key, item in whole.items()}
        records.write(out[name], dict(experiment="V21-K1", arm=name, fold=fold, role=f"inner{k}", seed=seed, rotations=rotations, fit=role.fit, monitor=monitor, validation=validation,
                                      commit=runs.commit(), config=digest([name, NETWORKS.get(name), CEILING, RATE])[:16], minutes=round((time.time() - begun) / 60, 2),
                                      report={k: v for k, v in report.items() if k != "history"}), rows)
        out[name].with_suffix(".json").write_text(json.dumps(report, default=float), encoding="utf8")
        log(f"{name} outer{fold}-inner{k}: written after {time.time() - begun:.0f} s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--seeds", type=int, nargs="*", default=[0])
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--free-gb", type=float, default=2.0)
    a = p.parse_args()
    torch.set_num_threads(1)
    runs.lowest_priority()
    print(f"process {os.getpid()}, commit {runs.commit()}", flush=True)
    for seed in a.seeds:
        for fold in a.folds:
            for k in range(a.rotations):
                while resources.free_memory_gb() < a.free_gb:
                    time.sleep(60)
                if (runs.home() / "stop").exists():
                    return
                job(fold, k, a.rotations, seed, a.arms, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))


if __name__ == "__main__":
    main()
