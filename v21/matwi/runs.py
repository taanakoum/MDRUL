"""Registered MATWI arms (V21-X1), resumable like the main runs.

  python -m v21.matwi.runs work ARM ... [--folds ..] [--only ..]      inner roles
  python -m v21.matwi.runs physical [--folds ..]                      ridge and age forecasts of the same roles
  python -m v21.matwi.runs status

Files go to cache_root/runs-v21-matwi. The code hash covers the shared training code and this package."""
import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import data.source  # noqa: F401
import torch

from training import resources
from v21.evaluation import physical, records
from v21.matwi import network, roles
from v21.training import arms, crossfit, runs, stages, store

SUITES = runs.SUITES
ARMS = {  # name: (arm of configs/v21_arms.yaml, options of the role, changes of the design)
    "full": ("full", {}, {}), "f0000": ("f0000", {}, {}),
    "cut": ("full", dict(window="cut"), {}),
    "settings": ("full", dict(known=True), dict(controls="regime")),
    "cut_settings": ("full", dict(window="cut", known=True), dict(controls="regime")),
    "wear200": ("full", dict(version="wear200"), {}),
    "l_none": ("l_none", {}, {})}
OWN = ("features.py", "source.py", "roles.py", "network.py")


def home():
    return runs.home().parent / "runs-v21-matwi"


def code():
    """The shared training code and what this package adds to it."""
    import ast
    import hashlib

    here = Path(__file__).parent
    return store.digest([store.code(), *(hashlib.sha256(ast.dump(ast.parse((here / n).read_text(encoding="utf8"))).encode()).hexdigest() for n in OWN)])


def configure(name):
    base, role, design = ARMS[name]
    d, how, options = arms.configure(base)
    return replace(d, **design), how, {**options, **role}


def place(arm, seed, fold, k, sha, root=None):
    return (home() if root is None else Path(root)) / "arms" / sha[:12] / arm / f"seed{seed}" / f"outer{fold}-inner{k}"


def views():
    return {n: s for suite in SUITES for n, s in records.views(suite).items()}


def job(arm, seed, fold, k, root=None, sha=None, log=print):
    root, sha = home() if root is None else Path(root), code() if sha is None else sha
    out = place(arm, seed, fold, k, sha, root)
    if (out / "done.json").exists():
        return out
    design, how, options = configure(arm)
    begun = time.time()
    with network.used(sha):
        data, monitor, validation = roles.inner(fold, k, seed=seed, **options)
        course = stages.Course(data, monitor, design, seed, how, disk=store.Store(root / "stages"), log=lambda m: log(f"{arm} s{seed} f{fold} inner{k} {m}"))
        course.run()
        out.mkdir(parents=True, exist_ok=True)
        header = dict(dataset="matwi", arm=arm, code=sha, commit=runs.commit(), seed=seed, fold=fold, role=f"inner{k}", fit=data.fit, monitor=monitor, validation=validation,
                      keys=course.keys, design=repr(design), how=repr(how), options=options, torch=torch.__version__)
        if not (out / "forecasts.npz").exists():
            header["sha256"] = records.write(out / "forecasts.npz", header, runs.forecasts(course, validation, views()))
    (out / "training.json").write_text(json.dumps(course.report, default=float), encoding="utf8")
    side = out / "done.tmp"
    side.write_text(json.dumps(dict(header, minutes=round((time.time() - begun) / 60, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, default=str), encoding="utf8")
    os.replace(side, out / "done.json")
    log(f"{arm} s{seed} f{fold} inner{k}: finished in {(time.time() - begun) / 60:.1f} min")
    return out


def baselines(fold, k, window="last"):
    """The physical baselines of V21-B0 on the same roles and views."""
    role, monitor, validation = roles.inner(fold, k, window, report="none", pool=1)
    streams = {(u, v): role.item(u, s, whole=True).stream for u in validation for v, s in views().items()}
    for name, (kind, noise) in physical.ARMS.items():
        path = home() / f"physical-{window}" / name.replace("/", "-") / f"outer{fold}-inner{k}.npz"
        if path.exists():
            continue
        a = crossfit.Anchors(role.source.series, role.labels, role.fit, kind, noise)
        traces = {key: a.trace(key[0], s) for key, s in streams.items()}
        rows = {key: records.age_only(s, traces[key]) if name == "age/lifetime" else records.record(s, physical.life(traces[key])) for key, s in streams.items()}
        records.write(path, dict(experiment="V21-X1", arm=name, fold=fold, role=f"inner{k}", fit=role.fit, monitor=monitor, validation=validation), rows)


def work(names, seeds, folds, only, free_gb, log):
    sha, failed = code(), 0
    todo = [(a, s, f, k) for a in names for s in seeds for f in folds for k in only]
    while todo:
        later = []
        for j in todo:
            if (home() / "stop").exists():
                log("stopped by the stop file")
                return failed
            while resources.free_memory_gb() < free_gb:
                time.sleep(60)
            out = place(*j, sha)
            if (out / "failed.txt").exists():
                continue
            try:
                job(*j, sha=sha, log=log)
            except store.Busy:
                later.append(j)
            except Exception:  # noqa: BLE001  the record of the failure is the point
                failed += 1
                out.mkdir(parents=True, exist_ok=True)
                (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
                log(f"{j} failed: {traceback.format_exc().splitlines()[-1]}")
        if later and len(later) == len(todo):
            time.sleep(60)
        todo = later
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("work", "physical", "status"))
    p.add_argument("arms", nargs="*")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--only", type=int, nargs="+", default=list(range(roles.ROTATIONS)))
    p.add_argument("--free-gb", type=float, default=2.5)
    a = p.parse_args()
    torch.set_num_threads(1)
    runs.lowest_priority()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    if a.what == "status":
        return runs.status(home())
    if a.what == "physical":
        for f in a.folds:
            for k in a.only:
                for w in ("last", "cut"):
                    baselines(f, k, w)
                log(f"fold {f} inner{k} written")
        return
    if set(a.arms) - set(ARMS) or not a.arms:
        raise SystemExit(f"arms: {', '.join(ARMS)}")
    log(f"code {code()[:12]}, commit {runs.commit()}, process {os.getpid()}")
    sys.exit(bool(work(a.arms, a.seeds, a.folds, a.only, a.free_gb, log)))


if __name__ == "__main__":
    main()
