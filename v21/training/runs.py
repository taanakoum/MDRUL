"""Runs registered arms, one job per arm, seed and role, and stores their forecasts (handbook 10.2, 12).

  python -m v21.training.runs work full f0000 --seeds 0 --folds 0 1 --rotations 4
  python -m v21.training.runs work full --seeds 0 1 2 --rotations 9 --refit       finalists: then nine tools predict the tenth
  python -m v21.training.runs status

A job continues from the finished stages on disk, so it can be stopped at any moment and started again with the same
command. Several workers may run the same command: a stage that another one is computing is left for later. Nothing here
prints or stores an error of a validation or test tool."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from training import resources
from v21.evaluation import records
from v21.training import arms, roles, stages, store

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("monitor", "small", "severity")
IDLE = 0x40


def home():
    from data.features import settings
    return Path(settings()["cache_root"]) / "runs-v21"


def commit():
    out = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def place(arm, seed, fold, role, rotations, code, root=None):
    """Runs of different code never share a folder; nine rotations contain the first four."""
    name = f"outer{fold}-{role}" + (f"of{rotations}" if role == "refit" or int(role[5:]) >= 4 else "")
    return (home() if root is None else root) / "arms" / code[:12] / arm / f"seed{seed}" / name


def views():
    out = {}
    for s in SUITES:
        out.update(records.views(s))
    return out


class Familiar:
    """How unusual an observation is for the fit tools: Mahalanobis distance per dimension with a covariance shrunk by Ledoit
    and Wolf's rule, each tool counting once (handbook 14). 1 is typical; NaN without a fresh measurement."""

    def __init__(self, course):
        from sklearn.covariance import ledoit_wolf

        by_tool = []
        for u in course.role.fit:
            _, o = course.predictions([course.role.item(u)])
            by_tool.append(o["v"][o["now"]["any"]].double().numpy())
        self.center = np.mean([v.mean(0) for v in by_tool], 0)
        n = min(map(len, by_tool))
        even = np.concatenate([v[np.linspace(0, len(v) - 1, n).round().astype(int)] for v in by_tool]) - self.center
        self.inverse = np.linalg.inv(ledoit_wolf(even, assume_centered=True)[0])

    def __call__(self, v, fresh):
        d = v.double().numpy() - self.center
        return np.where(fresh.numpy(), np.sqrt(np.einsum("...i,ij,...j->...", d, self.inverse, d) / d.shape[-1]), np.nan)


def forecasts(course, tools, specs):
    """{(tool, view): record} of tools whose outcomes the role does not hold."""
    rows, familiar = {}, Familiar(course)
    for u in tools:
        for name, spec in specs.items():
            i = course.role.item(u, spec, whole=True)
            if i.target is not None:
                raise AssertionError(f"the role holds outcomes of {u}")
            x, o = course.predictions([i])
            s, r = o["state"], o["read"]
            more = dict(gamma=s["gamma"], node=s["node"], prior=o["prior"], integrity=r["r"], weight=r["w"], used=o["used"], state_wear=o["state_wear"], base_log_a=x["base"]["log_a"],
                        base_m=x["base"]["m"], base_s=x["base"]["s"], pattern=o["now"]["pattern"], block=x["b"]["block"], new=x["b"]["latest"] > x["b"]["last_query"][..., None],
                        speed_mean=s["speed_mean"], speed_var=s["speed_var"], correction=o["correction"], gate=o["gate"],
                        quality=x["b"]["direct_quality"], distance=familiar(o["v"], o["now"]["any"]))
            if o["wear"] is not None:
                more.update({k: o["wear"][k] for k in ("wear", "prior_wear", "mean_rate", "rate_sd")})
            if course.valued:
                more.update(value=x["value"], surprise=x["surprise"])
            rows[u, name] = records.record(i.stream, o["life"], **more)
            if course.net.prospective is not None:
                with stages.resting(course.net):
                    p, a = course.absolute([i])[1:]
                late = records.record(i.stream, a["life"], reached=p["reached"], **{k: a[k] for k in ("log_pi", "log_not", "alpha", "beta")})
                rows[u, name].update({f"absolute_{k}": v for k, v in late.items() if k not in ("events", "tau_s")})
            i.memo.clear()
            del course.role.items[u, spec, True]
    return rows


def medians(arm, seed, fold, rotations, code, root):
    """{stage: epochs} of a refit: the median best epoch over the finished rotations, halves rounded up (handbook 10.2). Only
    training records are read, never a forecast or a score."""
    rows = {}
    for k in range(rotations):
        report = json.loads((place(arm, seed, fold, f"inner{k}", rotations, code, root) / "training.json").read_text(encoding="utf8"))
        for stage, r in report.items():
            if isinstance(r, dict) and "best_epoch" in r:
                rows.setdefault(stage, []).append(r["best_epoch"])
    if not rows or any(len(v) != rotations for v in rows.values()):
        raise ValueError(f"{arm}: the rotations do not agree on the stages: { {k: len(v) for k, v in rows.items()} }")
    return {s: math.floor(float(np.median(v)) + 0.5) for s, v in rows.items()}


def job(arm, seed, fold, role, rotations=4, root=None, disk=None, code=None, log=print):
    """Trains what is missing and writes the forecasts of the tools whose outcomes the role does not hold: the validation
    tool, or for a refit the test tool. Returns the folder."""
    root = home() if root is None else Path(root)
    code = store.code() if code is None else code
    out = place(arm, seed, fold, role, rotations, code, root)
    if (out / "done.json").exists():
        return out
    design, how, options = arms.configure(arm)
    begun = time.time()
    epochs = medians(arm, seed, fold, rotations, code, root) if role == "refit" else None
    data, monitor, validation = roles.refit(fold, seed=seed, **options) if epochs else roles.inner(fold, int(role[5:]), rotations, seed=seed, **options)
    course = stages.Course(data, monitor, design, seed, how, epochs, disk=store.Store(root / "stages") if disk is None else disk, log=lambda m: log(f"{arm} s{seed} f{fold} {role} {m}"))
    course.run()
    out.mkdir(parents=True, exist_ok=True)
    header = dict(arm=arm, config=arms.config_sha(arm), code=code, commit=commit(), seed=seed, fold=fold, role=role, rotations=rotations, fit=data.fit, monitor=monitor,
                  validation=validation, keys=course.keys, design=repr(design), how=repr(how), options=options, epochs=epochs, torch=torch.__version__, threads=torch.get_num_threads())
    if not (out / "forecasts.npz").exists():
        header["sha256"] = records.write(out / "forecasts.npz", header, forecasts(course, validation, views()))
    (out / "training.json").write_text(json.dumps(course.report, default=float), encoding="utf8")
    parameters = {}
    for n, p in course.net.named_parameters():
        parameters[n.split(".")[0]] = parameters.get(n.split(".")[0], 0) + p.numel()
    done = dict(header, minutes=round((time.time() - begun) / 60, 1), parameters=parameters, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    side = out / "done.tmp"
    side.write_text(json.dumps(done, indent=1, default=str), encoding="utf8")
    os.replace(side, out / "done.json")
    log(f"{arm} s{seed} f{fold} {role}: finished in {done['minutes']} min")
    return out


def lowest_priority():
    if not resources.WINDOWS:
        os.nice(19)
        return
    import ctypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if not k.SetPriorityClass(k.GetCurrentProcess(), IDLE):
        raise OSError("cannot lower priority")


def work(names, seeds, folds, rotations, free_gb=2.0, log=print, refit=False, only=None):
    """Goes through all jobs until every one is finished or has failed. A failed job is recorded and not repeated. refit:
    afterwards all nine training tools predict the test tool, which is a look at an outer tool (docs/V21_DATA_EXPOSURE.md).
    only: these rotations; a cluster gives each computer its own, because locks hold on one computer only."""
    root, code = home(), store.code()
    if only and set(only) - set(range(rotations)):
        raise ValueError(f"rotations {sorted(only)} of {rotations}")
    todo = [(a, s, f, f"inner{k}") for a in names for s in seeds for f in folds for k in (only or range(rotations))]
    todo += [(a, s, f, "refit") for a in names for s in seeds for f in folds] if refit else []
    failed = 0
    while todo:
        later = []
        for j in todo:
            if (root / "stop").exists():
                log("stopped by the stop file")
                return failed
            while resources.free_memory_gb() < free_gb:
                time.sleep(60)
            out = place(*j, rotations, code, root)
            if (out / "failed.txt").exists():
                continue
            if j[3] == "refit":
                inner = [place(*j[:3], f"inner{k}", rotations, code, root) for k in range(rotations)]
                if not all((p / "done.json").exists() for p in inner):
                    if not any((p / "failed.txt").exists() for p in inner):
                        later.append(j)
                    continue
            try:
                job(*j, rotations, root, code=code, log=log)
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


def status(root=None):
    root = home() if root is None else root
    for code in sorted((root / "arms").glob("*")):
        for arm in sorted(code.glob("*")):
            done, bad = len(list(arm.glob("seed*/*/done.json"))), len(list(arm.glob("seed*/*/failed.txt")))
            print(f"{code.name} {arm.name}: {done} finished, {bad} failed")
    print(len(list((root / "stages").glob("*/*.pt"))), "stage results on disk")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("work", "status"))
    p.add_argument("arms", nargs="*")
    p.add_argument("--wave", type=int)
    p.add_argument("--seeds", type=int, nargs="*", default=[0])
    p.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--only", type=int, nargs="+", help="these rotations only")
    p.add_argument("--free-gb", type=float, default=2.0)
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    if a.what == "status":
        return status()
    names = a.arms or [n for n, r in arms.load().items() if a.wave is not None and r["wave"] <= a.wave]
    unknown = set(names) - set(arms.load())
    if unknown or not names:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")
    torch.set_num_threads(1)
    lowest_priority()
    print(f"{len(names)} arms, code {store.code()[:12]}, commit {commit()}, process {os.getpid()}", flush=True)
    sys.exit(bool(work(names, a.seeds, a.folds, a.rotations, a.free_gb, lambda m: print(time.strftime("%H:%M:%S"), m, flush=True), a.refit, a.only)))


if __name__ == "__main__":
    main()
