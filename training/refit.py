"""One role of one arm: fit, forecast, seal, record (guide 10.2).

  python -B -m training.refit ARM FOLD ROLE [--seed 0] [--rotations 4]      ROLE: inner0..inner8 or refit

Inner results hold the true values of their validation tool, joined after its forecasts are written. A refit result holds
none: test-tool labels are never loaded here. evaluation/report.py joins them once, after the comparison is frozen.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch
import yaml
from wp09 import train as wp09

from data import cohort as cohorts
from data import features
from data.batch import Assets
from data.release import ROOT
from models.fusion import Architecture, Evidence
from models.mdrul import MDRUL
from models.prognostics import Lifetime
from training.arms import Arm, load
from training.pretrain import Pretrain
from training.trainer import Fit

CODE = ("data", "models", "objectives", "training")
EQUAL = ROOT / "docs/audit/code-equivalence.json"


@lru_cache
def settings():
    return yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf8"))


def runs():
    return Path(features.settings()["cache_root"]) / "runs/main"


def roles(dataset, fold, k, role):
    """WP09's own rule for 4 rotations; with 9 the same rule continues for the added ones."""
    return wp09.roles_split(dataset, k, fold, role)


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


@lru_cache
def code_sha256():
    files = sorted(p for d in CODE for p in (ROOT / d).glob("*.py"))
    return sha(b"".join(p.name.encode() + p.read_bytes().replace(b"\r\n", b"\n") for p in files))


@lru_cache
def features_sha256():
    """Of the numbers inside every feature file, so a file rebuilt with the same content keeps its identity."""
    h = hashlib.sha256()
    for path in sorted(features.folder().glob("[!.]*.npz")):
        with np.load(path) as f:
            for k in sorted(f.files):
                h.update(f"{path.stem}/{k}{f[k].dtype}{f[k].shape}".encode() + f[k].tobytes())
    return h.hexdigest()


def describe(arm):
    return {**vars(arm), "architecture": dict(vars(arm.architecture))}


def config_sha256(arm, seed, rotations):
    """Identity of a configuration: the arm, the shared protocol, WP09's protocol, the code and the features."""
    s = settings()
    arm = {k: v for k, v in describe(arm).items() if k not in ("parent", "change")}
    return sha(dict(arm=arm, seed=seed, rotations=rotations, protocol={k: s[k] for k in ("dataset", "cohort")}, wp09=wp09.P,
                    code=code_sha256(), features=features_sha256()))


def location(arm, k, seed, role, rotations):
    return runs() / f"{arm}/seed{seed}/r{rotations}/fold{k}/{role}.json"


def accepted(config):
    """This configuration and every older one that a change of code was shown to leave alone: scripts/check_code_change.py
    trained the same role again and found the same weights, history and forecasts to the last bit."""
    rows = json.loads(EQUAL.read_bytes()) if EQUAL.exists() else []
    out, before = {config}, None
    while before != out:
        before = set(out)
        out |= {r["old_config"] for r in rows if r["new_config"] in out}
    return out


def finished(path, config):
    return path.exists() and json.loads(path.read_bytes())["config_sha256"] in accepted(config)


def inner_roles(rotations):
    return [f"inner{i}" for i in range(rotations)]


def inner_results(arm, k, seed, rotations, config):
    """Every inner result of one outer fold. All must exist and share one configuration and device type."""
    out = [json.loads(location(arm, k, seed, r, rotations).read_bytes()) for r in inner_roles(rotations)]
    if not {r["config_sha256"] for r in out} <= accepted(config):
        raise RuntimeError("inner results of another configuration: rerun them before the refit")
    if {r["device"] for r in out} != {wp09.run_device().type}:
        raise RuntimeError("inner results come from another kind of device")
    return out


def median_epochs(results):
    """Median best epoch of each stage, halves rounded up."""
    best = {}
    for r in results:
        for stage, h in r["history"].items():
            if stage != "pretraining":
                best.setdefault(stage, []).append(h["best_epoch"])
    return {s: int(math.floor(np.median(v) + 0.5)) for s, v in best.items()}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.tmp")
    part.write_text(json.dumps(value, allow_nan=True), encoding="utf8")
    part.replace(path)


class Lock:
    """Stops two processes from running the same role. A lock left by a killed job is removed by training/jobs.py."""

    def __init__(self, path):
        self.path = path.with_suffix(".lock")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x") as f:
            f.write(f"{socket.gethostname()} {os.getpid()} {os.environ.get('SLURM_JOB_ID', '')}")

    def __exit__(self, *_):
        self.path.unlink()


def git_commit():
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uno", "--ignore-submodules=none"], check=True,
                           capture_output=True, text=True).stdout.strip()
    return head + ("-changed" if dirty else "")


def checkpoint(fit):
    """Everything needed to forecast again: weights, scales, references, output transforms, endpoint and architecture."""
    a = fit.assets
    return dict(arm=describe(fit.arm), roles=fit.roles, seed=fit.seed, model=fit.model.state_dict(), map=fit.model.map,
                conditions=fit.conditions.state_dict(), trainable=[n for n, p in fit.model.named_parameters() if p.requires_grad], gap_s=fit.typical_gap(), lifetime=vars(fit.lifetime),
                assets=dict(fit=list(a.fit), force=torch.tensor(a.force), joint=torch.tensor(a.joint), life_s=a.life_s))


class NoLabels:
    def only(self, tools, events):
        return None


def restore(saved, c):
    """A fit rebuilt from its checkpoint, ready to forecast. It holds no label."""
    d = saved["arm"]
    arm = Arm(**{**d, "architecture": Architecture(**d["architecture"]), "stages": tuple(d["stages"]), "pretrain": tuple(d["pretrain"])})
    fit = Fit(arm, c, NoLabels(), saved["roles"], saved["seed"])
    a = saved["assets"]
    fit.assets = Assets(tuple(a["fit"]), a["force"].numpy(), a["joint"].numpy(), a["life_s"])
    fit.lifetime = Lifetime(**saved["lifetime"])
    fit.conditions = wp09.device_conditions([c.context(u) for u in fit.fit_tools]).to(fit.device)
    fit.conditions.load_state_dict(saved["conditions"])
    fit.evidence = Evidence(arm.architecture, saved["gap_s"]).to(fit.device)
    fit.model = MDRUL(arm.architecture, fit.evidence, saved["map"], a["life_s"]).to(fit.device)
    fit.model.load_state_dict(saved["model"])
    # PyTorch picks its attention routine by this flag, and the two routines round differently
    for n, p in fit.model.named_parameters():
        p.requires_grad_(n in saved["trainable"])
    fit.conditions.requires_grad_(False)
    fit.model.eval()
    fit.conditions.eval()
    return fit


def forecast(arm, c, labels, r, seed, epochs=None, ceilings=None, mild=None, log=print):
    """Train and forecast. `labels` may cover the outer-training tools only; the fit drops all but its own."""
    init = Pretrain(arm.pretrain, mild or {}) if arm.pretrain else None
    fit = Fit(arm, c, labels, r, seed, ceilings=ceilings, epochs=epochs, log=log, init=init)
    fit.train()
    return fit, fit.predict(large=not r["monitor"])


def run(name, k, role, seed=0, rotations=4, arms=None, ceilings=None, log=print):
    arm = (arms or load())[name]
    config = config_sha256(arm, seed, rotations)
    path = location(name, k, seed, role, rotations)
    if finished(path, config):
        return "skipped"
    if ceilings:
        config = "trial-" + config  # a shortened run can never be taken for a real one
    with Lock(path):
        start = time.monotonic()
        s = settings()
        c = features.cohort(k, text=arm.text, damaged=arm.damaged, rotations=rotations)
        train, test = sorted(c.fold["train"]), sorted(c.fold["test"])
        r = roles(s["dataset"], c.fold, k, role)
        epochs = median_epochs(inner_results(name, k, seed, rotations, config)) if role == "refit" else None
        labels = cohorts.labels(s["dataset"], s["cohort"], train, c.events, arm.endpoint)
        fit, predictions = forecast(arm, c, labels, r, seed, epochs, ceilings, features.mild(c) if arm.pretrain else None, log)
        run_id = f"{name}-f{k}-{role}-s{seed}-r{rotations}-{config[:8]}"
        out = dict(run_id=run_id, config_sha256=config, commit=git_commit(), arm=describe(arm), fold=k, role=role, seed=seed,
                   rotations=rotations, fit_scope=r["fit"], monitor_scope=r["monitor"], query_scope=r["predict"], test_scope=test,
                   history=fit.history, warnings=fit.warnings, diagnostics=fit.diagnostics(), epochs=epochs,
                   weights_sha256=fit.weights_sha256(), predictions=predictions, predictions_sha256=sha(predictions),
                   lifetime=vars(fit.lifetime), mean_life_s=fit.assets.life_s,
                   device=fit.device.type, code_sha256=code_sha256(), features_sha256=features_sha256(),
                   environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                    host=platform.system(), threads=torch.get_num_threads()))
        if torch.cuda.is_available() and fit.device.type == "cuda":
            out["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        if role != "refit":  # only now, and only for the validation tool, which belongs to the outer-training tools
            truth = cohorts.labels(s["dataset"], s["cohort"], r["predict"], c.events)
            for views in predictions.values():
                for p in views.values():
                    p["y"] = [truth.eligible.get(e) for e in p["events"]]
            natural = [v["physical/natural"] for v in predictions.values()]
            out["wear_truth"] = {e: truth.wear[e] for p in natural for e in p["events"] if e in truth.wear}
            out["class_truth"] = {e: truth.classes[e] for p in natural for e in p["events"] if e in truth.classes}
        out["wall_s"] = time.monotonic() - start
        torch.save(dict(checkpoint(fit), run_id=run_id, config_sha256=config, endpoint=s["endpoint"]), path.with_suffix(".pt"))
        write(path, out)
        return f"{run_id} done in {out['wall_s']:.0f} s"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("arm")
    a.add_argument("fold", type=int)
    a.add_argument("role")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rotations", type=int, default=4)
    a.add_argument("--trial", action="store_true", help="two epochs per stage, to test the path")
    x = a.parse_args()
    torch.set_num_threads(int(os.environ.get("P14_THREADS", 2)))
    stages = ("fusion", "hmm", "expert", "joint", "tune")
    print(run(x.arm, x.fold, x.role, x.seed, x.rotations, ceilings=dict.fromkeys(stages, 2) if x.trial else None), flush=True)


if __name__ == "__main__":
    main()
