"""Finished stages on disk, so that a run can stop at any moment and arms that share their first stages share the work.

The name of a stage result is a hash of everything it depends on: the code, the role with its outcomes, the seed, and only
those settings that have mattered up to that stage. Results are written to a side file and renamed, and a lock that the
operating system drops when a process dies keeps two workers off the same stage."""
import ast
import hashlib
import json
import os
import time
from dataclasses import fields
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("v21/data", "v21/models", "v21/objectives", "v21/training", "data", "models", "objectives")
APART = ("v21/training/runs.py", "v21/training/arms.py")  # they choose what to run; what they choose is in the names of the results
# the stage at which each setting first has an effect; tests check that none is missing
FIRST_USE = dict(
    P3=dict(design=("factors", "chips"), how=("pretrain",), weights=()),
    P4=dict(design=("attention", "queries", "time_code", "mixer_start", "gate", "observation", "compress", "progression", "offsets", "anchor", "correction_gate", "bypass"),
            how=("adapters", "altered", "select", "redundant"), weights=("progression", "integrity", "robust", "diversity", "unimodal", "factors")),
    P5a=dict(design=("inflate", "shift", "proportional"), how=("state_start", "likelihood"), weights=()),
    P5b=dict(design=("phases", "nodes", "controls"), how=(), weights=()),
    P6=dict(design=("ordered_classes",), how=("order",), weights=()),
    P6w=dict(design=("decoder",), how=(), weights=()),
    P7=dict(design=("experts", "speeds"), how=(), weights=("correction",)),
    P8a=dict(design=("value",), how=("teacher", "gains"), weights=()),
    P8b=dict(design=("tilt", "tilt_bound", "edges"), how=("revision", "justified", "scorer"),
             weights=("risk", "tilt", "revision", "wider", "clock", "monotone", "late", "brier", "huber", "agreement", "moments")),
    P9a=dict(design=(), how=("combine",), weights=("classes", "state_wear", "order", "sequence", "late_factors")),
    P9b=dict(design=(), how=(), weights=()),
    PA=dict(design=("prospective",), how=(), weights=()))
LATE = {"emission.slope": "P6w", "emission.turn": "P6w", "expecting": "P6w"}  # single tensors that come later than their part
STRUCTURE = ("how.weights", "how.stages")  # listed field by field, or already the shape of the chain
# the stage from which a part of the network holds something learned; before it, every arm keeps its own fresh part
PART = dict(adapters="P3", factors="P3", generator="P5a", grid="P5b", emission="P5a", classes="P6", experts="P7", free_gate="P7", tilt="P8b", prospective="PA")
SEQUENCE = ("P3", "P4", "P5a", "P5b", "P6", "P6w", "P7", "P8a", "P8b", "P9a", "P9b", "PA")


class Busy(RuntimeError):
    """Another process is working on this stage."""


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def code():
    """Hash of what the training code does: comments, docstrings and layout do not count."""
    out = []
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).glob("*.py")):
            if f"{folder}/{path.name}" in APART:
                continue
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                body = getattr(node, "body", None)
                if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    node.body = body[1:] or [ast.Pass()]
            out.append((f"{folder}/{path.name}", hashlib.sha256(ast.dump(tree).encode()).hexdigest()))
    return digest(out)


def outcomes(role):
    y = role.labels
    return digest([sorted((k, tuple(map(float, v))) for k, v in y.tails.items())] + [sorted((str(k), float(v)) for k, v in d.items()) for d in (y.eligible, y.wear, y.classes)])


def keys(course):
    """{stage: name of its result}, following the stages this course runs."""
    role = course.role
    chain = digest(dict(code=course.code, source=role.source.name, outcomes=outcomes(role), fit=role.fit, monitor=course.monitor, seed=course.seed, pool=(role.size, role.seed), inputs=role.inputs))
    out = {}
    for stage in SEQUENCE:
        if stage != "P3" and stage not in course.how.stages:
            continue
        if stage == "P8a" and not course.design.value or stage == "PA" and not course.design.prospective or stage == "P6w" and course.design.decoder == "states":
            continue
        use = FIRST_USE[stage]
        row = dict(stage=stage, before=chain, design={k: getattr(course.design, k) for k in use["design"]}, how={k: getattr(course.how, k) for k in use["how"]},
                   weights={k: getattr(course.how.weights, k) for k in use["weights"]},
                   epochs=None if course.epochs is None else {k: v for k, v in course.epochs.items() if k == stage or (stage == "P3" and k in ("P1", "P2", "P3"))})
        if stage == "P4":  # the first stage that reads the physical forecast
            row["physical"], row["families"] = (role.kind, role.noise), role.families
        chain = out[stage] = digest(row)
    return out


def adopt(net, state, stage):
    """Copies the parts that hold something learned by `stage`; later parts keep this arm's own fresh values."""
    own, reached = net.state_dict(), SEQUENCE.index(stage)
    for k in own:
        if SEQUENCE.index(LATE.get(k) or PART.get(k.split(".")[0], "P4")) > reached:
            continue
        if k not in state:
            raise KeyError(f"the stored {stage} result has no {k}")
        if torch.is_tensor(own[k]) and own[k].shape != state[k].shape:
            if stage == "P5a" and k.startswith("generator."):  # phase layout belongs to P5b
                continue
            raise ValueError(f"{k}: stored {tuple(state[k].shape)}, needed {tuple(own[k].shape)}")
        own[k] = state[k]
    net.load_state_dict(own)


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)

    def path(self, key):
        return self.folder / key[:2] / f"{key}.pt"

    def has(self, key):
        return self.path(key).exists()

    def load(self, key):
        for _ in range(100):  # a virus scanner may hold a new file for a moment
            try:
                return torch.load(self.path(key), weights_only=True)
            except PermissionError:
                time.sleep(0.1)
        raise PermissionError(self.path(key))

    def save(self, key, data):
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        side = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(data, side)
        for _ in range(100):
            try:
                return os.replace(side, path)
            except PermissionError:
                time.sleep(0.1)
        raise PermissionError(path)

    def lock(self, key):
        return Lock(self.path(key).with_suffix(".lock"))


class Lock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.file.close()
            raise Busy(str(self.path)) from e
        return self

    def __exit__(self, *_):
        if os.name == "nt":
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        self.file.close()
        try:
            self.path.unlink()
        except OSError:
            pass


def settings_covered(design, how, weights):
    """Names of settings that no stage claims, or that two claim."""
    out = []
    for kind, cls in (("design", design), ("how", how), ("weights", weights)):
        names = [n for s in FIRST_USE.values() for n in s[kind]]
        out += [f"{kind}.{f.name}" for f in fields(cls) if names.count(f.name) != 1 and f"{kind}.{f.name}" not in STRUCTURE]
    return out
