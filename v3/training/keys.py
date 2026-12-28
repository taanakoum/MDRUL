"""Finished stages on disk, as in `v21.training.store`: the name of a result is a hash of everything it depends on (code, role, outcomes,
seed, kind of device, and only the settings that have mattered so far), so arms share the stages in which they do not differ, a teacher of
one role is the teacher of every other role with the same tools, and any change upstream gives new names to everything after it. A stage
stores only the numbers it changed; the network is put together from the results of its chain. Many computers may work in one folder."""
import ast
import copy
import json
import os
import socket
import threading
import time
import uuid
from dataclasses import fields
from pathlib import Path

import torch

from v3 import device
from v3.dynamics import structural
from v3.training.loop import Saver
from v3.training.plan import SEQUENCE
from v21.training import store
from v21.training.store import Busy, digest  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
# they read finished networks or forecasts, or only say what runs where; no trained number depends on them
APART = ("v3/decisions", "v3/uncertainty", "v3/evaluation", "v3/training/arms.py", "v3/training/runs.py", "v3/training/tasks.py")
# the stage at which each setting first has an effect; a test checks that every setting is named exactly once
FIRST_USE = {
    "P3": dict(settings=("adapter", "reference"), how=("pretrain", "encoder", "ranks", "mix", "adapted", "extras", "learned_gap", "diagonal"), weights=()),
    "P4": dict(settings=("dropped", "graph", "graph_layers", "graph_fresh", "gain", "anchored", "without"), how=("altered", "select"),
               weights=("progression", "integrity", "robust", "diversity", "unimodal", "factors", "innovation_first", "divergence")),
    "P5a": dict(settings=(), how=(), weights=()),
    "P5b.0": dict(settings=("susceptibility", "endpoint"), how=(), weights=()),
    "P5b.1": dict(settings=("generator", "emission", "latent", "proposal", "draws", "shown"), how=("refresh",), weights=()),
    "P5c": dict(settings=(), how=(), weights=()),
    "P6a": dict(settings=(), how=(), weights=()),
    "P6b": dict(settings=(), how=("trajectory", "paths", "locations"), weights=()),
    "P7a": dict(settings=(), how=(), weights=()),
    "P7b": dict(settings=("decoder", "bins", "layers", "base", "sharing", "state_routing", "trunk", "trunk_width", "trunk_depth", "memory"), how=(),
                weights=("risk", "routing")),
    "P7c": dict(settings=("branch_routing", "branches"), how=("teacher_router", "structural_paths"), weights=()),
    "P8a": dict(settings=("utility", "interactions", "opportunities", "rejection"), how=("value_inputs", "clip"), weights=()),
    "P8b": dict(settings=("judged_by",), how=("combine", "agree_at"), weights=("neural", "moments", "revision", "agreement")),
    "P8c": dict(settings=(), how=(), weights=()),
    "P9a": dict(settings=(), how=(), weights=("classes", "sequence", "state_wear", "order", "path", "innovation")),
    "P9b": dict(settings=(), how=(), weights=()),
    "P9c": dict(settings=(), how=(), weights=())}
STRUCTURE = ("how.weights", "how.stages", "how.ceilings", "how.frozen")  # listed field by field, or already part of the chain
SIDE = "P6b"  # the wear paths branch off the chain here and join it again in P9a, or in P7c where the branch of threshold crossings reads them
# the first stage that may change a part of the network; P4 and P5a rewrite readers of numbers whose scale they set
PART = {"ref.adapters": "P3", "ref.factors": "P3", "encoders": "P3", "ref.generator": "P5a", "ref.emission": "P5a", "ref.grid": "P5b.0", "ref.filtering": "P5b.0",
        "filtering": "P5b.0", "adjust": "P5b.1", "emission": "P5b.1", "latent": "P5b.1", "personal": "P5b.1", "particles": "P5c", "ref.classes": "P6a", "ref.state_wear": "P5a",
        "ref.experts": "P4", "ref.free_gate": "P7a", "trunk": "P7b", "experts": "P7b", "routing": "P7b", "endpoint": "P7b", "router": "P7c", "utility": "P8a",
        "valuing": "P8a", "ref.tilt": "never", "ref.prospective": "never"}


def code(cache={}):  # noqa: B006  one reading per process
    """Hash of what the training code does, V2.1 parts included."""
    if "v3" not in cache:
        out = [store.code()]
        for path in sorted((ROOT / "v3").rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            if name.startswith(APART):
                continue
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                body = getattr(node, "body", None)
                if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    node.body = body[1:] or [ast.Pass()]
            out.append((name, digest(ast.dump(tree))))
        cache["v3"] = digest(out)
    return cache["v3"]


def ceilings(course, stage):
    """The lengths that matter to a stage: its own, and for the first one those of P1 to P3."""
    names = ("P1", "P2", "P3") if stage == "P3" else (stage,)
    return {k: course.how.ceiling(k) for k in names}, None if course.epochs is None else {k: course.epochs.get(k) for k in names}


def names(course):
    """{stage: name of its result}, following the stages this course runs. Needs only the facts of a course, not its network."""
    role, s, h, places = course.role, course.settings, course.how, course.places
    chain = digest(dict(code=code(), source=role.source.name, outcomes=getattr(role, "outcomes", None) or store.outcomes(role), fit=role.fit, monitor=course.monitor, held=course.held, seed=course.seed,
                        pool=(role.size, role.seed), inputs=role.inputs, families=role.families))
    out = {}
    for stage in SEQUENCE:
        if stage not in h.stages:
            continue
        use = FIRST_USE[stage]
        row = dict(stage=stage, before=chain, settings={k: getattr(s, k) for k in use["settings"]}, how={k: getattr(h, k) for k in use["how"]},
                   weights={k: getattr(h.weights, k) for k in use["weights"]}, lengths=ceilings(course, stage))
        kept = sorted(f for f in h.frozen if SEQUENCE.index(part(f)) <= SEQUENCE.index(stage))
        if kept:  # a frozen part matters from the stage on that would have trained it
            row["frozen"] = kept
        if stage == "P4":  # the first stage that may read the physical forecast
            row["physical"] = (role.kind, role.noise)
        if stage == "P5b.0":  # the reference grid only asks whether speeds differ at all
            row["settings"] = dict(row["settings"], susceptibility=s.susceptibility == "fixed")
        if stage == "P5b.1":
            row["settings"] = dict(row["settings"], susceptibility=s.susceptibility)
        if stage == "P9a":
            row["paths"] = out.get(SIDE)
        if stage == "P7c" and structural.active(course):  # the third branch answers from the wear paths
            row.update(paths=out.get(SIDE), limit=structural.limit(role))
        if stage == "P8b" and h.weights.agreement:
            row["paths"] = out.get(SIDE)
        row["device"] = places.get(stage) or device.tag()
        key = digest(row)
        out[stage] = key
        if stage != SIDE:
            chain = key
    return out


def part(name):
    """The first stage that may change this entry, or \"never\"."""
    pieces = name.split(".")
    return PART.get(".".join(pieces[:2])) or PART.get(pieces[0]) or "P4"


def same(a, b):
    """A module's state may also hold plain values, such as the tools its scales were fitted on."""
    return torch.equal(a, b) if torch.is_tensor(a) else a == b


def changes(before, net, stage):
    """The entries of the network that this stage changed. None of them may belong to a part that a later stage starts."""
    out = {k: copy.deepcopy(v) for k, v in net.state_dict().items() if not same(v, before[k])}
    late = [k for k in out if part(k) == "never" or SEQUENCE.index(part(k)) > SEQUENCE.index(stage)]
    if late:
        raise AssertionError(f"{stage} changed parts of a later stage: {late[:5]}")
    return out


def adopt(net, changed, stage):
    """Puts the stored changes of one stage into the network."""
    own = net.state_dict()
    for k, v in changed.items():
        if k not in own:
            raise KeyError(f"this arm has no {k}, which {stage} trained")
        if torch.is_tensor(v) and own[k].shape != v.shape:
            raise ValueError(f"{k}: stored {tuple(v.shape)}, needed {tuple(own[k].shape)}")
        own[k] = v
    net.load_state_dict(own)


class Lease:
    """A stage belongs to one process at a time, on whichever computer. The file is made in one step that only one process can win; its
    owner renews it every minute, and a file that nobody has renewed for `STALE` seconds belongs to a process that has died."""
    RENEW, STALE = 60.0, 900.0
    held, thread, guard = {}, None, threading.Lock()

    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def renew(cls):
        while True:
            time.sleep(cls.RENEW)
            with cls.guard:
                for path in list(cls.held):
                    try:
                        os.utime(path)
                    except OSError:  # taken over after a long pause of this process: both write the same numbers
                        cls.held.pop(path, None)

    def age(self):
        """Seconds since the last renewal, by the clock of the file system: the clocks of two computers may differ."""
        probe = self.path.with_name(f".{uuid.uuid4().hex}.now")
        probe.touch()
        try:
            return probe.stat().st_mtime - self.path.stat().st_mtime
        finally:
            probe.unlink(missing_ok=True)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                with os.fdopen(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY), "w") as f:
                    f.write(json.dumps(dict(host=socket.gethostname(), process=os.getpid(), job=os.environ.get("SLURM_JOB_ID"), task=os.environ.get("SLURM_ARRAY_TASK_ID"))))
                break
            except (FileExistsError, PermissionError) as e:
                try:
                    old = self.age() > self.STALE
                except FileNotFoundError:   # finished this moment
                    old = False
                if attempt or not old:
                    raise Busy(str(self.path)) from e
                try:
                    dead = self.path.with_name(f".{uuid.uuid4().hex}.dead")
                    os.rename(self.path, dead)   # only one process can move it away
                    dead.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
        with self.guard:
            self.held[self.path] = True
            if Lease.thread is None:
                Lease.thread = threading.Thread(target=self.renew, daemon=True)
                Lease.thread.start()
        return self

    def __exit__(self, *_):
        with self.guard:
            mine = self.held.pop(self.path, False)
        if mine:
            self.path.unlink(missing_ok=True)


class Disk(store.Store):
    """Results in a folder, readable on every device, and a side file beside each stage that is still running."""

    def __init__(self, root, *more, **named):
        if (ROOT / "vendor").resolve() in (Path(root).resolve(), *Path(root).resolve().parents):
            raise ValueError(f"{root}: nothing may be written inside the read-only submodule")
        super().__init__(root, *more, **named)

    def load(self, key):
        return device.here(super().load(key))

    def save(self, key, data):
        return super().save(key, device.on_cpu(data))

    def lock(self, key):
        return Lease(self.path(key).with_suffix(".lock"))

    def saver(self, key, name=""):
        return Saver(self.path(key).with_suffix(f".{name or 'part'}.run"))


class Memory:
    """The same interface without a folder, for tests and for small studies in one process."""

    def __init__(self):
        self.data = {}

    def has(self, key):
        return key in self.data

    def load(self, key):
        return self.data[key]

    def save(self, key, data):
        self.data[key] = copy.deepcopy(data)

    def lock(self, key):
        import contextlib

        return contextlib.nullcontext()

    def saver(self, key, name=""):
        return None


def uncovered(settings, how, weights):
    """Names of settings that no stage claims, or that two claim."""
    out = []
    for kind, cls in (("settings", settings), ("how", how), ("weights", weights)):
        listed = [n for s in FIRST_USE.values() for n in s[kind]]
        out += [f"{kind}.{f.name}" for f in fields(cls) if listed.count(f.name) != 1 and f"{kind}.{f.name}" not in STRUCTURE]
        out += [f"{kind}.{n}?" for n in listed if n not in {f.name for f in fields(cls)}]
    return out
