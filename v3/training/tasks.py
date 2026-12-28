"""All training of a set of V3 runs as one graph of stages, and the program that works through it (V3 handbook 10, 11).

A run is one arm, seed, fold and role. Its stages, and those of the teachers it learns from, are named by what they depend on (`keys`), so
equal stages of different runs are one task. `plan` writes the graph once, from facts alone. Any number of `Worker`s on any number of
computers then share it: a worker takes the ready task with the longest work behind it, keeps the network in memory and goes on with the
same chain where that costs nothing. Only what an unfinished run still needs is computed, as `make` does. Nothing here prints an error of
a validation or test tool."""
import gzip
import hashlib
import heapq
import json
import math
import os
import signal
import socket
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

from v3 import device
from v3.dynamics import structural
from v3.training import arms, cohorts, excluded, keys, loop
from v3.training.plan import SEQUENCE, TEACHER

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("monitor", "small", "severity")
# seconds of one stage of a student that stops at half its ceiling, where all processes of a computer work. Only the order of work and the
# estimates read them. configs/placement.yaml holds the measured ones (scripts/v3_bench.py).
SECONDS = {k: 60.0 for k in SEQUENCE}


def home():
    from data.features import settings
    return Path(os.environ.get("P14_RUNS_V3") or Path(settings()["cache_root"]) / "runs-v3")


# ---- which runs --------------------------------------------------------------------------------------------------------------------
def asked(doc, argv=None):
    """The runs that the command line of a study names, for an array element or one of many processes only its share."""
    import argparse

    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", help="by default every fold of the arms' dataset")
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--only", type=int, nargs="+", help="numbers of the inner roles")
    p.add_argument("--element", action="store_true", help="the fold is the number of this array element")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="every n-th run, for many processes")
    a = p.parse_args(argv)
    folds = [int(os.environ["SLURM_ARRAY_TASK_ID"])] if a.element else a.folds or cohorts.FOLDS[cohorts.shared(a.arms)[0]]
    device.use()
    return [run_of(arm, s, f, f"inner{k}", a.rotations) for arm in a.arms for s in a.seeds for f in folds for k in a.only or range(a.rotations)][a.part[0]::a.part[1]]


def run_of(arm, seed, fold, role, rotations=4):
    return dict(arm=arm, seed=int(seed), fold=int(fold), role=role, rotations=int(rotations))


def folder(run, root=None, code=None):
    """Runs of different code or devices never share a folder; nine rotations contain the first four."""
    role = run["role"] + (f"of{run['rotations']}" if run["role"] == "refit" or int(run["role"][5:]) >= 4 else "")
    return (home() if root is None else Path(root)) / "arms" / (code or keys.code())[:12] / run["arm"] / f"seed{run['seed']}" / f"outer{run['fold']}-{role}"


def medians(run, root, code=None):
    """{stage: epochs} of a refit: the median best epoch over the finished rotations, halves rounded up (handbook 10.2). Only training records
    are read, never a forecast or a score."""
    rows, n = {}, run["rotations"]
    for k in range(n):
        report = json.loads((folder(dict(run, role=f"inner{k}"), root, code) / "training.json").read_text(encoding="utf8"))
        for stage, r in report.items():
            if isinstance(r, dict) and "best_epoch" in r:
                rows.setdefault(stage, []).append(r["best_epoch"])
    if not rows or any(len(v) != n for v in rows.values()):
        raise ValueError(f"{run['arm']}: the rotations do not agree on the stages: { {k: len(v) for k, v in rows.items()} }")
    return {s: math.floor(float(np.median(v)) + 0.5) for s, v in rows.items()}


@lru_cache(maxsize=4)
def material(fold, role, rotations, seed, options):
    """(role, monitor, validation) with outcomes of the fit and monitor tools only. Shared by all arms of a worker."""
    return cohorts.material(fold, role, rotations, seed, **{k: arms.frozen(v) for k, v in json.loads(options).items()})


class Sketch:
    """What the names of stages depend on in a role, without the scales and physical fits that make a role slow to build. Shared by all arms."""

    def __init__(self, role, tools=None, monitor=()):
        from v21.training.usefulness import restrict

        for k in ("source", "kind", "noise", "size", "seed", "families", "inputs"):
            setattr(self, k, getattr(role, k))
        self.fit = role.fit if tools is None else type(role.fit)(sorted(tools))
        self.labels = role.labels if tools is None else restrict(role.labels, (*tools, *(u for u in monitor if u in role.labels.tails)), role.source.series)
        self.outcomes, self.parts = keys.store.outcomes(self), {}

    def apart(self, tools, monitor=()):
        mark = (tuple(sorted(tools)), tuple(monitor))
        if mark not in self.parts:
            self.parts[mark] = Sketch(self, tools, monitor)
        return self.parts[mark]


def sketched(role):
    if isinstance(role, Sketch):
        return role
    if not hasattr(role, "sketch"):
        role.sketch = Sketch(role)
    return role.sketch


class Facts:
    """What the names of the stages of a course depend on, without its network."""

    def __init__(self, role, monitor, settings, how, seed, epochs=None, places=None, inner=False):
        from v3.training.course import held_out
        self.role, self.held = sketched(role), ()
        if settings.branch_routing == "latent" and not inner:
            self.held = held_out(self.role.fit, seed)
            self.role = self.role.apart(tuple(u for u in self.role.fit if u not in self.held), monitor)
        self.monitor, self.settings, self.how, self.seed, self.epochs, self.places, self.inner = tuple(monitor), settings, how, seed, epochs, dict(places or {}), inner

    def without(self, u):
        return Facts(self.role.apart(tuple(v for v in self.role.fit if v != u)), (), self.settings, self.how, self.seed, dict(TEACHER), self.places, inner=True)


def facts(run, places=None, root=None, material=material):
    settings, how, options = arms.configure(run["arm"])
    data, monitor, _ = material(run["fold"], run["role"], run["rotations"], run["seed"], json.dumps(options, sort_keys=True))
    return Facts(data, monitor, settings, how, run["seed"], medians(run, root or home()) if run["role"] == "refit" else None, places)


# ---- the graph ---------------------------------------------------------------------------------------------------------------------
def grow(f, until, run, left, tasks, seen):
    """Adds the chain of one course up to `until`, and everything its stages learn from. Returns the names that the course at `until` rests on: its
    last stage, and the wear paths where a branch of the forecast reads them."""
    mark = (tuple(f.role.fit), until)
    if mark in seen:
        return seen[mark]
    names, last, side, crossing = keys.names(f), None, None, structural.active(f)
    for stage, key in names.items():
        if SEQUENCE.index(stage) > SEQUENCE.index(until):
            break
        if stage == keys.SIDE and f.inner and not crossing and SEQUENCE.index(until) < SEQUENCE.index("P9a"):
            continue                                                  # nothing this teacher does reads them
        if key not in tasks:
            before = [] if last is None else [last]
            if side and (stage == "P9a" or stage == "P7c" and crossing or stage == "P8b" and f.how.weights.agreement):
                before.append(side)
            if excluded.needs(f, stage):
                for u in f.role.fit:
                    before += grow(f.without(u), excluded.UNTIL[stage], run, tuple(sorted({*left, u})), tasks, seen)
            tasks[key] = dict(stage=stage, needs=sorted(set(before)), run=run, left=list(left), place=f.places.get(stage) or device.tag())
        if stage == keys.SIDE:
            side = key
        else:
            last = key
    seen[mark] = [last] + [side] * bool(crossing and side)
    return seen[mark]


def target(run):
    return "run/" + "/".join(str(run[k]) for k in ("arm", "seed", "fold", "role", "rotations"))


def plan(runs, places=None, root=None, material=material, log=None):
    """{name: {stage, needs, run, left, place}} of all stages of these runs and one task per run that writes its forecasts."""
    tasks = {}
    for n, run in enumerate(runs):
        f = facts(run, places, root, material)
        last = grow(f, SEQUENCE[-1], run, (), tasks, {})
        side = keys.names(f).get(keys.SIDE)
        tasks[target(run)] = dict(stage="forecasts", needs=sorted({*last, side} - {None}), run=run, left=[], place=f.places.get("forecasts") or device.tag())
        if log and (n + 1) % 100 == 0:
            log(f"{n + 1} of {len(runs)} runs, {len(tasks)} tasks")
    return tasks


def urgency(tasks, seconds=SECONDS):
    """{name: seconds of the longest chain of work that starts with this task}. Teachers learn for fixed short lengths, students for more."""
    after, out = {k: [] for k in tasks}, {}
    for k, t in tasks.items():
        for n in t["needs"]:
            after[n].append(k)
    left = {k: len(v) for k, v in after.items()}
    ready = [k for k, n in left.items() if not n]
    while ready:
        k = ready.pop()
        t = tasks[k]
        out[k] = cost(t, seconds) + max((out[a] for a in after[k]), default=0.0)
        for n in t["needs"]:
            left[n] -= 1
            if not left[n]:
                ready.append(n)
    if len(out) != len(tasks):
        raise ValueError("the plan has a circle")
    return out


def cost(t, seconds=SECONDS):
    stage = t["stage"]
    full = seconds.get(stage, 60.0)
    if not t["left"] or stage == "forecasts":
        return full
    from v3.training.plan import CEILING
    names = ("P1", "P2", "P3") if stage == "P3" else (stage,)
    return full * sum(TEACHER[n] for n in names) / (0.5 * sum(CEILING[n] for n in names))


def estimate(tasks, seconds=SECONDS, workers=None):
    """What a plan costs: {place: dict(tasks, hours of one process, hours of the computers or cards that hold them)}, and the hours that remain with
    any number of computers, because one stage waits for another."""
    out = {}
    for t in tasks.values():
        row = out.setdefault(t["place"], dict(tasks=0, process_hours=0.0))
        row["tasks"] += 1
        row["process_hours"] += cost(t, seconds) / 3600
    for place, row in out.items():
        row["device_hours"] = row["process_hours"] / (workers or {}).get(place, 1)
    return out, max(urgency(tasks, seconds).values(), default=0.0) / 3600


def write(path, tasks, **facts_):
    """The plan with the code it belongs to. Refuses to replace a different plan."""
    path = Path(path)
    data = json.dumps(dict(code=keys.code(), **facts_, tasks=tasks), sort_keys=True).encode()
    side = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    side.write_bytes(gzip.compress(data, 5, mtime=0))
    os.replace(side, path)
    return hashlib.sha256(data).hexdigest()


def read(path):
    got = json.loads(gzip.decompress(Path(path).read_bytes()))
    if got["code"] != keys.code():
        raise ValueError(f"the plan {path} was made for code {got['code'][:12]}, this is {keys.code()[:12]}: plan again")
    return got["tasks"]


# ---- the work ------------------------------------------------------------------------------------------------------------------------
class Board:
    """What is finished, known without asking the shared disk about every file: one listing at the start, then the short diaries in which every
    worker writes what it finished."""

    def __init__(self, root, code=None):
        self.root, self.code = Path(root), code or keys.code()
        self.diaries, self.read = self.root / "diaries" / self.code[:12], {}
        self.have = {p.stem for p in (self.root / "stages").glob("*/*.pt")}
        self.failed = {p.stem for p in (self.root / "failed" / self.code[:12]).glob("*.txt")}
        self.mine = self.diaries / f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}.txt"

    def say(self, name, good=True):
        (self.have if good else self.failed).add(name if good else keys.digest(name))
        self.diaries.mkdir(parents=True, exist_ok=True)
        with self.mine.open("a", encoding="utf8", newline="\n") as f:
            f.write(("+" if good else "-") + name + "\n")

    def look(self):
        """Reads what the others wrote since the last look."""
        for p in self.diaries.glob("*.txt"):
            size = p.stat().st_size
            if p == self.mine or size == self.read.get(p.name, 0):
                continue
            with p.open("rb") as f:
                f.seek(self.read.get(p.name, 0))
                data = f.read()
            whole = data[: data.rfind(b"\n") + 1]                       # a line may be half written
            self.read[p.name] = self.read.get(p.name, 0) + len(whole)
            for line in whole.decode().splitlines():
                (self.have.add if line[0] == "+" else lambda n: self.failed.add(keys.digest(n)))(line[1:])

    def bad(self, name):
        return keys.digest(name) in self.failed


def wanted(tasks, have, goals=None):
    """The unfinished tasks that an unfinished run still waits for."""
    out, stack = set(), [k for k in (goals or [k for k, t in tasks.items() if t["stage"] == "forecasts"])]
    while stack:
        k = stack.pop()
        if k in have or k in out:
            continue
        out.add(k)
        stack.extend(tasks[k]["needs"])
    return out


class Worker:
    def __init__(self, tasks, root=None, log=print, material=material, seconds=SECONDS, look_s=20.0, disk=None, most_s=None, places=None):
        """most_s: stop taking tasks after so many seconds. The signal of the cluster stops the running stage at its next epoch."""
        self.tasks, self.root, self.log, self.material = tasks, home() if root is None else Path(root), log, material
        self.disk = keys.Disk(self.root / "stages") if disk is None else disk
        self.board, self.look_s, self.most_s, self.places = Board(self.root), look_s, most_s, places
        for k, t in tasks.items():
            if t["stage"] == "forecasts" and (folder(t["run"], self.root) / "done.json").exists():
                self.board.have.add(k)
        self.first, self.now, self.course, self.spent, self.full = urgency(tasks, seconds), None, None, {}, 0

    def ready(self):
        """Tasks that can start here, the most urgent first; also how many unfinished ones there are at all."""
        have, todo = self.board.have, wanted(self.tasks, self.board.have)
        rows = [(-self.first[k], k) for k in todo if self.tasks[k]["place"] == device.tag() and not self.board.bad(k) and all(n in have for n in self.tasks[k]["needs"])]
        heapq.heapify(rows)
        return rows, len(todo)

    def same(self, t):
        return (json.dumps(t["run"], sort_keys=True), tuple(t["left"]))

    def built(self, t):
        """The course of a task, kept while its chain goes on."""
        from v3.training.course import Course, apart

        if self.now != self.same(t):
            run = t["run"]
            settings, how, options = arms.configure(run["arm"])
            data, monitor, self.others = self.material(run["fold"], run["role"], run["rotations"], run["seed"], json.dumps(options, sort_keys=True))
            epochs = medians(run, self.root) if run["role"] == "refit" else None
            say = lambda m: self.log(f"{run['arm']} s{run['seed']} f{run['fold']} {run['role']} {m}")  # noqa: E731
            if t["left"]:
                data, held = parted_for_teachers(data, monitor, settings, run["seed"])
                self.course = Course(apart(data, tuple(u for u in data.fit if u not in t["left"])), (), settings, how, run["seed"], dict(TEACHER), lambda *_: None, self.disk, inner=True,
                                     places=self.places)
            else:
                self.course = Course(data, monitor, settings, how, run["seed"], epochs, say, self.disk, places=self.places)
            self.now = self.same(t)
        return self.course

    def do(self, k):
        t = self.tasks[k]
        course = self.built(t)
        if t["stage"] == "forecasts":
            with self.disk.lock(keys.digest(k)):
                finish(course, self.others, t["run"], self.root, self.log)
            return
        if course.keys[t["stage"]] != k:
            raise AssertionError(f"{t['stage']} of this course is {course.keys[t['stage']][:12]}, the plan says {k[:12]}")
        if t["stage"] == keys.SIDE:
            course.run("P6a", side=False)
            course.paths()
        else:
            course.run(t["stage"], side=False)

    def work(self):
        """Until everything is finished, waits for others, or the time is over. Returns the number of failed tasks."""
        begun, bad, looked = time.monotonic(), 0, 0.0
        while not (loop.Saver.halt or self.root.joinpath("stop").exists()):
            if self.most_s and time.monotonic() - begun > self.most_s:
                break
            if time.monotonic() - looked > self.look_s:
                self.board.look()
                looked = time.monotonic()
            rows, left = self.ready()
            if not rows:
                if not left or not self.board_moves():
                    break
                continue
            for k in self.order(rows):
                state = self.attempt(k)
                bad += state == "failed"
                if state != "busy":
                    break
            else:                                                     # others hold every ready task
                time.sleep(min(self.look_s, 5.0))
                self.board.look()
        self.log(f"worker ends after {(time.monotonic() - begun) / 60:.1f} min: { {k: round(v / 60, 1) for k, v in self.spent.items()} } min per stage, {bad} failed")
        return bad

    def board_moves(self):
        """Nothing is ready here. Waits while another worker can still finish something; says no when nobody holds a task."""
        for _ in range(3):
            before = len(self.board.have) + len(self.board.failed)
            time.sleep(self.look_s)
            self.board.look()
            if len(self.board.have) + len(self.board.failed) != before:
                return True
        return any(time.time() - p.stat().st_mtime < keys.Lease.STALE for p in (self.root / "stages").glob("*/*.lock"))

    def order(self, rows):
        """The next stage of the course in memory comes first unless something much more urgent waits: loading a chain costs seconds only."""
        rows = sorted(rows)
        mine = [r for r in rows if self.same(self.tasks[r[1]]) == self.now]
        if mine and -mine[0][0] >= 0.5 * -rows[0][0]:
            rows = mine[:1] + [r for r in rows if r is not mine[0]]
        return [k for _, k in rows[:200]]

    def attempt(self, k):
        t, begun = self.tasks[k], time.monotonic()
        if t["stage"] == "forecasts":
            if (folder(t["run"], self.root) / "done.json").exists():
                self.board.have.add(k)
                return "done"
        elif self.disk.has(k):
            self.board.have.add(k)
            return "done"
        elif isinstance(self.disk, keys.Disk) and self.disk.lock(k).path.exists() and not stale(self.disk.lock(k).path):
            return "busy"
        try:
            self.do(k)
        except keys.Busy:
            self.now = None
            return "busy"
        except loop.Halt:
            return "halted"
        except Exception as e:  # noqa: BLE001  the record of the failure is the point
            self.now = self.course = None
            if out_of_memory(e) and self.full < 5:                    # the neighbours on this card were too large just now; the stage is not to blame
                self.full += 1
                self.log(f"{t['stage']}: the card is full ({self.full}); the stage starts again later")
                e.__traceback__ = None
                free_card()
                time.sleep(min(self.look_s, 5.0) * (1 + os.getpid() % 7))
                return "busy"
            path = self.root / "failed" / self.board.code[:12] / f"{keys.digest(k)}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(task=k, **t), sort_keys=True) + "\n" + f"{socket.gethostname()} {device.name()} job {os.environ.get('SLURM_JOB_ID')}\n" + traceback.format_exc(), encoding="utf8")
            self.board.say(k, good=False)
            self.log(f"{t['stage']} of {t['run']} without {t['left']} failed: {traceback.format_exc().splitlines()[-1]}")
            return "failed"
        self.board.say(k)
        self.full = 0
        self.spent[t["stage"]] = self.spent.get(t["stage"], 0.0) + time.monotonic() - begun
        return "done"


def out_of_memory(e):
    import torch
    return isinstance(e, torch.cuda.OutOfMemoryError)


def free_card():
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stale(path):
    try:
        return time.time() - path.stat().st_mtime > keys.Lease.STALE
    except FileNotFoundError:
        return False


def parted_for_teachers(data, monitor, settings, seed):
    """The role whose tools teachers are taken from: the same one that the student learns from."""
    from v3.training.course import parted
    return parted(data, monitor, settings, seed)


def views():
    from v21.evaluation import records
    out = {}
    for s in SUITES:
        out.update(records.views(s))
    return out


@lru_cache(maxsize=1)
def provenance():
    """What this process computes with (handbook 11, "Run manifest"). changes_sha256: of the uncommitted changes to tracked files, None where there are none."""
    import platform
    import subprocess
    import sys

    import torch

    digest = lambda name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()  # noqa: E731
    try:
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=ROOT, capture_output=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        diff = b"unknown"
    return dict(command=" ".join([Path(sys.argv[0]).name, *sys.argv[1:]]), python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                deterministic=torch.are_deterministic_algorithms_enabled(), threads=torch.get_num_threads(), lock_sha256=digest("requirements.lock"),
                manifest_sha256=digest("manifest.json"), changes_sha256=hashlib.sha256(diff).hexdigest() if diff else None,
                job={k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION") if k in os.environ})


def finish(course, tools, run, root, log=print, specs=None):
    """Writes the forecasts of the tools whose outcomes the role does not hold, and the record of the training."""
    import torch

    from v21.evaluation import records as files
    from v21.training.runs import commit
    from v3.evaluation import records

    out, begun = folder(run, root), time.time()
    if (out / "done.json").exists():
        return out
    course.run(side=True)
    out.mkdir(parents=True, exist_ok=True)
    settings, how, options = arms.configure(run["arm"])
    header = dict(run, model="v3", config=arms.config_sha(run["arm"]), code=keys.code(), commit=commit(), fit=course.role.fit, held=course.held, monitor=course.monitor, validation=tools,
                  keys=course.keys, places={k: course.places.get(k, device.tag()) for k in course.keys}, settings=repr(settings), how=repr(how), options=options, epochs=course.epochs, device=device.name(), torch=torch.__version__, source=course.role.source.name, made_with=provenance())
    path = out / "forecasts.npz"
    if path.exists():                                                 # the job ended between the two files
        path.unlink()
    header["sha256"] = files.write(path, header, records.forecasts(course, tools, specs or views(), device.batch(4, 24)))
    (out / "training.json").write_text(json.dumps(course.report, default=float), encoding="utf8")
    parameters = {}
    for n, p in course.net.named_parameters():
        parameters[n.split(".")[0]] = parameters.get(n.split(".")[0], 0) + p.numel()
    side = out / "done.tmp"
    side.write_text(json.dumps(dict(header, minutes=round((time.time() - begun) / 60, 2), parameters=parameters, finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, default=str), encoding="utf8")
    os.replace(side, out / "done.json")
    log(f"{run['arm']} s{run['seed']} f{run['fold']} {run['role']}: finished")
    return out


def sweep(tasks, root, keep=False):
    """Removes the weights of teachers that no unfinished run waits for. Their reports go to one file first: a file per stage would exceed the
    number of files a cluster allows, and any of them can be computed again from its name. Returns (removed, bytes)."""
    import torch

    root = Path(root)
    disk, board = keys.Disk(root / "stages"), Board(root)
    done = {k for k, t in tasks.items() if t["stage"] == "forecasts" and (folder(t["run"], root) / "done.json").exists()}
    have = board.have | done
    needed = set()
    for k in wanted(tasks, have):
        needed.update(tasks[k]["needs"])
        # a stage is put together from its whole chain, so the chain of everything still needed stays
    stack = list(needed)
    while stack:
        for n in tasks[stack.pop()]["needs"]:
            if n not in needed:
                needed.add(n)
                stack.append(n)
    gone = [k for k, t in tasks.items() if t["left"] and k in board.have and k not in needed]
    if keep or not gone:
        return len(gone), sum(disk.path(k).stat().st_size for k in gone)
    size, book = 0, root / "swept" / f"{time.time_ns()}.jsonl.gz"
    book.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(book, "wt", encoding="utf8") as f:
        for k in gone:
            got = torch.load(disk.path(k), map_location="cpu", weights_only=True)
            f.write(json.dumps(dict(name=k, stage=got["stage"], fit=got["fit"], sha256=hashlib.sha256(disk.path(k).read_bytes()).hexdigest(), report=got["report"]), default=float) + "\n")
    for k in gone:
        size += disk.path(k).stat().st_size
        disk.path(k).unlink()
    return len(gone), size


def again(root, code=None):
    """Failed stages may be tried again: their records move to a folder of their own and are kept. Returns how many. Not while anybody works."""
    if any(not stale(p) for p in (Path(root) / "stages").glob("*/*.lock")):
        raise RuntimeError("workers are running (or stopped less than 15 minutes ago without a word); wait until they have ended")
    place = Path(root) / "failed" / (code or keys.code())[:12]
    rows = sorted(place.glob("*.txt"))
    if rows:
        kept = place / f"tried-{time.strftime('%Y%m%d-%H%M%S')}"
        kept.mkdir(parents=True)
        for p in rows:
            p.rename(kept / p.name)
        for p in (Path(root) / "diaries" / (code or keys.code())[:12]).glob("*.txt"):     # a worker that reads them later would believe the failure again
            text = p.read_text(encoding="utf8")
            p.write_text("".join(line + "\n" for line in text.splitlines() if not line.startswith("-")), encoding="utf8", newline="\n")
    return len(rows)


def halt_on_signal():
    """The cluster warns a job before it ends it; the running stage is then written down at the end of its epoch."""
    def told(*_):
        loop.Saver.halt = True
    for name in ("SIGUSR1", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), told)
