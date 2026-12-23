"""Plans many fits, packs them onto workers, resumes after an interruption.

  python -B -m training.jobs plan --wave 1 --elements 8 --name wave1       list of configurations per array element
  python -B -m training.jobs plan --noise --elements 4 --name noise         repeats of the parent with other seeds
  python -B -m training.jobs run --name wave1 --element 0 --workers 4      one array element
  python -B -m training.jobs status [--name wave1]
  python -B -m training.jobs unlock                                         after checking that no job is running

A configuration is (arm, fold, seed, rotations): its inner fits, then its refit. Refits are planned only with --refit,
because a screen reads inner results alone.
"""
import argparse
import heapq
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from data.release import ROOT
from training import refit
from training.arms import load, waves

FOLDS = range(10)


def home():
    return refit.runs() / "jobs"


def choose(wave=None, names=None, approved=False):
    """Arms of a plan. An arm marked `approval` is refused until the caller states that the owner agreed."""
    meta = waves()
    names = names or [n for n, m in meta.items() if m["wave"] == wave]
    if not names:
        raise ValueError("no arm selected")
    blocked = [n for n in names if meta[n]["approval"] and not approved]
    if blocked:
        raise PermissionError(f"these arms need the owner's approval first: {blocked}")
    return names


def seconds():
    """Measured time of one inner fit (median of finished ones), or None before the first."""
    done = [json.loads(p.read_bytes()) for p in refit.runs().rglob("inner*.json")]
    times = sorted(r["wall_s"] for r in done if not r["config_sha256"].startswith("trial"))
    return times[len(times) // 2] if times else None


def plan(names, name, elements, seeds, rotations, refits, folds=FOLDS):
    path = home() / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; a submitted plan is never changed")
    todo = [(a, k, s) for a in names for k in folds for s in seeds]
    roles = refit.inner_roles(rotations) + (["refit"] if refits else [])
    heap = [(0, i, []) for i in range(elements)]
    for c in todo:
        n, i, cs = heapq.heappop(heap)
        heapq.heappush(heap, (n + len(roles), i, [*cs, list(c)]))
    out = dict(arms=names, rotations=rotations, roles=roles, elements=[cs for _, _, cs in sorted(heap, key=lambda h: h[1])],
               fits=len(todo) * len(roles), seconds_per_fit=seconds())
    refit.write(path, out)
    return out


def call(arm, k, seed, role, rotations):
    log = home() / "logs" / f"{arm}-f{k}-{role}-s{seed}-r{rotations}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    n = os.environ.get("P14_THREADS", "2")
    env = dict(os.environ, P14_THREADS=n, OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1")
    start = time.monotonic()
    with log.open("a", encoding="utf8") as f:
        code = subprocess.call([sys.executable, "-B", "-m", "training.refit", arm, str(k), role, "--seed", str(seed),
                                "--rotations", str(rotations)], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f,
                               stderr=subprocess.STDOUT)
    print(f"{'ok    ' if code == 0 else 'FAILED'} {log.stem} {time.monotonic() - start:.0f} s", flush=True)
    return code


def run(name, element, workers, call=call):
    """Inner fits of an element side by side; a refit starts when its own inner fits have all succeeded."""
    p = json.loads((home() / f"{name}.json").read_bytes())
    failed, guard = [], threading.Lock()
    with ThreadPoolExecutor(workers) as pool:
        left = {}

        def one(c, role):
            code = call(*c, role, p["rotations"])
            with guard:
                if code:
                    failed.append((*c, role))
                    left[c] = None
                elif role != "refit" and left[c] is not None:
                    left[c] -= 1
                if role != "refit" and left[c] == 0 and "refit" in p["roles"]:
                    left[c] = None
                    return pool.submit(one, c, "refit")
        inner = [r for r in p["roles"] if r != "refit"]
        for c in map(tuple, p["elements"][element]):
            left[c] = len(inner)
        waiting = [pool.submit(one, c, r) for c in list(left) for r in inner]
        while waiting:
            after = waiting.pop(0).result()
            if after is not None:
                waiting.append(after)
    return failed


def status(name=None):
    names = [name] if name else [p.stem for p in sorted(home().glob("*.json"))]
    arms, out = load(), {}
    for n in names:
        p = json.loads((home() / f"{n}.json").read_bytes())
        rows = [(a, k, s, r) for cs in p["elements"] for a, k, s in cs for r in p["roles"]]
        config = {(a, s): refit.config_sha256(arms[a], s, p["rotations"]) for a, _, s, _ in rows}
        missing = [(a, k, s, r) for a, k, s, r in rows
                   if not refit.finished(refit.location(a, k, s, r, p["rotations"]), config[a, s])]
        out[n] = dict(done=len(rows) - len(missing), of=len(rows), missing=missing)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=("plan", "run", "status", "unlock"))
    a.add_argument("--name")
    a.add_argument("--wave", type=int)
    a.add_argument("--arms", nargs="+")
    a.add_argument("--elements", type=int, default=1)
    a.add_argument("--element", type=int, default=0)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    a.add_argument("--final", action="store_true", help="nine rotations and all finalist seeds")
    a.add_argument("--noise", action="store_true", help="only the repeats of the common parent that measure seed noise")
    a.add_argument("--refit", action="store_true")
    a.add_argument("--approved", action="store_true", help="the owner agreed to these arms; cite the decision in docs/DECISIONS.md")
    x = a.parse_args()
    s = refit.settings()
    if x.action == "plan":
        if x.noise and (x.wave or x.arms or x.final or x.refit):
            a.error("--noise plans its own registered arm and seeds")
        names, seeds = ([s["noise"]["arm"]], s["noise"]["seeds"]) if x.noise else (
            choose(x.wave, x.arms, x.approved), s["finalist_seeds" if x.final else "seeds"])
        p = plan(names, x.name, x.elements, seeds,
                 s["rotations"]["final" if x.final else "screen"], x.refit, x.folds)
        t = p["seconds_per_fit"]
        hours = "unknown until one fit is timed" if t is None else f"{p['fits'] * t / 3600:.1f} fit-hours at {t:.0f} s per fit"
        print(f"{x.name}: {p['fits']} fits on {len(p['elements'])} elements, {hours}")
    elif x.action == "run":
        failed = run(x.name, x.element, x.workers)
        print(f"{len(failed)} failed: {failed}" if failed else "all fits of this element are finished")
        sys.exit(bool(failed))
    elif x.action == "status":
        for n, v in status(x.name).items():
            print(f"{n}: {v['done']} of {v['of']} fits finished; first missing {v['missing'][:3]}")
    else:
        for p in refit.runs().rglob("*.lock"):
            print("removed", p, p.read_text())
            p.unlink()


if __name__ == "__main__":
    main()
