"""How long the stages of V3 take on one kind of device, alone and with several processes side by side, and what follows for the placement.

  python -B scripts/v3_bench.py crowd --workers N [--threads T] [--arm full] [--label mps]     N equal processes, stage by stage together
  python -B scripts/v3_bench.py choose                                                         table of all measurements and a proposal

`crowd` runs the real role of fold 0, rotation 0 through every stage with few updates and measures each update, each reading of the monitor and
the work around them. Nothing is stored but these times: the networks are useless, and no error of a validation or test tool is computed. In
place of a teacher the network itself makes the rows; that costs what a teacher's rows cost, and the teacher's own stages are ordinary stages.

`choose` writes `<runs>/bench/placement.yaml`: the device of every stage, the number of processes per card and the seconds of a stage that
only the order of work reads. It becomes active when the owner has seen it and it is committed as configs/placement.yaml. A stage has
one device in every arm, so no comparison between arms ever mixes two kinds of hardware."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

UPDATES, READINGS = 3, 1
LIMITS = dict(v100=dict(devices=8, partition="gpu", cpus=10), a100=dict(devices=4, partition="gpua100", cpus=8), cpu=dict(devices=1000, partition="cpu_med", cpus=1))


def home():
    from v3.training import tasks
    return tasks.home() / "bench"


def meet(place, name, n, k, limit=1800):
    """Waits until all n processes have arrived at this point, so that each stage is measured under n equal loads."""
    (place / f"{name}.{k}").touch()
    until = time.time() + limit
    while len(list(place.glob(f"{name}.*"))) < n:
        if (place / "broken").exists() or time.time() > until:
            raise SystemExit("another process of the benchmark ended early")
        time.sleep(0.05)


def finite(got):
    score = got[0] if isinstance(got, tuple) else got
    return score if math.isfinite(score) else 0.0


def one(a):
    """One process: every stage with UPDATES updates per epoch and one epoch; the times go to a file."""
    from unittest import mock

    from v3 import device
    device.use(a.device, a.threads)
    import torch

    from v3.training import arms, excluded, keys, loop, tasks
    from v3.training.course import Course
    from v3.training.plan import SEQUENCE, How

    place, card = Path(a.place), device.kind() == "cuda"
    sync = torch.cuda.synchronize if card else lambda: None
    seen, real = {}, loop.run

    def timed(book, f):
        def go(*x, **k):
            sync()
            begun = time.perf_counter()
            out = f(*x, **k)
            book.append(time.perf_counter() - begun)
            return out
        return go

    def run(name, root, allowed, step, per_epoch, ceiling, monitor=None, *more, **named):
        row = seen[name] = dict(per_epoch=per_epoch, steps=[], monitor=[], ceiling=ceiling)
        begun = time.perf_counter()
        named.update(epochs=None if monitor is not None else 1, saver=None)
        watch = None if monitor is None else timed(row["monitor"], lambda: finite(monitor()))
        named["accept"] = None                                                   # nothing here is trained long enough to be judged
        # the first update also prepares what the stage reads; `timed` measures the forward pass, the rest of an update is the remainder
        out = real(name, root, allowed, timed(row["steps"], step), min(UPDATES, per_epoch), 1, watch, *more, **named)
        sync()
        row.update(loop=time.perf_counter() - begun, updates=out["updates"])
        return out

    def rows_of(course, u, until, make, name, specs, judge=None):
        """The rows of an excluded tool, made by the network itself: the same forward passes, no teacher."""
        items = [course.item(u, s) for s in specs[: device.batch(*excluded.CHUNK)]]
        with torch.no_grad():
            return make(course, items, lambda n, items: excluded.outcomes(items, u, course.role.labels, n), course)

    settings, how, options = arms.configure(a.arm)
    begun = time.perf_counter()
    data, monitor, _ = tasks.material(0, "inner0", 4, 0, json.dumps(options, sort_keys=True))
    how = How(**{**how.__dict__, "ceilings": tuple((n, 1) for n in ("P1", "P2", "P3", *SEQUENCE[1:]))})
    out = dict(arm=a.arm, workers=a.workers, label=a.label, device=device.name(), tag=device.tag(), threads=a.threads, code=keys.code(), job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__)
    with mock.patch.object(loop, "run", run), mock.patch.object(excluded, "rows_of", rows_of):
        c = Course(data, monitor, settings, how, 0, log=lambda *_: None, disk=keys.Memory())
        out["build"] = time.perf_counter() - begun
        out["stages"] = {}
        for stage in SEQUENCE:
            if stage not in c.keys:
                continue
            meet(place, stage, a.workers, a.k)
            sync()
            begun = time.perf_counter()
            if stage == keys.SIDE:
                c.paths()
            else:
                c.run(stage, side=False)
            sync()
            out["stages"][stage] = dict(whole=time.perf_counter() - begun, loops={k: seen.pop(k) for k in list(seen)}, peak_mb=torch.cuda.max_memory_reserved() / 2**20 if card else None)
            if card:
                torch.cuda.reset_peak_memory_stats()
            try:
                import resource
                out["memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            except ImportError:
                pass
            side = place / f"done-{a.k}.tmp"                                      # after every stage: a measurement that is cut short keeps what it has
            side.write_text(json.dumps(out), encoding="utf8")
            os.replace(side, place / f"done-{a.k}.json")


def crowd(a):
    name = "-".join(str(x) for x in (os.environ.get("SLURM_JOB_ID", "here"), a.arm, a.workers, a.threads, a.label or "plain"))
    place = home() / name
    place.mkdir(parents=True, exist_ok=False)
    run = [subprocess.Popen([sys.executable, "-B", "-W", "ignore", __file__, "one", "--workers", str(a.workers), "--threads", str(a.threads), "--arm", a.arm, "--label", a.label,
                             "--place", str(place), "--k", str(k), *(["--device", a.device] if a.device else [])], cwd=ROOT) for k in range(a.workers)]
    bad = 0
    while run:
        for p in list(run):
            if p.poll() is not None:
                run.remove(p)
                if p.returncode:
                    bad += 1
                    (place / "broken").touch()
        time.sleep(0.5)
    print(f"{name}: {len(list(place.glob('done-*.json')))} of {a.workers} finished")
    return bad


# ---- reading the measurements ----------------------------------------------------------------------------------------------------------
def stage_seconds(row, epochs):
    """(preparation, seconds of the given epochs) of one measured stage. The first update is left out where there are others."""
    prepare, total = row["whole"], 0.0
    for name, r in row["loops"].items():
        prepare -= r["loop"]
        rest = max(0.0, r["loop"] - sum(r["steps"]) - sum(r["monitor"]))         # backward pass, optimizer, copies
        steps = r["steps"][1:] or r["steps"]
        update = sum(steps) / max(1, len(steps)) + rest / max(1, r["updates"])
        reading = sum(r["monitor"]) / max(1, len(r["monitor"]))
        prepare += max(0.0, r["steps"][0] - update) if r["steps"] else 0.0
        total += epochs[name] * (r["per_epoch"] * update + reading)
    return max(0.0, prepare) + total


def read(root):
    """Measurements of which every process has written something. A stage counts if all of them finished it."""
    out = []
    for place in sorted(Path(root).glob("*")):
        rows = [json.loads(p.read_text(encoding="utf8")) for p in sorted(place.glob("done-*.json"))]
        if rows and len(rows) == rows[0]["workers"]:
            both = set.intersection(*(set(r["stages"]) for r in rows))
            for r in rows:
                r["stages"] = {s: v for s, v in r["stages"].items() if s in both}
            if both:
                out.append(rows)
    return out


def throughput(rows, epochs):
    """{stage: seconds of wall time per finished stage when all processes of this measurement work}"""
    n, out = len(rows), {}
    for stage in rows[0]["stages"]:
        out[stage] = sum(stage_seconds(r["stages"][stage], epochs) for r in rows) / n / n
    return out


def choose(a):
    import yaml

    from v3.training.plan import CEILING, SEQUENCE

    got = read(home())
    if not got:
        raise SystemExit("no finished measurement")
    codes = {r[0]["code"] for r in got}
    if len(codes) > 1:
        raise SystemExit(f"measurements of {len(codes)} different versions of the code; move the old ones away")
    epochs = {k: v / 2 for k, v in CEILING.items()}      # stages usually stop near half of their ceiling; the same guess on every device
    every = [s for s in SEQUENCE if any(s in r[0]["stages"] for r in got)]
    common = [s for s in every if all(s in r[0]["stages"] for r in got)]          # measurements are compared by the stages that all of them have
    if not common:
        raise SystemExit("the measurements share no stage")
    chain = lambda t: sum(t[s] for s in common)  # noqa: E731
    best, seconds, table, each = {}, {}, [], {}
    for rows in got:
        r0 = rows[0]
        t = throughput(rows, epochs)
        peak = max((max((s["peak_mb"] or 0) for s in r["stages"].values()) for r in rows), default=0)
        each.setdefault(r0["tag"], []).append((r0, t))
        table.append((r0["tag"], r0["workers"], r0["threads"], r0["label"], chain(t), sum(r.get("memory_mb", 0) for r in rows), peak * len(rows), t))
        if r0["tag"] not in best or chain(t) < chain(best[r0["tag"]][1]):
            best[r0["tag"]] = (r0, dict(t))
    for tag, (r0, t) in best.items():                                            # a stage that the best one did not reach: from the next best that did
        for s in every:
            if s not in t:
                times = [o[s] for _, o in sorted(each[tag], key=lambda m: chain(m[1])) if s in o]
                if not times:
                    raise SystemExit(f"{s} was never measured on {tag}: run its bench again")
                t[s] = times[0]
    stages = every
    if len(common) < len(every):
        print(f"some measurements were cut short; `chain` counts only {', '.join(common)}")
    print("minutes per complete chain of one course, stages at half their ceilings, all processes working")
    print(f"{'device':8}{'procs':>6}{'thr':>4} {'label':8}{'chain':>8}{'RAM GB':>8}{'card GB':>8}  " + "".join(f"{s:>7}" for s in stages))
    for tag, n, thr, label, whole, ram, peak, t in sorted(table):
        print(f"{tag:8}{n:>6}{thr:>4} {label:8}{whole / 60:>8.1f}{ram / 1024:>8.1f}{peak / 1024:>8.1f}  " + "".join(f"{t[s]:>7.1f}" if s in t else f"{'-':>7}" for s in stages))
    card = min((k for k in best if k != "cpu"), key=lambda k: chain(best[k][1]) / LIMITS.get(k, dict(devices=4))["devices"], default=None)
    places, worth = {}, {}
    # a card comes with processors of its own: a stage goes there only if the card does more than those would
    least = LIMITS.get(card, dict(cpus=8))["cpus"] if card else 0
    for s in stages:
        # one processor for one stage, against the share of a card: `throughput` of a card is per card, of processors per whole measurement
        cpu = best["cpu"][1][s] * best["cpu"][0]["workers"] * best["cpu"][0]["threads"] if "cpu" in best else float("inf")
        gpu = best[card][1][s] if card else float("inf")
        worth[s] = cpu / gpu if card else 0.0
        places[s] = card if worth[s] > least else "cpu"
        r0, t = best[places[s]]
        seconds[s] = round(t[s] * r0["workers"], 1)
    out = dict(places=dict(places, forecasts=places[stages[-1]]), seconds=seconds, workers={k: v[0]["workers"] for k, v in best.items()}, mps={k: v[0]["label"] == "mps" for k, v in best.items()}, code=codes.pop()[:12])
    path = home() / "placement.yaml"
    path.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf8")
    if card:
        print(f"processors that one {card} replaces, stage by stage: " + ", ".join(f"{s} {w:.1f}" for s, w in worth.items()))
        print(f"it comes with {least} processors, so it gets the stages where it replaces more than that")
    print(f"proposal in {path}:\n" + path.read_text(encoding="utf8"))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("crowd", "one", "choose"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--arm", default="full@light")
    p.add_argument("--label", default="")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--place")
    p.add_argument("--k", type=int, default=0)
    a = p.parse_args()
    return dict(crowd=crowd, one=one, choose=choose)[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
