"""Every experiment of MDRUL from one program (V3 handbook 11, 12).

  python -m experiments.registry validate --config configs/v3.full.yaml
  python -m experiments.registry expand   --config configs/v3.full.yaml --protocol inner        writes experiments/jobs.csv
  python -m experiments.registry plan     --protocol inner --wave 1 --seeds 0                   writes the graph of stages for the workers
  python -m experiments.registry run      --stage P0 --protocol inner
  python -m experiments.registry run      --from P1 --through P9c --protocol inner --resume     one worker; a cluster job starts many
  python -m experiments.registry run      --from P10 --through P12 --protocol locked --resume
  python -m experiments.registry audit    --require-exclusion-closure
  python -m experiments.registry status

Protocols: inner = four rotations inside every outer fold; finalist = all nine; locked = nine tools predict the tenth, for frozen choices only.
Training runs inside a cluster job, or anywhere with --here for a smoke test."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG, JOBS = ROOT / "configs/v3.full.yaml", ROOT / "experiments/jobs.csv"
STAGES = ("P0", "P1", "P2", "P3", "P4", "P5a", "P5b.0", "P5b.1", "P5c", "P6a", "P6b", "P7a", "P7b", "P7c", "P8a", "P8b", "P8c", "P9a", "P9b", "P9c", "P10", "P11a", "P11b", "P12")
FOLDS, ROTATIONS = range(10), dict(inner=4, finalist=9, locked=9)

# the words of the handbook and what they mean in the code; anything else is refused
WORDS = dict(
    model={"v3.full": {}, "v3.strict": dict(anchored=False), "v21.full": None, "legacy.wp09": None},
    encoder={"E0": dict(encoder="E0"), "E1": dict(encoder="E1"), "E1high": dict(encoder="E1", ranks="high"), "E2": dict(encoder="E2")},
    adapter={"stochastic_mean": dict(adapter="stochastic"), "private_stochastic": dict(adapter="private"), "deterministic": dict(adapter="deterministic"), "linear": dict(adapter="linear")},
    graph_layers={n: dict(graph_layers=n) for n in (1, 2)} | {0: dict(graph="none")},
    gain={k: dict(gain=k) for k in ("unit", "scalar", "vector")},
    generator={"neural_adjacent": dict(generator="state"), "neural_skip": dict(generator="skip"), "tied": dict(generator="tied"), "fixed": dict(generator="fixed")},
    emission={"affine_coupling": dict(emission="coupled"), "gaussian": dict(emission="gaussian"), "gaussian_full": dict(emission="full")},
    susceptibility={"quadrature9": dict(susceptibility="nodes"), "fixed": dict(susceptibility="fixed")}
    | {f"{k}{p}": dict(susceptibility=k, latent=p) for k in ("gaussian", "flow") for p in (1, 2, 4, 8)},
    trajectory={"jump_diffusion": dict(trajectory="full"), "diffusion": dict(trajectory="diffusion"), "jumps": dict(trajectory="jumps"), "deterministic": dict(trajectory="deterministic"),
                "autoregressive": dict(trajectory="ar"), "flow_matching": dict(trajectory="flow"), "none": dict(trajectory="none")},
    decoder={f"spline{b}x{n}{e}": dict(decoder="spline", bins=b, layers=n, base=t) for b in (8, 16, 32) for n in (2, 4) for e, t in (("", "normal"), ("t5", "t5"))}
    | {k: dict(decoder=k) for k in ("lognormal", "mdn", "single", "hazard")},
    state_routing={"posterior_corrected": dict(state_routing="corrected"), "posterior": dict(state_routing="posterior"), "free": dict(state_routing="free"), "direct": dict(state_routing="direct")},
    branch_routing={"excluded_tool": dict(branch_routing="gate"), "constant": dict(branch_routing="constant"), "equal": dict(branch_routing="equal"), "latent": dict(branch_routing="latent")},
    endpoint={"prospective_absolute": dict(endpoint="prospective"), "verified_survival": dict(endpoint="verified")},
    external_filter={"none": {}},
    seeds=None)


def resolve(path=CONFIG):
    """(Settings, How, seeds) of a manifest. Every key must be there and known."""
    from dataclasses import fields

    from v3.models.mdrul import Settings, settings
    from v3.training.plan import How

    text = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    if set(text) != set(WORDS):
        raise KeyError(f"unknown keys {sorted(set(text) - set(WORDS))}, missing keys {sorted(set(WORDS) - set(text))}")
    given = {}
    for k, v in text.items():
        if k == "seeds":
            continue
        if v not in WORDS[k]:
            raise ValueError(f"{k}: {v!r} is none of {sorted(map(str, WORDS[k]))}")
        if WORDS[k][v] is None:
            raise ValueError(f"{v} is a frozen reference with a runner of its own, see `references`")
        given.update(WORDS[k][v])
    of_model = {f.name for f in fields(Settings)}
    return settings(**{k: v for k, v in given.items() if k in of_model}), How(**{k: v for k, v in given.items() if k not in of_model}), tuple(map(int, text["seeds"]))


# the configurations that are not arms of V3, and the program that runs each: one registry, and no reference is ever renamed to a V3 run
REFERENCES = dict(
    legacy=dict(id="N0", what="the unchanged WP09 pipeline with its filter", run="stored forecasts of HMM-model commit d82e40c, rescored by v21.evaluation (docs/EXPERIMENTS.md)"),
    audited=dict(id="N0", what="the audited V2.1 model", run="python -m v21.training.runs work full"),
    controls=dict(id="N0", what="constant, elapsed, lifetime and ridge controls", run="python -m v21.evaluation.studies"))


# ---- jobs --------------------------------------------------------------------------------------------------------------------------
def runs(names, protocol, seeds, folds=FOLDS):
    from v3.training.tasks import run_of

    n = ROTATIONS[protocol]
    rows = [run_of(a, s, f, f"inner{k}", n) for a in names for s in seeds for f in folds for k in range(n)]
    return rows + ([run_of(a, s, f, "refit", n) for a in names for s in seeds for f in folds] if protocol == "locked" else [])


def chosen(wave=None, names=None, light=False):
    """Arms by name or up to a wave. light: their variants with cheap teachers (v3.training.arms.LIGHT)."""
    from v3.training import arms

    rows = arms.load()
    picked = [arms.named(n) for n in names] if names else [n for n, r in rows.items() if wave is None or r["wave"] <= wave]
    if light:
        picked = [n if n.endswith(arms.LIGHT) else n + arms.LIGHT for n in picked if n != "b_uniform_teachers"]   # that arm is the light parent itself
    return list(dict.fromkeys(picked))


def eligibility(name):
    """Which part of an arm cannot act on this dataset, and why."""
    from v3.training import arms

    s, _, _ = arms.configure(name)
    if "S" in s.branches and s.branches != "PNS":
        return "structural branch not eligible on wear110: the endpoint is fitted after the end of the recording; the arm runs without it here and with it on MATWI"
    return "structural branch masked on wear110" if "S" in s.branches else ""


def jobs(protocol="inner", seeds=(0, 1, 2)):
    """One row per training: every arm in the screening rotations for seed 0, and every seed and rotation for finalists once they are named."""
    from v3.training import arms

    rows = arms.load()
    table = []
    for name, r in rows.items():
        ids = sorted({r["id"], *(a["id"] for a in r.get("also", ()))})
        for run in runs([name], protocol, seeds):
            table.append(dict(job=f"v3/{name}/s{run['seed']}/f{run['fold']}/{run['role']}of{run['rotations']}", hypotheses="+".join(ids), arm=name, also="+".join(a["name"] for a in r.get("also", ())),
                              parent=r["parent"] or "", change=r["change"], wave=r["wave"], seed=run["seed"], fold=run["fold"], role=run["role"], rotations=run["rotations"], protocol=protocol,
                              config=arms.config_sha(name), stages="P1-P9c", needs="P0" if run["role"] != "refit" else f"v3/{name}/s{run['seed']}/f{run['fold']}/inner*of{run['rotations']}",
                              eligibility=eligibility(name)))
    return table


def expand(protocol="inner", seeds=(0,), path=JOBS):
    """Writes the table of jobs; the state of each job is read from the results by `status`, not kept here."""
    table = jobs(protocol, seeds)
    path = Path(path)
    kept = []
    if path.exists():
        with path.open(encoding="utf8", newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["protocol"] != protocol]
    names = {r["job"] + r["protocol"] for r in table}
    if len(names) != len(table):
        raise ValueError("two jobs have one name")
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(kept, key=lambda r: r["job"]) + table)
    return table


# ---- what a run was -------------------------------------------------------------------------------------------------------------------
def environment():
    """Everything needed to say what a result came from: command, commit, uncommitted changes, libraries, device and switches."""
    import torch

    from v3 import device

    say = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf8", errors="replace").stdout  # noqa: E731
    diff = say("diff", "HEAD")
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in __import__("importlib.metadata").metadata.distributions())
    return dict(command=sys.argv, commit=say("rev-parse", "HEAD").strip(), changed=say("status", "--short").splitlines(), diff_sha256=hashlib.sha256(diff.encode()).hexdigest(), diff=diff,
                python=platform.python_version(), system=platform.platform(), packages=packages, torch=torch.__version__, cuda=torch.version.cuda, device=device.name(),
                deterministic=torch.are_deterministic_algorithms_enabled(), cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), threads=torch.get_num_threads(),
                job={k: v for k, v in os.environ.items() if k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION")}, time=time.strftime("%Y-%m-%d %H:%M:%S"))


def note(root, name, **more):
    """Keeps the environment of a command beside its results, one file each."""
    path = Path(root) / "notes" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}-{platform.node()}-{os.getpid()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(environment(), **more), indent=1, default=str), encoding="utf8")
    return path


def inputs_sha():
    """Hashes of the feature files that training reads."""
    from data.features import folder
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder().glob("*.npz")) if not p.name.startswith(".")}


# ---- commands --------------------------------------------------------------------------------------------------------------------------
def validate(config):
    from v3.models.mdrul import Settings
    from v3.training import arms, keys
    from v3.training.plan import How, Weights

    s, h, seeds = resolve(config)
    rows = arms.load()
    for name in rows:
        got = arms.configure(name)[0]
        __import__("v3.models.mdrul", fromlist=["settings"]).settings(**got.__dict__)
    missing = keys.uncovered(Settings, How, Weights)
    if missing:
        raise ValueError(f"settings without a stage: {missing}")
    if Path(config).resolve() == CONFIG and (s, h) != arms.configure("full")[:2]:
        raise ValueError("configs/v3.full.yaml and the arm `full` differ")
    print(f"{config}: {len(WORDS)} keys resolved, seeds {seeds}; {len(rows)} distinct arms, {sum(len(r.get('also', ())) for r in rows.values())} more names share one of them; code {keys.code()[:12]}")
    return s, h, seeds


def places(path=None):
    """{stage: kind of device}, chosen by the benchmark on the cluster. Empty: every stage where the worker runs."""
    path = Path(path or ROOT / "configs/placement.yaml")
    return yaml.safe_load(path.read_text(encoding="utf8")) or {} if path.exists() else {}


def plan_path(root, name):
    from v3.training import keys
    return Path(root) / "plans" / keys.code()[:12] / f"{name}.json.gz"


def planned(args, root, protocol):
    """The stored plan of these runs; made now if it is missing. A refit is planned once its rotations are finished."""
    from v3.training import tasks

    names = chosen(args.wave, args.arms, args.light)
    table = runs(names, protocol, args.seeds, args.folds)
    if protocol == "locked":
        done = lambda r: all((tasks.folder(dict(r, role=f"inner{k}"), root) / "done.json").exists() for k in range(r["rotations"]))  # noqa: E731
        late = [r for r in table if r["role"] == "refit" and not done(r)]
        table = [r for r in table if r["role"] != "refit" or done(r)]
        if late:
            print(f"{len(late)} refits wait for their rotations; run the same command again afterwards")
    label = hashlib.sha256(json.dumps([table, places(args.places)], sort_keys=True).encode()).hexdigest()[:12]
    path = plan_path(root, f"{protocol}-{label}")
    if path.exists():
        return tasks.read(path), path
    begun = time.time()
    got = tasks.plan(table, places(args.places), root, log=print)
    sha = tasks.write(path, got, runs=len(table), protocol=protocol)
    print(f"{len(table)} runs, {len(got)} tasks, {time.time() - begun:.0f} s: {path} {sha[:12]}")
    return got, path


def train(args):
    from v3 import device
    from v3.training import tasks

    if not (os.environ.get("SLURM_JOB_ID") or args.here):
        raise SystemExit("training belongs in a cluster job (docs/V3_RUCHE_RUNBOOK.md); --here overrides this for a smoke test")
    device.use(args.device)
    root = tasks.home()
    todo, path = planned(args, root, args.protocol)
    note(root, "work", plan=str(path))
    tasks.halt_on_signal()
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    return tasks.Worker(todo, root, say, most_s=args.minutes and args.minutes * 60, places=places(args.places)).work()


def ready(args):
    """P0: everything training needs is there and is what it was: code, features, folds, encoders; the reference numbers are reproduced."""
    from v3.training import tasks

    validate(args.config)
    got = subprocess.run([sys.executable, "-B", "scripts/build_manifest.py", "--check"], cwd=ROOT)
    if got.returncode:
        raise SystemExit("the inputs are not those of the manifest")
    print(note(tasks.home(), "P0", inputs=inputs_sha(), seeds=args.seeds))
    return 0


def closure(root, strict=True, log=print):
    """Reads every stored result and checks what it learned from: no teacher holds the tool it judges, and no stage of a run holds a tool that
    the run validates or tests on. Returns the list of violations."""
    import torch

    from v3.training import tasks

    root, bad, seen = Path(root), [], 0
    for path in sorted((root / "stages").glob("*/*.pt")):
        got = torch.load(path, map_location="cpu", weights_only=True)
        seen += 1
        if "rows" in got and got["tool"] in got["fit"]:
            bad.append(f"{path.name}: forecasts of {got['tool']} by a network that learned from it")
        if set(got.get("monitor") or ()) & set(got.get("fit") or ()):
            bad.append(f"{path.name}: a tool both trains and chooses")
        if "key" in got and got["key"] != path.stem:
            bad.append(f"{path.name}: holds {got['key'][:12]}")
    for path in sorted((root / "arms").rglob("done.json")):
        d = json.loads(path.read_text(encoding="utf8"))
        overlap = set(d["validation"]) & {*d["fit"], *d["monitor"], *d["held"]}
        if overlap:
            bad.append(f"{path.parent}: {sorted(overlap)} on both sides")
        f = path.with_name("forecasts.npz")
        if hashlib.sha256(f.read_bytes()).hexdigest() != d["sha256"]:
            bad.append(f"{f}: changed since it was written")
        if d["role"] != "refit":
            from v21.training import roles
            fit, monitor, validation = roles.rotations(d["fold"], d["rotations"])[int(d["role"][5:])]
            if (tuple(d["monitor"]), tuple(d["validation"])) != (tuple(monitor), tuple(validation)) or {*d["fit"], *d["held"]} != set(fit):
                bad.append(f"{path.parent}: not the registered rotation")
    books = sum(1 for _ in (root / "swept").glob("*.gz")) if (root / "swept").exists() else 0
    log(f"{seen} stored results and {len(list((root / 'arms').rglob('done.json')))} runs read, {books} books of removed teachers; {len(bad)} violations")
    for b in bad[:50]:
        log(b)
    if strict and bad:
        raise SystemExit(1)
    return bad


def status(args):
    from v3.training import tasks

    root = tasks.home()
    for code in sorted((root / "arms").glob("*")):
        for arm in sorted(code.glob("*")):
            print(f"{code.name} {arm.name}: {len(list(arm.glob('seed*/*/done.json')))} finished")
    for code in sorted((root / "failed").glob("*")):
        for p in sorted(code.glob("*.txt")):
            print("failed:", p.read_text(encoding="utf8").splitlines()[-1][:200], p.name)
    print(len(list((root / "stages").glob("*/*.pt"))), "stored results")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("validate", "expand", "plan", "run", "audit", "status", "sweep"))
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--protocol", choices=tuple(ROTATIONS), default="inner")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--from", dest="first", choices=STAGES)
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--resume", action="store_true", help="results that exist are always used; this says that some are expected")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--wave", type=int)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    p.add_argument("--light", action="store_true", help="the arms with cheap teachers, compared among themselves")
    p.add_argument("--places")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--minutes", type=float, help="take no new task after so many minutes")
    p.add_argument("--here", action="store_true")
    p.add_argument("--require-exclusion-closure", action="store_true")
    a = p.parse_args(argv)
    a.seeds = a.seeds or ([0] if a.protocol == "inner" else [0, 1, 2])
    if a.what == "validate":
        validate(a.config)
    elif a.what == "expand":
        resolve(a.config)
        print(f"{len(expand(a.protocol, a.seeds))} jobs in {JOBS}")
    elif a.what == "status":
        status(a)
    elif a.what in ("plan", "sweep", "audit"):
        from v3.training import tasks
        if a.what == "audit":
            closure(tasks.home(), a.require_exclusion_closure)
        else:
            got, _ = planned(a, tasks.home(), a.protocol)
            if a.what == "sweep":
                print("%d teachers removed, %d bytes" % tasks.sweep(got, tasks.home()))
    else:
        first, last = (a.stage, a.stage) if a.stage else (a.first or "P1", a.through or "P9c")
        lo, hi = STAGES.index(first), STAGES.index(last)
        if lo > hi:
            raise SystemExit(f"{first} comes after {last}")
        if lo == 0:
            ready(a)
        if lo <= STAGES.index("P9c") and hi >= 1:
            if (max(lo, 1), min(hi, STAGES.index("P9c"))) != (1, STAGES.index("P9c")):
                raise SystemExit("a worker takes the stages P1 to P9c together; it starts with whatever is missing")
            if train(a):
                return 1
        if hi >= STAGES.index("P10"):
            from v3.evaluation import locked
            return locked.run(a, STAGES[max(lo, STAGES.index("P10")): hi + 1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
