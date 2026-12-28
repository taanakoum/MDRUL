"""Every experiment of MDRUL from one program (V3 handbook 11, 12).

  python -m experiments.registry validate --config configs/v3.full.yaml
  python -m experiments.registry expand   --config configs/v3.full.yaml --protocol inner        writes experiments/jobs.csv
  python -m experiments.registry plan     --protocol inner --wave 1 --seeds 0                   writes the graph of stages for the workers
  python -m experiments.registry run      --stage P0 --protocol inner
  python -m experiments.registry run      --from P1 --through P9c --protocol inner --resume     one worker; a cluster job starts many
  python -m experiments.registry run      --from P10 --through P12 --protocol locked --resume
  python -m experiments.registry audit    --require-exclusion-closure
  python -m experiments.registry status
  python -m experiments.registry retry                                                          failed stages may be tried again
  python -m experiments.registry sweep    --wave 3                                              removes teachers that nothing waits for
  python -m experiments.registry score    --wave 1 --part 0 8                                   tables of scores, not shown
  python -m experiments.registry lock     --protocol locked --arms A B --reason "..."          names the finalists before P12
  python -m experiments.registry collect                                                        one archive of what is new
  python -m experiments.registry unpack   ARCHIVE                                               on the laptop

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
PROTOCOLS = ("inner", "finalist", "locked")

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
def runs(names, protocol, seeds, folds=None):
    """Folds and rotations are those of the dataset that an arm is about; folds: only these of them."""
    from v3.training import cohorts
    from v3.training.tasks import run_of

    def of(a):
        d = cohorts.of(a)[0]
        return [f for f in cohorts.FOLDS[d] if folds is None or f in folds], cohorts.ROTATIONS[d][protocol]
    size = {a: of(a) for a in names}
    rows = [run_of(a, s, f, f"inner{k}", size[a][1]) for a in names for s in seeds for f in size[a][0] for k in range(size[a][1])]
    return rows + ([run_of(a, s, f, "refit", size[a][1]) for a in names for s in seeds for f in size[a][0]] if protocol == "locked" else [])


def chosen(wave=None, names=None, light=False, dataset="nonastreda"):
    """Arms by name, or those of a dataset up to a wave. light: their variants with cheap teachers (v3.training.arms.LIGHT)."""
    from v3.training import arms, cohorts

    rows = arms.load()
    picked = [arms.named(n) for n in names] if names else [n for n, r in rows.items() if (wave is None or r["wave"] <= wave) and cohorts.of(n)[0] == dataset]
    if light:
        picked = [n if n.endswith(arms.LIGHT) else n + arms.LIGHT for n in picked if n != "b_uniform_teachers"]   # that arm is the light parent itself
    gone = {n: w for n in picked if (w := waits(n))}
    if gone:
        raise SystemExit(f"these arms cannot run yet, their data are not here: {gone}")
    return list(dict.fromkeys(picked))


def waits(name):
    """The datasets that an arm needs and that are not here."""
    from v3.training import cohorts, domains

    return domains.blocked(cohorts.of(name)[0]) if cohorts.of(name)[0] in cohorts.HOLDOUTS else []


def eligibility(name):
    """Which part of an arm cannot act on its endpoint, and why."""
    from v3.training import arms, cohorts

    s, _, _ = arms.configure(name)
    if (gone := waits(name)):
        return f"waits for the release of {', '.join(gone)}, which is not here; the protocol runs on made-up datasets (tests/test_v3_domains.py)"
    if "S" not in s.branches or cohorts.of(name)[1] in ("wear200", "wear110"):
        return ""
    why = "the end of a recording is no wear limit" if cohorts.of(name)[0] == "matwi" else "the 110 um of this endpoint are read off a curve fitted to the whole recording, the source declares no limit"
    return f"the structural branch may not answer: {why}; its law is stored as a diagnostic, and the arms matwi_wear200* use it"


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


def placement(path=None):
    """What the benchmark on the cluster found (scripts/v3_bench.py): places {stage: kind of device}, seconds {stage: ...}, workers {kind of
    device: processes on one card or node}. Without the file every stage is computed where the worker runs."""
    from v3.training import tasks

    path = Path(path or ROOT / "configs/placement.yaml")
    got = (yaml.safe_load(path.read_text(encoding="utf8")) or {}) if path.exists() else {}
    unknown = set(got.get("places", {})) - {*tasks.SEQUENCE, "forecasts"}
    if unknown:
        raise ValueError(f"{path}: unknown stages {sorted(unknown)}")
    return dict(places=got.get("places", {}), seconds={**tasks.SECONDS, **got.get("seconds", {})}, workers=got.get("workers", {}), measured=bool(got.get("seconds")))


def places(path=None):
    return placement(path)["places"]


def plan_path(root, name):
    from v3.training import keys
    return Path(root) / "plans" / keys.code()[:12] / f"{name}.json.gz"


def planned(args, root, protocol):
    """The stored plan of these runs; made now if it is missing. A refit is planned once its rotations are finished."""
    from v3.training import tasks

    names = chosen(args.wave, args.arms, args.light, args.dataset)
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
    p = placement(args.places)
    return tasks.Worker(todo, root, say, most_s=args.minutes and args.minutes * 60, places=p["places"], seconds=p["seconds"]).work()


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
            from v3.training import cohorts
            fit, monitor, validation = cohorts.rotations(cohorts.of(d["arm"])[0], d["fold"], d["rotations"])[int(d["role"][5:])]
            if (tuple(d["monitor"]), tuple(d["validation"])) != (tuple(monitor), tuple(validation)) or {*d["fit"], *d["held"]} != set(fit):
                bad.append(f"{path.parent}: not the registered rotation")
    books = sum(1 for _ in (root / "swept").glob("*.gz")) if (root / "swept").exists() else 0
    log(f"{seen} stored results and {len(list((root / 'arms').rglob('done.json')))} runs read, {books} books of removed teachers; {len(bad)} violations")
    for b in bad[:50]:
        log(b)
    if strict and bad:
        raise SystemExit(1)
    return bad


# ---- between the cluster and the laptop -------------------------------------------------------------------------------------------------
KEEP = ("arms", "scores", "locked", "failed", "notes", "swept", "bench", "plans")    # everything that is read afterwards; the networks stay on the cluster


def collect(root, log=print):
    """One archive with every result file that is new or changed since the last archive, and the checksum of each. Returns its path or None."""
    import io
    import tarfile

    root = Path(root)
    packs = root / "packs"
    packs.mkdir(parents=True, exist_ok=True)
    seen = {}
    for p in sorted(packs.glob("*.json")):
        seen.update(json.loads(p.read_text(encoding="utf8")))
    files = [p for k in KEEP for p in sorted((root / k).rglob("*")) if p.is_file() and not p.name.endswith((".tmp", ".lock"))]
    files += [p for p in (root / "exposure.md",) if p.exists()]
    ready = lambda p: p.parts[len(root.parts)] != "arms" or (p.parent / "done.json").exists()  # noqa: E731  a run that is being written waits
    sums = {}
    for p in files:
        if ready(p):
            n, h = p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()
            if seen.get(n) != h:
                sums[n] = h
    if not sums:
        log("nothing new since the last archive")
        return None
    name = f"mdrul-v3-{time.strftime('%Y%m%d-%H%M%S')}"
    side = packs / f"{name}.tmp"
    with tarfile.open(side, "w") as tar:
        listed = json.dumps(sums, indent=0).encode()
        info = tarfile.TarInfo("sha256.json")
        info.size = len(listed)
        tar.addfile(info, io.BytesIO(listed))
        for n in sums:
            tar.add(root / n, n)
    out = packs / f"{name}.tar"
    side.replace(out)
    with out.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (packs / f"{name}.tar.sha256").write_text(f"{digest}  {out.name}\n", encoding="utf8", newline="\n")
    (packs / f"{name}.json").write_text(json.dumps(sums), encoding="utf8")
    log(f"{len(sums)} files, {out.stat().st_size / 2**20:.0f} MB: {out}")
    return out


def unpack(path, root, ledger=ROOT / "docs/V3_DATA_EXPOSURE.md", log=print):
    """Puts an archive of `collect` into the results folder here. Every file is checked; one that is here with other contents is never replaced,
    a second failure or measurement of the same name is put beside the first. Lines of the exposure ledger are added to the one in docs."""
    import tarfile

    path, root, new, same = Path(path), Path(root), 0, 0
    told = Path(f"{path}.sha256")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if not told.exists() or told.read_text(encoding="utf8").split()[0] != digest:
        raise ValueError(f"{path.name}: the archive is not the one that was packed (or its .sha256 file is missing)")
    with tarfile.open(path) as tar:
        sums = json.loads(tar.extractfile("sha256.json").read())
        for n, h in sums.items():
            if n.startswith("/") or ".." in n.split("/") or "\\" in n or ":" in n:      # `Path.is_absolute` accepts "/x" on Windows
                raise ValueError(f"{n}: not a name inside the results")
            data = tar.extractfile(n).read()
            if hashlib.sha256(data).hexdigest() != h:
                raise ValueError(f"{n}: damaged")
            if n == "exposure.md":
                have = Path(ledger).read_text(encoding="utf8")
                more = [line for line in data.decode().splitlines() if line.startswith("|") and line not in have.splitlines()]
                with Path(ledger).open("a", encoding="utf8", newline="\n") as f:
                    f.writelines(line + "\n" for line in more)
                continue
            to = root / n
            if to.exists():
                old = hashlib.sha256(to.read_bytes()).hexdigest()
                if old == h:
                    same += 1
                    continue
                if n.split("/")[0] not in ("failed", "bench"):
                    raise ValueError(f"{to} exists with other contents; nothing was replaced")
                to.rename(to.with_name(f"{to.name}.{old[:8]}"))                # a second failure or measurement; the first is kept beside it
            to.parent.mkdir(parents=True, exist_ok=True)
            side = to.with_name(to.name + ".tmp")
            side.write_bytes(data)
            side.replace(to)
            new += 1
    log(f"{path.name}: {new} new files, {same} were here already")
    return new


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
    from v3.training import cohorts

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("validate", "expand", "plan", "run", "audit", "status", "sweep", "retry", "score", "collect", "unpack", "lock"))
    p.add_argument("archives", nargs="*", help="for unpack")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--protocol", choices=PROTOCOLS, default="inner")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--from", dest="first", choices=STAGES)
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--resume", action="store_true", help="results that exist are always used; this says that some are expected")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--wave", type=int)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--folds", type=int, nargs="+", help="by default every fold of the arm's dataset")
    p.add_argument("--dataset", choices=tuple(cohorts.FOLDS), default="nonastreda", help="which dataset's arms --wave means")
    p.add_argument("--light", action="store_true", help="the arms with cheap teachers, compared among themselves")
    p.add_argument("--places")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--minutes", type=float, help="take no new task after so many minutes")
    p.add_argument("--here", action="store_true")
    p.add_argument("--reason", help="for lock: why these arms, from inner results only")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="for score: every n-th arm")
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
    elif a.what == "retry":
        from v3.training import tasks
        print(f"{tasks.again(tasks.home())} failed stages may be tried again; their records are kept")
    elif a.what == "score":
        from v3.evaluation import compare
        names = chosen(a.wave, a.arms, a.light, a.dataset)
        compare.prepare(names, a.folds, cohorts.ROTATIONS[cohorts.of(names[0])[0]][a.protocol], tuple(a.seeds), a.part)
    elif a.what == "lock":
        from v3.evaluation import locked
        if not (a.arms and a.reason):
            raise SystemExit("lock needs --arms and --reason")
        got = locked.lock([n + "@light" if a.light and not n.endswith("@light") else n for n in a.arms], a.reason, seeds=tuple(a.seeds), folds=a.folds)
        print(f"{locked.lock_of(list(got['arms']))}: {sorted(got['arms'])}, code {got['code'][:12]}; commit it before anything outside is scored")
    elif a.what == "collect":
        from v3.training import tasks
        collect(tasks.home())
    elif a.what == "unpack":
        from v3.training import tasks
        for one in a.archives:
            unpack(one, tasks.home())
    elif a.what in ("plan", "sweep", "audit"):
        from v3.training import tasks
        if a.what == "audit":
            closure(tasks.home(), a.require_exclusion_closure)
        else:
            got, _ = planned(a, tasks.home(), a.protocol)
            if a.what == "plan":
                p = placement(a.places)
                rows, chain = tasks.estimate(got, p["seconds"], p["workers"])
                print("estimate from the benchmark" if p["measured"] else "no benchmark yet: every stage is counted as 60 s, so these hours only show the size of the plan")
                for place, r in sorted(rows.items()):
                    print(f"  {place}: {r['tasks']} stages, {r['process_hours']:.0f} process-hours, {r['device_hours']:.0f} hours of " + ("one processor" if place == "cpu" else "one card"))
                print(f"  the longest chain takes {chain:.1f} h with any number of computers")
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
