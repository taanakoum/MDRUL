"""Step 2: the original WP09 and the wrapper on the same inputs, then every number compared.

  python -B scripts/run_parity.py prepare    feature extraction and freeze with the original commands (label-free)
  python -B scripts/run_parity.py inputs     every packed input of all 5 folds and 88 views, both sides
  python -B scripts/run_parity.py fits --arch A0 A1 --fold 0 --workers 2
  python -B scripts/run_parity.py scores     score.py and recompute.py, both sides
  python -B scripts/run_parity.py compare    writes docs/audit/step-02-parity.json

"original" is the untouched pinned commit in its own checkout outside the repository, run with its own commands.
Heavy jobs wait for a free computer (training/resources.py) and run below normal priority. Logs are written to files;
no error on a test tool is printed, only differences between the two sides.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.release import manifest  # noqa: E402
from evaluation.baseline import differences, features_home, file_sha, local  # noqa: E402
from training import resources  # noqa: E402

HOME = features_home()
RUNS = Path(local()["cache_root"]) / "runs/step02"
OUT = {"original": HOME, "wrapper": RUNS / "wrapper"}
ROLES = ("inner0", "inner1", "inner2", "inner3", "refit")
THREADS = 2
FIT_NEEDS = (1.5, 2.5)  # GB and cores that must be free before one more fit starts
EXTRACT_NEEDS = (4.5, 2.5)  # the text encoder alone holds about 2.4 GB
STARTING = threading.Lock()


def environment():
    p = local()
    n = str(THREADS)
    return dict(os.environ, P14_DATA=p["raw_root"], HF_HOME=p["hf_home"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                P14_DEVICE="cpu", P14_THREADS=n, OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n,
                PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")


def call(side, args, name, needs=None, limit_s=6 * 3600):
    """One command in its own process. With `needs`, starts are one at a time and only on a free computer."""
    log = RUNS / "logs" / side / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf8") as f:
        def start():
            return subprocess.Popen([sys.executable, "-B", *map(str, args)], cwd=HOME if side == "original" else ROOT,
                                    env=environment(), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        if needs:
            with STARTING:
                resources.wait(*needs, limit_s=limit_s)
                p = start()
                time.sleep(20)  # let it claim its memory before the next check
        else:
            p = start()
        return p.wait(), log


def must(result, allowed=(0,)):
    code, log = result
    if code not in allowed:
        raise SystemExit(f"failed with code {code}, see {log}")


def prepare():
    must(call("original", ["-m", "wp09.extract"], "extract", EXTRACT_NEEDS))
    must(call("original", ["-m", "wp09.freeze"], "freeze"))
    print("features ready, freeze", file_sha(HOME / "configs/wp09-freeze.json"))


def fit(side, arch, fold, role):
    task = ["nonastreda", fold, arch, 0, role]
    args = ["-m", "wp09.train", *task] if side == "original" else ["-m", "training.wp09_fit", *task, "--out", OUT[side]]
    start = time.monotonic()
    must(call(side, args, f"{arch}-fold{fold}-{role}", FIT_NEEDS))
    print(f"{side:8s} {arch} fold {fold} {role}: {time.monotonic() - start:.0f} s including waiting", flush=True)


def fits(archs, folds, roles, workers):
    for group in ([r for r in roles if r != "refit"], [r for r in roles if r == "refit"]):  # a refit needs its inner fits
        jobs = [(side, a, k, r) for r in group for k in folds for a in archs for side in OUT]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda j: fit(*j), jobs))


def both(name, args, allowed=(0,)):
    """The same step on both sides at the same time; args[side] is its command."""
    with ThreadPoolExecutor(2) as pool:
        for result in list(pool.map(lambda side: call(side, args[side], name), OUT)):
            must(result, allowed)


def inputs():
    both("inputs", {side: [ROOT / "scripts/dump_inputs.py", side, RUNS / f"inputs-{side}.json"] for side in OUT})


def scores():
    original = {"score-inner": ["-m", "wp09.score", "--scope", "inner"],
                "score-test": ["-m", "wp09.score", "--scope", "test", "--allow-incomplete"],
                "recompute": ["-m", "wp09.recompute"]}
    for name, args in original.items():
        # recompute ends with 1 while only part of the 20 registered configurations exists; compare() reads its numbers
        both(name, {"original": args, "wrapper": ["-m", "evaluation.score", OUT["wrapper"], name]},
             (0, 1) if name == "recompute" else (0,))


def read(path):
    return json.loads(Path(path).read_bytes())


def summary(rows):
    return dict(different=len(rows), largest_relative_difference=max((d for _, d in rows), default=0.0),
                examples=[p for p, _ in sorted(rows, key=lambda r: -r[1])[:5]])


def compare():
    out = dict(tolerance=1e-9, freeze_sha256=file_sha(HOME / "configs/wp09-freeze.json"),
               original_commit=manifest()["hmm_model"]["commit"], fits={})
    a, b = (read(RUNS / f"inputs-{side}.json") for side in OUT)
    out["inputs"] = dict(packed_batches=len(a["batches"]), rows=a["rows"], **summary(differences(a, b)))
    for path in sorted((OUT["original"] / "artifacts/wp09/fits").rglob("*.json")):
        x, y = read(path), read(OUT["wrapper"] / path.relative_to(OUT["original"]))
        natural = [v["physical/natural"] for v in x["predictions"].values()]
        out["fits"][x["task"]] = dict(
            same_weights=x["weights_sha256"] == y["weights_sha256"], forecasts=sum(len(v["events"]) for v in natural),
            views=len(next(iter(x["predictions"].values()))), wall_s=[round(x["wall_s"]), round(y["wall_s"])],
            **summary(differences(x, y)))
    names = ("inner", "test", "recompute")
    for name in names:
        x, y = (read(OUT[side] / f"artifacts/wp09/score/{name}.json") for side in OUT)
        out[f"score_{name}"] = summary(differences(x, y))
    out["recompute_against_score"] = [x["max_relative_difference"], y["max_relative_difference"]]
    out["runs"] = sorted(p.stem for p in (OUT["wrapper"] / "runs").glob("*.json"))
    parts = [out["inputs"], *out["fits"].values(), *(out[f"score_{n}"] for n in names)]
    out["pass"] = bool(out["fits"]) and (
        all(p["largest_relative_difference"] <= out["tolerance"] for p in parts)
        and all(f["same_weights"] for f in out["fits"].values())
        and max(out["recompute_against_score"]) <= out["tolerance"])
    (ROOT / "docs/audit/step-02-parity.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("fits", "runs")}, indent=1))
    print(len(out["fits"]), "fits compared; pass =", out["pass"])
    sys.exit(0 if out["pass"] else 1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=("prepare", "inputs", "fits", "scores", "compare"))
    a.add_argument("--arch", nargs="+", default=["A0", "A1"])
    a.add_argument("--fold", nargs="+", type=int, default=[0])
    a.add_argument("--role", nargs="+", default=list(ROLES), choices=ROLES)
    a.add_argument("--workers", type=int, default=2)
    x = a.parse_args()
    resources.low_priority()
    if x.action == "fits":
        fits(x.arch, x.fold, x.role, x.workers)
    else:
        globals()[x.action]()


if __name__ == "__main__":
    main()
