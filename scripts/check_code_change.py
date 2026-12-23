"""After a change in data/, models/, objectives/ or training/: do the arms that were already run still give the same result?

  python -B scripts/check_code_change.py wp09_A1 wp09_A1:1 m1_zero ... [--workers 2]      ARM or ARM:SEED

Trains one finished role of each arm again with the present code, in a separate folder, and compares weights, training
history and forecasts bit for bit. Only equal arms are written to docs/audit/code-equivalence.json, which lets their
earlier results count. A different arm is reported and must be run again in full.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from training import refit, resources  # noqa: E402
from training.arms import load  # noqa: E402

SAME = ("weights_sha256", "predictions_sha256", "features_sha256", "fit_scope", "monitor_scope", "query_scope")


def history(r):
    """Losses, monitor scores and chosen epochs; not the time they took."""
    return {s: {k: v for k, v in h.items() if k != "wall_s"} for s, h in r["history"].items() if s != "pretraining"}


def compare(old, new):
    """Names of everything that differs."""
    return [k for k in SAME if old[k] != new[k]] + (["history"] if history(old) != history(new) else [])


def again(name, seed, k, role, rotations):
    """Trains the role in runs/recheck and prints its path."""
    folder = refit.runs().with_name("recheck") / refit.code_sha256()[:12]
    refit.runs = lambda: folder
    refit.run(name, k, role, seed, rotations)
    print(refit.location(name, k, seed, role, rotations))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("arms", nargs="+")
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--role", default="inner0")
    a.add_argument("--rotations", type=int, default=4)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--one", action="store_true", help="used by this script itself")
    x = a.parse_args()
    jobs = [(n.split(":")[0], int(n.split(":")[1]) if ":" in n else 0) for n in x.arms]
    if x.one:
        import torch
        torch.set_num_threads(2)  # as in every stored fit: another number rounds differently
        return again(*jobs[0], x.fold, x.role, x.rotations)
    resources.low_priority()
    todo = []
    for name, seed in jobs:
        old = json.loads(refit.location(name, x.fold, seed, x.role, x.rotations).read_bytes())
        config = refit.config_sha256(load()[name], seed, x.rotations)
        if old["config_sha256"] in refit.accepted(config):
            print(f"{name}:{seed} needs no check")
        else:
            todo.append((name, seed, old, config))

    def one(job):
        name, seed, old, config = job
        p = subprocess.run([sys.executable, "-B", "-W", "ignore", __file__, f"{name}:{seed}", "--fold", str(x.fold), "--role", x.role,
                            "--rotations", str(x.rotations), "--one"], capture_output=True, text=True, cwd=ROOT,
                           env=dict(os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "2")))
        if p.returncode:
            print(f"{name}:{seed} FAILED\n{p.stderr[-2000:]}", flush=True)
            return None
        new = json.loads(Path(p.stdout.strip().splitlines()[-1]).read_bytes())
        if new["config_sha256"] != config:
            raise RuntimeError("the code changed while this check was running")
        differs = compare(old, new)
        print(f"{name}:{seed} " + (f"DIFFERS in {differs}" if differs else "same to the last bit"), flush=True)
        return None if differs else dict(arm=name, seed=seed, role=f"fold{x.fold}/{x.role}", rotations=x.rotations, old_config=old["config_sha256"],
                                         new_config=config, old_code=old["code_sha256"], new_code=new["code_sha256"], old_commit=old["commit"],
                                         new_commit=new["commit"], weights_sha256=new["weights_sha256"], predictions_sha256=new["predictions_sha256"])

    def waiting():
        for job in todo:
            resources.wait(1.5, 2.5, limit_s=12 * 3600)
            yield job
    with ThreadPoolExecutor(x.workers) as pool:
        rows = [r for r in pool.map(one, waiting()) if r]
    known = json.loads(refit.EQUAL.read_bytes()) if refit.EQUAL.exists() else []
    refit.EQUAL.write_text(json.dumps(known + rows, indent=1) + "\n", encoding="utf8", newline="\n")
    print(f"{len(rows)} of {len(todo)} arms unchanged")
    sys.exit(len(rows) != len(todo))


if __name__ == "__main__":
    main()
