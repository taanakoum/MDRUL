"""One unmodified WP09 fit through the wrapper, with a run record. Heavy: start it through scripts/run_parity.py.

  python -B -m training.wp09_fit nonastreda 0 A1 0 inner0 --out D:/Project14/mdrul-cache/runs/step02/wrapper
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from data.release import ROOT, SUB
from evaluation.baseline import connect


def commit(folder):
    return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def record(wp09, task, freeze):
    """What identifies a run: the task, the protocol and freeze it used, and both commits."""
    p = dict(task=task, protocol_sha256=hashlib.sha256(wp09.train.CONFIG.read_bytes()).hexdigest(),
             freeze_sha256=freeze, mdrul_commit=commit(ROOT), hmm_commit=commit(SUB))
    key = json.dumps({k: p[k] for k in ("task", "protocol_sha256", "freeze_sha256")}, sort_keys=True)
    config = hashlib.sha256(key.encode()).hexdigest()
    return dict(run_id=f"step02-{task.replace('/', '-')}-{config[:8]}", config_sha256=config, **p)


def run(wp09, out, dataset, fold, arch, seed, role):
    task = wp09.train.task_id(dataset, fold, arch, seed, role)
    r = record(wp09, task, wp09.train.check_freeze())
    start = time.monotonic()
    r["status"] = wp09.train.run_task(dataset, fold, arch, seed, role)
    r["wall_s"] = time.monotonic() - start
    if r["status"] != "skipped":  # kept apart from the fits: WP09 reads every inner*.json next to them
        (out / "runs").mkdir(parents=True, exist_ok=True)
        (out / "runs" / f"{r['run_id']}.json").write_text(json.dumps(r, indent=1), encoding="utf8")
    return r


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset")
    a.add_argument("fold", type=int)
    a.add_argument("arch")
    a.add_argument("seed", type=int)
    a.add_argument("role")
    a.add_argument("--out", type=Path, required=True)
    x = a.parse_args()
    r = run(connect(x.out), x.out, x.dataset, x.fold, x.arch, x.seed, x.role)
    print(r["run_id"], r["status"], flush=True)


if __name__ == "__main__":
    main()
