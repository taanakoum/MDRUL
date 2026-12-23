"""Runs existing plans on this computer. Every fit waits for free memory and cores and gives way to other programs.

  python -B scripts/run_local.py wave1 noise --workers 3

Finished fits are skipped, so the same command continues after an interruption. Plans come from `training.jobs plan`.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from training import jobs, refit, resources  # noqa: E402
from training.arms import load  # noqa: E402

NEEDS = (1.5, 2.5)  # GB and cores that must be free before one more fit starts
STARTING = threading.Lock()


def careful(needs=NEEDS, settle_s=20, limit_s=12 * 3600, wait=resources.wait, call=jobs.call, sleep=time.sleep):
    """jobs.call behind a gate: starts are one at a time, and the last start has settled before the next check."""
    configs = {}

    def one(arm, k, seed, role, rotations):
        with STARTING:
            if (arm, seed) not in configs:
                configs[arm, seed] = refit.config_sha256(load()[arm], seed, rotations)
            if refit.finished(refit.location(arm, k, seed, role, rotations), configs[arm, seed]):
                return 0
            wait(*needs, limit_s=limit_s)
            out = []
            t = threading.Thread(target=lambda: out.append(call(arm, k, seed, role, rotations)))
            t.start()
            sleep(settle_s)
        t.join()
        return out[0] if out else 1
    return one


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="+")
    a.add_argument("--workers", type=int, default=3)
    x = a.parse_args()
    resources.low_priority()
    failed = []
    for name in x.names:
        for i in range(len(json.loads((jobs.home() / f"{name}.json").read_bytes())["elements"])):
            failed += jobs.run(name, i, x.workers, careful())
        s = jobs.status(name)[name]
        print(f"{name}: {s['done']} of {s['of']} fits finished", flush=True)
    print(f"{len(failed)} failed: {failed}" if failed else "no failure")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
