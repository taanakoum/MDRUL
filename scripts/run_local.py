"""Runs existing plans on this computer. Every fit waits for free memory and cores and gives way to other programs.

  python -B scripts/run_local.py wave1 noise --workers 3
  python -B scripts/run_local.py wave2 --workers 3 --leftover    for a computer that stays busy

With --leftover the fits run at the lowest priority, on time that no other program wants. One fit then runs whenever memory
is free, however busy the cores are; each further fit needs a free core.
Finished fits are skipped, so the same command continues after an interruption. Plans come from `training.jobs plan`.
"""
import argparse
import ctypes
import json
import os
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
LEFTOVER = (1.5, 1.0)
STARTING = threading.Lock()


def lowest_priority():
    """Run only on time that no other program uses. Processes started from this one inherit the setting."""
    if not resources.WINDOWS:
        os.nice(19)
        return
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if not k.SetPriorityClass(k.GetCurrentProcess(), 0x40):  # idle
        raise OSError("cannot lower priority")


def careful(needs=NEEDS, settle_s=20, limit_s=12 * 3600, wait=resources.wait, call=jobs.call, sleep=time.sleep,
            always_one=False):
    """jobs.call behind a gate: starts are one at a time, and the last start has settled before the next check.

    always_one: with no fit running, the next one waits for memory only."""
    configs, running = {}, set()

    def probe():
        idle = resources.idle_cores()
        return resources.free_memory_gb(), idle if running else float("inf")
    gate = dict(probe=probe) if always_one else {}

    def one(arm, k, seed, role, rotations):
        with STARTING:
            if (arm, seed) not in configs:
                configs[arm, seed] = refit.config_sha256(load()[arm], seed, rotations)
            if refit.finished(refit.location(arm, k, seed, role, rotations), configs[arm, seed]):
                return 0
            wait(*needs, limit_s=limit_s, **gate)
            out, me = [], object()
            running.add(me)
            t = threading.Thread(target=lambda: out.append(call(arm, k, seed, role, rotations)))
            t.start()
            sleep(settle_s)
        t.join()
        running.discard(me)
        return out[0] if out else 1
    return one


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="+")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--leftover", action="store_true")
    x = a.parse_args()
    (lowest_priority if x.leftover else resources.low_priority)()
    failed = []
    for name in x.names:
        for i in range(len(json.loads((jobs.home() / f"{name}.json").read_bytes())["elements"])):
            failed += jobs.run(name, i, x.workers, careful(LEFTOVER if x.leftover else NEEDS, always_one=x.leftover))
        s = jobs.status(name)[name]
        print(f"{name}: {s['done']} of {s['of']} fits finished", flush=True)
    print(f"{len(failed)} failed: {failed}" if failed else "no failure")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
