"""Is this computer ready for V2.1 training? Checks the feature files, builds every kind of replay of one role, prints the
code hash that names the results. Reads no outcome of a validation or test tool.

  python -B scripts/v21_ready.py [--train]        --train: also one epoch of every stage, in a folder that is deleted afterwards
"""
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--train", action="store_true")
    a = a.parse_args()
    import data.source  # noqa: F401
    import numpy as np
    import torch
    from data.features import folder
    from v21.training import arms, replays, roles, runs, store

    torch.set_num_threads(1)
    listed = folder().parent / "v21-sha256.json"
    if listed.exists():
        for name, digest in json.loads(listed.read_text()).items():
            if name.startswith("cache/") and hashlib.sha256((folder().parents[1] / name[6:]).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{name} differs from the packed file")
        print("features agree with the packed list")
    begun = time.time()
    data, monitor, validation = roles.inner(0, 0)
    for u in (*data.fit[:1], *validation[:1]):
        for spec in replays.monitor_views():
            s = data.item(u, spec, whole=True).stream
            if not np.isfinite(s["time"]).all():
                raise SystemExit("a replay has no time")
    print(f"replays of two tools in {time.time() - begun:.0f} s; {len(arms.load())} arms; torch {torch.__version__}")
    if a.train:
        from tests.test_v21_course import SHORT
        from v21.training import stages

        begun = time.time()
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(stages.CEILING, SHORT):
            runs.job("full", 0, 0, "inner0", root=t, log=lambda *_: None)
        print(f"every stage of the reference arm ran for an epoch in {time.time() - begun:.0f} s")
    print("ready, code", store.code())


if __name__ == "__main__":
    main()
