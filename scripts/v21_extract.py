"""Builds the V2.1 feature caches one after another, each only when the computer has room. Finished parts are skipped, so
it can be stopped (or the computer switched off) at any time and started again:  python -B scripts/v21_extract.py"""
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.resources import free_memory_gb, low_priority, wait  # noqa: E402  (imports nothing heavy)

CACHE = Path(yaml.safe_load(open(ROOT / "paths.local.yaml", encoding="utf8"))["cache_root"]) / "pycache"  # compiled files stay out of the repository
PARTS = [("v21.data.regime", [], 1.3), ("v21.data.bank", ["force"], 1.6), ("v21.data.bank", ["image"], 1.3), ("v21.data.bank", ["focus"], 0.8),
         ("v21.data.clauses", ["--now"], 3.0)]

if __name__ == "__main__":
    low_priority()
    for module, args, memory in PARTS:
        wait(memory, 0.0, limit_s=48 * 3600, every_s=45)
        print(module, *args, f"{free_memory_gb():.1f} GB free", flush=True)
        code = subprocess.run([sys.executable, "-W", "ignore", "-m", module, *args], cwd=ROOT, env=dict(os.environ, PYTHONPYCACHEPREFIX=str(CACHE))).returncode
        print(module, *args, "exit", code, flush=True)
