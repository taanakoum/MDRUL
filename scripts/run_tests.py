"""Runs the test classes in separate processes, a few at a time. Same tests as `unittest discover`, less waiting.

  python -B scripts/run_tests.py [name part ...] [--jobs 2]
"""
import argparse
import ast
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.resources import low_priority  # noqa: E402


def classes():
    """Every test class, read from the source without importing it."""
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        for node in ast.parse(path.read_text(encoding="utf8")).body:
            if isinstance(node, ast.ClassDef) and any(isinstance(x, ast.FunctionDef) and x.name.startswith("test")
                                                      for x in node.body):  # a class with inherited tests only is not found
                yield f"tests.{path.stem}.{node.name}"


def run(name):
    start = time.monotonic()
    p = subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", "unittest", name], cwd=ROOT, capture_output=True,
                       text=True)
    return name, p.returncode, p.stderr.strip(), time.monotonic() - start


def main():
    a = argparse.ArgumentParser()
    a.add_argument("parts", nargs="*")
    a.add_argument("--jobs", type=int, default=2)
    x = a.parse_args()
    low_priority()  # tests give way to every other program; their processes inherit this
    names = [n for n in classes() if not x.parts or any(p in n for p in x.parts)]
    failed = 0
    with ThreadPoolExecutor(x.jobs) as pool:
        for name, code, log, seconds in pool.map(run, names):
            failed += code != 0
            ran = next((line for line in log.splitlines() if line.startswith("Ran ")), "did not run")
            print(f"{'FAIL' if code else 'ok  '} {name}  {ran}, {seconds:.0f}s in all", flush=True)
            if code:
                print(log[-2500:], flush=True)
    print(f"{len(names) - failed} of {len(names)} test classes passed")
    sys.exit(bool(failed) or not names)


if __name__ == "__main__":
    main()
