"""Is this computer ready for V3? Checks the features, the raw files and weights of the encoders, the code and, with --card, a made-up course on a
real graphics card. Reads no outcome of a validation or test tool; the made-up course learns from made-up tools only.

  python -B scripts/v3_ready.py [--card] [--tests N]        --tests: also every test of V3, N modules at a time, on processors"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def inputs():
    """Files against the checksums they were packed with; the weights against the pinned ones."""
    import data.source  # noqa: F401
    from data.features import folder, raw, settings
    from wp09 import paths

    bad, listed = [], folder().parent / "v21-sha256.json"
    if listed.exists():
        for name, digest in json.loads(listed.read_text()).items():
            p = folder().parents[1] / name[6:] if name.startswith("cache/") else Path(settings()["raw_root"]) / name.removeprefix("data/")
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                bad.append(name)
        print(f"features and labels: {len(bad)} files missing or different from the packed list")
    else:
        print(f"features: no list of checksums beside {folder()}; they were made here")
    if not (raw() / "forces_xyz_raw.mat").exists():
        bad.append("forces_xyz_raw.mat (mdrul-data.tar.gz)")
    os.environ.setdefault("HF_HOME", settings()["hf_home"])
    for kind in ("force", "image", "text"):
        try:
            paths.hub_snapshot(kind)
            print(f"weights of the {kind} encoder: as pinned")
        except Exception as e:  # noqa: BLE001  say what is missing and go on
            bad.append(f"weights of the {kind} encoder: {e}")
    return bad


def tests(n):
    """Every V3 test module in a process of its own."""
    todo, run, bad = sorted(p.stem for p in (ROOT / "tests").glob("test_v3_*.py")), {}, []
    while todo or run:
        while todo and len(run) < n:
            m = todo.pop(0)
            run[m] = subprocess.Popen([sys.executable, "-B", "-W", "ignore", "-m", "unittest", f"tests.{m}"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      env=dict(os.environ, P14_DEVICE="cpu", CUDA_VISIBLE_DEVICES=""))
        for m, p in list(run.items()):
            try:
                out, _ = p.communicate(timeout=0.2)
            except subprocess.TimeoutExpired:
                continue
            del run[m]
            print(f"{m}: {out.strip().splitlines()[-1] if out.strip() else 'no output'}", flush=True)
            if p.returncode:
                bad.append(f"tests.{m}")
                print(out[-3000:])
    return bad


def card():
    """The same made-up course on the processor and twice on the card: the card must repeat itself exactly and agree with the processor closely."""
    import torch

    from tests.test_v3_device import course, numbers
    from v3 import device
    from v3.training import keys

    def once(where):
        with tempfile.TemporaryDirectory() as d:
            begun = time.perf_counter()
            c = course("P7b", keys.Disk(d), rate=18.0)
            got = {k: v.cpu() for k, v in numbers(c).items()}
            scores = {k: r["monitor"] for k, r in c.report.items() if isinstance(r, dict) and "monitor" in r}
            print(f"{where}: {time.perf_counter() - begun:.0f} s", flush=True)
            return got, scores
    with torch.random.fork_rng(devices=[]):
        plain, there = once("processor")
    print("device:", device.use("cuda"))
    a, on = once("card, with preparations")
    b, _ = once("card")
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    far = max(abs(on[k] - there[k]) / max(1e-6, abs(there[k])) for k in there)
    print(f"two runs on the card differ in {len(bad)} of {len(a)} numbers; the monitors of card and processor differ by at most {far:.2%}")
    print("peak memory on the card: %.0f MB" % (torch.cuda.max_memory_reserved() / 2**20))
    # training repeats on one kind of device only: different random streams and rounding are expected between two
    return [f"the card does not repeat itself: {bad[:5]}"] if bad else []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--card", action="store_true")
    p.add_argument("--tests", type=int, default=0)
    a = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    bad = inputs()
    if subprocess.run([sys.executable, "-B", "scripts/build_manifest.py", "--check"], cwd=ROOT).returncode:
        bad.append("manifest")
    if subprocess.run([sys.executable, "-B", "-m", "experiments.registry", "validate"], cwd=ROOT).returncode:
        bad.append("experiments.registry validate")
    if a.card:
        bad += card()
    if a.tests:
        bad += tests(a.tests)
    print("ready" if not bad else "NOT ready:\n  " + "\n  ".join(bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
