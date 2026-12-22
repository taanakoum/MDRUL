"""Verify the raw datasets against the release and measure channel validity. Reads no wear value and no label.

  python -B scripts/audit_raw.py matwi       sensor files: checksum, clock, force hash, channel validity
  python -B scripts/audit_raw.py images      MATWI photo checksums
  python -B scripts/audit_raw.py cutting     when each MATWI recording is actually cutting, and what the last 8.192 s holds
  python -B scripts/audit_raw.py pictures    Nonastreda photo sizes and workpiece image type
  python -B scripts/audit_raw.py nonastreda  checksums of every published file, force hash, trimmed duration, axes

Each writes artifacts/step01/<name>.json. The jobs are independent and can run at the same time.
"""
import argparse
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/hmm_model")]
sys.dont_write_bytecode = True
from data.release import Release  # noqa: E402

OUT = ROOT / "artifacts/step01"
CHANNELS = ("accelerometer", "acoustic", "Fx", "Fy", "Fz")
WINDOW_NS = 8_192_000_000  # the trailing window the encoders and descriptors see


def validity(x):
    """Rule behind the published fractions (archived relabel/channels.py): valid, dead or clipped."""
    x = x[np.isfinite(x)]
    if len(x) < 64:
        return "dead"
    u = np.unique(x)
    step = np.diff(u).min() if len(u) > 1 else 0.0
    if len(u) < 3 or x.std() < 3 * step:
        return "dead"
    if max(np.mean(x == u[0]), np.mean(x == u[-1])) > 0.01:
        return "clipped"
    return "valid"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sensor(job):
    import pandas as pd
    root, name, info = job
    raw = (Path(root) / name).read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), header=None)
    t = frame[5].to_numpy(dtype="datetime64[ns]").astype("int64")
    x = frame.iloc[:, :5].to_numpy(dtype=float)
    dt = np.diff(t)
    end = int(t[-1] + dt[0])
    lo = t.searchsorted(info["end_ns"] - WINDOW_NS)
    force = hashlib.sha256(np.ascontiguousarray(x[:, 2:], dtype="<f8")).hexdigest()
    return name, dict(
        file=hashlib.sha256(raw).hexdigest() == info["file_sha256"], force_hash=force == info["hash"],
        clock=(int(t[0]), end, len(t)) == (info["start_ns"], info["end_ns"], info["samples"]),
        finite=bool(np.isfinite(x).all()), increasing=bool(dt.min() > 0), max_step_ms=float(dt.max() / 1e6),
        fs_hz=float(len(t) * 1e9 / (end - t[0])), duration_s=float((end - t[0]) / 1e9),
        window=[validity(x[lo:, c]) for c in range(5)], full=[validity(x[:, c]) for c in range(5)])


def photo(job):
    root, name, expected = job
    return name, digest(Path(root) / name) == expected


def cut(job):
    """Cutting = 0.25 s blocks whose SD is at least a quarter of the median block SD in the middle fifth of the pass.

    Uses the accelerometer, and Fy where it is alive over the whole recording. The rule is descriptive, not tuned.
    """
    import pandas as pd
    root, name, fs = job
    x = pd.read_csv(Path(root) / name, header=None, usecols=[0, 1, 2, 3, 4]).to_numpy(float)
    size = round(fs / 4)
    n = len(x) // size
    x = x[len(x) - n * size:].reshape(n, size, 5)  # blocks end exactly at the end of the recording
    sd, row = x.std(1), dict(recorded_s=n / 4)
    for c, a in ((0, "accelerometer"), (3, "Fy")):
        level = np.median(sd[int(n * 0.4):int(n * 0.6), c])
        if validity(x[:, :, c].ravel()) != "valid" or level == 0:
            continue
        on = sd[:, c] >= level / 4
        last = np.flatnonzero(on)[-1] if on.any() else -1
        row[a] = dict(cutting_s=float(on.sum() / 4), idle_tail_s=float((n - 1 - last) / 4), window_share=float(on[-33:].mean()),
                      window_sd_ratio=float(x[-33:, :, c].std() / x[:, :, c].std()))
    return name, row


def cutting(root, pool):
    done = json.loads((OUT / "matwi.json").read_bytes())["files"]
    return dict(files=dict(pool.map(cut, [(root, n, r["fs_hz"]) for n, r in done.items()], chunksize=4)))


def picture(job):
    from PIL import Image
    root, rid = job
    out = {}
    for kind, ext in (("tool", "jpg"), ("chip", "jpg"), ("work", "png")):
        with Image.open(Path(root) / kind / f"{rid}.{ext}") as im:
            out[kind] = im.size
            if kind == "work":
                g = np.asarray(im.convert("L"), float)
                # a spectrum image is its own half-turn, about a pixel (first row and column dropped) or between pixels
                out["symmetry"] = max(float(np.corrcoef(v.ravel(), v[::-1, ::-1].ravel())[0, 1]) for v in (g, g[1:, 1:]))
    return rid, out


def pictures(root, pool):
    ids = [r["rid"] for r in Release().read("nonastreda/native-source-index.json")]
    return dict(photos=dict(pool.map(picture, [(root, i) for i in ids], chunksize=8)))


def matwi(root, pool):
    index = Release().read("matwi/native-source-index.json")
    jobs = [(root, n, i) for n, i in index.items() if "/sensordata/" in n]
    return dict(channels=CHANNELS, files=dict(pool.map(sensor, jobs, chunksize=4)))


def images(root, pool):
    index = Release().read("matwi/native-source-index.json")
    jobs = [(root, n, i["file_sha256"]) for n, i in index.items() if "/images/" in n]
    return dict(files=dict(pool.map(photo, jobs, chunksize=8)))


def nonastreda(root, pool):
    from scipy.io import loadmat
    from scipy.ndimage import uniform_filter1d
    root = Path(root)
    listed = json.loads((root / "MANIFEST.json").read_bytes())["files"]
    checks = dict(pool.map(photo, [(root, n, r["sha256"]) for n, r in listed.items()], chunksize=16))
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    rows = loadmat(root / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    out = {}
    for r in rows:
        rid, x = Path(str(r[0])).stem, np.asarray(r[3]).T
        info = native[rid]
        env = np.sqrt(np.maximum(0, uniform_filter1d(np.square(x, dtype=float).sum(1), 20, mode="nearest")))
        on = np.flatnonzero(env >= np.median(env[:5000]) / 2)
        lo, hi = int(on[0]), int(on[-1]) + 1
        window = x[max(lo, hi - 8192):hi]
        out[rid] = dict(force_hash=hashlib.sha256(np.ascontiguousarray(x, dtype="<f8")).hexdigest() == info["hash"],
                        trim=(lo, hi, len(x)) == (info["start_sample"], info["stop_sample"], info["samples"]),
                        finite=bool(np.isfinite(x).all()), window=[validity(window[:, c]) for c in range(3)],
                        full=[validity(x[:, c]) for c in range(3)])
    return dict(published=checks, passes=out, unlisted=[n for n in native if n not in out],
                photo_hashes={n: r["sha256"] for n, r in listed.items() if n.split("/")[0] in ("tool", "chip", "work")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("matwi", "images", "cutting", "pictures", "nonastreda"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    raw = Path(yaml.safe_load((ROOT / "paths.local.yaml").read_text())["raw_root"])
    folder = raw / ("raw/nonastreda" if a.job in ("nonastreda", "pictures") else "extracted/matwi")
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        result = globals()[a.job](str(folder), pool)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.job}.json").write_text(json.dumps(result) + "\n", encoding="utf8")
    print(a.job, "done in", round(time.time() - start), "s")
