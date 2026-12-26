"""Frozen features of the MATWI release: 1,700 recordings, 1,663 photos, 17 tools. Reads no label.

  python -m v21.matwi.features windows squares            reads the 18 GB release once and keeps what the encoders need, exactly
  python -m v21.matwi.features force damage image text    runs the frozen encoders on those files; needs no raw data

Each tool once; finished tools are skipped, so both can be stopped at any time and run on different computers.
Two force windows of 8.192 s: "last", the published one that ends with the recording, and "cut", which ends with the last
0.25 s block that is still cutting (docs/DECISIONS.md D-008). A channel that is dead or clipped inside a window is masked
before anything is computed from it. Files go to cache_root/features/<VERSION>/<part>-<tool>.npz."""
import hashlib
import io
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import data.source  # noqa: F401
import numpy as np

from data.features import encoder, settings
from data.release import Release, inputs
from v21.data import bank

VERSION, WINDOW_NS, BLOCK_S = "matwi-ns-v1", 8_192_000_000, 0.25
WINDOWS, CHANNELS = ("last", "cut"), ("accelerometer", "acoustic", "Fx", "Fy", "Fz")
MILD = 4
FIELDS = ("tokens", "mask", "absolute", "joint", "quality", "axes")


def folder():
    return Path(settings()["cache_root"]) / "features" / VERSION


def raw():
    return Path(settings()["raw_root"]) / "extracted/matwi"


def save(name, **arrays):
    folder().mkdir(parents=True, exist_ok=True)
    side = folder() / f".{name}.{os.getpid()}.npz"
    np.savez_compressed(side, **arrays)
    os.replace(side, folder() / f"{name}.npz")


@lru_cache(maxsize=None)
def released():
    return inputs("matwi")


@lru_cache(maxsize=None)
def names(tool):
    """{release event: name}. T17R12B2/image is a photo of insert 2 of Set17 after pass 12. The release does not say which
    insert a photo shows; Set17's come in pairs per pass, always in the same order, and a single one keeps position 0. The one
    photographed last is position 1, the position of the passes, because P1 to P3 pair a pass with its last photo.
    A second photo of a pass of a one-insert tool gets the word "again"."""
    u, out, photos = f"T{int(tool[3:]):02d}", {}, {}
    for e in released()[tool]:
        if e["kind"] == "inspection":
            photos.setdefault(e["operation"], []).append(e["event_id"])
    for e in released()[tool]:
        if e["kind"] == "pass_end":
            out[e["event_id"]] = f"{u}R{e['operation']}B1/end"
    for op, ids in photos.items():
        if tool == "Set17":
            if len(ids) > 2:
                raise ValueError(f"{tool} pass {op} has {len(ids)} photos")
            for k, i in enumerate(ids):
                out[i] = f"{u}R{op}B{2 - k if len(ids) == 2 else 0}/image"
        else:
            for k, i in enumerate(ids):
                out[i] = f"{u}R{op}B1/" + "again/" * k + "image"
    if len(set(out.values())) != len(out):
        raise ValueError(f"{tool}: names are not unique")
    return out


def validity(x):
    """The rule behind the published fractions (scripts/audit_raw.py): valid, dead or clipped."""
    x = x[np.isfinite(x)]
    if len(x) < 64:
        return "dead"
    u = np.unique(x)
    step = np.diff(u).min() if len(u) > 1 else 0.0
    if len(u) < 3 or x.std() < 3 * step:
        return "dead"
    return "clipped" if max(np.mean(x == u[0]), np.mean(x == u[-1])) > 0.01 else "valid"


def last_cut(x, fs):
    """(sample after the last cutting block, seconds of cutting, which channel told). Cutting: a 0.25 s block whose SD is at least a
    quarter of the median block SD in the middle fifth of the same recording. Uses this recording alone, which is complete
    when it is delivered."""
    size = round(fs * BLOCK_S)
    n = len(x) // size
    first = len(x) - n * size
    sd = x[first:].reshape(n, size, x.shape[1]).std(1)
    for c in (0, 3):
        level = np.median(sd[int(n * 0.4): int(n * 0.6), c])
        if validity(x[:, c]) == "valid" and level > 0:
            on = np.flatnonzero(sd[:, c] >= level / 4)
            return first + (on[-1] + 1) * size, len(on) * BLOCK_S, CHANNELS[c]
    return len(x), np.nan, ""


def recording(event):
    """The part of one recording that the two windows cover. Checked against the release's force hash."""
    import pandas as pd

    info = _index()[event["source_id"]]
    f = pd.read_csv(io.BytesIO((raw() / event["source_id"]).read_bytes()), header=None)
    x, t = f.iloc[:, :5].to_numpy(float), f[5].to_numpy(dtype="datetime64[ns]").astype("int64")
    if hashlib.sha256(np.ascontiguousarray(x[:, 2:], dtype="<f8")).hexdigest() != event["source_hash"]:
        raise ValueError(f"{event['source_id']} differs from the release")
    fs, span = 1e9 / info["median_step_ns"], {}
    stop, cutting, told = last_cut(x, fs)
    for w, hi, end in (("last", len(x), info["end_ns"]), ("cut", stop, int(t[stop - 1]) + info["median_step_ns"])):
        span[w] = int(t.searchsorted(end - WINDOW_NS)), hi
    lo = min(a for a, _ in span.values())
    return dict(x=x[lo:], ns=t[lo:] - t[lo], fs=fs, **{w: (a - lo, b - lo) for w, (a, b) in span.items()},
                cut_stop_s=(t[stop - 1] - t[0]) * 1e-9, cutting_s=cutting, recorded_s=(t[-1] - t[0]) * 1e-9, told=told)


def extract_windows(tool):
    rows = {}
    folder().mkdir(parents=True, exist_ok=True)
    for table in ("sets.csv", "labels.csv"):  # settings are inputs; labels are read by roles.py only
        if not (folder() / table).exists():
            (folder() / table).write_bytes((raw() / table).read_bytes())
    for n, e in enumerate(ends(tool)):
        rows.update({f"{n}|{k}": np.asarray(v) for k, v in recording(e).items()})
    save(f"windows-{tool}", ids=[names(tool)[e["event_id"]] for e in ends(tool)], hashes=[e["source_hash"] for e in ends(tool)], **rows)


def windows(tool):
    """[(name, source hash, {window: (samples x 5 with failed channels as NaN, seconds, rate, valid channels)}, detector)]"""
    out = []
    with np.load(folder() / f"windows-{tool}.npz") as f:
        for n, (i, h) in enumerate(zip(map(str, f["ids"]), map(str, f["hashes"]))):
            x, ns, mine = f[f"{n}|x"], f[f"{n}|ns"], {}
            for w in WINDOWS:
                lo, hi = f[f"{n}|{w}"]
                v = x[lo:hi].copy()
                ok = np.array([validity(v[:, c]) == "valid" for c in range(5)])
                v[:, ~ok] = np.nan
                mine[w] = v, (ns[lo:hi] - ns[lo]) * 1e-9, float(f[f"{n}|fs"]), ok
            out.append((i, h, mine, {k: f[f"{n}|{k}"].item() for k in ("cut_stop_s", "cutting_s", "recorded_s", "told")}))
    return out


@lru_cache(maxsize=1)
def _index():
    return Release().read("matwi/native-source-index.json")


def describe(x, t, fs, encode):
    """What the network reads from one window of the three force channels; NaN columns are failed channels."""
    from wp02.features import physical_features
    from wp04.encoders import force_chunks, force_tokens
    from wp05.quality import force_quality

    axes = np.isfinite(x).sum(0) >= 32
    absolute, joint = physical_features(x, t, fs)
    tokens, count = force_tokens(encode, force_chunks(x, t, fs, len(t), axes))
    return dict(tokens=tokens.numpy(), mask=count.numpy() > 0, absolute=absolute, joint=joint, quality=force_quality(x, t, fs), axes=axes)


def others(x, t, fs):
    """Eight descriptors each of accelerometer and microphone, kept apart: the common trunk reads force only (handbook 2.3)."""
    from wp02.features import physical_features
    return physical_features(np.c_[x[:, :2], np.full(len(x), np.nan)], t, fs)[0][:2]


def ends(tool):
    return [e for e in released()[tool] if e["kind"] == "pass_end" and e["source_id"]]


def extract_force(tool, encode, damaged):
    rows, found, extra, kinds = {}, [], [], bank.names("force") if damaged else ["force-clean"]
    read = windows(tool)
    for _, source, both, seen in read:
        found.append(seen)
        for w, (x, t, fs, ok) in both.items():
            if not damaged:
                extra.append(others(x, t, fs))
            for k in kinds:
                _, family, *level = k.split("-")
                f = x[:, 2:]
                if damaged and ok[2:].any():
                    f = bank.force(f, family, level[0], source)
                for name, v in describe(f, t, fs, encode).items():
                    rows.setdefault(f"{w}|{k}|{name}", []).append(v)
    more = {} if damaged else dict(cut_stop_s=[f["cut_stop_s"] for f in found], cutting_s=[f["cutting_s"] for f in found], recorded_s=[f["recorded_s"] for f in found],
                                   told=[f["told"] for f in found], other_channels=np.array(extra).reshape(-1, 2, 2, 8))
    save(f"{'damage' if damaged else 'force'}-{tool}", ids=[r[0] for r in read], **rows, **more)


def region(tool):
    """Tool region of the photos, as the publishers cropped them."""
    row = next(r for r in Release().read("matwi/set-metadata.json") if int(r[""].split()[-1]) == int(tool[3:]))
    return tuple(map(int, row["crop"].split(",")))


def square(im, roi):
    """The part of the photo that WP04's transform would cut out around the tool; it keeps the pixels the encoder sees."""
    import math

    side = math.ceil(max(roi[2] - roi[0], roi[3] - roi[1]) * 256 / 224) + 2
    w, h = im.size
    left, top = (min(n - side, max(0, round((a + b) / 2 - side / 2))) for n, a, b in ((w, roi[0], roi[2]), (h, roi[1], roi[3])))
    return im.crop((left, top, left + side, top + side))


def extract_squares(tool):
    """The square around the tool of every photo, without loss, in one archive."""
    import zipfile

    from PIL import Image
    from wp01.acquire import sha

    side = folder() / f".squares-{tool}.{os.getpid()}"
    folder().mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(side, "w") as z:
        for e in released()[tool]:
            if e["kind"] == "inspection":
                path, out = raw() / e["source_id"], io.BytesIO()
                if sha(path) != e["source_hash"]:
                    raise ValueError(f"{path} differs from the release")
                with Image.open(path) as im:
                    square(im.convert("RGB"), region(tool)).save(out, "PNG", compress_level=1)
                z.writestr(names(tool)[e["event_id"]] + "|" + e["source_hash"] + ".png", out.getvalue())
    os.replace(side, folder() / f"squares-{tool}.zip")


def extract_image(tool, encode):
    import zipfile

    import torch
    from PIL import Image
    from wp04.encoders import image_tokens, image_transform
    from wp05.quality import image_quality

    from data import corruption

    kinds, rows, ids = ["image-clean", *bank.names("image"), *(f"image-mild-{i}" for i in range(MILD))], {}, []
    archive = zipfile.ZipFile(folder() / f"squares-{tool}.zip")
    for member in archive.namelist():
        name, source = member.removesuffix(".png").split("|")
        with Image.open(io.BytesIO(archive.read(member))) as im:
            whole, pixels = im.convert("RGB"), []
        for k in kinds:
            _, family, *level = k.split("-")
            im = whole if family == "clean" else corruption.mild(whole, int(level[0]), source) if family == "mild" else bank.image(whole, family, level[0], source)
            x, box = image_transform(im)
            q = image_quality(im, box)
            pixels.append(x)
            rows.setdefault(f"{k}|quality", []).append([q[3], q[1], q[2], bank.sharpness(im, box), 1 - q[3]])
        for k, v in zip(kinds, image_tokens(encode, torch.stack(pixels)).numpy()):
            rows.setdefault(f"{k}|tokens", []).append(v)
        ids.append(name)
    save(f"image-{tool}", ids=ids, **rows)


@lru_cache(maxsize=None)
def load(part, tool):
    """{recording or photo: {kind: {field: value}}}; for force parts the kind is "window|variant"."""
    with np.load(folder() / f"{part}-{tool}.npz") as f:
        rows, out = {k: f[k] for k in f.files}, {}
    for n, i in enumerate(map(str, rows.pop("ids"))):
        mine = out.setdefault(i, {})
        for k, v in rows.items():
            kind, _, name = k.rpartition("|")
            mine.setdefault(kind, {})[name] = v[n]
    return out


def sentences():
    """Every sentence that a view of any tool can need and that Nonastreda's store does not hold, in both wordings."""
    from v21.data import clauses
    from v21.matwi.source import clock

    out = set()
    for tool, events in released().items():
        for e in events:
            if e["kind"] == "pass_end":
                out |= {clock(e["operation"], e["tau_s"], o) for o in (False, True)}
        for part in ("force", "damage"):
            for row in load(part, tool).values():
                out |= {clauses.force(v["absolute"], o) for v in row.values() if "absolute" in v for o in (False, True)}
    return sorted(out - {""} - set(clauses.store()))


def extract_text(batch=16):
    from wp04.encoders import text_tokens

    def store(done):
        save("text", ids=sorted(done), tokens=np.stack([done[s] for s in sorted(done)]))
    path, done = folder() / "text.npz", {}
    if path.exists():
        with np.load(path) as f:
            done = dict(zip(map(str, f["ids"]), f["tokens"]))
    todo, start = [s for s in sentences() if s not in done], time.monotonic()
    if not todo:
        return print("all sentences embedded", len(done))
    model, tokenizer = encoder("text")
    for i in range(0, len(todo), batch):
        x, n = text_tokens(model, tokenizer, todo[i: i + batch])
        if int(n.max()) > 256:
            raise ValueError("a sentence is longer than the encoder's 256 tokens")
        done.update(zip(todo[i: i + batch], x.numpy()[:, 0]))
        if i % 320 == 0:
            store(done)
            print(f"text {i}/{len(todo)}, {time.monotonic() - start:.0f}s", flush=True)
    store(done)
    print("text", len(done), flush=True)


def main(part, tools=()):
    if part == "text":
        return extract_text()
    todo = [u for u in sorted(released()) if (not tools or u in tools) and not (folder() / f"{part}-{u}.{'zip' if part == 'squares' else 'npz'}").exists()]
    encode = encoder("image" if part == "image" else "force") if todo and part in ("force", "damage", "image") else None
    for u in todo:
        start = time.monotonic()
        if part in ("windows", "squares"):
            dict(windows=extract_windows, squares=extract_squares)[part](u)
        elif part == "image":
            extract_image(u, encode)
        else:
            extract_force(u, encode, part == "damage")
        print(time.strftime("%H:%M:%S"), part, u, f"{time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    import torch

    from training.resources import wait
    from v21.training.runs import lowest_priority

    lowest_priority()
    torch.set_num_threads(1)
    parts, _, only = " ".join(sys.argv[1:]).partition("--tools")
    for what in parts.split():
        wait(3.2 if what == "text" else 1.2, 0.0, limit_s=24 * 3600)
        main(what, only.split())
