"""Damage of the kind and size the handbook asks for in training (6.10), beside the repository's own stress bank (V21-D4).

  python -B -m v21.data.bank force | image | focus     each cache once; finished ones are skipped

Noise is scaled by the damaged recording's own spread, not by the fit tools' spread: the caches then hold no number from
another tool and serve every fold. A dead axis repeats one constant value, as a stuck sensor does, so it stays "present"."""
import sys
import time

import data.source  # noqa: F401
import numpy as np
from PIL import Image, ImageFilter

from data import corruption
from data.features import describe, encoder, folder, raw, rid, save, todo
from data.release import Release, inputs

LEVELS = ("moderate", "severe")
FORCE = ("hbnoise", "hbgap", "hbflat")
IMAGE = ("hbblur", "hbcover")
HELD_OUT = ("force-clipping-severe",)  # never used in training; with a delayed inspection it is the unseen family


def force(x, family, level, source):
    severe, rng, x = level == "severe", corruption.key("v21", family, level, source), np.array(x, float)
    n = len(x)
    if family == "hbnoise":
        return x + rng.normal(0, 1, x.shape) * np.nanstd(x, 0) * (0.5 if severe else 0.1)
    if family == "hbgap":
        length = int(n * (0.4 if severe else 0.1))
        start = int(rng.integers(0, n - length + 1))
        x[start: start + length] = np.nan
        return x
    if family == "hbflat":
        axis = int(rng.integers(3)) if not severe else int(np.nanargmax(np.nanstd(x, 0)))  # severe: the strongest axis
        x[:, axis] = np.nanmedian(x[:, axis])
        return x
    raise ValueError(family)


def image(im, family, level, source):
    """Sizes refer to the 224-pixel square the encoder sees."""
    severe, rng, im = level == "severe", corruption.key("v21", family, level, source), im.convert("RGB")
    side = min(im.size)
    if family == "hbblur":
        return im.filter(ImageFilter.GaussianBlur((3 if severe else 1) * side / 224))
    if family == "hbcover":
        size = int(side * np.sqrt(0.35 if severe else 0.10))
        left = (im.size[0] - side) // 2 + int(rng.integers(0, side - size + 1))
        top = (im.size[1] - side) // 2 + int(rng.integers(0, side - size + 1))
        im = im.copy()
        im.paste((90, 90, 90), (left, top, left + size, top + size))
        return im
    raise ValueError(family)


def names(kind):
    return [f"{kind}-{f}-{lv}" for f in (FORCE if kind == "force" else IMAGE) for lv in LEVELS]


def recordings():
    """{run/block id: the last 8.192 s, samples x 3}, checked against the release, with each recording's hash."""
    from pathlib import Path

    from scipy.io import loadmat
    from wp01.acquire import wave_hash

    used = {rid(e): e for v in inputs("nonastreda", "wear110").values() for e in v if e["kind"] == "pass_end" and e["source_id"]}
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    rows, out = loadmat(raw() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"], {}
    for r in rows:
        i = Path(str(r[0])).stem
        if i in used:
            x = np.asarray(r[3]).T
            if wave_hash(x) != used[i]["source_hash"]:
                raise ValueError(f"{i}: the recording differs from the release")
            out[i] = x[max(native[i]["start_sample"], native[i]["stop_sample"] - 8192): native[i]["stop_sample"]].copy(), used[i]["source_hash"]
    return out


def extract_force():
    missing = todo(names("force"))
    if not missing:
        return
    waves, encode = recordings(), encoder("force")
    for name in missing:
        start, (_, family, level) = time.monotonic(), name.split("-")
        out = [describe(force(waves[i][0], family, level, waves[i][1]), encode) for i in sorted(waves)]
        save(name, ids=sorted(waves), **{k: [o[k] for o in out] for k in out[0]})
        print(name, len(out), f"{time.monotonic() - start:.0f}s", flush=True)


def photos():
    return [e for v in inputs("nonastreda", "wear110").values() for e in v if e["kind"] == "inspection" and e["source_id"]]


def extract_image():
    import torch
    from wp04.encoders import image_tokens, image_transform
    from wp05.quality import image_quality

    missing, rows = todo(names("image")), photos()
    encode = encoder("image") if missing else None
    for name in missing:
        start, (_, family, level), tokens, quality = time.monotonic(), name.split("-"), [], []
        for i in range(0, len(rows), 8):
            pixels = []
            for e in rows[i: i + 8]:
                with Image.open(raw() / e["source_id"]) as im:
                    im = image(im, family, level, e["source_hash"])
                x, visible = image_transform(im)
                pixels.append(x)
                quality.append(image_quality(im, visible))
            tokens.append(image_tokens(encode, torch.stack(pixels)).numpy())
        save(name, ids=[rid(e) for e in rows], tokens=np.concatenate(tokens), quality=quality)
        print(name, len(quality), f"{time.monotonic() - start:.0f}s", flush=True)


def sharpness(im, box):
    """log(1 + variance of the Laplacian) of the crop the encoder sees, at 224 pixels (handbook 4.2)."""
    crop = im.convert("L").crop(tuple(map(round, box))).resize((224, 224), Image.Resampling.BILINEAR)
    g = np.asarray(crop, float)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(np.log1p(lap.var()))


def extract_focus():
    """Focus score of every photo in every image cache. Rendered again from the pixels; no encoder involved."""
    from wp04.encoders import image_transform

    have = sorted(p.stem for p in folder().glob("image-*.npz"))
    missing = [n for n in have if todo([f"focus-{n}"])]
    rows = photos() if missing else []
    values = {n: [] for n in missing}
    for k, e in enumerate(rows):
        with Image.open(raw() / e["source_id"]) as im:
            im = im.convert("RGB")
        _, box = image_transform(im)
        for n in missing:
            _, family, *rest = n.split("-")
            seen = im if family == "clean" else corruption.mild(im, int(rest[0]), e["source_hash"]) if family == "mild" else \
                image(im, family, rest[0], e["source_hash"]) if family in IMAGE else corruption.image(im, family, rest[0], e["source_hash"])
            values[n].append(sharpness(seen, box))
        if k % 100 == 0:
            print(f"focus {k}/{len(rows)}", flush=True)
    for n in missing:
        save(f"focus-{n}", ids=[rid(e) for e in rows], focus=values[n])


if __name__ == "__main__":
    import torch

    from training.resources import low_priority, wait

    low_priority()
    torch.set_num_threads(1)
    if "--wait" in sys.argv:
        wait(1.6, 0.0, limit_s=6 * 3600)
    dict(force=extract_force, image=extract_image, focus=extract_focus)[sys.argv[1]]()
