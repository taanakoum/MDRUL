"""Which stored recording, photo or clause every event of a stream carries, and the cached state of the frozen blocks for it.

A stream holds references into the caches of recordings and photos, so such a release is recognized by the place of its data in memory. Sentences
are copied into the four slots of a report and are recognized by their content. A cache entry is
keyed by kind, bank, encoder revision, checksums of its weights, checksum of the content of every release, transform and code version; it
depends on no fold, because everything before the trained blocks is frozen and nothing in it is fitted.

  python -B -m v3.encoders.releases force-clean image-clean text      computes the named caches; finished ones are skipped
  python -B -m v3.encoders.releases --part 3 17                       the caches of one of 17 equal parts, for a job on a cluster
  python -B -m v3.encoders.releases --check                           says which are missing; no error means that training can start"""
import hashlib
import io
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from data import corruption
from data.features import encoder, folder, load, raw, rid
from v3.encoders.adaptive import ForceTail, ImageTail, text_depths
from v21.data import bank, clauses

VERSION = 2  # of the transforms below; 2: content and weights are part of the name
CHUNKS = 48
ROOT = Path(__file__).resolve().parents[2]


def address(x):
    return np.asarray(x).__array_interface__["data"][0]


def content(x):
    return hashlib.blake2b(np.asarray(x, np.float32).tobytes(), digest_size=16).digest()


def mark(kind, x):
    """What a stored array is recognized by."""
    return content(x) if kind == "text" else address(x)


def rows_by_content(vectors):
    out = {content(v): i for i, v in enumerate(vectors)}
    if len(out) != len(vectors):
        raise ValueError("two sentences have the same embedding")
    return out


@lru_cache
def banks(kind):
    """Names in a fixed order; a bank counts even where it is not extracted, so row numbers never move."""
    if kind == "text":
        return ("text",)
    return (f"{kind}-clean", *bank.names(kind), *((f"image-mild-{i}" for i in range(4)) if kind == "image" else ()))


@lru_cache
def ids(kind):
    return tuple(clauses.store()) if kind == "text" else tuple(sorted(load(f"{kind}-clean")))


@lru_cache
def contents(kind):
    """{release: SHA-256 of its raw content} as published; both computations below check the content they read against it."""
    if kind == "text":
        return {i: hashlib.sha256(i.encode()).hexdigest() for i in ids(kind)}
    what = dict(force="pass_end", image="inspection")[kind]
    got = {rid(e): e["source_hash"] for v in bank.inputs("nonastreda", "wear110").values() for e in v if e["kind"] == what and e["source_id"]}
    return {i: got[i] for i in ids(kind)}


@lru_cache
def places(kind):
    """{mark of a stored feature array: row}, rows counted bank by bank."""
    if kind == "text":
        return rows_by_content(clauses.store().values())
    n = len(ids(kind))
    return {address(load(name)[r]["tokens"]): b * n + i for b, name in enumerate(banks(kind)) if (folder() / f"{name}.npz").exists()
            for i, r in enumerate(ids(kind))}


def annotate(s, find=None):
    """Adds `release` [n, 12] to a stream of `streams.build`: force, photo, four clauses, six versions of the status clause.
    An unknown array raises, because an unnoticed copy would silently keep the old frozen feature. find: the `places` of the store that holds the
    dataset's captures."""
    n, find = len(s["valid"]), find or places
    out = np.full((n, 12), -1)
    for i in range(n):
        for column, kind, x in ((0, "force", s["force_x"][i]), (1, "image", s["image_x"][i])):
            if x is not None and s["fresh"][i, column] and s[f"{kind}_mask"][i].any():
                out[i, column] = find(kind)[mark(kind, x)]
        for j, x in enumerate(s["slots"][i] if s["slots"][i] is not None else ()):
            if s["slot_mask"][i, j]:
                out[i, 2 + j] = find("text")[mark("text", x)]
        for j, x in enumerate(s["alt_status"][i] or ()):
            if x is not None:
                out[i, 6 + j] = find("text")[mark("text", x)]
    return dict(s, release=out)


def passes(role, tools, n, find=None):
    """[U, n, 22] rows for the table of passes used in pretraining: force, photo, four clauses, four clauses in the other wording
    (columns 6 to 9), and at 18 to 21 the four lightly relit photos."""
    out, find = np.full((len(tools), n, 22), -1), find or places
    for k, u in enumerate(tools):
        s = role.item(u, whole=True).stream
        ends, mild, words = np.flatnonzero(s["query"]), role.source.mild(u), role.source.other_words(u)
        photo_at = {int(s["operation"][j]): j for j in np.flatnonzero(s["fresh"][:, 1])}
        for p, j in enumerate(ends):
            name, i = s["events"][j].removesuffix("/delayed"), photo_at.get(int(s["operation"][j]), -1)
            if s["fresh"][j, 0]:
                out[k, p, 0] = find("force")[address(s["force_x"][j])]
            if i >= 0:
                out[k, p, 1] = find("image")[address(s["image_x"][i])]
                for v, x in enumerate(mild.get(s["events"][i].removesuffix("/delayed"), ())):
                    out[k, p, 18 + v] = find("image")[address(x)]
            for c in range(4):
                if s["slots"][j] is not None and s["slot_mask"][j, c]:
                    out[k, p, 2 + c] = find("text")[mark("text", s["slots"][j][c])]
                if name in words and words[name][1][c]:
                    out[k, p, 6 + c] = find("text")[mark("text", words[name][0][c])]
    return torch.from_numpy(out)


class Store:
    """Rows of the frozen prefix, computed once per bank and kept on disk outside git. Another dataset has other banks, captures and raw data and
    overrides what names them (`v3.encoders.matwi`)."""

    def __init__(self, backbones=None):
        self.backbones, self.opened = dict(backbones or {}), {}

    def banks(self, kind):
        return banks(kind)

    def ids(self, kind):
        return ids(kind)

    def contents(self, kind):
        return contents(kind)

    def places(self, kind):
        return places(kind)

    def home(self):
        return folder() / "prefix"

    def facts(self):
        return {}

    def backbone(self, kind):
        if kind not in self.backbones:
            got = encoder(kind)
            self.backbones[kind] = (got[0].backbone, got[1]) if kind == "text" else got.backbone
        return self.backbones[kind]

    def key(self, kind, name):
        from wp04.encoders import CFG

        weights = json.loads((ROOT / "manifest.json").read_bytes())["encoders"][kind]["files"]  # `data.features.encoder` checks the files against these
        facts = dict(kind=kind, bank=name, encoder=CFG[kind], weights=weights, version=VERSION,
                     rows=hashlib.sha256("\n".join(f"{i} {h}" for i, h in self.contents(kind).items()).encode()).hexdigest(), **self.facts())
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()[:16], facts

    def has(self, kind, name):
        key, _ = self.key(kind, name)
        return (self.home() / f"{name}-{key}" / "facts.json").exists()

    def arrays(self, kind, name):
        if (kind, name) not in self.opened:
            key, facts = self.key(kind, name)
            at = self.home() / f"{name}-{key}"
            if not (at / "facts.json").exists():
                self.write(kind, name, at, facts)
            self.opened[kind, name] = {p.stem: np.load(p, mmap_mode="r") for p in at.glob("*.npy")}
        return self.opened[kind, name]

    def write(self, kind, name, at, facts):
        part = at.with_name(f".{at.name}.{os.getpid()}")
        part.mkdir(parents=True, exist_ok=True)
        start, files, n, every = time.monotonic(), {}, 0, self.ids(kind)
        for rows in getattr(self, f"compute_{kind}")(name, every):
            for k, v in rows.items():
                if k not in files:
                    files[k] = np.lib.format.open_memmap(part / f"{k}.npy", "w+", v.dtype, (len(every), *v.shape[1:]))
                files[k][n: n + len(v)] = v
            n += len(v)
        if n != len(every):
            raise ValueError(f"{name}: {n} rows of {len(every)}")
        for f in files.values():
            f.flush()
        del f, rows, v
        files.clear()
        (part / "facts.json").write_text(json.dumps(facts, default=str, indent=1))
        part.replace(at)
        print("prefix", name, n, f"{time.monotonic() - start:.0f}s", flush=True)

    def compute_force(self, name, only, waves=None):
        from wp04.encoders import force_chunks

        net, waves = self.backbone("force"), bank.recordings() if waves is None else waves
        for i in only:
            x, source = waves[i]
            if name != "force-clean":
                x = bank.force(x, *name.split("-")[1:], source)
            yield force_rows(net, force_chunks(x, np.arange(len(x)) / 1000, 1000.0, len(x)))

    def compute_image(self, name, only):
        from PIL import Image
        from wp04.encoders import image_transform

        net, rows = self.backbone("image"), {rid(e): e for e in bank.photos()}
        for i in only:
            data = (raw() / rows[i]["source_id"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != rows[i]["source_hash"]:
                raise ValueError(f"{i}: the photo differs from the release")
            with Image.open(io.BytesIO(data)) as im:
                _, what, *level = name.split("-")
                im = im.convert("RGB")
                if what == "mild":
                    im = corruption.mild(im, int(level[0]), rows[i]["source_hash"])
                elif what != "clean":
                    im = bank.image(im, what, level[0], rows[i]["source_hash"])
            first, x = ImageTail.prefix(net, image_transform(im)[0][None])
            yield dict(first=first.numpy(), x=x.numpy())

    def compute_text(self, name, only, batch=16):
        net, tokenizer = self.backbone("text")
        for i in range(0, len(only), batch):
            yield dict(first=text_depths(net, tokenizer, list(only[i: i + batch])).numpy())

    def get(self, kind, rows):
        """Inputs of the trained part for the given rows [R]."""
        rows, n, named = rows.tolist(), len(self.ids(kind)), self.banks(kind)
        got = [{k: np.array(v[r % n]) for k, v in self.arrays(kind, named[r // n]).items()} for r in rows]
        return assemble(kind, {k: torch.from_numpy(np.stack([g[k] for g in got])) for k in got[0]})


def assemble(kind, x):
    if kind == "text":
        return (x["first"],)
    if kind == "image":
        return x["first"], x["x"]
    on, n = x["place"] >= 0, len(x["place"])
    return x["first"][on], x["x"][on], (x["place"] + 12 * torch.arange(n)[:, None])[on], n


def force_rows(net, chunks, room=CHUNKS):
    """One recording: padded chunks [1, room, ...] and their cell axis * 4 + time bin, -1 for padding."""
    n, place = len(chunks.values), np.full((1, room), -1)
    if n > room:
        raise ValueError(f"{n} chunks, room for {room}")
    first, x = np.zeros((1, room, 2, 256), np.float32), np.zeros((1, room, 33, 256), np.float32)
    if n:
        a, b = ForceTail.prefix(net, chunks.values)
        first[0, :n], x[0, :n], place[0, :n] = a.numpy(), b.numpy(), chunks.axes * 4 + chunks.bins
    return dict(first=first, x=x, place=place)


def store_of(source):
    """The store that holds the captures of this source."""
    if getattr(source, "dataset", "nonastreda") == "matwi":
        from v3.encoders.matwi import Store as Matwi
        return Matwi()
    return Store()


def main(s, words):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    every = [(k, n) for k in ("force", "image", "text") for n in s.banks(k)]
    if words == ["--check"]:
        gone = [n for k, n in every if not s.has(k, n)]
        print(f"{len(every) - len(gone)} of {len(every)} caches of the encoders are there; missing: {gone}")
        return bool(gone)
    if words[:1] == ["--part"]:
        i, n = map(int, words[1:3])
        every = every[i::n]
    else:
        every = [(k, n) for k, n in every if n in words]
        if len(every) != len(set(words)):
            raise SystemExit(f"unknown caches: {sorted(set(words) - {n for _, n in every})}")
    for kind, name in every:
        s.arrays(kind, name)
    return 0


if __name__ == "__main__":
    sys.exit(main(Store(), sys.argv[1:]))
