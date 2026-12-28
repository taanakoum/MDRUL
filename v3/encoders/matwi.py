"""The frozen encoder parts for MATWI's captures: the same transforms and the same store as for the main dataset, read from the packed windows and
photos of `v21.matwi.features` (V3 handbook 2.3, 4). Needs those files; the raw release is not read again.

  python -B -m v3.encoders.matwi --part 3 24       the caches of one of 24 equal parts, for a job on a cluster
  python -B -m v3.encoders.matwi --check           says which are missing"""
import hashlib
import io
import sys
import zipfile
from functools import lru_cache

import numpy as np
import torch

from data import corruption
from v3.encoders import releases
from v3.encoders.adaptive import ImageTail, text_depths
from v21.data import bank
from v21.matwi import features, source

CHUNKS = 81        # three axes with up to 27 chunks of 512 samples: 8.192 s at 1.6 kHz
DAMAGE = lambda kind: (f"{kind}-clean", *bank.names(kind))  # noqa: E731


@lru_cache(maxsize=1)
def tools():
    return sorted(features.released())


@lru_cache
def held(kind):
    """{capture: (tool, SHA-256 of its raw content)} in the order of the rows."""
    of = dict(force="pass_end", image="inspection")[kind]
    return {features.names(u)[e["event_id"]]: (u, str(e["source_hash"])) for u in tools() for e in features.released()[u] if e["kind"] == of and e["source_id"]}


@lru_cache
def places(kind):
    """{mark of a stored feature array: row}, rows counted bank by bank."""
    if kind == "text":
        return releases.rows_by_content(source.store().values())
    names, rows = Store.banks(None, kind), {i: n for n, i in enumerate(held(kind))}
    out = {}
    for b, name in enumerate(names):
        for u in tools():
            if kind == "image":
                got = {i: v[name] for i, v in features.load("image", u).items() if name in v}
            else:
                window, variant = name.split("-", 1)
                key = f"{window}|{variant}"
                got = {i: v[key] for i, v in features.load("force" if variant == "force-clean" else "damage", u).items() if key in v}
            out.update({releases.address(v["tokens"]): b * len(rows) + rows[i] for i, v in got.items()})
    return out


class Store(releases.Store):
    def banks(self, kind):
        """Force: every variant of the window at the end of the recording, then of the one at the end of the cut."""
        if kind == "text":
            return ("text",)
        if kind == "image":
            return (*DAMAGE("image"), *(f"image-mild-{i}" for i in range(features.MILD)))
        return tuple(f"{w}-{k}" for w in features.WINDOWS for k in DAMAGE("force"))

    def ids(self, kind):
        return tuple(source.store()) if kind == "text" else tuple(held(kind))

    def contents(self, kind):
        return {i: hashlib.sha256(i.encode()).hexdigest() for i in self.ids(kind)} if kind == "text" else {i: h for i, (_, h) in held(kind).items()}

    def places(self, kind):
        return places(kind)

    def home(self):
        return features.folder() / "prefix"

    def facts(self):
        return dict(dataset=features.VERSION)

    def compute_force(self, name, only):
        from wp04.encoders import force_chunks

        window, variant = name.split("-", 1)
        _, family, *level = variant.split("-")
        net, of, tool, mine = self.backbone("force"), held("force"), None, {}
        for i in only:
            u, h = of[i]
            if u != tool:
                tool, mine = u, {n: (digest, both[window]) for n, digest, both, _ in features.windows(u)}
            digest, (x, t, fs, ok) = mine[i]
            if digest != h:
                raise ValueError(f"{i}: the packed recording is not the one of the release")
            f = x[:, 2:]
            if family != "clean" and ok[2:].any():
                f = bank.force(f, family, level[0], h)
            yield releases.force_rows(net, force_chunks(f, t, fs, len(t), np.isfinite(f).sum(0) >= 32), CHUNKS)

    def compute_image(self, name, only):
        from PIL import Image
        from wp04.encoders import image_transform

        net, of, tool, archive = self.backbone("image"), held("image"), None, None
        _, family, *level = name.split("-")
        for i in only:
            u, h = of[i]
            if u != tool:
                tool, archive = u, zipfile.ZipFile(features.folder() / f"squares-{u}.zip")
            with Image.open(io.BytesIO(archive.read(f"{i}|{h}.png"))) as im:        # the member's name holds the checksum of the photo
                whole = im.convert("RGB")
            im = whole if family == "clean" else corruption.mild(whole, int(level[0]), h) if family == "mild" else bank.image(whole, family, level[0], h)
            first, x = ImageTail.prefix(net, image_transform(im)[0][None])
            yield dict(first=first.numpy(), x=x.numpy())

    def compute_text(self, name, only, batch=16):
        net, tokenizer = self.backbone("text")
        for i in range(0, len(only), batch):
            yield dict(first=text_depths(net, tokenizer, list(only[i: i + batch])).numpy())


if __name__ == "__main__":
    sys.exit(releases.main(Store(), sys.argv[1:]))
