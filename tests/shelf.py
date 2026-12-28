"""Made-up prefixes of the encoders for the tools of a made-up workshop, so that trained encoders can be tested without the caches. The blocks that
follow a prefix are the real ones; what enters them is noise that belongs to the captured array, the same at every use."""
import hashlib
from collections import defaultdict
from unittest import mock

import numpy as np
import torch

from v3.encoders import releases


class Rows(defaultdict):
    """The next free number for every array that is new."""

    def __missing__(self, key):
        self[key] = len(self)
        return self[key]


class Shelf:
    def __init__(self):
        self.rows = defaultdict(Rows)

    def places(self, kind):
        return self.rows[kind]

    def get(self, kind, rows):
        out = [self.one(kind, int(r)) for r in rows]
        x = {k: torch.cat([o[k] for o in out]) for k in out[0]}
        if kind == "force":
            return x["first"], x["x"], torch.cat([o["place"] + 12 * j for j, o in enumerate(out)]), len(out)
        return tuple(x.values())

    def one(self, kind, row):
        g = torch.Generator(device="cpu").manual_seed(row + 10**6 * ("force", "image", "text").index(kind))
        noise = lambda *s: 0.3 * torch.randn(*s, generator=g)  # noqa: E731
        if kind == "text":
            return dict(first=noise(1, 4, 1024))
        if kind == "image":
            return dict(first=noise(1, 2, 9, 384), x=noise(1, 257, 384))
        return dict(first=noise(12, 2, 256), x=noise(12, 33, 256), place=torch.arange(12))

    def patches(self):
        """Arrays are known by their content while these are active."""
        return (mock.patch.object(releases, "address", lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest()), mock.patch.object(releases, "places", lambda kind: self.rows[kind]))


def use(case, shelf):
    """Activates the shelf for one test class or test."""
    add = case.addClassCleanup if isinstance(case, type) else case.addCleanup
    for p in shelf.patches():
        p.start()
        add(p.stop)
