"""The registered arms of configs/v21_arms.yaml and the sixteen cells of the factorial design (handbook 12.4)."""
import itertools
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import yaml

from v21.models.network import Design
from v21.training.pretrain import Plan
from v21.training.stages import Training, Weights
from v21.training.store import digest

FILE = Path(__file__).resolve().parents[2] / "configs/v21_arms.yaml"
PARTS = ("design", "plan", "how", "weights", "role")
OFF = dict(A=dict(design=dict(anchor="age"), role=dict(anchor="age")), B=dict(design=dict(progression=False, nodes=1)),
           C=dict(design=dict(value=False), weights=dict(revision=0.0)), D=dict(design=dict(tilt="none")))
CORNERS = ("f0000", "f0111", "f1011", "f1101", "f1110")


def cell(bits):
    """One factorial cell as an arm; bits such as (1, 0, 1, 1) for A, B, C, D."""
    off = [k for k, b in zip("ABCD", bits) if not b]
    out = {p: {} for p in PARTS}
    for k in off:
        for p, v in OFF[k].items():
            out[p].update(v)
    name = "f" + "".join(map(str, bits))
    return name, dict(out, section="12.4", wave=1 if name in CORNERS else 2, parent="full", change="off: " + ", ".join(off) if off else "all on")


@lru_cache
def load():
    rows = yaml.safe_load(FILE.read_text(encoding="utf8"))["arms"]
    for name, r in rows.items():
        unknown = set(r) - {*PARTS, "section", "wave", "change", "parent", "approval"}
        if unknown:
            raise KeyError(f"{name}: {sorted(unknown)}")
        r.setdefault("parent", None if name == "full" else "full")
    for bits in itertools.product((0, 1), repeat=4):
        name, r = cell(bits)
        if all(bits):
            continue  # the cell with every factor on is `full`
        rows[name] = r
    return rows


def frozen(v):
    return tuple(v) if isinstance(v, list) else v


def configure(name):
    """(Design, Training, options of the role) of an arm."""
    r = load()[name]
    part = {p: {k: frozen(v) for k, v in (r.get(p) or {}).items()} for p in PARTS}
    how = replace(Training(pretrain=replace(Plan(), **part["plan"]), weights=replace(Weights(), **part["weights"])), **part["how"])
    return replace(Design(), **part["design"]), how, part["role"]


def config_sha(name):
    d, h, r = configure(name)
    return digest([repr(d), repr(h), sorted(r.items())])[:16]
