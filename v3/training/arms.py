"""The registered V3 arms: single changes, crosses, and the sixteen cells of the neural factorial (V3 handbook 12)."""
import itertools
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path

import yaml

from v3.models.mdrul import Settings
from v3.training.plan import How, Weights
from v21.training.pretrain import Plan
from v21.training.store import digest

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "configs/v3_arms.yaml"
PARTS = dict(set=Settings, how=How, weights=Weights, plan=Plan)
# what "off" means in the factorial: audited fusion, fixed phase dynamics, unanchored lognormal experts, unit gain
OFF = dict(A=dict(graph="none", utility="none"), B=dict(generator="fixed", emission="gaussian"), C=dict(decoder="lognormal"), D=dict(gain="unit"))
FACTORS = dict(A="graph and distributional usefulness", B="neural dynamics", C="spline decoder", D="innovation gain")
CORNERS = ("n0000", "n0111", "n1011", "n1101", "n1110")  # everything off, and each factor alone switched off


def frozen(v):
    return tuple(frozen(x) for x in v) if isinstance(v, (list, tuple)) else v


def cell(bits):
    off = [k for k, b in zip(FACTORS, bits) if not b]
    given = {}
    for k in off:
        given.update(OFF[k])
    name = "n" + "".join(map(str, bits))
    return name, dict(id="factorial", wave=1 if name in CORNERS else 2, parent="full", change="off: " + ", ".join(FACTORS[k] for k in off), set=given)


def crossed(block):
    """The cells of one cross. An axis may join several settings with "+", whose values are then given together."""
    names = [k.split("+") for k in block["axes"]]
    for values in itertools.product(*block["axes"].values()):
        row = {k: v for k, v in block.items() if k not in ("axes", "name", "change")}
        words = {}
        for keys, v in zip(names, values):
            for k, x in zip(keys, v if len(keys) > 1 else [v]):
                part, field = k.split(".")
                row.setdefault(part, {})[field] = x
                words[field] = {True: "on", False: "off"}.get(x, x) if isinstance(x, bool) else x
        yield block["name"].format(**words), dict(row, parent="full", change=block["change"].format(**words))


@lru_cache
def load():
    text = yaml.safe_load(FILE.read_text(encoding="utf8"))
    rows = dict(text["arms"])
    for r in rows.values():
        r.setdefault("parent", "full")
    rows["full"]["parent"] = None
    extra = [c for b in text["crosses"] for c in crossed(b)] + [cell(b) for b in itertools.product((0, 1), repeat=4) if not all(b)]
    for name, r in extra:
        if name in rows:
            raise ValueError(f"two arms are called {name}")
        rows[name] = r
    seen, out = {}, {}
    for name, r in rows.items():
        unknown = set(r) - {*PARTS, "role", "id", "wave", "change", "parent"}
        for p, cls in PARTS.items():
            unknown |= {f"{p}.{k}" for k in r.get(p) or {} if k not in {f.name for f in fields(cls)}}
        if unknown:
            raise KeyError(f"{name}: {sorted(unknown)}")
        same = config_sha(r)
        if same in seen:  # one run answers both questions
            out[seen[same]].setdefault("also", []).append(dict(id=r["id"], name=name, change=r["change"]))
            continue
        seen[same] = name
        out[name] = r
    return out


def build(r):
    part = {p: {k: frozen(v) for k, v in (r.get(p) or {}).items()} for p in PARTS}
    how = replace(How(pretrain=replace(Plan(), **part["plan"]), weights=replace(Weights(), **part["weights"])), **part["how"])
    return replace(Settings(), **part["set"]), how, dict(r.get("role") or {})


LIGHT = "@light"   # the same arm with the cheaper teachers that the handbook allows (10.5): inside a teacher the router keeps equal weights and
#                    usefulness is off, so teachers need no teachers. Compared with the light parent only, never with the full one.


def row(name):
    """The registry's entry of an arm, or of its light variant."""
    base = name.removesuffix(LIGHT)
    r = load()[base]
    if base == name:
        return r
    return dict(r, how={**(r.get("how") or {}), "teacher_router": "uniform"}, parent=None if r["parent"] is None else r["parent"] + LIGHT)


def configure(name):
    """(Settings, How, options of the role) of an arm."""
    return build(row(name))


def config_sha(r):
    s, h, o = build(row(r) if isinstance(r, str) else r)
    return digest([repr(s), repr(h), sorted(o.items())])[:16]


def named(name):
    """The arm that runs for a name of the registry: itself, or the identical one that was listed first."""
    rows, base = load(), name.removesuffix(LIGHT)
    found = base if base in rows else next(k for k, r in rows.items() for a in r.get("also", ()) if a["name"] == base)
    return found + name[len(base):]
