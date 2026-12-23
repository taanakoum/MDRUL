"""Three short synthetic tools holding every awkward case of guide 11.3 step 3, plus helpers to build a model on them.

A: photos that arrive with no cutting time added, and a force recording delivered twice (with its report).
B: one missing force axis, a photo dated 150 s before it arrives, a report about force and an earlier photo.
C: no force at first, one event with nothing new, unknown quality, and a recording that stops before the tool fails.
"""
import data.source  # noqa: F401
import numpy as np
import torch
from wp02.data import Series
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report, View, replay

from data.batch import fit_assets, pack
from models.fusion import Architecture, Evidence
from models.mdrul import MDRUL
from models.observation import fit_map, fit_standard

NATURAL = View("physical")
ENDS = {"A": ("exact", 1000.0), "B": ("exact", 900.0), "C": ("right_censored", 1100.0)}


def _force(rng, key, t, frac, axes=(True, True, True), quality=0.1):
    axes = np.array(axes)
    x = (rng.normal(0, 1, (3, 4, 256)) + frac).astype(np.float32)
    a = np.where(axes[:, None], 0.5 + frac + rng.normal(0, 0.1, (3, 8)), np.nan)
    joint = rng.normal(0, 0.2, 12) + frac
    pairs = [axes[0] & axes[1], axes[0] & axes[2], axes[1] & axes[2]]
    joint[~np.r_[pairs, pairs, axes, axes]] = np.nan
    return Reading("F", key, t, payload("F", x * axes[:, None, None], np.repeat(axes[:, None], 4, 1),
                                        quality=np.full(5, quality), absolute=a, joint=joint, axes=axes))


def _image(rng, key, t, frac, quality=0.2):
    return Reading("I", key, t, payload("I", (rng.normal(0, 1, (9, 384)) + 2 * frac).astype(np.float32),
                                        np.ones(9, bool), quality=np.full(5, quality)))


def _text(rng, key, t, frac):
    return Reading("T", key, t, payload("T", (rng.normal(0, 1, (1, 1024)) + frac).astype(np.float32), np.ones(1, bool),
                                        quality=np.zeros(5)))


def _tool(name, passes, step, life, seed):
    rng = np.random.default_rng(seed)
    events, rows = [], []
    for i in range(1, passes + 1):
        t, frac, key = i * step, i * step / life, f"{name}/p{i}"
        axes = (True, True, name != "B")
        force = _force(rng, f"{name}-f{i}", t, frac, axes, np.nan if name == "C" and i == 5 else 0.1)
        raw, report = (force,), None
        if name == "A" and i == 4:  # the same recording and report as pass 3, delivered again
            raw, report = events[-1 if i % 2 else -2].raw, events[-1 if i % 2 else -2].report
            raw, report = next((e.raw, e.report) for e in events if e.key == "A/p3")
        elif name == "C" and (i <= 2 or i == 4):
            raw = ()
        elif i % 2:
            r = _text(rng, key + "/report", t, frac)
            variants = {(force.key,): r}
            parents = (force.key,)
            if name == "B" and i == 5:  # says something about this force recording and the photo of pass 2
                parents = (force.key, "B-i2")
                variants = {parents: _text(rng, key + "/both", t, frac), (force.key,): r,
                            ("B-i2",): _text(rng, key + "/photo", t, frac)}
            report = Report(r.key, parents, variants)
        events.append(Event(key, i, t, raw, report))
        rows.append((key, i, t, raw))
        if i % 2 == 0 and not (name == "C" and i == 2):
            taken = t - 150 if name == "B" and i == 4 else t
            events.append(Event(key + "/photo", i, t, (_image(rng, f"{name}-i{i}", taken, frac),), query=False))
    a = np.array([r[3][0].payload["absolute"] if r[3] else np.full((3, 8), np.nan) for r in rows])
    j = np.array([r[3][0].payload["joint"] if r[3] else np.full(12, np.nan) for r in rows])
    n = len(rows)
    series = Series(ids=np.array([r[0] for r in rows]), operation=np.array([r[1] for r in rows]),
                    tau=np.array([r[2] for r in rows]), absolute=a, joint=j, image=np.full((n, 19), np.nan),
                    force_hash=np.array([r[3][0].key if r[3] else "" for r in rows]), image_hash=np.array([""] * n),
                    image_new_operation=np.full(n, -1), context=np.array([100 + 10 * seed, .05, 1, 1, 0, 0], float))
    return events, series


def tools():
    """{tool: (events, Series)}"""
    return {"A": _tool("A", 8, 110.0, 1000.0, 1), "B": _tool("B", 7, 120.0, 900.0, 2), "C": _tool("C", 9, 100.0, 1300.0, 3)}


def packets(data, view=NATURAL):
    return {u: replay(e, view)[0] for u, (e, _) in data.items()}


def assets(data):
    return fit_assets({u: s for u, (_, s) in data.items()}, data, 1000.0)


def condition():
    return torch.linspace(-1, 1, 16)


def batch(views, a, c=None):
    b = pack(views, a)
    c = condition() if c is None else c
    b["c_event"] = b["c_interval"] = c.expand(*b["valid"].shape, -1)
    return b


def model(arch, data, seed=0, location=False):
    """An untrained model with every scale fitted on the fixture. Extra weights are made non-zero, so that a leak through
    any path would show."""
    torch.manual_seed(seed)
    a, views = assets(data), packets(data)
    evidence = Evidence(arch).eval()
    evidence.fit_scales({u: batch([v], a) for u, v in views.items()}, sorted(data))
    with torch.no_grad():
        out = {u: evidence(_located(batch([v], a), location), condition().expand(1, len(v), -1)) for u, v in views.items()}
        if arch.observation == "pca":
            groups = {u: {"n": torch.randn(20, 64) + o["h"][o["active"]].mean(0)} for u, o in out.items()}
            m = fit_map(groups, sorted(groups))
        else:
            m = fit_standard({u: {"n": o["observation"][o["active"]]} for u, o in out.items()}, sorted(out))
        net = MDRUL(arch, evidence, m, 1000.0).eval()
        for p in net.hmm.degradation_rate[-1:].parameters():
            p.add_(0.1 * torch.randn_like(p))
    return net, a


def _located(b, location):
    if location:
        b["location"] = torch.log1p(b["times"] / 100)
    return b
