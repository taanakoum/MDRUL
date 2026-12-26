"""Trained networks under interventions (handbook 6.11, 16.6.1 to 16.6.3; experiments V21-N1 to N3).

Nothing here trains. A network is loaded from its stored stages; sources, scores or deliveries are changed and the whole
recording is replayed. Outcomes are joined by the callers, after the forecasts."""
import contextlib
from dataclasses import replace

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event

from v21.data import streams
from v21.data.events import Spec
from v21.evaluation import records
from v21.models.root_attention import EPS
from v21.training import arms, crossfit, roles, runs, stages, store
from v21.training.replays import Item, collate


def trained(arm, seed, fold, k, rotations=4, root=None):
    """(course with the finished network, validation tools). Refuses to train."""
    design, how, options = arms.configure(arm)
    data, monitor, validation = roles.inner(fold, k, rotations, seed=seed, **options)
    disk = store.Store((runs.home() if root is None else root) / "stages")
    course = stages.Course(data, monitor, design, seed, how, disk=disk, log=lambda *_: None)
    last = list(course.keys)[-1]
    if not disk.has(course.keys[last]):
        raise FileNotFoundError(f"{arm} seed {seed} outer{fold}-inner{k}: {last} is not finished")
    course.resume(last)
    return course, validation


# ---- the gate (N1) ---------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def gate(net, integrity=None, weights=None, kind=None):
    """Inside, the source scores of `net` are changed on every pass: integrity(r) -> r, weights(w, available) -> w, or
    another kind of gate. The fused vector, the attention and every later input follow."""
    own, design = net.score, net.design

    def score(e, time, idx, prior, value=None):
        g = own(e, time, idx, prior, value)
        w, r = g["w"], g["r"]
        if integrity is not None:
            new = integrity(r) * g["available"]
            if (kind or design.gate) in ("full", "quality", "no_decay"):  # the gate holds log(r + eps), so this is the gate with the new score
                w = w * (new + EPS) / (r + EPS)
                w = w / w.sum(-1, keepdim=True).clamp_min(EPS)
            r = new
        if weights is not None:
            w = weights(w, g["available"])
        return dict(g, w=w, r=r, gate=(w[..., None] * g["s"]).sum(-2))
    try:
        net.score = score
        if kind:
            net.design = replace(design, gate=kind)
        yield
    finally:
        del net.score
        net.design = design


def strata(b):
    """[L, 3] group of every event for each source: third of the recorded exposure, and which sources are new."""
    valid = b["valid"][0]
    t = b["time"][0]
    third = torch.bucketize(t, torch.quantile(t[valid], torch.tensor([1 / 3, 2 / 3], dtype=torch.float64)))
    new = (b["latest"][0] > b["last_query"][0][:, None]).long()
    return (third * 8 + new[:, 0] * 4 + new[:, 1] * 2 + new[:, 2])[:, None] * 3 + torch.arange(3)


def shuffled(x, group, valid, rng):
    """x [L, 3] with values exchanged among valid events of the same group; the multiset of every group stays."""
    out = x.clone()
    for m in range(3):
        for g in torch.unique(group[valid, m]).tolist():
            at = torch.nonzero(valid & (group[:, m] == g))[:, 0]
            out[at, m] = x[at[torch.from_numpy(rng.permutation(len(at)))], m]
    return out


def run(course, item, value="own", **change):
    """The deployed forecast of one item with changed gate or usefulness: (inputs, outputs)."""
    x = course.batch([item])
    v = x.get("value") if isinstance(value, str) else value
    with gate(course.net, **change), stages.resting(course.net):
        return x, course.net(x["b"], x["base"], v)


def trust_one(m):
    def weights(w, available):
        one = torch.zeros_like(w)
        one[..., m] = 1.0
        return torch.where(available[..., m, None], one, w)
    return weights


def equal(w, available):
    return available.to(w.dtype) / available.sum(-1, keepdim=True).clamp_min(1)


def usefulness(course, item, draws=20, seed=0):
    """{intervention: [records]} for one item. Records hold no outcome."""
    x, o = run(course, item)
    b, value, rng = x["b"], x.get("value"), np.random.default_rng([seed, 91])
    group, valid, keep = strata(b), b["valid"][0], lambda o: [records.record(item.stream, o["life"])]  # noqa: E731
    out = dict(own=[records.record(item.stream, o["life"], **({} if value is None else dict(value=value)), new=b["latest"] > b["last_query"][..., None])])
    if value is not None:
        out["usefulness zero"] = keep(run(course, item, value * 0)[1])
        out["usefulness reversed"] = keep(run(course, item, -value)[1])
        out["usefulness shuffled"] = [keep(run(course, item, shuffled(value[0], group, valid, rng)[None])[1])[0] for _ in range(draws)]
    trust = o["read"]["r"][0]
    out["integrity shuffled"] = [keep(run(course, item, integrity=lambda r, t=shuffled(trust, group, valid, rng)[None]: t)[1])[0] for _ in range(draws)]
    out["equal weights"] = keep(run(course, item, weights=equal)[1])
    out["integrity and age only"] = keep(run(course, item, value=None, kind="quality")[1])
    for m, name in enumerate(("force", "photo", "report")):
        out[f"trust {name}"] = keep(run(course, item, weights=trust_one(m))[1])
    return out


def bound(rows, y):
    """Log score of the best single trusted source at every query, picked with the outcome. y: {event: remaining s}."""
    each = []
    for name in ("trust force", "trust photo", "trust report"):
        r = rows[name][0]
        on = np.array([y.get(e) is not None and y[e] > 0 for e in r["events"]])
        t = torch.tensor([y[e] for e in r["events"][on]], dtype=torch.float64)
        each.append(-records.lifetime(r)[torch.from_numpy(on)].log_pdf(t).numpy())
    return float(np.min(each, 0).mean())


def paths(course, item):
    """Loss of the force recording since the last forecast, on both ways it reaches the answer: records of the forecast itself,
    without it everywhere, without it in the network only, and without it in the physical forecast only."""
    x, o = run(course, item)
    b, net, value, gone = x["b"], course.net, x.get("value"), (False, True, True)
    less = crossfit.without_force(x["base"])
    with stages.resting(net):
        both = net.branch(b, o, gone, less, value)
        neural = net.branch(b, o, gone, x["base"], value)
        physical = net.rebase(o, less)
    out = {k: records.record(item.stream, v["life"]) for k, v in dict(own=o, both=both, neural=neural, physical=physical).items()}
    return out, (b["latest"][0, :, 0] > b["last_query"][0])[b["query"][0]].numpy()  # where a new recording exists to lose


# ---- the same source again (N2) --------------------------------------------------------------------------------------
KINDS = ("as recorded", "report repeated", "recording repeated", "second recording", "report reworded", "recording deleted", "delivery lost")


def redelivered(events, op, kind, mild=None):
    """The events of a tool in which the pass `op` is delivered in one of the ways of KINDS. The first three additions come at
    the same moment, right after the pass, so that only their content differs. mild: the same pass with a mildly noisy
    recording, which plays the second, independent acquisition."""
    at = next(i for i, e in enumerate(events) if e.query and e.op == op)
    e, out = events[at], list(events)
    extra = {"report repeated": (e.raw, e.report), "recording repeated": (e.raw, None),
             "second recording": (tuple(replace(r, key=r.key + "/second") for r in mild.raw), None)}
    if kind in extra:
        out.insert(at + 1, Event(f"{e.key}/again", e.op, e.time, *extra[kind], query=False))
    return out


def deliveries(course, u, op):
    """{kind: (item stream, forecast outputs)} of tool u when pass `op` is delivered differently."""
    from wp05.replay import View

    role, out = course.role, {}
    plain = role.source.events(u, Spec())
    mild = next((e for e in role.source.events(u, Spec(family="degraded", onset=op, length=1, force="force-hbnoise-moderate")) if e.query and e.op == op), None)
    words = next((e for e in role.source.events(u, Spec(report="paraphrase")) if e.query and e.op == op), None) if hasattr(role.source, "report") else None
    for kind in KINDS:
        events, view = plain, View("physical")
        if kind == "report reworded":
            if words is None:
                continue
            events = [words if e.key == words.key else e for e in plain]
        elif kind in ("recording deleted", "delivery lost"):
            view = View("physical" if kind == "recording deleted" else "feed", "fixed_block", onset=op, length=1, hidden="F")
        else:
            events = redelivered(plain, op, kind, mild)
        s = streams.stream(events, view, role.assets, role.source.texts)
        out[kind] = s, run(course, Item(u, Spec(), s, role.anchors.trace(u, s), damage=np.full((len(s["time"]), 3), np.nan), twin=np.full(len(s["time"]), -1)))[1]
    return out


def movement(got, op):
    """How far each delivery moves the forecast at pass `op`, at the next one and at the last: mean, 300 s risk and state."""
    def at(s, o, when):
        q = np.flatnonzero(s["query"])
        i = q[-1] if when == 2 else q[np.flatnonzero(s["operation"][q] == op)[0] + when]
        life = o["life"]
        return torch.cat((life.mean()[0, i: i + 1], life.sf(torch.tensor([300.0], dtype=torch.float64))[0, i], o["state"]["gamma"][0, i]))
    own = [at(*got["as recorded"], when) for when in range(3)]
    return {k: {name: (at(*v, when) - own[when]).tolist() for when, name in enumerate(("same pass", "next pass", "end"))} for k, v in got.items() if k != "as recorded"}


# ---- what identifies the speed (N3) ----------------------------------------------------------------------------------
INFORMATION = dict(survival=(False, False), force=(True, False), photo=(False, True), both=(True, True))


def speeds(course, u):
    """{information: [events, 2] mean and variance of the speed, at every pass end} for the undamaged recording of u."""
    net, item, out = course.net, course.role.item(u, whole=True), {}
    b = collate([item])["b"]
    if net.design.nodes == 1 or not bool(net.filtering) or net.expects:
        raise ValueError("this network has no speeds, or its state cannot be run apart from the reading")
    with stages.resting(net):
        e, q = net.encode(b), b["query"][0]
        for name, (force, photo) in INFORMATION.items():
            now = net.direct(b, (force, photo, True))
            s = net.state(net.observe(e, now), now, b)
            out[name] = torch.stack((s["speed_mean"][0, q], s["speed_var"][0, q]), -1).numpy()
    return dict(out, tau_s=b["time"][0, q].numpy(), events=np.array([str(e) for e, on in zip(item.stream["events"], item.stream["query"]) if on]))
