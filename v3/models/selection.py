"""Arms that refuse evidence (V3 handbook 6, "recompute the entire accepted path with excluded keys removed").

A choice is made for every packet with new physical roots, from the state just before it. What is refused is taken out of the tool's
events by its root, and the stream is built again by the audited replay: later copies of the root, clauses that quote it, relative
features and the physical forecast that had used it all change with it, and the network never meets it. What remains is that a choice
took place; it is kept in the record, because a refusal that depends on content reveals something too."""
import copy

import numpy as np
import torch
from wp05.replay import Report

from v3.fusion.utility import choose


def fewer(events, lost, silent):
    """The events of a tool as if the recordings `lost` had never been made and the reports `silent` never written."""
    out = []
    for e in events:
        report, raw = e.report, tuple(r for r in e.raw if r.key not in lost)
        if report is not None:
            left = tuple(k for k in report.parents if k not in lost)
            report = Report(report.key, left, {k: v for k, v in report.variants.items() if set(k) <= set(left)}) if left and report.key not in silent else None
        if e.key.endswith("/chip") and not raw:
            continue  # such an event does nothing but register its photo
        out.append(type(e)(e.key, e.op, e.time, raw, report, e.query))
    return out


class Fewer:
    """The source of a role without some roots of one tool."""

    def __init__(self, source, tool, lost, silent):
        self.source, self.tool, self.lost, self.silent = source, tool, lost, silent

    def __getattr__(self, name):
        return getattr(self.__dict__["source"], name)

    def events(self, u, spec):
        got = self.source.events(u, spec)
        return fewer(got, self.lost, self.silent) if u == self.tool else got


def rebuilt(role, tool, spec, lost, silent):
    """The item of a role without these roots, made by the role's own code."""
    r = copy.copy(role)
    r.source, r.items = Fewer(role.source, tool, frozenset(lost), frozenset(silent)), {}
    if spec.family != "natural":
        first = type(spec)()
        r.items[tool, first, True] = role.item(tool, first, whole=True)  # the undamaged stream, for the places of twins
    return r.item(tool, spec, whole=True)


def roots(events, view):
    """What every delivery of a stream carries: {packet name: {family: roots}} and the key of its report."""
    from data.events import deliver

    of = {e.key: e.report.key for e in events if e.report is not None}
    return {p.event: ({"FIT".index(k): tuple(v) for k, v in p.ancestry.items()}, of.get(p.event.removesuffix("/delayed"))) for p in deliver(events, view)}


@torch.no_grad()
def select(net, role, item, dress, batch):
    """The item that is left when `net` has made its choices, with `offered` and `kept` [L, 3] for the record.

    dress(item): what a course adds to an item; batch(item): its inputs."""
    if net.training:
        raise ValueError("choices are made without noise")
    s, spec, tool = net.settings, item.spec, item.tool
    carried, lost, silent, judged, known = roots(role.source.events(tool, spec), spec.view), set(), set(), {}, set()

    def load(it):
        b = batch(it)
        return b, net.encode(b), net.ref.direct(b), net.ref.index(b), b["unconsumed"] * (b["fresh"] & b["valid"][..., None])
    b, e, now, idx, new = load(item)
    who, i = net.people(1), 0
    st, trust = net.initial(b, who, 1), torch.zeros(1, len(item.stream["time"]), 3)
    while i < len(item.stream["events"]):
        name, at, part = item.stream["events"][i], torch.full((1, 1), i), {k: x[:, i: i + 1] for k, x in idx.items()}
        fresh = new[0, i] > 0
        if name not in judged and fresh.any():
            c = net.clock(b, st, who, at)
            raw, v, on, _ = net.value(e, c["time"], st, c["slow"], part, fresh[None, None])
            pair = net.utility.interaction(v) if s.interactions else torch.zeros(1, 1, 3)
            kept, _ = choose(net.utility.location(raw)[0], pair[0], on[0])
            refused = fresh & ~kept[0]
            judged[name] = fresh.numpy().copy(), (fresh & kept[0]).numpy().copy()
            if refused.any():
                mine, report = carried[name]
                staying = known | {k for m in (0, 1) if m in mine and not refused[m] for k in mine[m]}
                for m in refused.nonzero()[:, 0].tolist():
                    lost |= {k for k in mine[m] if m < 2 or k not in staying}
                    if m == 2:
                        silent.add(report)
                item = dress(rebuilt(role, tool, spec, lost, silent))
                b, e, now, idx, new = load(item)
                trust = torch.cat((trust[:, :i], torch.zeros(1, len(item.stream["time"]) - i, 3)), 1)
                continue
        known |= {k for m, keys in carried[name][0].items() for k in keys if item.stream["fresh"][i, m] and k not in lost}
        st, _, task, _ = net.step(b, e, st, who, at, part, {k: x[:, i: i + 1] for k, x in now.items()}, new[:, i: i + 1], trust)
        trust[:, i] = task["r"][:, 0]
        i += 1
    empty = np.zeros(3, bool)
    item.offered, item.kept = (np.stack([judged.get(n, (empty, empty))[j] for n in item.stream["events"]]) for j in (0, 1))
    item.refused = dict(offered=np.sum([v[0] for v in judged.values()], 0).tolist(), refused=np.sum([v[0] & ~v[1] for v in judged.values()], 0).tolist()) if judged else None
    return item
