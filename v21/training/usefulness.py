"""How much does a fresh source improve the forecast? (handbook 6.9, 6.10, 10.5; stage P8a)

For each fit tool a separate network is trained without it. On that tool, every pass end is forecast eight times: with and
without the fresh force recording, photo and chip photo. The average gain in log score over the orders in which the sources
could have been added is the target; the inputs come from the same network, so inputs and target rest on the same tools."""
import copy
import itertools
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from data.cohort import Labels
from v21.data import streams
from v21.models.lifetime import Lifetime
from v21.objectives import supervised as loss
from v21.training import loop, store, targets
from v21.training.crossfit import without_force
from v21.training.replays import Replays, collate, monitor_views

SUBSETS = list(itertools.product((True, False), repeat=3))
CEILING, REPLAYS = 25, 6
# fixed lengths of a teacher's stages: it may not choose them by looking at the tool it is meant to judge
LIGHT = dict(factors="single", attention="latest", queries=1, phases=(1, 1, 1, 1), nodes=1, experts="single", progression=False, decoder="states")
TEACHER = dict(P1=12, P2=10, P3=8, P4=15, P5a=15, P5b=20, P6=12, P6w=12, P7=15)


def extras(net, b, base, o):
    """Four numbers known before the update: rate and its spread at the last forecast, how far the physical forecast is from
    the age forecast, and the 300 s risk the last forecast gives now (the age forecast's for a first one)."""
    at, w = b["last_query"], o["wear"]
    zero = torch.zeros(at.shape)
    rate, sd = (zero, zero) if w is None else (streams.take(w["mean_rate"], at), streams.take(w["rate_sd"], at))
    gap = b["time"] - streams.take(b["time"], at)
    index = (torch.arange(len(at))[:, None].expand_as(at), at.clamp_min(0))
    old = o["life"][index]
    alive = old.sf(gap[..., None])[..., 0]
    later = 1 - old.sf((gap + 300)[..., None])[..., 0] / alive.clamp_min(1e-12)
    age = Lifetime(torch.zeros((*at.shape, 1), dtype=torch.float64), base["age_mu"][..., None], base["age_sd"][..., None])
    first = 1 - age.sf((b["time"] + 300)[..., None])[..., 0] / age.sf(b["time"][..., None])[..., 0].clamp_min(1e-12)
    risk = torch.where((at >= 0) & (alive > 1e-6), later, first).clamp(0, 1)
    return torch.stack((rate.double() / net.facts["rate"], sd.double() / net.facts["rate"], (base["log_a"] - base["log_age"]).abs(), risk), -1).float()


def independent(b, e):
    """Fresh since the last forecast and an independent source: a report counts only for the chip photo it describes."""
    new = b["latest"] > b["last_query"][..., None]
    chip = streams.take(e["chip"], b["latest"][..., 2])
    return torch.stack((new[..., 0], new[..., 1], new[..., 2] & chip), -1)


def features(net, b, base, o):
    """[B, L, 3, 28]"""
    more = extras(net, b, base, o)
    return torch.cat((o["read"]["evidence"], more[..., None, :].expand(*more.shape[:-1], 3, 4)), -1).detach()


class Scorer(nn.Module):
    """The network as P7 left it, never trained again, plus the three value networks. Its answers steer the gates and say
    how much a revision was justified, so later training cannot switch that penalty off (handbook 9.6)."""

    def __init__(self, net):
        super().__init__()
        self.net = copy.deepcopy(net).eval().requires_grad_(False)
        # sizes of change that fit tools show from one capture to the next: force and photo, each position and all together
        self.register_buffer("levels", torch.zeros(2, 5, 101, dtype=torch.float64))
        self.register_buffer("support", torch.zeros(2, 5))

    def restore(self, state):
        """From a stored state_dict: everything learned up to P8a, and the sizes of change. Later parts are never asked."""
        store.adopt(self.net, {k.removeprefix("net."): v for k, v in state.items() if k.startswith("net.")}, "P8a")
        self.levels.copy_(state["levels"])
        self.support.copy_(state["support"])

    @staticmethod
    def change(b, e):
        """[B, L, 2] distance to the same source's previous capture, NaN where there is none; and its position on the tool."""
        previous = b["memory"][..., :2, 0]
        s = e["s"][..., :2, :]
        index = (torch.arange(len(s)).view(-1, 1, 1), previous.clamp_min(0), torch.arange(2))
        size = (s - s[index]).norm(dim=-1).double()
        known = b["fresh"][..., :2] & b["valid"][..., None] & (previous >= 0)
        return torch.where(known, size, torch.nan), torch.stack((b["block"], b["block_of"][..., 1]), -1).clamp_min(0)

    @torch.no_grad()
    def fit_change(self, batches):
        """batches: undamaged streams of the fit tools."""
        size, place = (torch.cat([v.flatten(0, 1) for v in x]) for x in zip(*(self.change(b, self.net.encode(b)) for b in batches)))
        for m in range(2):
            for k in range(5):  # 0: every position together
                v = size[:, m][size[:, m].isfinite() & ((place[:, m] == k) | (k == 0))]
                self.support[m, k] = len(v)
                if len(v):
                    self.levels[m, k] = torch.quantile(v, torch.linspace(0, 1, 101, dtype=torch.float64))

    def surprise(self, b, e, r):
        """max of r n over fresh direct sources with integrity of at least 0.8; n is the percentile of the change among fit
        tools at the same position, or over all positions with fewer than 20 of them (handbook 9.7)."""
        size, place = self.change(b, e)
        out = torch.zeros(size.shape[:2], dtype=torch.float64)
        for m in range(2):
            k = torch.where(self.support[m][place[..., m]] >= 20, place[..., m], 0)
            n = (size[..., m, None] >= self.levels[m][k]).double().sum(-1).sub(1).clamp(0, 100) / 100
            on = size[..., m].isfinite() & (r[..., m] >= 0.8) & (self.support[m, 0] >= 20)
            out = torch.where(on, torch.maximum(out, r[..., m].double() * n), out)
        return out

    def value(self, x):
        return torch.cat([f(x[..., m, :]) for m, f in enumerate(self.net.gates.value)], -1)

    def forward(self, b, base, net=None):
        """net: another network whose features the value networks read instead of the snapshot's."""
        net = self.net if net is None else net
        o = net(b, base, tilted=False)
        new = independent(b, o["encoded"])
        return dict(value=self.value(features(net, b, base, o)) * new, trust=o["read"]["r"], surprise=self.surprise(b, o["encoded"], o["read"]["r"]))


def shapley(cost):
    """cost {subset of present sources (three flags): [...]} -> [..., 3] mean gain of adding each source, over all orders."""
    out = []
    for m in range(3):
        gain = 0.0
        for s in SUBSETS:
            if not s[m]:
                size = sum(s)
                gain = gain + (1 / 3, 1 / 6, 1 / 3)[size] * (cost[s] - cost[tuple(v or j == m for j, v in enumerate(s))])
        out.append(gain)
    return torch.stack(out, -1)


@torch.no_grad()
def traces(net, items, outcomes):
    """Rows (features [N, 3, 28], gains [N, 3], usable [N, 3], stream) of one tool's replays, forecast by a network that
    does not know the tool. outcomes: one per item, joined after the forecasts."""
    x = collate(items)
    b, base = x["b"], x["base"]
    o = net(b, base, tilted=False)
    bank, lives = net.without(b, o["encoded"]), {SUBSETS[0]: o["life"]}
    for keep in SUBSETS[1:]:
        lives[keep] = net.branch(b, o, keep, base if keep[0] else without_force(base), tilted=False, bank=bank)["life"]
    f, new = features(net, b, base, o), independent(b, o["encoded"])
    y = targets.stack(outcomes, b["valid"].shape[1])
    on = loss.usable(b, y)
    gain = shapley({k: loss.observed(v, y, on) for k, v in lives.items()})
    stream = torch.arange(len(items))[:, None].expand(on.shape)
    return dict(x=f[on], gain=gain[on], on=new[on], stream=stream[on])


def restrict(labels, tools, series):
    """The outcomes of `tools` and nothing about any other tool."""
    passes = {str(e).split("/")[0] for u in tools for e in series[u].ids}
    part = lambda d: {k: v for k, v in d.items() if str(k).split("/")[0] in passes}  # noqa: E731
    return Labels({u: labels.tails[u] for u in tools}, part(labels.eligible), part(labels.wear), part(labels.classes))


def replays(role, u):
    """The views on which usefulness is measured: undamaged and a few altered ones."""
    index = role.fit.index(u)
    return [role.item(u).spec, *(role.altered(u, k).spec for k in range(min(REPLAYS, role.size)))], index


def teacher(course, u):
    """The same architecture and course up to P7 on the other fit tools, without utility, for fixed numbers of epochs. Its
    stages go through the store: 280 teachers of the 40 screening roles are 162 different ones."""
    from v21.training.stages import Course

    role, rest = course.role, [v for v in course.role.fit if v != u]
    apart = Replays(role.source, rest, restrict(role.labels, rest, role.source.series), role.kind, role.seed, role.size, role.noise, role.families, role.inputs)
    design, how = replace(course.design, value=False, tilt="none", prospective=False), course.how
    if how.teacher == "light":
        design, how = replace(design, **LIGHT), replace(how, pretrain=replace(how.pretrain, stages=()))
    t = Course(apart, (), design, course.seed, how, TEACHER, log=lambda *_: None, disk=course.disk)
    t.run(until="P7")
    return t


def excluded_rows(course, u):
    t, role = teacher(course, u), course.role
    specs, _ = replays(role, u)
    items = [t.role.item(u, s) for s in specs]
    if any(i.target is not None for i in items):
        raise AssertionError("a teacher may not hold outcomes of the tool it judges")
    rows = [traces(t.net, items[i: i + 3], [targets.outcome(u, j.stream, None, role.labels) for j in items[i: i + 3]]) for i in range(0, len(items), 3)]
    for k, r in enumerate(rows):
        r["stream"] = r["stream"] + 3 * k
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def weights(rows):
    """Each tool counts once, half through its undamaged stream and half through the altered ones."""
    w = torch.zeros(rows["on"].shape, dtype=torch.float64)
    for m in range(3):
        on, natural = rows["on"][:, m], rows["stream"] == 0
        for part in (natural, ~natural):
            hit = on & part
            if hit.any():
                w[hit, m] = 0.5 / hit.sum()
    return w


def fit(course, log=None):
    """Returns the scorer and a report. The monitor's rows come from the course's own P7 network, which never saw it."""
    net, role = course.net, course.role
    scorer = Scorer(net)
    scorer.fit_change([collate([role.item(u)])["b"] for u in role.fit])
    rows = {u: course.cached(f"usefulness-{u}", lambda u=u: excluded_rows(course, u)) for u in role.fit}
    gains = torch.cat([r["gain"][r["on"]] for r in rows.values()])
    limits = tuple(torch.quantile(gains, torch.tensor([0.01, 0.99], dtype=torch.float64)).tolist())
    scale = max(0.01, 1.4826 * float((gains - gains.median()).abs().median()))
    scorer.net.gates.value_scale.fill_(scale)
    sides = {}
    for part, group in (("fit", rows), ("monitor", {u: monitor_rows(course, u) for u in course.monitor})):
        if group:
            sides[part] = {k: torch.cat([r[k] for r in group.values()]) for k in ("x", "gain", "on")} | dict(w=torch.cat([weights(r) for r in group.values()]),
                                                                                                            unit=torch.cat([torch.full((len(r["x"]),), i) for i, r in enumerate(group.values())]))

    def error(d, units=None):
        w = d["w"] if units is None else d["w"] * torch.isin(d["unit"], units)[:, None]
        u = scorer.value(d["x"]).double()
        each = 0.5 * ((u - d["gain"]) / scale).square() if course.how.gains == "mean" else loss.huber((u - d["gain"].clamp(*limits)) / scale)
        parts = [(w[:, m] * each[:, m]).sum() / w[:, m].sum() for m in range(3) if w[:, m].sum() > 0]
        return torch.stack(parts).mean() if parts else None
    nets = scorer.net.gates.value.requires_grad_(True)
    count, per = len(role.fit), -(-len(role.fit) // 2)
    order = [torch.from_numpy(np.random.default_rng([course.seed, 51, e]).permutation(count)) for e in range(CEILING)]

    def step(update, _):
        e, i = divmod(update, per)
        v = error(sides["fit"], order[e % CEILING][2 * i: 2 * i + 2])
        return v, {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9000 + course.seed)
        fixed = None if course.epochs is None else course.epochs["P8a"]
        out = loop.run("P8a", scorer, {f"net.gates.value.{n}": 3e-4 for n, _ in nets.named_parameters()}, step, per, CEILING,
                       (lambda: float(error(sides["monitor"]))) if "monitor" in sides and fixed is None else None, epochs=fixed, log=course.log)
    scorer.requires_grad_(False).eval()
    with torch.no_grad():
        for name, d in sides.items():
            u = scorer.value(d["x"]).double()
            out[name] = [dict(source=s, rows=int(d["on"][:, m].sum()), mean_gain=weighted(d["gain"][:, m], d["w"][:, m]), error=weighted((u - d["gain"])[:, m].abs(), d["w"][:, m]),
                              error_of_zero=weighted(d["gain"][:, m].abs(), d["w"][:, m])) for m, s in enumerate(("force", "photo", "chip"))]
    out.update(scale=scale, limits=limits, change_support=scorer.support.tolist())
    return scorer, out


def weighted(x, w):
    return float((x * w).sum() / w.sum()) if w.sum() > 0 else None


def monitor_rows(course, u):
    items = [course.role.item(u, s) for s in monitor_views()]
    rows = [traces(course.net, items[i: i + 3], [j.target for j in items[i: i + 3]]) for i in range(0, len(items), 3)]
    for k, r in enumerate(rows):
        r["stream"] = r["stream"] + 3 * k
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
