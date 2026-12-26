"""The two alternative path samplers of V3.7c: they learn to imitate paths of the fitted wear process, on complete windows of four later
passes of the fit tools. What they gain is speed, not evidence, so the record names them distillation and also scores the level of their
paths, and that of their teacher's paths, against the real readings of the same windows."""
from dataclasses import replace

import numpy as np
import torch

from v3.dynamics.stochastic_dynamics import Autoregressive, FlowMatching, energy_all_pairs
from v3.objectives import forecast  # noqa: F401  (loaded with the course)
from v3.training import loop

KINDS = dict(ar=Autoregressive, flow=FlowMatching)
STEPS = 4


def teacher(how):
    return replace(how, trajectory="full")


def start(process, w, nodes):
    """The latent start of every path under the process' own prior: mean and spread [B, N, 16]."""
    b, n = nodes.shape
    wide = lambda x: x[:, None].expand(b, n, *x.shape[1:])  # noqa: E731
    given = torch.cat((wide(w["h"]), wide(w["context"]), nodes[..., None].to(w["h"].dtype), wide(w["common"])[..., None].to(w["h"].dtype)), -1)
    return process.latent(process.prior, given)


def windows(course, items, update=None, per=8):
    """Windows whose next four passes were all recorded, with four steps kept."""
    rng = None if update is None else np.random.default_rng([course.seed, 67, update])
    w = course.windows(items, per=per, rng=rng)
    if w is None:
        return None
    full = w["on"][:, :STEPS].all(1)
    if not full.any():
        return None
    return dict({k: v[full] for k, v in w.items() if torch.is_tensor(v) and k != "visit"}, x=w["x"])


def cut(w):
    return dict(w, **{k: w[k][:, :STEPS] for k in ("times", "y", "on", "offset", "last", "level", "block")})


@torch.no_grad()
def imitate(course, w, paths, seed):
    """Paths of the teacher: log increments [B N, 4] with everything a sampler may be told about them."""
    w = cut(w)
    o = course.simulate(w, paths, seed)
    n = len(w["h"])
    level = torch.cat((w["common"][:, None, None].expand(n, paths, 1).to(o["level"].dtype), o["level"]), -1)
    y = torch.log((level[..., 1:] - level[..., :-1]).double().clamp_min(1e-9)).flatten(0, 1)
    times = torch.cat((torch.zeros(n, 1, dtype=torch.float64), w["times"].double()), -1)
    wide = lambda v: v[:, None].expand(n, paths, *v.shape[1:]).flatten(0, 1)  # noqa: E731
    mean, sd = start(course.wear, w, o["nodes"])
    return dict(y=y, h=wide(w["h"]), context=wide(w["context"]), gaps=wide(times[:, 1:] - times[:, :-1]), node=o["nodes"].flatten(),
                latent=(mean + sd * o["latent"].to(mean.dtype)).flatten(0, 1), level=level)


def cost(net, d, generator=None):
    if isinstance(net, Autoregressive):
        return -net.log_prob(d["h"], d["latent"], d["context"], d["gaps"], d["node"], d["y"]).mean() / STEPS
    n = len(d["y"])
    t = torch.rand(n, generator=generator)
    return net.loss(d["y"], d["h"], d["context"], d["gaps"], t, torch.randn(n, STEPS, generator=generator)).double()


@torch.no_grad()
def sampled(net, d, seed, steps=32):
    """Levels [B N, 4] above the start, from a sampler."""
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(len(d["y"]), STEPS, generator=g)
    y = net.sample(d["h"], d["latent"], d["context"], d["gaps"], d["node"], e) if isinstance(net, Autoregressive) else net.sample(d["h"], d["context"], d["gaps"], e, steps)
    return y.exp().cumsum(-1)


def judged(course, net, tools, paths=64):
    """Energy scores against the real readings, of the sampler's levels, of its teacher's, and of the flow with twice as many steps."""
    rows = []
    for u in tools:
        w = windows(course, [course.item(u)])
        if w is None:
            continue
        d, c = imitate(course, w, paths, 11), cut(w)
        n = len(c["h"])
        real = (c["y"] - c["offset"]).nan_to_num(0.0).float()
        begin = c["common"][:, None, None].float()
        score = lambda v: float(energy_all_pairs(v.view(n, paths, STEPS).float(), real, c["on"]).mean())  # noqa: E731,B023
        row = dict(sampler=score(begin + sampled(net, d, 12).view(n, paths, STEPS)), teacher=score(d["level"][..., 1:]))
        if isinstance(net, FlowMatching):
            row["sampler_64_steps"] = score(begin + sampled(net, d, 12, 64).view(n, paths, STEPS))
        rows.append(row)
    return loop.average(rows) if rows else {}


def train(course):
    """Second half of P6b in the arms "ar" and "flow". The teacher is the wear process of the arm "full"."""
    net, name = course.sampler, "P6b"
    first = [d["y"] for u in course.role.fit if (w := windows(course, [course.item(u)])) is not None for d in [imitate(course, w, 16, 3)]]
    if not first:
        raise ValueError("no fit tool has a window of four recorded passes")
    mean = torch.stack([v.mean() for v in first]).mean()
    net.mean.copy_(mean), net.sd.copy_(torch.stack([(v - mean).square().mean() for v in first]).mean().sqrt().clamp_min(1e-3))

    def step(items, update):
        w = windows(course, items, update)
        if w is None:
            return None, {}
        value = cost(net, imitate(course, w, 16, 10**6 + update))
        return value, dict(distillation=float(value.detach()))

    def monitor():
        rows = []
        for u in course.monitor:
            w = windows(course, [course.item(u)])
            if w is not None:
                rows.append(float(cost(net, imitate(course, w, 16, 7), torch.Generator().manual_seed(8))))
        return float(np.mean(rows)), {}
    out = course.stage(name, {("sampler.",): 3e-4}, step, monitor, natural_only=True, root=torch.nn.ModuleDict(dict(sampler=net)))
    out["kind"] = "distillation of the wear process"
    net.eval()
    out["fit"] = judged(course, net, course.role.fit)
    if course.monitor and course.epochs is None:
        out["watched"] = judged(course, net, course.monitor)
