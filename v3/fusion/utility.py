"""Predicted usefulness of a source as a distribution, interactions between sources, and choices among them (V3 handbook 6).

Targets are improvements in log score that a teacher realized when a source was removed and its descendants recomputed, for a
tool the teacher never saw. Usefulness is counted in units of the fit scale s_d."""
import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from v3.distributions.spline import student5_log_sf
from v3.dynamics.neural_generator import mlp

KINDS = ("student", "point", "sign", "quantile")
LEVELS = torch.arange(1, 20, dtype=torch.float64) * 0.05
STEPS = (1.0, 0.9, 0.81)


def positive_probability(a, b):
    """P(U > 0) for a + b T with 5 degrees of freedom, differentiable (the integral of the density after x = sqrt5 tan v)."""
    return torch.exp(student5_log_sf(-a.double() / b.double()))


class Usefulness(nn.Module):
    """[context 16, projected memory 64, own summary 64, mean of the others 64, quality 8, task code 8] -> 64 -> 32 -> out."""

    def __init__(self, kind="student", tasks=1, opportunities=1):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind, self.opportunities = kind, opportunities
        self.memory = nn.Linear(96, 64)
        nn.init.xavier_uniform_(self.memory.weight), nn.init.zeros_(self.memory.bias)
        self.task = nn.Embedding(tasks, 8)
        nn.init.normal_(self.task.weight, std=0.02)
        self.family = nn.Parameter(torch.zeros(3, 64))
        width = {"student": 2, "point": 1, "sign": 2, "quantile": 19}[kind]
        self.net = mlp(224, 64, 32, width)
        self.later = mlp(224, 64, 32, width) if opportunities > 1 else None   # its own output pair over three opportunities
        self.both = mlp(128, 32, 1)
        nn.init.zeros_(self.both[-1].weight)

    def inputs(self, context, h, v, on, quality, task=0):
        """v [..., 3, 64], on [..., 3], quality [..., 3, 8] -> [..., 3, 224]."""
        others = on[..., None, :] & ~torch.eye(3, dtype=torch.bool)
        mean = (others[..., None] * v[..., None, :, :]).sum(-2) / others.sum(-1).clamp_min(1)[..., None]
        wide = lambda x: x[..., None, :].expand(*v.shape[:-1], x.shape[-1])  # noqa: E731
        return torch.cat((wide(context), wide(self.memory(h)), v + self.family, mean, quality, self.task.weight[task].expand(*v.shape[:-1], 8)), -1)

    def forward(self, x, later=False):
        """x from `inputs`; returns the raw outputs [..., 3, K]."""
        return (self.later if later else self.net)(x)

    def location(self, raw):
        """The number that takes the place of the point value in the task gate."""
        return self.quantiles(raw).mean(-1) if self.kind == "quantile" else raw[..., 0]   # the mean of the 19 ordered values, not of the numbers behind them

    def parts(self, raw):
        """Location, scale and probability of being useful."""
        a = raw[..., 0].double()
        if self.kind == "student":
            b = 0.02 + F.softplus(raw[..., 1]).double()
            return a, b, positive_probability(a, b)
        if self.kind == "sign":
            return a, None, torch.sigmoid(raw[..., 1]).double()
        if self.kind == "quantile":
            q = self.quantiles(raw)
            below = (q < 0).double()  # linear interpolation of the 19 levels at zero
            i = below.sum(-1).long()
            j0, j1 = (i - 1).clamp_min(0), i.clamp_max(18)
            lo, hi = q.gather(-1, j0[..., None])[..., 0], q.gather(-1, j1[..., None])[..., 0]
            t = torch.where(hi > lo, (0 - lo) / (hi - lo).clamp_min(1e-12), 0.0).clamp(0, 1)
            level = torch.where(i == 0, 0.025, torch.where(i == 19, 0.975, 0.05 * (j0 + 1 + t)))
            return q[..., 9], None, 1 - level
        return a, None, (a > 0).double()

    def quantiles(self, raw):
        """19 ordered values from a location and 18 positive spacings around the median."""
        raw = raw.double()
        gaps = F.softplus(raw[..., 1:]) + 1e-3
        steps = torch.cat((torch.zeros_like(gaps[..., :1]), torch.cumsum(gaps, -1)), -1)
        return raw[..., :1] + steps - steps[..., 9:10]

    def loss(self, raw, d):
        """L_U per target; d in units of s_d, already clipped where the registered arm asks for it."""
        d = d.double()
        yes = (d > 0).double()
        a, b, p = self.parts(raw)
        if self.kind == "student":
            return b.log() + 3 * torch.log1p((d - a).square() / (5 * b.square())) + 0.2 * (p - yes).square()
        huber = F.huber_loss(a, d, reduction="none")
        if self.kind == "point":
            return huber
        if self.kind == "sign":
            return huber + 0.2 * F.binary_cross_entropy_with_logits(raw[..., 1].double(), yes, reduction="none")
        e = d[..., None] - self.quantiles(raw)
        return torch.maximum(LEVELS * e, (LEVELS - 1) * e).mean(-1)

    def interaction(self, v):
        """Estimated I_mn for the three pairs (force-photo, force-report, photo-report): symmetric in the two sources."""
        return torch.stack([self.both(torch.cat((v[..., m, :] + v[..., n, :], (v[..., m, :] - v[..., n, :]).abs()), -1))[..., 0] for m, n in PAIRS], -1)


PAIRS = ((0, 1), (0, 2), (1, 2))
SUBSETS = tuple(sorted((s for k in range(4) for s in itertools.combinations(range(3), k)), key=lambda s: (len(s), s)))


def interactions(gain):
    """gain {subset: v(S)} -> {pair: v(m, n) - v(m) - v(n)}, where all three were replayed."""
    return {p: gain[p] - gain[p[:1]] - gain[p[1:]] for p in PAIRS if p in gain and p[:1] in gain and p[1:] in gain}


def choose(value, pair, on, same_root=()):
    """The best legal subset of each forecast: sum of values plus interactions, the empty set at zero.

    value [N, 3], pair [N, 3], on [N, 3]; same_root: pairs of families that carry one physical root and count once. Ties go to
    fewer sources, then to the fixed order of families. Returns a mask [N, 3] and the score."""
    best, mask = torch.zeros(len(value), dtype=torch.float64), torch.zeros_like(on)
    for s in SUBSETS[1:]:
        if any(m in s and n in s for m, n in same_root):
            continue
        legal = on[:, list(s)].all(-1)
        score = sum(value[:, m].double() for m in s) + sum(pair[:, i].double() for i, p in enumerate(PAIRS) if p[0] in s and p[1] in s)
        better = legal & (score > best + 1e-12)
        best = torch.where(better, score, best)
        new = torch.zeros(3, dtype=torch.bool)
        new[list(s)] = True
        mask = torch.where(better[:, None], new, mask)
    return mask, best


def over_opportunities(gains, on):
    """Mean improvement over the next three scheduled forecasts, weights 1, 0.9, 0.81 normalized over those that exist: [..., 3]."""
    w = torch.tensor(STEPS, dtype=torch.float64) * on
    total = w.sum(-1)
    return torch.where(total > 0, (torch.where(on, gains, 0.0) * w).sum(-1) / total.clamp_min(1e-12), math.nan)
