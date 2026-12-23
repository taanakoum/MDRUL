"""Remaining-life distributions: state experts, the age-only lifetime control and their blend (guide 8)."""
import math
from dataclasses import dataclass

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri
from torch import nn

from objectives.survival import CENSORED, EXACT, INTERVAL

SCALE = 1.95


def moments(weight, mu, sigma):
    """Mean, within-state variance and between-state variance of a lognormal mixture, in seconds."""
    m = (mu + sigma.square() / 2).exp()  # per 100 s; the sum below keeps WP06's order of operations
    v = 1e4 * torch.expm1(sigma.square()) * (2 * mu + sigma.square()).exp()
    mean = 100 * (weight * m).sum(-1)
    return mean, (weight * v).sum(-1), (weight * (100 * m - mean[..., None]).square()).sum(-1)


@dataclass(frozen=True)
class Lifetime:
    """Lognormal total life of a tool, fitted on fit tools only, one record per tool."""
    mu: float      # of log(life / 100 s)
    sigma: float
    longest_s: float  # longest support among the fit tools; later ages are extrapolation

    def log_survival(self, t):
        t = np.asarray(t, float)
        with np.errstate(divide="ignore"):
            return log_ndtr(-(np.log(np.maximum(t, 0) / 100) - self.mu) / self.sigma)

    def remaining_log_survival(self, r, age):
        """log P(remaining > r | alive at this age)."""
        return self.log_survival(np.asarray(age) + r) - self.log_survival(age)

    def remaining_cdf(self, r, age):
        return -np.expm1(self.remaining_log_survival(r, age))

    def remaining_quantile(self, p, age):
        """Inverts the conditional survival directly, stable in the far tail."""
        target = self.log_survival(age) + np.log1p(-np.asarray(p, float))
        z = -_ndtri_exp(target)
        return np.maximum(100 * np.exp(self.mu + self.sigma * z) - age, 0.0)

    def remaining_mean(self, age):
        """E[life - age | life > age] in closed form."""
        a = (np.log(np.maximum(np.asarray(age, float), 1e-9) / 100) - self.mu) / self.sigma
        up = np.exp(self.mu + self.sigma**2 / 2 + log_ndtr(self.sigma - a) - log_ndtr(-a))
        return np.maximum(100 * up - age, 0.0)

    def supported(self, age):
        return np.asarray(age) <= self.longest_s


def _ndtri_exp(log_p):
    from scipy.special import ndtri_exp

    return ndtri_exp(log_p)


def fit_lifetime(records, floor=0.05):
    """records: [(kind, exact, lower, upper)] in seconds, one per tool. A weak prior keeps the spread finite."""
    kind = np.array([r[0] for r in records])
    exact, lower, upper = (np.array([r[i] for r in records], float) for i in (1, 2, 3))
    known = np.where(kind == EXACT, exact, np.where(kind == INTERVAL, (lower + np.minimum(upper, 10 * lower + 1)) / 2, lower))
    if len(records) < 2 or (known <= 0).any():
        raise ValueError("a lifetime fit needs at least two tools with positive times")
    start = np.log(known / 100)

    def loss(theta):
        mu, sigma = theta[0], floor + math.exp(theta[1])
        z = lambda t: (np.log(np.maximum(t, 1e-12) / 100) - mu) / sigma  # noqa: E731
        total = 0.0
        e, c, i = kind == EXACT, kind == CENSORED, kind == INTERVAL
        total -= (-0.5 * z(exact[e]) ** 2 - math.log(sigma)).sum()
        total -= log_ndtr(-z(lower[c])).sum()
        if i.any():
            total -= np.log(np.maximum(ndtr(z(upper[i])) - ndtr(z(lower[i])), 1e-300)).sum()
        return total + 0.5 * ((theta[1] - math.log(0.25)) / 1.0) ** 2
    best = minimize(loss, [start.mean(), math.log(max(start.std(), 0.1))], method="Nelder-Mead",
                    options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000))
    return Lifetime(float(best.x[0]), floor + math.exp(best.x[1]), float(known.max()))


@dataclass(frozen=True)
class Mixture:
    """Forecasts of one tool: events x components, with optional weight 1 - g on the age-only control."""
    weight: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    base: Lifetime | None = None
    age: np.ndarray | None = None
    g: float = 1.0

    def cdf(self, r):
        """P(remaining <= r); r is a scalar or one value per event."""
        r = np.broadcast_to(np.asarray(r, float), (len(self.weight),))
        with np.errstate(divide="ignore"):
            z = (np.log(np.maximum(r, 0) / 100)[:, None] - self.mu) / self.sigma
        neural = (self.weight * ndtr(z)).sum(-1)
        return neural if self.base is None else (1 - self.g) * self.base.remaining_cdf(r, self.age) + self.g * neural

    def quantile(self, p):
        """Bisection on the mixture CDF. Component quantiles are never averaged."""
        z = ndtri(p)
        ends = 100 * np.exp(self.mu + self.sigma * z)
        lo, hi = ends.min(-1), ends.max(-1)
        if self.base is not None:
            q = self.base.remaining_quantile(p, self.age)
            lo, hi = np.minimum(lo, q), np.maximum(hi, q)
        lo, hi = lo * (1 - 1e-12), hi * (1 + 1e-12)
        for _ in range(100):
            mid = (lo + hi) / 2
            below = self.cdf(mid) < p
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return (lo + hi) / 2

    def mean(self):
        m = (self.weight * 100 * np.exp(self.mu + self.sigma**2 / 2)).sum(-1)
        return m if self.base is None else (1 - self.g) * self.base.remaining_mean(self.age) + self.g * m

    def log_density(self, y):
        """Per second."""
        z = (np.log(y / 100)[:, None] - self.mu) / self.sigma
        with np.errstate(divide="ignore"):
            neural = logsumexp(np.log(self.weight) - 0.5 * z**2 - np.log(self.sigma), axis=-1) - np.log(y) - 0.5 * math.log(2 * math.pi)
        if self.base is None:
            return neural
        b, t = self.base, self.age + y
        zb = (np.log(t / 100) - b.mu) / b.sigma
        base = -0.5 * zb**2 - math.log(b.sigma) - np.log(t) - 0.5 * math.log(2 * math.pi) - b.log_survival(self.age)
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log1p(-self.g) + base if self.g < 1 else -np.inf, np.log(self.g) + neural)


class Experts(nn.Module):
    """WP06's trunk and four lognormal heads. Added inputs enter the first layer through one extra weight matrix, which
    equals a wider first layer and leaves the original weights as they were."""

    def __init__(self, arch, extra):
        super().__init__()
        self.arch = arch
        self.trunk = nn.Sequential(nn.Linear(139, 64), nn.GELU(), nn.Dropout(0.1)).double()
        self.heads = nn.ModuleList(nn.Linear(64, 2).double() for _ in range(4))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() % 2**31 + 2)
            added = extra + (4 if arch.experts == "features" else 0)
            self.widen = nn.Linear(added, 64, bias=False).double() if added and arch.readout == "source" else None
            if arch.readout == "compact":
                self.compact = nn.Sequential(nn.Linear(87, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.GELU(),
                                             nn.Dropout(0.1)).double()

    def forward(self, history, regimes, extra, compact, stages, location=None):
        """Returns mu and raw scale, [batch, event, stage * regime]."""
        o = len(regimes)
        lead = history.shape[:-1]
        if self.arch.readout == "compact":
            hidden = self.compact(compact.double())[..., None, :].expand(*lead, o, -1)
        else:
            x = torch.cat((history.double()[..., None, :].expand(*lead, o, -1), regimes.expand(*lead, -1, -1)), -1)
            added = [] if extra is None else [extra.double()]
            if self.arch.experts == "features":
                added.append(stages)
            if self.widen is None:
                hidden = self.trunk(x)
            else:
                first = self.trunk[0](x) + self.widen(torch.cat(added, -1))[..., None, :]
                hidden = self.trunk[2](self.trunk[1](first))
        heads = self.heads if self.arch.experts == "posterior" else [self.heads[0]] * 4
        raw = torch.stack([h(hidden) for h in heads], -3).flatten(-3, -2)
        mu, s = raw.unbind(-1)
        if location is not None:
            mu = mu + location.double()[..., None]
        return mu, 0.05 + SCALE * s.sigmoid()
