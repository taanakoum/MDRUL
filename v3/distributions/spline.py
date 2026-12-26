"""Monotone rational-quadratic splines and the direct law of the remaining life built on them (V3 handbook 8).

R = 100 exp(m0 + s0 T2(T1(e))) with e standard normal. Raw parameters of zero give the identity, so an untrained expert is
the lognormal of the fit tools. Outside [-5, 5] a transform is the identity."""
import math

import numpy as np
import torch
from torch.nn import functional as F

SPAN, FLOOR = 5.0, 1e-3
UNIT_SLOPE = math.log(math.expm1(1 - FLOOR))  # raw value of an interior slope of one


def width(bins):
    """Raw numbers per transform: widths, heights and interior slopes. The two boundary slopes are one and have no parameter."""
    return 3 * bins - 1


def knots(raw):
    """raw [..., 3K - 1] -> positions x, y [..., K + 1] and slopes [..., K + 1]."""
    k = (raw.shape[-1] + 1) // 3
    raw = raw.double()
    size = lambda a: FLOOR + (2 * SPAN - FLOOR * k) * torch.softmax(a, -1)  # noqa: E731
    edge = lambda a: torch.cat((torch.zeros_like(a[..., :1]), torch.cumsum(a, -1)), -1) - SPAN  # noqa: E731
    d = FLOOR + F.softplus(raw[..., 2 * k:] + UNIT_SLOPE)
    one = torch.ones_like(d[..., :1])
    return edge(size(raw[..., :k])), edge(size(raw[..., k: 2 * k])), torch.cat((one, d, one), -1)


def _bin(at, v):
    """Values of the bin that holds v: at [..., K + 1], v [..., H] -> index [..., H]."""
    return (torch.searchsorted(at.detach().contiguous(), v.detach().contiguous(), right=True) - 1).clamp(0, at.shape[-1] - 2)


def _pieces(k, i):
    x, y, d = k
    take = lambda a, j: a.gather(-1, j)  # noqa: E731
    w, h = take(x, i + 1) - take(x, i), take(y, i + 1) - take(y, i)
    return take(x, i), take(y, i), w, h, h / w, take(d, i), take(d, i + 1)


def _slope(theta, s, d0, d1):
    b = s + (d0 + d1 - 2 * s) * theta * (1 - theta)
    return 2 * s.log() + torch.log(d1 * theta.square() + 2 * s * theta * (1 - theta) + d0 * (1 - theta).square()) - 2 * b.log()


def forward(k, u):
    """T(u) and log T'(u) for u [..., H]."""
    inside = u.abs() < SPAN
    v = torch.where(inside, u, 0.0)
    x, y, w, h, s, d0, d1 = _pieces(k, _bin(k[0], v))
    t = ((v - x) / w).clamp(0, 1)
    out = y + h * (s * t.square() + d0 * t * (1 - t)) / (s + (d0 + d1 - 2 * s) * t * (1 - t))
    return torch.where(inside, out, u), torch.where(inside, _slope(t, s, d0, d1), 0.0)


def inverse(k, y):
    """T^-1(y) and log T' there. The root is taken in the form that stays exact when the quadratic term vanishes."""
    inside = y.abs() < SPAN
    v = torch.where(inside, y, 0.0)
    x0, y0, w, h, s, d0, d1 = _pieces(k, _bin(k[1], v))
    r = ((v - y0) / h).clamp(0, 1)
    c = d0 + d1 - 2 * s
    a, b = s - d0 + r * c, d0 - r * c
    root = torch.sqrt((b.square() + 4 * a * r * s).clamp_min(1e-300))
    straight = a.abs() < 1e-10
    low = b + root
    t = torch.where(straight, r * s / torch.where(straight, b, 1.0), 2 * r * s / torch.where(straight, 1.0, low)).clamp(0, 1)
    return torch.where(inside, x0 + w * t, y), torch.where(inside, _slope(t, s, d0, d1), 0.0)


@torch.no_grad()
def inverse_by_bisection(k, y, steps=60):
    lo, hi = torch.full_like(y, -SPAN), torch.full_like(y, SPAN)
    for _ in range(steps):
        mid = (lo + hi) / 2
        low = forward(k, mid)[0] < y
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return torch.where(y.abs() < SPAN, (lo + hi) / 2, y)


# ---- base distributions --------------------------------------------------------------------------------------------------
_X, _W = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(32))


def student5_log_sf(t):
    """log P(T > t) for Student's t with 5 degrees of freedom: 8 / (3 pi) times the integral of sin^4 from 0 to acot(t / sqrt 5).
    Nothing is subtracted, so far tails keep their digits; differentiable."""
    top = torch.atan2(torch.tensor(math.sqrt(5.0), dtype=torch.float64), t.double())
    x = top[..., None] * (_X + 1) / 2
    return torch.log(8 / (3 * math.pi) * top / 2 * (torch.sin(x).pow(4) * _W).sum(-1))


def student5_log_pdf(t):
    return math.log(8 / (3 * math.pi * math.sqrt(5))) - 3 * torch.log1p(t.square() / 5)


def _nodes(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return torch.tensor(x * math.sqrt(2)), torch.tensor(w / math.sqrt(math.pi))


class Direct:
    """Components [..., C] given by raw spline numbers [..., C, layers, 3K - 1]. base "normal": exponential output; "t5":
    Student base with a softplus output, whose mean exists."""

    def __init__(self, raw, m0, s0, base="normal"):
        self.raw, self.base = raw, base
        self.m0, self.s0 = (torch.as_tensor(v, dtype=torch.float64) for v in (m0, s0))
        self.layers = [knots(raw[..., i, :]) for i in range(raw.shape[-2])]

    def back(self, r):
        """r [..., 1, H] seconds -> e and the summed log slopes, [..., C, H]."""
        q = r / 100
        y = (torch.log(q) if self.base == "normal" else q + torch.log(-torch.expm1(-q))) - self.m0
        y = (y / self.s0).expand(*self.raw.shape[:-2], r.shape[-1])
        total = torch.zeros_like(y)
        for k in reversed(self.layers):
            y, slope = inverse(k, y)
            total = total + slope
        return y, total

    def ahead(self, e):
        """e [..., C, N] -> seconds."""
        for k in self.layers:
            e = forward(k, e)[0]
        y = self.m0 + self.s0 * e
        return 100 * (torch.exp(y) if self.base == "normal" else F.softplus(y))

    def logs(self, r):
        e = self.back(r)[0]
        return (torch.special.log_ndtr(-e), torch.special.log_ndtr(e)) if self.base == "normal" else (student5_log_sf(e), student5_log_sf(-e))

    def log_pdf(self, t):
        e, slope = self.back(t[..., None])
        e, slope = e[..., 0], slope[..., 0]
        if self.base == "normal":
            return -0.5 * e.square() - 0.5 * math.log(2 * math.pi) - slope - self.s0.log() - t.log()
        return student5_log_pdf(e) - slope - self.s0.log() - math.log(100) - torch.log(-torch.expm1(-t / 100))

    def hermite(self, nodes=64):
        """The handbook's rule for the normal base. Between uneven knots it can be some percent off, which doubling the nodes
        reveals; `moments` therefore integrates between the knots (decision V3-D06)."""
        x, w = _nodes(nodes)
        r = self.ahead(x.expand(*self.raw.shape[:-2], nodes))
        return (r * w).sum(-1), (r.square() * w).sum(-1)

    def breaks(self):
        """Values of e where the transform changes its formula, sorted, from -5 to 5."""
        at = []
        for i, k in enumerate(self.layers):
            e = k[0]
            for before in reversed(self.layers[:i]):
                e = inverse(before, e)[0]
            at.append(e if i == 0 else e[..., 1:-1])
        return torch.cat(at, -1).sort(-1).values.detach()

    def moments(self, nodes=6):
        """First and second moment: Gauss-Legendre between neighbouring knots, tails apart."""
        b = self.breaks()
        x, w = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(nodes))
        half = (b[..., 1:] - b[..., :-1])[..., None] / 2
        e = ((b[..., 1:] + b[..., :-1])[..., None] / 2 + half * x).flatten(-2)
        w = (half * w).flatten(-2)
        r = self.ahead(e)
        if self.base == "normal":
            p = torch.exp(-0.5 * e.square()) / math.sqrt(2 * math.pi) * w
            out = []
            for h in (1, 2):  # beyond the knots the law is lognormal
                s = h * self.s0
                tails = torch.special.ndtr(-(SPAN - s)) + torch.special.ndtr(-SPAN - s)
                out.append((r.pow(h) * p).sum(-1) + 100.0**h * torch.exp(h * self.m0 + s.square() / 2) * tails)
            return tuple(out)
        p = torch.exp(student5_log_pdf(e)) * w
        x, w = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(64))  # e = sqrt(5) tan v: density 8 / (3 pi) cos^4 v
        a = math.atan(SPAN / math.sqrt(5))
        v, w = a + (x + 1) / 2 * (math.pi / 2 - a), w / 2 * (math.pi / 2 - a) * 8 / (3 * math.pi)
        far = torch.cat((math.sqrt(5) * torch.tan(v), -math.sqrt(5) * torch.tan(v)))
        q = (w * torch.cos(v).pow(4)).repeat(2)
        y = 100 * F.softplus(self.m0 + self.s0 * far)
        return (r * p).sum(-1) + (y * q).sum(), (r.square() * p).sum(-1) + (y.square() * q).sum()

    def sample(self, noise):
        return self.ahead(noise)

    def detach(self):
        return Direct(self.raw.detach(), self.m0, self.s0, self.base)

    def __getitem__(self, index):
        return Direct(self.raw[index], self.m0, self.s0, self.base)
