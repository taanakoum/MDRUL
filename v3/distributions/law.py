"""One interface for every distribution of the remaining life (V3 handbook 8). Times are seconds, algebra is float64.

A part holds C component distributions per forecast: `logs(r)` for r [..., 1, H] gives (log survival, log cdf) [..., C, H],
`log_pdf(t)` for t [..., 1] gives [..., C], `moments()` gives first and second moments [..., C]. `Mixture` weights the
components of one part, `Blend` weights whole laws. Everything reported comes from these, never from averaged quantiles."""
import math

import numpy as np
import torch

from objectives.survival import CENSORED, EXACT, INTERVAL, NONE

LEAST = -1e300
EDGES = (100.0, 300.0, 600.0)


def lse(x, dim=-1):
    return torch.logsumexp(x, dim)


def log_minus(a, b):
    """log(exp(a) - exp(b)) for a >= b; -inf where they are equal. Gradients stay finite there."""
    gap = b - a
    open_ = gap < 0
    safe = torch.where(open_, gap, -1.0)
    near = safe > -math.log(2)
    value = torch.where(near, torch.log(-torch.expm1(torch.where(near, safe, -0.1))), torch.log1p(-torch.exp(torch.where(near, -1.0, safe))))
    return torch.where(open_, torch.where(open_, a, 0.0) + value, -math.inf)


def seconds(r, lead):
    r = torch.as_tensor(r, dtype=torch.float64)
    return r.expand(*lead, r.shape[-1]) if r.ndim <= 1 else r


class Law:
    """Needs `shape`, `log_pdf`, `log_sf`, `log_cdf`."""

    def sf(self, r):
        return self.log_sf(r).exp()

    def cdf(self, r):
        return self.log_cdf(r).exp()

    def log_interval(self, lower, upper):
        """log P(lower < life <= upper), from whichever tail keeps the digits."""
        s0, s1, f0, f1 = self.log_sf(lower), self.log_sf(upper), self.log_cdf(lower), self.log_cdf(upper)
        return torch.where(s0 < f1, log_minus(s0, s1), log_minus(f1, f0))

    def nll(self, kind, exact, lower, upper):
        """Minus log-likelihood per second for exact, censored and interval outcomes; zero where nothing is known."""
        out = torch.zeros(kind.shape, dtype=torch.float64)
        for code in (EXACT, CENSORED, INTERVAL):
            on = kind == code
            if not on.any():
                continue
            d = self[on]
            if code == EXACT:
                if (exact[on] <= 0).any():
                    raise ValueError("exact outcomes must be positive")
                value = -d.log_pdf(exact[on])
            elif code == CENSORED:
                value = -d.log_sf(lower[on][:, None])[:, 0]
            else:
                value = -d.log_interval(lower[on][:, None], upper[on][:, None])[:, 0]
            if not value.isfinite().all():
                raise ArithmeticError(f"non-finite likelihood, outcome kind {code}, first at {on.nonzero()[0].tolist()}")
            out = out.index_put((on,), value)
        return out

    @torch.no_grad()
    def quantile(self, q, steps=80):
        """[..., Q]: the smallest time whose cdf reaches q, by bisection on log time."""
        q = torch.as_tensor(q, dtype=torch.float64)
        lo = torch.full((*self.shape, len(q)), math.log(1e-6), dtype=torch.float64)
        hi = torch.full_like(lo, math.log(1e12))
        for _ in range(steps):
            mid = (lo + hi) / 2
            low = self.cdf(mid.exp()) < q
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        return hi.exp()

    def conditional_sf(self, gap_s, r):
        """S(gap + r) / S(gap) and whether it is defined: the forecast after `gap` seconds of verified survival."""
        gap = torch.as_tensor(gap_s, dtype=torch.float64)[..., None]
        base = self.log_sf(gap)
        ok = base[..., 0] > math.log(1e-6)
        return torch.exp(self.log_sf(gap + seconds(r, self.shape)) - torch.where(ok[..., None], base, 0.0)), ok

    @torch.no_grad()
    def crps(self, y, points=80):
        """Integral of (F - 1[r >= y])^2: Gauss-Legendre between the usual horizons and y, then on a log scale."""
        y = torch.as_tensor(y, dtype=torch.float64)
        x, w = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(points))
        x, w = (x + 1) / 2, w / 2
        cuts = torch.stack([torch.zeros_like(y), *(torch.full_like(y, e) for e in EDGES), y], -1).sort(-1).values
        total = torch.zeros_like(y)
        for a, b in zip(cuts.unbind(-1)[:-1], cuts.unbind(-1)[1:]):
            r = a[..., None] + (b - a)[..., None] * x**2
            s = self.sf(r)
            total = total + (torch.where(r < y[..., None], 1 - s, s).square() * w * 2 * x).sum(-1) * (b - a)
        top = cuts[..., -1]
        end = torch.maximum(self.quantile([1 - 1e-7])[..., 0], top * 2)
        for a, b in ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0)):
            span = (end / top).log()
            r = top[..., None] * ((a + (b - a) * x) * span[..., None]).exp()
            total = total + (self.sf(r).square() * r * w).sum(-1) * (b - a) * span
        return total


class Mixture(Law):
    def __init__(self, log_weight, part):
        """log_weight [..., C], normalized; -inf removes a component."""
        self.log_weight, self.part = log_weight.double(), part

    @property
    def shape(self):
        return self.log_weight.shape[:-1]

    def _sides(self, r):
        r = seconds(r, self.shape)
        on = r > 0
        s, f = self.part.logs(torch.where(on, r, 1.0)[..., None, :])
        w = self.log_weight[..., None]
        return on, lse(w + s, -2), lse(w + f, -2)

    def log_sf(self, r):
        on, s, _ = self._sides(r)
        return torch.where(on, s, 0.0)

    def log_cdf(self, r):
        on, _, f = self._sides(r)
        return torch.where(on, f, LEAST)

    def log_pdf(self, t):
        return lse(self.log_weight + self.part.log_pdf(torch.as_tensor(t, dtype=torch.float64)[..., None]))

    def moments(self):
        a, b = self.part.moments()
        w = self.log_weight.exp()
        return (w * a).sum(-1), (w * b).sum(-1)

    def mean(self):
        return self.moments()[0]

    def variance(self):
        a, b = self.moments()
        return b - a.square()

    def parts(self, nodes, states):
        """Mean and the variance inside experts, between states at one speed, between speeds (handbook 9.6)."""
        a, b = (x.unflatten(-1, (nodes, states)) for x in self.part.moments())
        w = self.log_weight.exp().unflatten(-1, (nodes, states))
        p = w.sum(-1)
        node = (w * a).sum(-1) / p.clamp_min(1e-300)
        mean = (p * node).sum(-1)
        return mean, (w * (b - a.square())).sum((-1, -2)), (w * (a - node[..., None]).square()).sum((-1, -2)), \
            (p * (node - mean[..., None]).square()).sum(-1)

    def detach(self):
        return Mixture(self.log_weight.detach(), self.part.detach())

    def __getitem__(self, index):
        return Mixture(self.log_weight[index], self.part[index])


class Blend(Law):
    """Laws from different branches with weights per forecast, [..., B]. A branch of weight zero is never evaluated into the sum."""

    def __init__(self, laws, log_weight):
        self.laws, self.log_weight = list(laws), log_weight.double()

    @property
    def shape(self):
        return self.log_weight.shape[:-1]

    def _join(self, rows, extra=0):
        w = self.log_weight.view(*self.log_weight.shape[:-1], *[1] * extra, self.log_weight.shape[-1])
        x = torch.stack(rows, -1)
        off = torch.isneginf(w)
        return lse(torch.where(off, 0.0, w) + torch.where(off, LEAST, x))

    def log_sf(self, r):
        return self._join([p.log_sf(r) for p in self.laws], 1)

    def log_cdf(self, r):
        return self._join([p.log_cdf(r) for p in self.laws], 1)

    def log_pdf(self, t):
        return self._join([p.log_pdf(t) for p in self.laws])

    def moments(self):
        w = self.log_weight.exp()
        rows = [moments_of(p) for p in self.laws]
        return tuple((w * torch.stack([r[k] for r in rows], -1)).sum(-1) for k in (0, 1))

    mean, variance = Mixture.mean, Mixture.variance

    def detach(self):
        return Blend([p.detach() for p in self.laws], self.log_weight.detach())

    def __getitem__(self, index):
        return Blend([p[index] for p in self.laws], self.log_weight[index])


def moments_of(law):
    if hasattr(law, "moments"):
        return law.moments()
    a = law.mean()
    return a, law.variance() + a.square()


class Lognormal:
    """Components 100 exp(N(mu, sd^2)) seconds."""

    def __init__(self, mu, sd):
        self.mu, self.sd = (x.double() for x in torch.broadcast_tensors(mu, sd))

    def logs(self, r):
        z = (torch.log(r / 100) - self.mu[..., None]) / self.sd[..., None]
        return torch.special.log_ndtr(-z), torch.special.log_ndtr(z)

    def log_pdf(self, t):
        z = (torch.log(t / 100) - self.mu) / self.sd
        return -0.5 * z.square() - self.sd.log() - t.log() - 0.5 * math.log(2 * math.pi)

    def moments(self):
        v = self.sd.square()
        return 100 * torch.exp(self.mu + v / 2), 1e4 * torch.exp(2 * self.mu + 2 * v)

    def detach(self):
        return Lognormal(self.mu.detach(), self.sd.detach())

    def __getitem__(self, index):
        return Lognormal(self.mu[index], self.sd[index])


class Histogram(Law):
    """Branch S (handbook 8, structural law): simulated first crossings in bins of 100 s, then an exponential tail."""

    def __init__(self, log_mass, excess_s=1000.0, width_s=100.0):
        """log_mass [..., bins + 1], normalized; the last entry is the tail beyond the last bin."""
        self.log_mass, self.width = log_mass.double(), float(width_s)
        self.excess = torch.as_tensor(excess_s, dtype=torch.float64).clamp_min(100.0)
        p = self.log_mass
        self.behind = torch.cat((torch.full_like(p[..., :1], LEAST), torch.logcumsumexp(p, -1)), -1)     # log mass before each edge
        self.ahead = torch.cat((torch.logcumsumexp(p.flip(-1), -1).flip(-1), torch.full_like(p[..., :1], LEAST)), -1)

    @classmethod
    def from_counts(cls, counts, pseudo=0.5, **k):
        """counts [..., bins + 1] of simulated positive lives."""
        c = counts.double() + pseudo
        return cls((c / c.sum(-1, keepdim=True)).log(), **k)

    @property
    def shape(self):
        return self.log_mass.shape[:-1]

    def _place(self, r):
        n = self.log_mass.shape[-1] - 1
        j = torch.div(r, self.width, rounding_mode="floor").clamp(0, n).long()
        return n, j, r - j * self.width

    def _at(self, x, j):
        return x.gather(-1, j.reshape(*self.shape, -1)).reshape(j.shape)

    def log_sf(self, r):
        r = seconds(r, self.shape).clamp_min(0)
        n, j, rest = self._place(r)
        inside = torch.logaddexp(self._at(self.ahead, j + 1), self._at(self.log_mass, j) + torch.log1p(-(rest / self.width).clamp(0, 1 - 1e-16)))
        return torch.where(j < n, inside, self._at(self.log_mass, j) - rest / self.excess)

    def log_cdf(self, r):
        r = seconds(r, self.shape)
        on = r > 0
        n, j, rest = self._place(r.clamp_min(1e-300))
        share = torch.where(j < n, torch.log((rest / self.width).clamp_min(1e-300)), torch.log(-torch.expm1(-rest / self.excess).clamp(max=-1e-300)))
        return torch.where(on, torch.logaddexp(self._at(self.behind, j), self._at(self.log_mass, j) + share), LEAST)

    def log_pdf(self, t):
        n, j, rest = self._place(t[..., None])
        out = torch.where(j < n, self._at(self.log_mass, j) - math.log(self.width), self._at(self.log_mass, j) - self.excess.log() - rest / self.excess)
        return out[..., 0]

    def moments(self):
        n = self.log_mass.shape[-1] - 1
        a = torch.arange(n, dtype=torch.float64) * self.width
        p, top = self.log_mass.exp(), n * self.width
        one = (p[..., :-1] * (a + self.width / 2)).sum(-1) + p[..., -1] * (top + self.excess)
        two = (p[..., :-1] * (a.square() + a * self.width + self.width**2 / 3)).sum(-1) + p[..., -1] * (top**2 + 2 * top * self.excess + 2 * self.excess.square())
        return one, two

    mean, variance = Mixture.mean, Mixture.variance

    def detach(self):
        return Histogram(self.log_mass.detach(), self.excess, self.width)

    def __getitem__(self, index):
        return Histogram(self.log_mass[index], self.excess, self.width)


__all__ = ["Law", "Mixture", "Blend", "Lognormal", "Histogram", "lse", "log_minus", "NONE", "EXACT", "CENSORED", "INTERVAL"]
