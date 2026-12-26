"""The forecast as one distribution: 36 lognormal components, then four adjustable time bands (handbook 8.1, 8.2, 8.9).

Times are seconds, component parameters describe log(time / 100 s), algebra is float64. Every number that is reported or
trained on (likelihood, risk, mean, quantile, variance) comes from this one object, so they cannot disagree."""
import math

import torch

from objectives.survival import CENSORED, EXACT, INTERVAL, NONE, log_density, log_difference, log_interval

EDGES = (100.0, 300.0, 600.0)
INF = math.inf


def lse(x, dim=-1):
    return torch.logsumexp(x, dim)


class Lifetime:
    def __init__(self, log_weight, mu, sd, eta=None, edges=EDGES):
        """log_weight, mu, sd [..., C]; eta [..., len(edges) + 1] or None for no adjustment."""
        self.log_weight, self.mu, self.sd = (x.double() for x in torch.broadcast_tensors(log_weight, mu, sd))
        self.edges = tuple(float(e) for e in edges)
        self.eta = None if eta is None else eta.double()
        self._bands = None

    # ---- before the adjustment ----------------------------------------------------------------------------------
    def base_log_mass(self, lower, upper):
        """log P0(lower < life <= upper), [..., H]; -inf where the interval is empty."""
        lower, upper = torch.broadcast_tensors(torch.as_tensor(lower, dtype=torch.float64), torch.as_tensor(upper, dtype=torch.float64))
        some = upper > lower
        lo, hi = torch.where(some, lower, 0.0), torch.where(some, upper, INF)
        value = lse(self.log_weight[..., None, :] + log_interval(lo, hi, self.mu[..., None, :], self.sd[..., None, :]))
        return torch.where(some, value, -INF)

    def _grid(self, r):
        """Accepts [H] or [..., H] and returns [..., H] in float64."""
        r = torch.as_tensor(r, dtype=torch.float64, device=self.mu.device)
        return r.expand(*self.mu.shape[:-1], r.shape[-1]) if r.ndim <= 1 else r

    def bands(self):
        """(log p0, log q, log Z): band masses before and after the adjustment, [..., 4]."""
        if self._bands is None:
            b = self.mu.new_tensor((0.0, *self.edges, INF))
            p = self.base_log_mass(self._grid(b[:-1]), self._grid(b[1:]))
            eta = torch.zeros_like(p) if self.eta is None else self.eta
            z = lse(p + eta)
            self._bands = p, p + eta - z[..., None], z
        return self._bands

    # ---- distribution functions ----------------------------------------------------------------------------------
    def _pieces(self, lower, upper):
        """log P(lower < life <= upper), split at the band edges."""
        if self.eta is None:
            return self.base_log_mass(lower, upper)
        b, parts = (0.0, *self.edges, INF), []
        for j in range(len(b) - 1):
            parts.append(self.base_log_mass(lower.clamp_min(b[j]), upper.clamp_max(b[j + 1])) + self.eta[..., j, None])
        return lse(torch.stack(parts, -1)) - self.bands()[2][..., None]

    def log_cdf(self, r):
        r = self._grid(r)
        return self._pieces(torch.zeros_like(r), r)

    def log_sf(self, r):
        r = self._grid(r)
        return self._pieces(r, torch.full_like(r, INF))

    def log_interval(self, lower, upper):
        return self._pieces(self._grid(lower), self._grid(upper))

    def sf(self, r):
        """Survival without logarithms: cheaper, exact to about 1e-15 in absolute terms. Used on training grids."""
        r = self._grid(r)
        base = self._base_sf(r)
        if self.eta is None:
            return base
        edge = self._base_sf(self._grid(self.edges))
        edge = torch.cat((torch.ones_like(edge[..., :1]), edge, torch.zeros_like(edge[..., :1])), -1)
        _, _, z = self.bands()
        scale = (self.eta - z[..., None]).exp()
        out = 0.0
        for j in range(scale.shape[-1]):
            out = out + scale[..., j, None] * (torch.minimum(base, edge[..., j, None]) - edge[..., j + 1, None]).clamp_min(0)
        return out

    def _base_sf(self, r):
        positive = r > 0
        z = (torch.where(positive, r, 1.0).div(100).log()[..., None] - self.mu[..., None, :]) / self.sd[..., None, :]
        return torch.where(positive, (self.log_weight.exp()[..., None, :] * torch.special.ndtr(-z)).sum(-1), 1.0)

    def log_pdf(self, t):
        """Density per second at one time per forecast, [...]."""
        t = torch.as_tensor(t, dtype=torch.float64)
        value = lse(self.log_weight + log_density(t, self.mu, self.sd))
        if self.eta is None:
            return value
        band = torch.bucketize(t, self.mu.new_tensor(self.edges))  # b[j-1] < t <= b[j]
        return value + self.eta.gather(-1, band[..., None])[..., 0] - self.bands()[2]

    def nll(self, kind, exact, lower, upper):
        """Minus log-likelihood per second for exact, right-censored and interval outcomes; zero where kind is NONE."""
        out = self.mu.new_zeros(kind.shape)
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
            out[on] = value
        return out

    @property
    def shape(self):
        """Leading dimensions, without the components."""
        return self.mu.shape[:-1]

    def detach(self):
        return Lifetime(self.log_weight.detach(), self.mu.detach(), self.sd.detach(), None if self.eta is None else self.eta.detach(), self.edges)

    def __getitem__(self, index):
        return Lifetime(self.log_weight[index], self.mu[index], self.sd[index], None if self.eta is None else self.eta[index],
                        self.edges)

    # ---- moments and quantiles -----------------------------------------------------------------------------------
    def component_moments(self):
        """Per component: log weight after the adjustment, mean and variance (seconds) inside the adjusted distribution."""
        if self.eta is None:
            m = 100 * torch.exp(self.mu + self.sd.square() / 2)
            return self.log_weight, m, torch.expm1(self.sd.square()) * m.square()
        logs = torch.log(self.mu.new_tensor((*self.edges,)) / 100)
        scale = (self.eta - self.bands()[2][..., None]).exp()  # [..., 4]
        parts = []
        for h in range(3):
            z = (logs - self.mu[..., None] - h * self.sd.square()[..., None]) / self.sd[..., None]
            low = torch.special.ndtr(z)
            up = torch.special.ndtr(-z)
            one = torch.ones_like(low[..., :1])
            lower_tail = torch.diff(torch.cat((one * 0, low, one), -1), dim=-1)
            upper_tail = -torch.diff(torch.cat((one, up, one * 0), -1), dim=-1)
            mass = torch.where(torch.cat((z, z[..., -1:]), -1) > 0, upper_tail, lower_tail)  # keeps digits in both tails
            parts.append(100.0**h * torch.exp(h * self.mu + h * h * self.sd.square() / 2) * (mass * scale[..., None, :]).sum(-1))
        zero, first, second = parts
        safe = zero.clamp_min(1e-300)
        mean = first / safe
        return self.log_weight + safe.log(), mean, (second / safe - mean.square()).clamp_min(0)

    def mean(self):
        w, m, _ = self.component_moments()
        return (w.exp() * m).sum(-1)

    def variance(self):
        w, m, v = self.component_moments()
        mean = (w.exp() * m).sum(-1)
        return (w.exp() * (v + (m - mean[..., None]).square())).sum(-1)

    def parts(self, nodes, states):
        """Mean, and the variance split into spread inside experts, between states at one speed, and between speeds."""
        w, m, v = (x.unflatten(-1, (nodes, states)) for x in self.component_moments())
        w = w.exp()
        p = w.sum(-1)
        node = (w * m).sum(-1) / p.clamp_min(1e-300)
        mean = (p * node).sum(-1)
        return mean, (w * v).sum((-1, -2)), (w * (m - node[..., None]).square()).sum((-1, -2)), \
            (p * (node - mean[..., None]).square()).sum(-1)

    @torch.no_grad()
    def quantile(self, q, steps=70):
        """[..., Q] by bisection on the logarithm of time."""
        q = torch.as_tensor(q, dtype=torch.float64)
        lo = torch.full((*self.mu.shape[:-1], len(q)), math.log(1e-6), dtype=torch.float64)
        hi = torch.full_like(lo, math.log(1e12))
        for _ in range(steps):
            mid = (lo + hi) / 2
            low = 1 - self.sf(mid.exp()) < q
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        return ((lo + hi) / 2).exp()

    # ---- other views of the same forecast ------------------------------------------------------------------------
    def conditional_sf(self, gap_s, r):
        """S(gap + r) / S(gap): the forecast after `gap` further seconds without failure and without news (handbook 9.5).
        Second result: False where S(gap) is below 1e-6 and nothing can be said."""
        gap = torch.as_tensor(gap_s, dtype=torch.float64)[..., None]
        base = self.sf(gap)
        ok = base[..., 0] > 1e-6
        return self.sf(gap + self._grid(r)) / torch.where(ok[..., None], base, 1.0), ok

    def scaled(self, factor, keep_mean=False):
        """Wider or narrower components; keep_mean shifts the location so that the unadjusted mean stays."""
        sd = self.sd * factor
        mu = self.mu + (self.sd.square() - sd.square()) / 2 if keep_mean else self.mu
        return Lifetime(self.log_weight, mu, sd, self.eta, self.edges)

    @torch.no_grad()
    def crps(self, y, points=80):
        """Integral of (F - 1[r >= y])^2, by Gauss-Legendre between band edges and y, then on a log scale to infinity."""
        import numpy as np

        y = torch.as_tensor(y, dtype=torch.float64)
        x, w = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(points))
        x, w = (x + 1) / 2, w / 2
        cuts = torch.stack([torch.zeros_like(y), *(torch.full_like(y, e) for e in self.edges), y], -1).sort(-1).values
        total = torch.zeros_like(y)
        for a, b in zip(cuts.unbind(-1)[:-1], cuts.unbind(-1)[1:]):
            r = a[..., None] + (b - a)[..., None] * x**2  # denser near the left end, where a density may rise steeply
            s = self.sf(r)
            f = torch.where(r < y[..., None], 1 - s, s)
            total = total + (f.square() * w * 2 * x).sum(-1) * (b - a)
        top = cuts[..., -1]
        end = torch.maximum(self.quantile([1 - 1e-7])[..., 0], top * 2)
        for a, b in ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0)):
            span = (end / top).log()
            u = (a + (b - a) * x) * span[..., None]
            r = top[..., None] * u.exp()
            total = total + (self.sf(r).square() * r * w).sum(-1) * (b - a) * span
        return total


def mix(parts, weights):
    """Average of several forecasts as one mixture of all their components; adjusted forecasts keep their own bands."""
    return Mixed(parts, weights)


class Mixed:
    """Weighted average of distributions (ensembles, stacks). Offers the functions that scoring needs."""

    def __init__(self, parts, weights):
        self.parts, self.weights = list(parts), [float(w) for w in weights]
        if abs(sum(self.weights) - 1) > 1e-9 or min(self.weights) < 0:
            raise ValueError("weights must be non-negative and sum to one")

    def sf(self, r):
        return sum(w * p.sf(r) for w, p in zip(self.weights, self.parts) if w)

    def log_pdf(self, t):
        return lse(torch.stack([p.log_pdf(t) + math.log(w) for w, p in zip(self.weights, self.parts) if w], -1))

    def mean(self):
        return sum(w * p.mean() for w, p in zip(self.weights, self.parts) if w)

    def variance(self):
        m = self.mean()
        return sum(w * (p.variance() + (p.mean() - m).square()) for w, p in zip(self.weights, self.parts) if w)

    def nll(self, kind, exact, lower, upper):
        rows = [math.log(w) - p.nll(kind, exact, lower, upper) for w, p in zip(self.weights, self.parts) if w]
        return torch.where(kind == NONE, 0.0, -lse(torch.stack(rows, -1)))

    @property
    def mu(self):
        return self.parts[0].mu

    def _grid(self, r):
        return self.parts[0]._grid(r)

    edges = EDGES
    quantile = Lifetime.quantile
    crps = Lifetime.crps


__all__ = ["Lifetime", "Mixed", "mix", "lse", "log_difference", "EDGES"]
