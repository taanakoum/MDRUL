"""A remaining life with a constant hazard inside each time band (the direct hazard control of handbook 8.9, 12.1). It offers
the functions of `Lifetime` that likelihoods and scores need, all in closed form."""
import torch

from objectives.survival import CENSORED, EXACT, INTERVAL


class Piecewise:
    def __init__(self, log_hazard, edges):
        """log_hazard [..., J + 1] per 100 s; edges: J inner band edges in seconds."""
        self.log_hazard, self.edges = log_hazard.double(), tuple(map(float, edges))
        self.low = torch.tensor((0.0, *self.edges), dtype=torch.float64)
        self.h = self.log_hazard.exp() / 100
        steps = self.h[..., :-1] * torch.diff(self.low)
        self.start = torch.cat((torch.zeros_like(steps[..., :1]), steps.cumsum(-1)), -1)  # cumulative hazard at each band's start

    shape = property(lambda self: self.log_hazard.shape[:-1])

    def __getitem__(self, index):
        return Piecewise(self.log_hazard[index], self.edges)

    def _at(self, r):
        r = torch.as_tensor(r, dtype=torch.float64)
        r = r.expand(*self.shape, r.shape[-1]) if r.ndim <= 1 else r
        j = torch.bucketize(r, self.low[1:])
        return r, j

    def log_sf(self, r):
        r, j = self._at(r)
        return -(self.start.gather(-1, j) + self.h.gather(-1, j) * (r - self.low[j]))

    def sf(self, r):
        return self.log_sf(r).exp()

    def log_pdf(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)[..., None]
        _, j = self._at(t)
        return (torch.log(self.h.gather(-1, j)) + self.log_sf(t))[..., 0]

    def nll(self, kind, exact, lower, upper):
        out = torch.zeros(kind.shape, dtype=torch.float64)
        for code in (EXACT, CENSORED, INTERVAL):
            on = kind == code
            if on.any():
                d = self[on]
                if code == EXACT:
                    value = d.log_pdf(exact[on])
                else:
                    value = d.log_sf(lower[on][:, None])[:, 0]
                    if code == INTERVAL:
                        value = value + torch.log(-torch.expm1(d.log_sf(upper[on][:, None])[:, 0] - value))
                out = out.index_put((on,), -value)
        return out

    def _integral(self, start, power):
        """Integral of S^power from start [...] to infinity."""
        low = torch.maximum(self.low.expand(*self.shape, -1), start[..., None])
        high = torch.cat((self.low[1:].expand(*self.shape, -1).maximum(start[..., None]), torch.full((*self.shape, 1), torch.inf, dtype=torch.float64)), -1)
        at = lambda r: torch.exp(-power * (self.start + self.h * (r - self.low)))  # noqa: E731
        return ((at(low) - at(high)) / (power * self.h)).sum(-1)

    def mean(self):
        return self._integral(torch.zeros(self.shape, dtype=torch.float64), 1)

    def quantile(self, q):
        need = -torch.log1p(-torch.as_tensor(q, dtype=torch.float64)).expand(*self.shape, -1).contiguous()
        j = torch.searchsorted(self.start.contiguous(), need, right=True).sub(1).clamp(0, len(self.edges))
        return self.low[j] + (need - self.start.gather(-1, j)) / self.h.gather(-1, j)

    def crps(self, y):
        """Integral of (1 - S)^2 up to y and of S^2 beyond it."""
        zero = torch.zeros(self.shape, dtype=torch.float64)
        first, second = (self._integral(zero, p) - self._integral(y, p) for p in (1, 2))
        return y - 2 * first + second + self._integral(y, 2)
