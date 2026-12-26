"""Any law of the remaining life as a small table, for forecasts on disk. The nodes r = 50 sinh(u) lie evenly in u from 0 to 1e7 s, about
2 s apart at the start and 3% apart far out. Kept is the logarithm of the smaller tail at every node: below the median that of the cdf,
above it that of the survival function. Between nodes that logarithm follows a monotone cubic, so the table is a law of its own whose
tails agree with the original at every node; scores are taken from it, never from a mixture of table and original."""
import numpy as np
import torch

from v3.distributions.law import Law

NODES, SCALE_S, LAST_S, LEAST = 400, 50.0, 1e7, -700.0
STEP = float(np.arcsinh(LAST_S / SCALE_S)) / (NODES - 1)


def grid():
    return SCALE_S * torch.sinh(STEP * torch.arange(NODES, dtype=torch.float64))


@torch.no_grad()
def tabulate(law, rows=256):
    """{tail [N, NODES], turn [N]} of a law of shape [N]. turn: the first node whose cdf exceeds one half."""
    tails, turns, r = [], [], grid()
    for lo in range(0, law.shape[0], rows):
        part = law[torch.arange(lo, min(lo + rows, law.shape[0]))]
        s, f = part.log_sf(r[None].expand(*part.shape, -1)), part.log_cdf(r[None].expand(*part.shape, -1))
        above = f > np.log(0.5)
        turn = torch.where(above.any(-1), above.int().argmax(-1), NODES)
        tails.append(torch.where(torch.arange(NODES) < turn[:, None], f, s).clamp_min(LEAST)), turns.append(turn)
    if not tails:
        return dict(tail=np.zeros((0, NODES), np.float32), turn=np.zeros(0, np.int16))
    return dict(tail=torch.cat(tails).numpy().astype(np.float32), turn=torch.cat(turns).numpy().astype(np.int16))


def slopes(y):
    """Slopes at the nodes of a monotone cubic through y [N, K] with unit spacing: fourth order inside, limited so that it stays monotone."""
    d = y[:, 1:] - y[:, :-1]
    m = torch.zeros_like(y)
    m[:, 1:-1] = (d[:, 1:] + d[:, :-1]) / 2
    m[:, 2:-2] = (y[:, :-4] - 8 * y[:, 1:-3] + 8 * y[:, 3:-1] - y[:, 4:]) / 12
    m[:, 0], m[:, -1] = d[:, 0], d[:, -1]
    most = torch.full_like(y, torch.inf)
    most[:, 1:], most[:, :-1] = 3 * d.abs(), torch.minimum(3 * d.abs(), most[:, :-1])
    most[:, 1:] = torch.minimum(most[:, 1:], 3 * d.abs())
    way = torch.zeros_like(y)
    way[:, 1:] = d.sign()
    way[:, 0] = d[:, 0].sign()
    return way * (m * way).clamp_min(0).minimum(most)


class Table(Law):
    def __init__(self, tail, turn):
        """tail [N, NODES], turn [N]."""
        self.tail, self.turn = torch.as_tensor(np.asarray(tail), dtype=torch.float64), torch.as_tensor(np.asarray(turn), dtype=torch.long)
        on = torch.arange(NODES) < self.turn[:, None]
        other = torch.log(-torch.expm1(self.tail.clamp_max(-1e-300)))
        # both tails at every node; the larger one only bounds the one segment that holds the median
        self.low, self.high = torch.where(on, self.tail, other).clamp_min(LEAST), torch.where(on, other, self.tail).clamp_min(LEAST)
        self.low_slope, self.high_slope = slopes(self.low), slopes(self.high)

    @property
    def shape(self):
        return self.tail.shape[:-1]

    def __getitem__(self, index):
        return Table(self.tail[index].numpy(), self.turn[index].numpy())

    def _at(self, r):
        """Below the median?, log of that tail, and its derivative per second, at r [N, H]."""
        r = torch.as_tensor(r, dtype=torch.float64)
        r = r.expand(*self.shape, r.shape[-1]) if r.ndim < 2 else r
        x = torch.asinh(r.clamp(0, LAST_S) / SCALE_S) / STEP
        k = x.floor().long().clamp(0, NODES - 2)
        t, below = x - k, k + 1 < self.turn[:, None]

        def cubic(y, m):
            a, b, p, q = (v.gather(1, i) for v, i in ((y, k), (y, k + 1), (m, k), (m, k + 1)))
            value = (1 + 2 * t) * (1 - t) ** 2 * a + t * (1 - t) ** 2 * p + t**2 * (3 - 2 * t) * b + t**2 * (t - 1) * q
            slope = 6 * t * (t - 1) * (a - b) + (1 - t) * (1 - 3 * t) * p + t * (3 * t - 2) * q
            return value, slope
        (a, da), (b, db) = cubic(self.low, self.low_slope), cubic(self.high, self.high_slope)
        speed = 1 / (STEP * torch.sqrt(r.clamp(0, LAST_S) ** 2 + SCALE_S**2))
        return below, torch.where(below, a, b), torch.where(below, da, -db).clamp_min(0) * speed, r

    def log_sf(self, r):
        below, v, _, r = self._at(r)
        return torch.where(r <= 0, 0.0, torch.where(below, torch.log(-torch.expm1(v.clamp_max(-1e-300))), v))

    def log_cdf(self, r):
        below, v, _, r = self._at(r)
        return torch.where(r <= 0, -1e300, torch.where(below, v, torch.log(-torch.expm1(v.clamp_max(-1e-300)))))

    def log_pdf(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)
        _, v, slope, _ = self._at(t[..., None])
        return (v + slope.clamp_min(1e-300).log())[..., 0]

    @staticmethod
    def _cubic(t, a, b, p, q):
        return (1 + 2 * t) * (1 - t) ** 2 * a + t * (1 - t) ** 2 * p + t**2 * (3 - 2 * t) * b + t**2 * (t - 1) * q

    @torch.no_grad()
    def quantile(self, q, steps=45):
        """[N, Q]: the node before it is looked up, then the cubic of that one segment is inverted by bisection."""
        q = torch.as_tensor(q, dtype=torch.float64).expand(*self.shape, -1).contiguous()
        place = torch.arange(NODES)
        f = torch.where(place < self.turn[:, None], self.low.exp(), -torch.expm1(self.high)).cummax(-1).values
        k = (torch.searchsorted(f, q, right=False) - 1).clamp(0, NODES - 2)
        below = k + 1 < self.turn[:, None]
        ends = [torch.where(below, x.gather(1, i), y.gather(1, i)) for x, y, i in ((self.low, self.high, k), (self.low, self.high, k + 1), (self.low_slope, self.high_slope, k),
                                                                                (self.low_slope, self.high_slope, k + 1))]
        goal = torch.where(below, q.clamp_min(1e-300).log(), torch.log1p(-q))
        lo, hi = torch.zeros_like(q), torch.ones_like(q)
        for _ in range(steps):
            mid = (lo + hi) / 2
            v = self._cubic(mid, *ends)
            early = torch.where(below, v < goal, v > goal)
            lo, hi = torch.where(early, mid, lo), torch.where(early, hi, mid)
        return SCALE_S * torch.sinh(STEP * (k + (lo + hi) / 2))

    @torch.no_grad()
    def crps(self, y, points=6):
        """Integral of F^2 before the outcome and of S^2 after it, by Gauss points in every segment; the one that holds y is cut there."""
        y = torch.as_tensor(y, dtype=torch.float64)
        x, w = (torch.from_numpy(v) for v in np.polynomial.legendre.leggauss(points))
        x, w = (x + 1) / 2, w / 2
        at = torch.asinh(y / SCALE_S) / STEP
        cut = at.floor().clamp(0, NODES - 2)
        u = STEP * (torch.arange(NODES - 1, dtype=torch.float64)[:, None] + x)
        s = self.sf((SCALE_S * torch.sinh(u)).flatten()).view(-1, NODES - 1, points)
        part = torch.arange(NODES - 1) < cut[:, None]
        size = SCALE_S * STEP * torch.cosh(u) * w
        total = ((torch.where(part[..., None], 1 - s, s).square() * size).sum(-1) * (torch.arange(NODES - 1) != cut[:, None])).sum(-1)
        for a, b, late in ((cut, at, False), (at, cut + 1, True)):
            v = STEP * (a[:, None] + (b - a)[:, None] * x)
            s = self.sf(SCALE_S * torch.sinh(v))
            total = total + ((s if late else 1 - s).square() * SCALE_S * STEP * torch.cosh(v) * w).sum(-1) * (b - a)
        return total

    def moments(self):
        """First and second moment: integrals of S and of 2 r S, by five Gauss points in every segment."""
        x, w = (torch.from_numpy(v) for v in np.polynomial.legendre.leggauss(5))
        u = STEP * (torch.arange(NODES - 1, dtype=torch.float64)[:, None] + (x + 1) / 2)
        r = (SCALE_S * torch.sinh(u)).flatten()
        value = self.sf(r) * (torch.cosh(u) * SCALE_S * STEP * w / 2).flatten()
        return value.sum(-1), (2 * r * value).sum(-1)

    def mean(self):
        return self.moments()[0]

    def variance(self):
        a, b = self.moments()
        return b - a.square()

    def detach(self):
        return self
