"""Alternative decoder: a positive hazard in continuous time (V3 handbook 8). S(r) = exp(-H(r)), so the law is always proper."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STEP_S = 100.0
WAVES = 4


def fourier(r):
    """Eight coordinates of log(1 + r / 100): sine and cosine at periods 1, 2, 4 and 8."""
    x = torch.log1p(r / 100)[..., None] * 2 * math.pi / torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
    return torch.cat((x.sin(), x.cos()), -1)


class HazardNet(nn.Module):
    """[context, 8] -> 64 -> 32 -> 1, per 100 s, with a floor that keeps survival proper."""

    def __init__(self, context=128, level=0.05):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(context + 8, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight), nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(math.expm1(level)))

    def forward(self, x, r):
        """x [..., W]; r [..., N] seconds -> hazard per second [..., N]."""
        f = fourier(r).to(x.dtype)
        return (1e-4 + F.softplus(self.net(torch.cat((x[..., None, :].expand(*f.shape[:-1], x.shape[-1]), f), -1))[..., 0]).double()) / STEP_S


class HazardLaw:
    """Components [..., C] with contexts [..., C, W]. The integral uses `nodes` Gauss-Legendre points per 100 s; beyond
    `last` seconds the hazard stays at its value there."""

    def __init__(self, net, x, nodes=32, last=12800.0):
        self.net, self.x, self.nodes, self.last = net, x, nodes, last
        t, w = np.polynomial.legendre.leggauss(nodes)
        self.t, self.w = torch.tensor((t + 1) / 2), torch.tensor(w / 2)
        self._grid = None

    def grid(self):
        """Cumulative hazard at every multiple of 100 s, [..., C, G + 1], and the hazard at the end."""
        if self._grid is None:
            g = int(self.last / STEP_S)
            r = (torch.arange(g, dtype=torch.float64)[:, None] + self.t) * STEP_S
            lam = self.net(self.x, r.flatten().expand(*self.x.shape[:-1], r.numel())).unflatten(-1, (g, self.nodes))
            piece = (lam * self.w).sum(-1) * STEP_S
            total = torch.cat((torch.zeros_like(piece[..., :1]), torch.cumsum(piece, -1)), -1)
            self._grid = total, self.net(self.x, torch.full((*self.x.shape[:-1], 1), self.last, dtype=torch.float64))[..., 0]
        return self._grid

    def cumulative(self, r):
        """H(r) for r [..., 1, H] -> [..., C, H]."""
        total, end = self.grid()
        r = r.expand(*self.x.shape[:-1], r.shape[-1])
        inside = r.clamp(max=self.last)
        j = torch.div(inside, STEP_S, rounding_mode="floor").clamp(max=total.shape[-1] - 2).long()
        rest = inside - j * STEP_S
        at = (j * STEP_S)[..., None] + rest[..., None] * self.t
        lam = self.net(self.x, at.flatten(-2)).unflatten(-1, (r.shape[-1], self.nodes))
        return total.gather(-1, j) + (lam * self.w).sum(-1) * rest + (r - self.last).clamp_min(0) * end[..., None]

    def logs(self, r):
        h = self.cumulative(r)
        return -h, torch.log(-torch.expm1(-h.clamp_min(1e-300)))

    def log_pdf(self, t):
        t = t.expand(*self.x.shape[:-1])
        lam = self.net(self.x, t[..., None].clamp(max=self.last))[..., 0]
        return lam.log() - self.cumulative(t[..., None])[..., 0]

    def moments(self, points=8):
        """E[R] = integral of S, E[R^2] = 2 integral of r S, with the exponential remainder in closed form."""
        total, end = self.grid()
        g = total.shape[-1] - 1
        t, w = (torch.tensor(a) for a in np.polynomial.legendre.leggauss(points))
        t, w = (t + 1) / 2, w / 2
        r = ((torch.arange(g, dtype=torch.float64)[:, None] + t) * STEP_S).flatten()
        s = torch.exp(-self.cumulative(r[None])).unflatten(-1, (g, points))
        r = r.view(g, points)
        tail = torch.exp(-total[..., -1])
        one = (s * w).sum((-1, -2)) * STEP_S + tail / end
        two = 2 * ((s * r * w).sum((-1, -2)) * STEP_S + tail * (self.last / end + 1 / end.square()))
        return one, two

    def detach(self):
        import copy
        return HazardLaw(copy.deepcopy(self.net).requires_grad_(False), self.x.detach(), self.nodes, self.last)

    def __getitem__(self, index):
        return HazardLaw(self.net, self.x[index], self.nodes, self.last)
