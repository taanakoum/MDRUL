"""A persistent random effect per tool with a learned population law (V3 handbook 7, V3.7b): the challenger to nine fixed nodes.

One draw follows a tool through its whole prefix. The filter treats N draws like N speed nodes whose starting weight is prior
over proposal; its evidence is then exactly the importance-weighted bound, so prefix weights are never used twice."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v3.distributions import spline
from v3.distributions.law import lse
from v3.dynamics.neural_generator import mlp


def normal(x):
    return -0.5 * x.square() - 0.5 * math.log(2 * math.pi)


class Flow(nn.Module):
    """Invertible map of width p given a condition: two affine couplings with 64 hidden units, or for p = 1 an eight-bin spline."""

    def __init__(self, width, condition):
        super().__init__()
        self.width, self.cut = width, width // 2
        if width == 1:
            self.nets = nn.ModuleList([mlp(condition, 64, spline.width(8), zero=True)])
        else:
            self.nets = nn.ModuleList(mlp((self.cut if i % 2 == 0 else width - self.cut) + condition, 64, 2 * (width - self.cut if i % 2 == 0 else self.cut), zero=True)
                                      for i in range(2))

    def _split(self, i, x):
        a, b = x[..., : self.cut], x[..., self.cut:]
        return (a, b) if i == 0 else (b, a)

    def _join(self, i, still, moved):
        return torch.cat((still, moved) if i == 0 else (moved, still), -1)

    def _shift(self, i, still, c):
        a, b = self.nets[i](torch.cat((still.to(c.dtype), c.expand(*still.shape[:-1], c.shape[-1])), -1)).double().chunk(2, -1)
        return 0.5 * torch.tanh(a), b

    def forward(self, e, c):
        """e [..., p] standard normal; c broadcastable to [..., condition]. Returns u and log |du/de|."""
        if self.width == 1:
            k = spline.knots(self.nets[0](c).expand(*e.shape[:-1], spline.width(8)))
            u, slope = spline.forward(k, e)
            return u, slope[..., 0]
        total = 0.0
        for i in range(2):
            still, moved = self._split(i, e)
            a, b = self._shift(i, still, c)
            e, total = self._join(i, still, moved * a.exp() + b), total + a.sum(-1)
        return e, total

    def inverse(self, u, c):
        """The standard normal value behind u, and log |du/de| there."""
        if self.width == 1:
            k = spline.knots(self.nets[0](c).expand(*u.shape[:-1], spline.width(8)))
            e, slope = spline.inverse(k, u)
            return e, slope[..., 0]
        total = 0.0
        for i in (1, 0):
            still, moved = self._split(i, u)
            a, b = self._shift(i, still, c)
            u, total = self._join(i, still, (moved - b) * torch.exp(-a)), total + a.sum(-1)
        return u, total


class Susceptibility(nn.Module):
    """prior "gaussian" or "flow" (given the settings recorded at the start); proposal "learned" or "prior"."""

    def __init__(self, width=1, prior="flow", proposal="learned", spread=0.2):
        super().__init__()
        if width not in (1, 2, 4, 8) or prior not in ("gaussian", "flow") or proposal not in ("learned", "prior"):
            raise ValueError((width, prior, proposal))
        self.width, self.kind, self.learned = width, prior, proposal == "learned"
        self.prior = Flow(width, 16) if prior == "flow" else None
        self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(spread)), dtype=torch.float64))
        self.others = nn.Linear(width - 1, 4, bias=False) if width > 1 else None
        if self.learned:
            self.encoder = nn.GRUCell(32, 96)                 # of the observed prefix alone, never of the draws
            self.guess, self.shape = mlp(112, 64, 2 * width, zero=True), Flow(width, 112)

    def encode(self, v, context, on):
        """Observed-prefix code after every event: v [B, L, 16], context [B, L, 16], on [B, L] -> [B, L, 96]."""
        h, out = v.new_zeros(len(v), 96).float(), []
        for i in range(v.shape[1]):
            new = self.encoder(torch.cat((v[:, i], context[:, i]), -1).float(), h)
            h = torch.where(on[:, i, None], new, h)
            out.append(h)
        return torch.stack(out, 1)

    def log_prior(self, u, c0):
        if self.prior is None:
            return normal(u).sum(-1)
        e, slope = self.prior.inverse(u, c0[..., None, :])
        return normal(e).sum(-1) - slope

    def draw(self, noise, code, c0):
        """noise [..., N, p] -> draws, and log prior minus log proposal of each: their starting weights in the filter."""
        if not self.learned:
            if self.prior is None:
                return noise, torch.zeros(noise.shape[:-1], dtype=torch.float64)
            return self.prior(noise, c0[..., None, :])[0], torch.zeros(noise.shape[:-1], dtype=torch.float64)
        c = torch.cat((code, c0), -1)
        at, sd = self.guess(c).double().chunk(2, -1)
        sd = 0.05 + F.softplus(sd + math.log(math.expm1(0.95)))
        e, slope = self.shape(noise, c[..., None, :])
        u = at[..., None, :] + sd[..., None, :] * e
        log_q = normal(noise).sum(-1) - slope - sd.log().sum(-1)[..., None]
        return u, self.log_prior(u, c0) - log_q

    def effect(self, u):
        """What a draw does: its speed (first coordinate, positive scale) and a shift of the four state logits."""
        speed = F.softplus(self.raw) * u[..., 0]
        return speed, torch.zeros((*u.shape[:-1], 4), dtype=torch.float64) if self.others is None else self.others(u[..., 1:].float()).double()

    def cost(self, u):
        """0.001 of the mean squared shift that the further coordinates cause."""
        return 0.001 * self.effect(u)[1].square().mean() if self.others is not None else u.new_zeros(())


def summarize(log_ratio, log_like):
    """Bound -log mean(w), normalized weights and effective sample size of N draws on the last axis."""
    w = log_ratio + log_like
    total = lse(w)
    p = torch.exp(w - total[..., None])
    return -(total - math.log(w.shape[-1])), p, 1 / p.square().sum(-1)
