"""Wear level and wear rate per tool, carried through cutting time (handbook 7.8, 7.9). Micrometres and micrometres per 100 s."""
import torch
from torch import nn
from torch.nn import functional as F

from v21.models.factors import start
from v21.models.phase_generator import inverse_softplus


class Progression(nn.Module):
    """One small recurrent memory per speed node; the nodes share all weights."""

    def __init__(self, first_wear=30.0, rate=2.0, step=10.0, scale=40.0, offsets=True):
        """first_wear, rate, step (95th percentile of same-block changes) and scale come from the fit tools."""
        super().__init__()
        self.rate_net = nn.Sequential(nn.Linear(33, 32), nn.GELU(), nn.Linear(32, 1))
        self.cell = nn.GRUCell(68, 16)
        self.change = nn.Linear(16, 1)
        start(self)
        nn.init.zeros_(self.rate_net[-1].weight)
        nn.init.constant_(self.rate_net[-1].bias, float(inverse_softplus(max(rate, 1e-3))))
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.change.bias)
        self.first = nn.Parameter(inverse_softplus(max(first_wear, 0.1)).float())
        self.offset = nn.Parameter(torch.zeros(4), requires_grad=offsets)
        self.register_buffer("step", torch.tensor(float(max(step, 1.0))))
        self.register_buffer("scale", torch.tensor(float(scale)))

    def initial(self, batch, nodes):
        return self.first.new_zeros(batch, nodes, 16), F.softplus(self.first).expand(batch, nodes)

    def rate(self, hidden, context, speeds):
        """hidden [..., D, 16], context [..., 16], speeds [D]."""
        lead = hidden.shape[:-1]
        x = torch.cat((hidden, context[..., None, :].expand(*lead, 16), speeds.to(hidden.dtype)[:, None].expand(*lead, 1)), -1)
        return F.softplus(self.rate_net(x))[..., 0]

    def advance(self, level, rate, gap_s):
        return level + rate * (gap_s / 100).to(level.dtype)[..., None]

    def update(self, hidden, level, h_read, v, context, speeds, gap_s, on):
        """New physical evidence corrects memory and level; without it (`on` False) both stay as they are."""
        lead = hidden.shape[:-1]
        x = torch.cat((h_read, v, context), -1)[..., None, :].expand(*lead, 64)
        one = torch.ones((*lead, 1), dtype=hidden.dtype)
        x = torch.cat((x, (level / self.scale)[..., None], speeds.to(hidden.dtype)[:, None].expand(*lead, 1), one,
                       torch.log1p(gap_s / 100).to(hidden.dtype)[..., None, None].expand(*lead, 1)), -1)
        new = self.cell(x.reshape(-1, 68), hidden.reshape(-1, 16)).view_as(hidden)
        moved = (level + self.step * torch.tanh(self.change(new))[..., 0]).clamp_min(0)
        return torch.where(on[..., None, None], new, hidden), torch.where(on[..., None], moved, level)

    def offsets(self):
        return self.offset - self.offset.mean()

    def at_block(self, wear, block):
        """Reading expected at a block (1 to 4); an unknown block (0) gives the common level."""
        o = torch.cat((self.offset.new_zeros(1), self.offsets()))
        return wear + o[block]


class StateWear(nn.Module):
    """Wear read from the state posterior, with ordered state levels (handbook 7.4, 7.7). A probe, never a new measurement."""

    def __init__(self, center=60.0, scale=30.0):
        super().__init__()
        self.trunk = start(nn.Sequential(nn.Linear(68, 32), nn.GELU(), nn.Linear(32, 4)))
        self.level = nn.Parameter(torch.linspace(-1, 1, 4))
        self.register_buffer("center", torch.tensor(float(center)))
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, x, gamma):
        out = self.trunk(x)
        shared = out.mean(-1, keepdim=True)
        residual = out - shared
        return self.center + self.scale * (gamma.to(out.dtype) * (self.level + shared + residual)).sum(-1), residual

    def order_penalty(self, residual=None, margin=0.05):
        """residual [..., 4]: judge every event's four readings instead of the four levels alone."""
        a = self.level if residual is None else self.level + residual
        return (margin + a[..., :-1] - a[..., 1:]).clamp_min(0).mean(-1)


class ClassMap(nn.Module):
    """P(used | state). ordered=True makes it rise with the state; there is no second classifier."""

    def __init__(self, ordered=False):
        super().__init__()
        self.ordered = ordered
        self.raw = nn.Parameter(torch.zeros(4))

    def used(self):
        a = torch.cat((self.raw[:1], self.raw[:1] + torch.cumsum(F.softplus(self.raw[1:]), 0))) if self.ordered else self.raw
        return torch.sigmoid(a)

    def forward(self, gamma):
        return (gamma * self.used().to(gamma.dtype)).sum(-1)
