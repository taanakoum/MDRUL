"""Fast and slow memory with a learned gain on surprise (V3 handbook 6, neural innovation)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v3.dynamics.neural_generator import mlp

GAINS = ("vector", "scalar", "unit")
CLIP = 8.0


def cell(a, b):
    c = nn.GRUCell(a, b)
    nn.init.xavier_uniform_(c.weight_ih)
    for part in c.weight_hh.chunk(3):
        nn.init.orthogonal_(part)
    nn.init.zeros_(c.bias_ih), nn.init.zeros_(c.bias_hh)
    return c


class Innovation(nn.Module):
    """fast [B, 32] follows observations and fades with wall time; slow [B, 96] follows degradation and fades with cutting time."""

    def __init__(self, gain="vector"):
        super().__init__()
        if gain not in GAINS:
            raise ValueError(gain)
        self.kind = gain
        inverse = lambda y: math.log(math.expm1(y))  # noqa: E731
        self.fade_fast = nn.Parameter(torch.full((32,), inverse(0.1)))
        self.fade_slow = nn.Parameter(torch.full((96,), inverse(0.01)))
        self.expect = mlp(112, 64, 32)
        self.fast, self.slow = cell(24, 32), cell(92, 96)
        self.gain = mlp(124, 64, 1 if gain == "scalar" else 96) if gain != "unit" else None
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))

    @torch.no_grad()
    def rescale(self, times, plus):
        """The observation got a new scale, old = new * times + plus: the memory keeps reading it on the scale it was trained on."""
        self.center += self.scale * plus
        self.scale *= times

    def decay(self, fast, slow, gap_s, wall_hours=None):
        """An unknown wall gap (None or NaN) leaves the fast memory as it is; the caller reports the missing clock."""
        slow = slow * torch.exp(-F.softplus(self.fade_slow) * (gap_s / 100).to(slow.dtype)[:, None])
        if wall_hours is not None:
            hours = torch.where(wall_hours.isfinite(), wall_hours, 0.0).to(fast.dtype)
            fast = fast * torch.exp(-F.softplus(self.fade_fast) * hours[:, None])
        return fast, slow

    def expected(self, slow, context):
        m, s = self.expect(torch.cat((slow, context), -1)).chunk(2, -1)
        return m, 0.05 + F.softplus(s)

    def surprise(self, z, slow, context, on):
        """Standardized difference between the fresh observation and what the prior memory expected, and its score per event
        (against the detached observation). Zero where nothing was measured."""
        m, s = self.expected(slow, context)
        z = z * self.scale + self.center
        e = (z.detach() - m) / s
        score = (s.log() + e.square() / 2).mean(-1)
        return ((z - m) / s).clamp(-CLIP, CLIP) * on[:, None], score * on

    def update(self, fast, slow, e, q, readout, context, macro, on):
        """fast, slow: after the decay. macro: posterior state after the filter. on [B]: new accepted physical evidence."""
        new = self.fast(torch.cat((e, q), -1), fast)
        fast = torch.where(on[:, None], new, fast)
        candidate = self.slow(torch.cat((fast, readout, context, q, macro), -1), slow)
        k = torch.ones_like(slow) if self.gain is None else torch.sigmoid(self.gain(torch.cat((slow, e, q, macro), -1))).expand_as(slow)
        return fast, slow + on[:, None] * k * (candidate - slow), k * on[:, None]


def quality_channels(integrity, fresh, e, any_new):
    """q: three integrity scores, three fresh fractions, size of the surprise, any new root. Eight numbers."""
    return torch.cat((integrity, fresh.to(integrity.dtype), (e.square().mean(-1) + 1e-12).sqrt()[:, None], any_new.to(integrity.dtype)[:, None]), -1)
