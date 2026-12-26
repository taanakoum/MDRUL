"""Density of one fresh observation per macro state (V3 handbook 7, V3.7a): the Gaussian of the reference state model, then two
affine couplings whose conditions were all known before the release. At the start the couplings do nothing."""
import math

import torch
from torch import nn

from v3.dynamics.neural_generator import mlp

HALF, UNKNOWN = 8, 0


class Couplings(nn.Module):
    """Condition: untouched half 8, prior memory 96, known context 16, macro code 8, pattern code 4 -> 64 -> 32 -> 16."""

    def __init__(self, states=5, patterns=5, layers=2):
        super().__init__()
        self.macro, self.pattern = nn.Embedding(states, 8), nn.Embedding(patterns, 4)
        nn.init.normal_(self.macro.weight, std=0.02), nn.init.normal_(self.pattern.weight, std=0.02)
        self.nets = nn.ModuleList(mlp(132, 64, 32, 16, zero=True) for _ in range(layers))

    def _shift(self, i, still, h, context, pattern):
        k = still.shape[-2]
        lead = still.shape[:-1]
        wide = lambda x: x[..., None, :].expand(*lead, x.shape[-1])  # noqa: E731
        x = torch.cat((still.to(h.dtype), wide(h), wide(context.to(h.dtype)), self.macro.weight[:k].expand(*lead, 8), wide(self.pattern(pattern))), -1)
        a, b = self.nets[i](x).double().chunk(2, -1)
        return 0.5 * torch.tanh(a), b

    def forward(self, y, h, context, pattern):
        """y [..., K, 16] standardized per state -> transformed values and log determinant [..., K]. pattern [...]: 0 where the
        pattern of sources was not known before the release."""
        total = 0.0
        for i in range(len(self.nets)):
            left, right = y[..., :HALF], y[..., HALF:]
            still, moved = (left, right) if i % 2 == 0 else (right, left)
            a, b = self._shift(i, still, h, context, pattern)
            moved = moved * a.exp() + b
            y = torch.cat((still, moved) if i % 2 == 0 else (moved, still), -1)
            total = total + a.sum(-1)
        return y, total

    def inverse(self, y, h, context, pattern):
        total = 0.0
        for i in reversed(range(len(self.nets))):
            left, right = y[..., :HALF], y[..., HALF:]
            still, moved = (left, right) if i % 2 == 0 else (right, left)
            a, b = self._shift(i, still, h, context, pattern)
            moved = (moved - b) * torch.exp(-a)
            y = torch.cat((still, moved) if i % 2 == 0 else (moved, still), -1)
            total = total - a.sum(-1)
        return y, total


class Emission(nn.Module):
    """log p(z | state, past). `base`: the reference emission of V2.1, whose means, spreads, source shifts and acquisition noise
    stay the Gaussian part. coupled=False is the Gaussian arm. full=True adds correlations inside each state."""

    def __init__(self, coupled=True, full=False, states=4, width=16):
        super().__init__()
        self.coupled, self.full = coupled, full
        self.couplings = Couplings() if coupled else None
        self.lower = nn.Parameter(torch.zeros(states, width, width, dtype=torch.float64), requires_grad=full)

    def gaussian(self, base, pattern, quality):
        mean = base.mean + base.offset[(pattern - 1).clamp_min(0)][..., None, :]
        var = base.log_sd.exp().clamp(0.05, 10).square() + (base.nu() * (1 - quality.double())[..., None, None]).square()
        return mean, var.sqrt()

    def forward(self, base, v, pattern, quality, h, context, known_pattern=False):
        """v [..., 16] -> [..., 4] log densities. h [..., 96] is the memory before the event."""
        mean, sd = self.gaussian(base, pattern, quality)
        y = (v.double()[..., None, :] - mean) / sd
        if self.full:  # C = diag(sd) (1 + strictly lower part), so the determinant stays that of the spreads
            c = torch.eye(y.shape[-1], dtype=torch.float64) + torch.tril(self.lower, -1)
            y = torch.linalg.solve_triangular(c.expand(*y.shape, y.shape[-1]), y[..., None], upper=False)[..., 0]
        log_det = -sd.log().sum(-1)
        if self.coupled:
            y, more = self.couplings(y, h, context, pattern if known_pattern else torch.zeros_like(pattern))
            log_det = log_det + more
            self.last_scale = more
        return -0.5 * y.square().sum(-1) - 0.5 * y.shape[-1] * math.log(2 * math.pi) + log_det
