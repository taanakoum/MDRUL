"""Degradation as a chain of short phases inside four macro states, ending in one absorbing state (handbook 7.1, 7.5).

Rates are per 100 cutting seconds. A state with d phases leaves each phase at d times its rate, so its mean duration
stays 100 / rate seconds whatever d is."""
import math

import torch
from torch import nn
from torch.nn import functional as F

FLOOR = 1e-6
UNIT = 100.0


def inverse_softplus(y):
    y = torch.as_tensor(y, dtype=torch.float64)
    return y + torch.log(-torch.expm1(-y))


class PhaseGenerator(nn.Module):
    """phases=(1, 1, 1, 1) is the homogeneous model; proportional=True uses exp instead of softplus rates."""

    def __init__(self, life_s, phases=(2, 2, 2, 1), controls=3, proportional=False):
        super().__init__()
        self.phases, self.proportional = tuple(phases), proportional
        k = len(self.phases)
        self.register_buffer("state", torch.repeat_interleave(torch.arange(k), torch.tensor(self.phases)))
        self.register_buffer("group", F.one_hot(self.state, k).double())
        rate = torch.full((k,), k * UNIT / float(life_s), dtype=torch.float64) - FLOOR
        self.alpha = nn.Parameter(rate.log() if proportional else inverse_softplus(rate))
        self.beta = nn.Parameter(torch.zeros(controls, dtype=torch.float64))  # shared by the four states

    def rates(self, controls, speed):
        """controls [..., 3] standardized, zero where unknown; speed [...] one value per node. Returns [..., states]."""
        x = self.alpha + ((controls.double() * self.beta).sum(-1) + speed)[..., None]
        return (x.exp() if self.proportional else F.softplus(x)) + FLOOR

    def transient(self, controls, speed):
        """The generator between phases that have not failed, [..., J, J]."""
        out = self.rates(controls, speed)[..., self.state] * torch.as_tensor(self.phases, device=self.alpha.device)[self.state]
        return torch.diag_embed(-out) + torch.diag_embed(out[..., :-1], offset=1)

    def full(self, controls, speed):
        """With the absorbing state as last row and column."""
        t = self.transient(controls, speed)
        n = t.shape[-1]
        q = t.new_zeros((*t.shape[:-2], n + 1, n + 1))
        q[..., :n, :n] = t
        q[..., :n, n] = exits(t)
        return q


def exits(transient):
    """Rate into the absorbing state from each phase."""
    return -transient.sum(-1)


def kernel(generator, gap_s):
    """exp(generator * gap / 100) for a chain (only the diagonal and the entries right of it); the identity for a zero gap.
    gap_s [...] broadcasts over the leading dimensions.

    Uniformization: with P = I + T/q >= 0 the kernel is a Poisson mixture of powers of P, then squared for long gaps. Only
    non-negative numbers are ever added, so an entry of 1e-30 is as accurate as one of 0.5, and so are its derivatives. The
    general matrix exponential has absolute accuracy; its derivative broke down when evidence favoured an unlikely state."""
    gap = torch.as_tensor(gap_s, dtype=torch.float64, device=generator.device)
    if (gap < 0).any():
        raise ValueError("cutting time cannot run backwards")
    t, lead = gap / UNIT, torch.broadcast_shapes(gap.shape, generator.shape[:-2])
    stay, move = generator.diagonal(dim1=-2, dim2=-1), generator.diagonal(offset=1, dim1=-2, dim2=-1)
    n = generator.shape[-1]
    q = (-stay.detach()).amax(-1).clamp_min(1e-300)  # any q at least this large gives the same kernel
    x = q * t
    halvings = max(0, math.ceil(math.log2(max(float(x.max()), 1e-300)))) if x.numel() else 0
    x = (x / 2**halvings).expand(lead)[..., None, None]
    keep = (1 + stay / q[..., None]).expand(*lead, n)[..., None, :]
    step = F.pad(move / q[..., None], (1, 0)).expand(*lead, n)[..., None, :]  # into column j from column j - 1
    one = torch.eye(n, dtype=torch.float64, device=generator.device).expand(*lead, n, n)
    out = one
    for i in range(n + 16, 0, -1):  # Horner; the shortest path to the far corner takes n - 1 steps
        out = one + x / i * (out * keep + F.pad(out[..., :-1], (1, 0)) * step)
    out = torch.exp(-x) * out
    for _ in range(halvings):
        out = out @ out
    return out
