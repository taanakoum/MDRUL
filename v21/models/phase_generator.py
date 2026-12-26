"""Degradation as a chain of short phases inside four macro states, ending in one absorbing state (handbook 7.1, 7.5).

Rates are per 100 cutting seconds. A state with d phases leaves each phase at d times its rate, so its mean duration
stays 100 / rate seconds whatever d is."""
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
    """exp(generator * gap / 100); the identity for a zero gap. gap_s [...] broadcasts over the leading dimensions."""
    gap = torch.as_tensor(gap_s, dtype=torch.float64, device=generator.device)
    if (gap < 0).any():
        raise ValueError("cutting time cannot run backwards")
    return torch.linalg.matrix_exp(generator * (gap / UNIT)[..., None, None])
