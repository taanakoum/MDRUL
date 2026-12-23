"""Absolute trust in each new reading, kept apart from the relative weights (guide 6.1)."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Reliability(nn.Module):
    """15 -> 16 -> 1 from measured quality, known flags, agreement with other sources, and two ages."""

    def __init__(self, gap_s):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(15, 16), nn.GELU(), nn.Linear(16, 1))
        self.decay = nn.Parameter(torch.full((3,), math.log(math.expm1(max(gap_s, 1.0) / 100))))

    def forward(self, quality, known, shared, fresh, other_root, age_s, wall_s=None):
        """other_root[..., m, n]: reading n of the same event has a different physical source than reading m."""
        s = F.normalize(shared.detach(), dim=-1)
        others = (other_root & fresh[..., None, :]).to(s.dtype)
        n = others.sum(-1, keepdim=True)
        mean = F.normalize(others @ s, dim=-1)
        agree = (F.normalize(shared, dim=-1) * mean).sum(-1) * (n[..., 0] > 0)
        wall_known = torch.zeros_like(agree) if wall_s is None else torch.ones_like(agree)
        wall = torch.zeros_like(agree) if wall_s is None else torch.log1p(wall_s / 100)
        x = torch.cat((torch.where(known, quality, 0.0), known, agree[..., None], (n > 0), torch.log1p(age_s / 100)[..., None],
                       wall[..., None], wall_known[..., None]), -1)
        trust = self.net(x.to(shared.dtype)).squeeze(-1).sigmoid() * fresh
        weight = trust * torch.exp(-(age_s / 100) / (F.softplus(self.decay) + 1e-6)).to(trust.dtype)
        # normalized in log space, so a very small total never divides by zero
        share = torch.where(fresh, weight.clamp_min(1e-30).log(), -torch.inf)
        on = fresh.any(-1, keepdim=True)
        share = torch.where(on, torch.where(on, share, 0.0).softmax(-1), 0.0)
        return trust, share
