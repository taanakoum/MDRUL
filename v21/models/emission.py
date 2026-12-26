"""What a fresh direct measurement says about the macro state (handbook 6.3, 6.10, 7.7). Reports never enter here."""
import math

import torch
from torch import nn

from v21.models.factors import start


class Bottleneck(nn.Module):
    """83 -> 64 -> 16, then centre and scale fitted on the fit tools' fresh events with equal tool weight."""

    def __init__(self, width=16):
        super().__init__()
        self.net = start(nn.Sequential(nn.Linear(83, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, width)))
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    @torch.no_grad()
    def fit(self, by_tool, floor=1e-3):
        means = torch.stack([v.mean(0) for v in by_tool])
        self.center.copy_(means.mean(0))
        self.scale.copy_(torch.stack([(v - self.center).square().mean(0) for v in by_tool]).mean(0).sqrt().clamp_min(floor))

    def forward(self, x):
        return (self.net(x) - self.center) / self.scale


class Emission(nn.Module):
    """Diagonal Gaussians, one per macro state. Fresh-source patterns shift the mean; poor acquisition adds variance."""

    def __init__(self, width=16, states=4, inflate=True, shift=True):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(states, width, dtype=torch.float64))
        self.log_sd = nn.Parameter(torch.zeros(states, width, dtype=torch.float64))
        self.offset = nn.Parameter(torch.zeros(3, width, dtype=torch.float64), requires_grad=shift)  # force, photo, both
        self.spread = nn.Parameter(torch.full((width,), math.log(0.25 / 1.75), dtype=torch.float64), requires_grad=inflate)
        self.inflate = inflate

    def nu(self):
        return 2 * torch.sigmoid(self.spread) * self.inflate

    @torch.no_grad()
    def start_means(self, v, exposure, shuffle=None):
        """Quartiles of elapsed cutting time on fit observations: a starting point only. shuffle: generator, breaks the
        link to age for the control run."""
        order = torch.argsort(exposure) if shuffle is None else torch.randperm(len(v), generator=shuffle)
        for k, part in enumerate(order.tensor_split(len(self.mean))):
            self.mean[k] = v[part].double().mean(0)

    def forward(self, v, pattern, quality, states=None):
        """v [..., 16]; pattern 1 force, 2 photo, 3 both (0: nothing, ignored); quality in [0, 1]. Returns [..., states].
        states: (means, log_sd) of other states read under the same source shifts and noise."""
        mean, log_sd = (self.mean, self.log_sd) if states is None else states
        mean = mean + self.offset[(pattern - 1).clamp_min(0)][..., None, :]
        var = log_sd.exp().clamp(0.05, 10).square() + (self.nu() * (1 - quality.double())[..., None, None]).square()
        return -0.5 * ((v.double()[..., None, :] - mean).square() / var + var.log() + math.log(2 * math.pi)).sum(-1)
