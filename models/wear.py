"""Flank wear from history, observation, descriptors and state (guide 7.4). Outputs micrometres."""
import torch
from torch import nn


class WearHead(nn.Module):
    """Before the HMM exists its two inputs are zero and a flag says so. Targets: wear, and optionally its increase over
    the same place on the tool four passes earlier."""

    def __init__(self, observation, targets):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(32 + observation + 16 + 4 + 1, 32), nn.GELU(), nn.Linear(32, targets))
        self.observation = observation
        self.register_buffer("center", torch.zeros(targets))
        self.register_buffer("scale", torch.ones(targets))

    @torch.no_grad()
    def fit(self, by_tool):
        """by_tool: {fit tool: [readings, targets]} with NaN where a value does not exist. Tools weigh the same."""
        x = torch.stack([torch.nanmean(v.double(), 0) for v in by_tool.values()])
        center = torch.nanmean(x, 0)
        spread = torch.stack([torch.nanmean((v.double() - center).square(), 0) for v in by_tool.values()])
        self.center.copy_(center)
        self.scale.copy_(torch.nanmean(spread, 0).sqrt().clamp_min(1.0))

    def forward(self, history, physical, observation=None, posterior=None):
        lead = history.shape[:-1]
        ready = posterior is not None
        v = history.new_zeros((*lead, self.observation)) if observation is None else observation.to(history.dtype)
        g = history.new_zeros((*lead, 4)) if posterior is None else posterior.to(history.dtype)
        flag = history.new_full((*lead, 1), float(ready))
        return self.center + self.scale * self.net(torch.cat((history, v, physical, g, flag), -1))


def wear_loss(predicted, target, scale):
    """Huber loss per target in units of its fit-tool spread, averaged within each tool, then over tools that have any."""
    known = target.isfinite()
    e = torch.nn.functional.huber_loss(predicted / scale, torch.where(known, target / scale, predicted.detach() / scale),
                                       reduction="none")
    count = known.flatten(1).sum(1)
    if not (count > 0).any():
        return predicted.sum() * 0
    return ((e * known).flatten(1).sum(1) / count.clamp_min(1))[count > 0].mean()
