"""Shared 32-wide and private 16-wide parts of each modality (guide 4.5)."""
import torch
from torch import nn


class Decomposition(nn.Module):
    def __init__(self, private):
        super().__init__()
        self.shared = nn.ModuleList(nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32)) for _ in range(3))
        self.private = nn.ModuleList(nn.Linear(64, 16) for _ in range(3)) if private else None

    def share(self, x):
        """x: [batch, event, modality, ..., 64], pooled vectors or tokens; the same weights serve both."""
        return torch.stack([f(x[:, :, m]) for m, f in enumerate(self.shared)], 2)

    def separate(self, z, fresh):
        """Private parts, zero where nothing new arrived; None when the model keeps only the shared part."""
        if self.private is None:
            return None
        return torch.stack([f(z[:, :, m]) for m, f in enumerate(self.private)], 2) * fresh[..., None]


def redundancy(shared, private, fresh):
    """Squared covariance between shared and private parts, averaged over tools with at least three readings."""
    total, tools = shared.new_zeros(()), 0
    for u in range(len(fresh)):
        parts = []
        for m in range(3):
            on = fresh[u, :, m]
            if on.sum() >= 3:
                s, v = shared[u, on, m], private[u, on, m]
                c = (s - s.mean(0)).T @ (v - v.mean(0)) / (on.sum() - 1)
                parts.append(c.square().sum() / (32 * 16))
        if parts:
            total, tools = total + torch.stack(parts).sum(), tools + 1
    return total / max(tools, 1)
