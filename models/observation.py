"""The compact observation the CT-HMM sees: fit-only PCA (WP05) or a supervised bottleneck (guide 6.3)."""
import torch
from torch import nn

import data.source  # noqa: F401
from wp05.observation import fit_map, project  # noqa: F401  (the PCA route, unchanged)


class Bottleneck(nn.Module):
    """83 -> 64 -> width from new evidence only. History and conditions stay out, so an old photo adds no evidence."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(83, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, width))

    def forward(self, summary, private, fresh):
        v = summary.new_zeros((*summary.shape[:-1], 48)) if private is None else private.flatten(-2)
        x = torch.cat((summary, v, fresh.to(summary.dtype)), -1)
        return self.net(x) * fresh.any(-1, keepdim=True)


def fit_standard(groups, units, floor=1e-3):
    """Center and scale per coordinate, each fit tool and each of its views weighted equally. Also returns the rank."""
    xs, ws = [], []
    for u in units:
        views = [h.detach().double() for h in groups[u].values() if len(h)]
        for h in views:
            xs.append(h)
            ws.append(h.new_full((len(h),), 1 / (len(views) * len(h))))
    x, w = torch.cat(xs), torch.cat(ws)
    w = w / w.sum()
    center = w @ x
    c = (w[:, None] * (x - center)).T @ (x - center)
    values = torch.linalg.eigvalsh(c).clamp_min(0)
    rank = float(values.sum() ** 2 / values.square().sum().clamp_min(1e-30))
    return dict(center=center, scale=c.diagonal().sqrt().clamp_min(floor), effective_rank=rank, fit_scope=list(units))


def standardize(data, v, fresh):
    out = torch.where(fresh[..., None], (v.double() - data["center"]) / data["scale"], 0.0)
    return out


