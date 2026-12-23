"""Protected path for the 60 force descriptors: 180 -> 32 -> 16 (guide 4.4, PLAN.md Q4)."""
import torch
from torch import nn

import data.source  # noqa: F401
from wp04.adapters import CoordinateScale

RELATIVE = torch.tensor(([False] * 8 + [True] * 8) * 3 + [False] * 12)  # descriptors already relative to early life


def supported(axes):
    """Which of the 60 descriptors exist when only some force axes do. A missing axis removes all that depend on it."""
    pairs = axes[..., [0, 0, 1]] & axes[..., [1, 2, 2]]
    return torch.cat((axes.repeat_interleave(16, -1), pairs, pairs, axes, axes), -1)


class ChipNumbers(nn.Module):
    """Statistics of the newest delivered chip photo, their change from the first passes, and its age: 17 -> 16."""

    def __init__(self):
        super().__init__()
        self.scale = CoordinateScale(8)
        self.net = nn.Sequential(nn.Linear(17, 16), nn.GELU())

    def fit(self, by_tool, units):
        self.scale.fit({u: (b["chips"], b["chips"].isfinite()) for u, b in by_tool.items()}, units)

    def forward(self, b):
        known = b["chips"].isfinite() & self.scale.known
        on = known.any(-1, keepdim=True) & b["valid"][..., None]
        age = torch.where(on[..., 0], b["times"] - b["chip_time"], 0.0).clamp_min(0)
        x = torch.cat((self.scale(b["chips"], known), known, torch.log1p(age / 100)[..., None].to(b["chips"].dtype)), -1)
        return self.net(x) * on


class PhysicalBypass(nn.Module):
    """mode: "zero" (same size, no information), "absolute" or "relative" (absolute and relative values)."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("zero", "absolute", "relative"):
            raise ValueError(f"unknown bypass {mode}")
        self.mode = mode
        self.joint_scale = CoordinateScale(12)
        self.net = nn.Sequential(nn.Linear(180, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())

    def fit(self, by_tool, units):
        self.joint_scale.fit({u: (b["joint_relative"], b["joint_relative"].isfinite()) for u, b in by_tool.items()}, units)

    def inputs(self, b, scale):
        there = supported(b["axes"])
        known = b["physical"].isfinite() & there & scale.known
        value = scale(b["physical"], known)
        rel = RELATIVE.to(value.device)
        relative = torch.zeros_like(value)
        if self.mode == "relative":
            joint_known = b["joint_relative"].isfinite() & there[..., 48:]
            relative = torch.where(rel, value, 0.0)
            relative = torch.cat((relative[..., :48], self.joint_scale(b["joint_relative"], joint_known)), -1)
        else:
            known = known & ~rel
        return torch.cat((torch.where(rel, 0.0, value), relative, known), -1), known.any(-1)

    def forward(self, b, scale):
        x, on = self.inputs(b, scale)
        out = x.new_zeros((*x.shape[:-1], 16))
        on = on & b["valid"]
        if self.mode != "zero" and on.any():
            out[on] = self.net(x[on])
        return out
