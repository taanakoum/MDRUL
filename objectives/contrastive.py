"""S2: a force recording and the photo of the same pass should be closest among all passes of that tool."""
import math

import torch
from torch.nn import functional as F


def soft_targets(position, width):
    """Rows sum to one; passes close in cutting time (or in wear) share the weight."""
    return (-(position[:, None] - position[None]).abs() / width).softmax(-1)


def loss(force, photo, position, tau, width=None):
    """force, photo: [pass, 32] of ONE tool, row i of both from the same pass. width None: only the same pass counts.

    Every other pass is a candidate; nothing is masked out. Fewer than two passes give no loss."""
    n = len(force)
    if n < 2:
        return force.sum() * 0, False
    score = F.normalize(force, dim=-1) @ F.normalize(photo, dim=-1).T / tau
    target = torch.eye(n, dtype=score.dtype, device=score.device) if width is None else \
        soft_targets(position, width).to(score.dtype)
    a = -(target * score.log_softmax(-1)).sum(-1).mean()
    b = -(target * score.T.log_softmax(-1)).sum(-1).mean()  # the distance is symmetric, so are the targets
    return (a + b) / 2, True


def bounds(position, width=None):
    """(loss of a guess that treats every pass alike, lowest possible loss). A trained loss should lie between them."""
    n = len(position)
    if width is None:
        return math.log(n), 0.0
    p = soft_targets(position.double(), width)
    return math.log(n), float(-(p * p.clamp_min(1e-300).log()).sum(-1).mean())


def temperature(raw):
    """Starts at 0.1 for raw = 0 and stays within 0.03 and 0.5."""
    start = torch.logit(torch.tensor((0.1 - 0.03) / (0.5 - 0.03), dtype=raw.dtype, device=raw.device))
    return 0.03 + 0.47 * torch.sigmoid(raw + start)


def retrieval(force, photo):
    """Share of recordings whose own photo ranks first. Chance is 1 / passes."""
    score = F.normalize(force, dim=-1) @ F.normalize(photo, dim=-1).T
    return float((score.argmax(-1) == torch.arange(len(force), device=force.device)).float().mean())
