"""Health classes from the filtered state of the single CT-HMM (guide 7.3)."""
import torch
from torch import nn
from torch.nn import functional as F


class StateToLabel(nn.Module):
    """P(used | state) for each stage. ordered=True forces it to rise with the stage."""

    def __init__(self, stages=4, ordered=True):
        super().__init__()
        self.ordered = ordered
        self.first = nn.Parameter(torch.tensor(-1.5, dtype=torch.float64))
        self.rest = nn.Parameter(torch.zeros(stages - 1, dtype=torch.float64))

    def matrix(self):
        """Rows are stages, columns are (sharp, used). Each row sums to one."""
        step = F.softplus(self.rest) if self.ordered else self.rest
        used = torch.cat((self.first[None], self.first + step.cumsum(0))).sigmoid()
        return torch.stack((1 - used, used), -1)

    def forward(self, stages):
        return stages @ self.matrix()


def class_loss(probability, label):
    """label: 0 sharp, 1 used, -1 unknown. Tools weigh the same."""
    known = label >= 0
    p = probability.gather(-1, label.clamp_min(0)[..., None]).squeeze(-1).clamp_min(1e-12)
    count = known.sum(1)
    if not (count > 0).any():
        return probability.sum() * 0
    return ((-p.log() * known).sum(1) / count.clamp_min(1))[count > 0].mean()


def entropy(posterior):
    """Normalized to 0 (certain) .. 1 (no idea)."""
    p = posterior.clamp_min(1e-300)
    return -(posterior * p.log()).sum(-1) / torch.log(torch.tensor(float(posterior.shape[-1]), dtype=posterior.dtype))
