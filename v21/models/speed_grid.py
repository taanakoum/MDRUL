"""One hidden wear speed per tool, constant over its life, on Gauss-Hermite nodes (handbook 7.5, 7.6)."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v21.models.phase_generator import inverse_softplus


class SpeedGrid(nn.Module):
    """nodes=1 gives the model without speed differences."""

    def __init__(self, nodes=9, spread=0.2):
        super().__init__()
        x, w = np.polynomial.hermite.hermgauss(nodes)
        self.register_buffer("x", torch.tensor(x * math.sqrt(2)))
        self.register_buffer("log_weight", torch.tensor(np.log(w / math.sqrt(math.pi))))
        self.raw = nn.Parameter(inverse_softplus(spread), requires_grad=nodes > 1)

    def __len__(self):
        return len(self.x)

    def spread(self):
        return F.softplus(self.raw)

    def speeds(self):
        return self.spread() * self.x if len(self) > 1 else self.x * 0.0

    def penalty(self):
        """Half-normal with scale 0.5, as used in L5."""
        return 0.5 * (self.spread() / 0.5).square() if len(self) > 1 else self.raw * 0.0
