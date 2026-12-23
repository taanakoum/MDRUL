"""S3: predict the summary of the next pass from earlier ones, against a slowly moving copy of the encoder."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class NextPass(nn.Module):
    """Temporary: a causal GRU, a predictor and a degradation score. Removed after the stage.

    The predictor adds a learned change to the teacher's summary of the current pass, so it starts as good as repeating that
    summary. Starting from the student's own summary instead would charge it for the student moving away from the teacher."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 32))
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)
        self.order = nn.Linear(32, 1, bias=False)

    def predict(self, summary, teacher):
        """[pass, 32] -> the teacher's expected summary of each next pass, from this and earlier passes."""
        return teacher.detach() + self.head(self.gru(summary[None])[0][0])

    def forward(self, summary, teacher):
        """summary, teacher: [pass, 32] of one tool. Returns the loss and the loss of repeating the current summary."""
        if len(summary) < 2:
            return summary.sum() * 0, summary.new_zeros(())
        out, target = self.predict(summary, teacher), teacher.detach()
        return F.huber_loss(out[:-1], target[1:]), F.huber_loss(target[:-1], target[1:]).detach()

    @staticmethod
    def average(teacher):
        """Loss of guessing the mean of all passes so far: the control for a gain that comes from smoothing alone."""
        so_far = teacher.cumsum(0) / torch.arange(1, len(teacher) + 1, device=teacher.device)[:, None]
        return F.huber_loss(so_far[:-1], teacher[1:])

    def ordering(self, summary, times, gap):
        """Later passes score higher by at least 0.1 when they lie at least `gap` seconds apart."""
        score = self.order(summary)[:, 0]
        later = times[None] - times[:, None] >= gap
        if not later.any():
            return score.sum() * 0
        return (0.1 - (score[None] - score[:, None])).clamp_min(0)[later].mean()


class Teacher:
    """Moving average of the student, updated after each step and never trained."""

    def __init__(self, module, keep=0.99):
        self.module, self.keep = copy.deepcopy(module).requires_grad_(False).eval(), keep

    @torch.no_grad()
    def update(self, module):
        for t, s in zip(self.module.parameters(), module.parameters(), strict=True):
            t.mul_(self.keep).add_(s, alpha=1 - self.keep)
        for t, s in zip(self.module.buffers(), module.buffers(), strict=True):
            t.copy_(s)
