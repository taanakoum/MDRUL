"""Temporary decoders of the pretraining stages (V3 handbook 5): one family from the others, and the joint forecast of three
future representations with a low-rank covariance. Both are thrown away afterwards."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v3.dynamics.neural_generator import mlp

HORIZONS = (1, 2, 4)
JITTER = 1e-6


class GapCode(nn.Module):
    """Eight numbers for an elapsed time: sine and cosine of log(1 + gap / 100) at periods 1, 2, 4, 8, or a learned affine
    coordinate with seven learned sines."""

    def __init__(self, learned=False):
        super().__init__()
        self.learned = learned
        if learned:
            self.a, self.b = nn.Parameter(torch.randn(8) * 0.5), nn.Parameter(torch.zeros(8))

    def forward(self, gap_s):
        x = torch.log1p(gap_s.clamp_min(0) / 100).float()[..., None]
        if self.learned:
            y = x * self.a + self.b
            return torch.cat((y[..., :1], y[..., 1:].sin()), -1)
        y = 2 * math.pi * x / torch.tensor([1.0, 2.0, 4.0, 8.0])
        return torch.cat((y.sin(), y.cos()), -1)


class LeaveOneOut(nn.Module):
    """[mean of the other families' shared parts 32, context 16, gap code 8] -> 128 -> 64: the stopped clean mean of the family."""

    def __init__(self, learned_gap=False):
        super().__init__()
        self.gap = GapCode(learned_gap)
        self.nets = nn.ModuleList(mlp(56, 128, 64, dropout=0.1) for _ in range(3))

    def forward(self, shared, on, context, gap_s, target, legal):
        """shared [N, 3, 32], on [N, 3], target [N, 3, 64] from the clean pass, legal [N, 3, 3]: may family n help to predict m?
        A report written from the target's own recording may not. Returns the mean over eligible families, or None."""
        rows = []
        for m, net in enumerate(self.nets):
            use = on & legal[:, m]
            use[:, m] = False
            ok = on[:, m] & use.any(-1)
            if ok.any():
                mean = (shared * use[..., None]).sum(1) / use.sum(1).clamp_min(1)[:, None]
                x = torch.cat((mean, context, self.gap(gap_s)), -1)[ok]
                rows.append(F.smooth_l1_loss(net(x), target[ok, m].detach()))
        return torch.stack(rows).mean() if rows else None


def low_rank_nll(mean, raw_sd, factor, y, on):
    """Minus log density per observed coordinate of N(mean, diag(sd^2) + U U^T / 4), for each row with an observation.

    mean, raw_sd, y, on [N, W], factor [N, W, R]. Unobserved coordinates are left out by giving them unit variance, no factor and
    no residual, which equals deleting their rows and columns."""
    keep = on.any(-1)
    if not keep.any():
        return None
    mean, raw_sd, factor, y, on = (x[keep] for x in (mean, raw_sd, factor, y, on))
    sd = (0.03 + F.softplus(raw_sd)).double()
    d = torch.where(on, sd.square() + JITTER, 1.0)
    u = factor.double() / 2 * on[..., None]
    e = torch.where(on, y.double() - mean.double(), 0.0)
    cov = torch.diag_embed(d) + u @ u.transpose(-1, -2)
    c = torch.linalg.cholesky(cov)
    z = torch.linalg.solve_triangular(c, e[..., None], upper=False)[..., 0]
    n = on.sum(-1).double()
    return (n * math.log(2 * math.pi) + 2 * c.diagonal(dim1=-2, dim2=-1).log().sum(-1) + z.square().sum(-1)) / (2 * n)


class JointFuture(nn.Module):
    """[memory projected to 64, context 16, current gap code 8] -> 128 -> 576: mean, spread and four directions of the 96 numbers
    that describe the shared part one, two and four passes ahead."""

    def __init__(self, memory=32, joint=True, learned_gap=False):
        super().__init__()
        self.joint, self.gap = joint, GapCode(learned_gap)
        self.enter, self.net = nn.Linear(memory, 64), mlp(88, 128, 576, dropout=0.1)
        nn.init.xavier_uniform_(self.enter.weight), nn.init.zeros_(self.enter.bias)
        with torch.no_grad():
            self.net[-1].weight *= 0.1

    def forward(self, memory, context, gap_s):
        out = self.net(torch.cat((self.enter(memory), context, self.gap(gap_s)), -1))
        u = out[..., 192:].unflatten(-1, (96, 4))
        return out[..., :96], out[..., 96:192], u if self.joint else u * 0

    def loss(self, memory, context, gap_s, y, on):
        """y [N, 3, 32] detrended future shared parts, on [N, 3]. Nothing about the future gaps is an input."""
        mean, sd, u = self(memory, context, gap_s)
        nll = low_rank_nll(mean, sd, u, y.detach().flatten(-2), on[..., None].expand(-1, -1, 32).flatten(-2))
        return None if nll is None else nll.mean()

    @torch.no_grad()
    def report(self, memory, context, gap_s, y, on):
        """Score and cosine per horizon, against repeating the present, effective rank of the covariance, residual correlation."""
        mean, sd, u = self(memory, context, gap_s)
        out = {}
        for i, h in enumerate(HORIZONS):
            k = on[:, i]
            if k.any():
                part = slice(32 * i, 32 * i + 32)
                out[f"nll_{h}"] = float(low_rank_nll(mean[k][:, part], sd[k][:, part], u[k][:, part], y[k, i], torch.ones_like(y[k, i], dtype=torch.bool)).mean())
                out[f"cosine_{h}"] = float(F.cosine_similarity(mean[k][:, part], y[k, i], dim=-1).mean())
                out[f"error_{h}"], out[f"persistence_{h}"] = float((mean[k][:, part] - y[k, i]).square().mean()), float(y[k, i].square().mean())
        s = 0.03 + F.softplus(sd)
        cov = (torch.diag_embed(s.square()) + u @ u.transpose(-1, -2) / 4).mean(0)
        p = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
        p = p / p.sum()
        out["covariance_rank"] = float(torch.exp(-(p * p.log()).sum()))
        both = on.all(-1)
        if both.sum() > 2:
            e = (y[both] - mean[both].unflatten(-1, (3, 32)))
            out["residual_correlation_1_2"] = float(F.cosine_similarity(e[:, 0].flatten(), e[:, 1].flatten(), dim=0))
            out["residual_correlation_1_4"] = float(F.cosine_similarity(e[:, 0].flatten(), e[:, 2].flatten(), dim=0))
        return out
