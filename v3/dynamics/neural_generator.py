"""Phase generator whose rates follow the prior memory (V3 handbook 7, V3.7a), and the exact kernel of any chain that never
runs backwards. Rates are per 100 cutting seconds, algebra is float64, inputs are the values at the left end of the interval."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v21.models.phase_generator import FLOOR, UNIT

PHASES = (2, 2, 2, 1)
KINDS = ("fixed", "tied", "state", "skip")


def mlp(*widths, zero=False, act=nn.SiLU, dropout=0.0):
    """Linear layers with an activation (and dropout after it) between them; Xavier, zero biases, last layer zero if asked."""
    out = []
    for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
        layer = nn.Linear(a, b)
        nn.init.xavier_uniform_(layer.weight), nn.init.zeros_(layer.bias)
        out.append(layer)
        if i < len(widths) - 2:
            out.append(act())
            if dropout:
                out.append(nn.Dropout(dropout))
    if zero:
        nn.init.zeros_(out[-1].weight)
    return nn.Sequential(*out)


class RateAdjustment(nn.Module):
    """g: [prior memory 96, context 16, common wear / scale, speed node, macro posterior 4] -> 96 -> 64 -> one number per state.

    Its mean over fixed fit prefixes is subtracted, so the base rates keep their meaning. `personal` is the bias-free map of
    stage P5c on the same memory, with its own mean."""

    def __init__(self, kind="state"):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown generator {kind}")
        self.kind = kind
        self.net = mlp(118, 96, 64, 1 if kind == "tied" else 4, zero=True)
        self.personal = nn.Linear(96, 4, bias=False)
        nn.init.zeros_(self.personal.weight)
        self.skip = nn.Parameter(torch.full((2,), -4.0, dtype=torch.float64), requires_grad=kind == "skip")
        self.register_buffer("mean", torch.zeros(4, dtype=torch.float64))
        self.register_buffer("personal_mean", torch.zeros(4, dtype=torch.float64))

    def raw(self, h, context, wear, speeds, macro):
        """h [..., 96], context [..., 16], wear [...] in fit scales, speeds [..., D] or [D], macro [..., 4] -> [..., D, 4]."""
        lead, d = h.shape[:-1], speeds.shape[-1]
        wide = lambda x: x[..., None, :].expand(*lead, d, x.shape[-1])  # noqa: E731
        x = torch.cat((wide(h), wide(context), wide(wear[..., None].to(h.dtype)), speeds.to(h.dtype).expand(*lead, d)[..., None], wide(macro.to(h.dtype))), -1)
        return self.net(x).double().expand(*lead, d, 4)

    def forward(self, h, context, wear, speeds, macro):
        if self.kind == "fixed":
            return torch.zeros((*h.shape[:-1], speeds.shape[-1], 4), dtype=torch.float64)
        own = self.personal(h).double() - self.personal_mean
        return self.raw(h, context, wear, speeds, macro) - self.mean + own[..., None, :]

    @torch.no_grad()
    def centre(self, rows):
        """rows: per fit tool the arguments of `raw` on its fixed prefixes, each [N, ...]; every tool counts the same."""
        if self.kind != "fixed":
            self.mean.copy_(torch.stack([self.raw(*r).mean((0, 1)) for r in rows]).mean(0))
            self.personal_mean.copy_(torch.stack([self.personal(r[0]).double().mean(0) for r in rows]).mean(0))


def rates(alpha, beta, controls, speeds, adjust):
    """lambda [..., D, 4] = floor + softplus(alpha + beta c + speed + adjustment). controls [..., 3], speeds [..., D] or [D]."""
    x = alpha + ((controls.double() * beta).sum(-1)[..., None] + speeds)[..., None] + adjust
    return F.softplus(x) + FLOOR


def build(lam, phases=PHASES, skip=None):
    """Generator with the endpoint as last row and column, [..., J + 1, J + 1]. skip [2]: logits of the two jumps that leave out
    one macro state, each at most a tenth of the rate of the phase they start from."""
    count = torch.tensor(phases)
    state = torch.repeat_interleave(torch.arange(len(phases)), count)
    leave = lam[..., state] * count[state]
    n = len(state)
    q = torch.diag_embed(leave, offset=1)
    if skip is not None:
        first = torch.cumsum(torch.tensor((0, *phases)), 0)
        for k in range(2):
            a, b = int(first[k + 1]) - 1, int(first[k + 2])
            hop = torch.zeros((n + 1, n + 1), dtype=torch.float64)
            hop[a, b] = 1.0
            q = q + (0.1 * leave[..., a] * torch.sigmoid(skip[k]))[..., None, None] * hop
    return q - torch.diag_embed(q.sum(-1))


def _terms(n):
    return n + 16


def kernel(q, gap_s):
    """exp(q gap / 100) by uniformization: only non-negative numbers are added, so small probabilities keep their digits and
    every row sums to one. q [..., n, n] with zero row sums; gap_s broadcasts over the leading dimensions."""
    t = torch.as_tensor(gap_s, dtype=torch.float64) / UNIT
    if (t < 0).any():
        raise ValueError("cutting time cannot run backwards")
    n, lead = q.shape[-1], torch.broadcast_shapes(t.shape, q.shape[:-2])
    top = (-q.detach().diagonal(dim1=-2, dim2=-1)).amax(-1).clamp_min(1e-300)
    x = (top * t).expand(lead)
    halvings = max(0, math.ceil(math.log2(max(float(x.max()), 1e-300)))) if x.numel() else 0
    x = (x / 2**halvings)[..., None, None]
    one = torch.eye(n, dtype=torch.float64)
    p = (one + q / top[..., None, None]).expand(*lead, n, n)
    out = one.expand(*lead, n, n)
    for i in range(_terms(n), 0, -1):
        out = one + x / i * (out @ p)
    out = torch.exp(-x) * out
    for _ in range(halvings):
        out = out @ out
    return out


def advance(row, q, gap_s):
    """row @ kernel(q, gap) without forming the kernel, for simulated paths: row [..., n]."""
    t = torch.as_tensor(gap_s, dtype=torch.float64) / UNIT
    top = (-q.detach().diagonal(dim1=-2, dim2=-1)).amax(-1).clamp_min(1e-300)
    x = (top * t).expand(row.shape[:-1])
    pieces = max(1, math.ceil(float(x.max()))) if x.numel() else 1
    x = (x / pieces)[..., None]
    p = torch.eye(q.shape[-1], dtype=torch.float64) + q / top[..., None, None]
    for _ in range(pieces):
        term, out = row, row
        for i in range(1, _terms(q.shape[-1]) + 1):
            term = x / i * (term[..., None, :] @ p)[..., 0, :]
            out = out + term
        row = torch.exp(-x) * out
    return row


def skip_share(q, mass, phases=PHASES):
    """Share of the probability flow between states that leaves one out, under a joint mass [..., J + 1]."""
    first = [int(v) for v in torch.cumsum(torch.tensor((0, *phases)), 0)]
    hops = sum((mass[..., first[k + 1] - 1] * q[..., first[k + 1] - 1, first[k + 2]]).sum() for k in range(2))
    steps = sum((mass[..., first[k + 1] - 1] * q[..., first[k + 1] - 1, first[k + 1]]).sum() for k in range(len(phases)))
    return hops / (hops + steps).clamp_min(1e-300)
