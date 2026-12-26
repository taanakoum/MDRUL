"""Generic sequence models and heads without states, sources or physical structure (handbook 12.1, 16.6.6)."""
import math

import torch
from torch import nn

from v21.evaluation.piecewise import Piecewise
from v21.models.lifetime import Lifetime

BANDS = (50.0, 100.0, 150.0, 200.0, 300.0, 450.0, 600.0, 900.0, 1200.0, 1800.0, 2400.0, 3600.0)
DROPOUT = 0.1


class Entry(nn.Module):
    """64 numbers per event, from the ridge's numbers with their flags, or from one projection per source."""

    def __init__(self, kind, scale):
        super().__init__()
        self.kind, self.scale = kind, scale
        if kind == "numbers":
            self.net = nn.Linear(8 + 36 + 36, 64)
        else:
            self.parts = nn.ModuleList(nn.Linear(w, 32) for w in (256, 384, 1024))
            self.net = nn.Linear(8 + 3 * 32 + 3, 64)

    def forward(self, x):
        x, on = self.scale(x)
        if self.kind == "numbers":
            return self.net(torch.cat((x, on[..., 8:].float()), -1))
        pieces = x[..., 8:].split((256, 384, 1024), -1)
        flags = torch.stack([o.any(-1) for o in on[..., 8:].split((256, 384, 1024), -1)], -1).float()
        return self.net(torch.cat((x[..., :8], *(p(v) for p, v in zip(self.parts, pieces)), flags), -1))


class Causal(nn.Module):
    """Three residual convolutions of width 3 that look back only; dilations 1, 2, 4."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(64, 64, 3, dilation=d) for d in (1, 2, 4))
        self.norms = nn.ModuleList(nn.LayerNorm(64) for _ in range(3))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, valid):
        for conv, norm in zip(self.layers, self.norms):
            y = nn.functional.pad(norm(x).transpose(1, 2), (2 * conv.dilation[0], 0))
            x = x + self.drop(nn.functional.gelu(conv(y).transpose(1, 2)))
        return x


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(64, 4, 128, DROPOUT, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, x, valid):
        n = x.shape[1]
        later = torch.ones(n, n, dtype=torch.bool).triu(1)
        padding = ~valid & valid.any(1, keepdim=True)
        return self.net(x, mask=later, src_key_padding_mask=padding)


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.GRU(64, 64, batch_first=True)

    def forward(self, x, valid):
        return self.net(x)[0]


class Present(nn.Module):
    """No history beyond what the inputs already carry."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(DROPOUT))

    def forward(self, x, valid):
        return self.net(x)


BODIES = dict(gru=Memory, tcn=Causal, transformer=Attention, feedforward=Present)


class Control(nn.Module):
    """head: "life", one lognormal; "hazard", constant hazards in 13 bands; "refine", 13 band factors on the ridge's own
    distribution (a distributional refinement network), starting at the ridge itself."""

    def __init__(self, body, kind, scale, head="life", start=None):
        super().__init__()
        self.entry, self.body, self.head = Entry(kind, scale), BODIES[body](), head
        self.norm = nn.LayerNorm(64)
        self.out = nn.Linear(64, 2 if head == "life" else len(BANDS) + 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)
        if start is not None:
            with torch.no_grad():
                self.out.bias.copy_(torch.as_tensor(start, dtype=torch.float32))

    def forward(self, x, valid, base):
        y = self.out(self.norm(self.body(nn.functional.gelu(self.entry(x)), valid)))
        if self.head == "life":
            return Lifetime(torch.zeros_like(y[..., :1]), y[..., :1], 0.05 + 1.95 * torch.sigmoid(y[..., 1:]))
        if self.head == "hazard":
            return Piecewise(y.clamp(-12, 6), BANDS)
        point = (base["log_a"] + base["m"] - math.log(100))[..., None]
        return Lifetime(torch.zeros_like(point), point, base["s"][..., None], y - y.mean(-1, keepdim=True), BANDS)


def hazard_start(lives):
    """log hazard per 100 s in every band from the fit tools' remaining lives. lives: {tool: array}, equal weight per tool."""
    out = []
    for lo, hi in zip((0.0, *BANDS), (*BANDS, math.inf)):
        ends = sum(float(((v > lo) & (v <= hi)).mean()) for v in lives.values())
        time = sum(float((v.clip(lo, hi) - lo).mean()) for v in lives.values())
        out.append(math.log((ends + 0.05) / (time / 100 + 0.5)))
    return out
