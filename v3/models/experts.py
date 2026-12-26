"""The independent neural law of the remaining life: one trunk and four distinct experts (V3 handbook 8).

None of the 160 inputs comes from the physical forecast. `BLOCKS` names their places so that a control can remove one."""
import math

import torch
from torch import nn

from v3.distributions import spline
from v3.distributions.hazard import HazardLaw, HazardNet
from v3.dynamics.neural_generator import mlp

BLOCKS = dict(memory=(0, 96), readout=(96, 128), context=(128, 144), quality=(144, 152), state=(152, 156), speed=(156, 158), wear=(158, 160))
SHARING = ("four", "shared_state", "shared", "features")


class Residual(nn.Module):
    """x + net(LayerNorm(x))."""

    def __init__(self, width, inner):
        super().__init__()
        self.before, self.net = nn.LayerNorm(width), mlp(width, inner, width, dropout=0.1)

    def forward(self, x):
        return x + self.net(self.before(x))


class Trunk(nn.Module):
    """160 -> 128, LayerNorm, two residual blocks. For the scaling study the inside may be narrower or wider; the output stays 128."""

    def __init__(self, width=128, depth=2, inputs=160):
        super().__init__()
        self.enter, self.norm = nn.Linear(inputs, width), nn.LayerNorm(width)
        self.blocks = nn.Sequential(*(Residual(width, 2 * width) for _ in range(depth)))
        self.leave = nn.Identity() if width == 128 else nn.Linear(width, 128)
        for m in (self.enter, self.leave):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.leave(self.blocks(self.norm(self.enter(x))))


def plain_trunk(kind, inputs=160):
    """Comparators of the scaling study with the parameter count of the default trunk: "linear" maps the 160 numbers through one narrow layer
    without any curve and is told so by its name; "mlp" has one hidden layer and no residual path. Both end in the 128-wide interface."""
    count = sum(p.numel() for p in Trunk().parameters())
    middle = max(1, round((count - 128) / (inputs + 128 + (1 if kind == "mlp" else 0))))
    first, second = nn.Linear(inputs, middle, bias=kind == "mlp"), nn.Linear(middle, 128)
    for m in (first, second):
        nn.init.xavier_uniform_(m.weight)
    nn.init.zeros_(second.bias)
    if kind == "linear":
        return nn.Sequential(first, second)
    if kind == "mlp":
        nn.init.zeros_(first.bias)
        return nn.Sequential(first, nn.SiLU(), nn.Dropout(0.1), second)
    raise ValueError(kind)


def last(width, bins, layers):
    """Final layer whose output is exactly the identity transform at the start: zero numbers mean equal bins and slopes of one
    (`spline.knots`). The experts still part at once, because each learns from its own hidden layers."""
    out = nn.Linear(width, layers * spline.width(bins))
    nn.init.zeros_(out.weight), nn.init.zeros_(out.bias)
    return out


class SplineExpert(nn.Module):
    """[x 128, state code 16, node 1] -> 128 -> 128 -> its own numbers for every layer of the transform."""

    def __init__(self, bins=16, layers=2, code=True):
        super().__init__()
        self.shape = (layers, spline.width(bins))
        self.code = nn.Parameter(torch.randn(16) * 0.02) if code else None
        self.net = mlp(145 if code else 129, 128, 128, dropout=0.1)
        self.out = last(128, bins, layers)

    def forward(self, x, node, code=None):
        """x [B, 128], node [B, D] -> [B, D, layers, 3K - 1]."""
        code = self.code if code is None else code
        wide = x[:, None].expand(-1, node.shape[1], -1)
        parts = [wide] + ([] if code is None else [code.expand(*wide.shape[:-1], 16)]) + [node.to(x.dtype)[..., None]]
        return self.out(torch.nn.functional.silu(self.net(torch.cat(parts, -1)))).unflatten(-1, self.shape)


class DirectExperts(nn.Module):
    """sharing: "four" separate networks; "shared_state" one network that is told the state; "shared" one that is not; "features"
    one trunk with four last layers, the legacy arrangement, which cannot certify free routing."""

    def __init__(self, sharing="four", bins=16, layers=2, base="normal"):
        super().__init__()
        if sharing not in SHARING:
            raise ValueError(sharing)
        self.sharing, self.base = sharing, base
        self.nets = nn.ModuleList(SplineExpert(bins, layers, code=sharing != "shared") for _ in range(4 if sharing == "four" else 1))
        if sharing == "shared_state":
            self.codes = nn.Parameter(torch.randn(4, 16) * 0.02)
        if sharing == "features":
            self.heads = nn.ModuleList(last(128, bins, layers) for _ in range(4))
        self.register_buffer("m0", torch.zeros((), dtype=torch.float64))
        self.register_buffer("s0", torch.ones((), dtype=torch.float64))

    @torch.no_grad()
    def fit_scale(self, life_s_by_tool):
        """Mean and SD of log(life / 100 s) with equal weight per fit tool, SD at least 0.2; 0 and 1 without any exact label. The t5
        base is transformed by 100 softplus(y), so its location and spread are those of y."""
        to = (lambda v: v + torch.log(-torch.expm1(-v))) if getattr(self, "base", "normal") == "t5" else torch.log
        rows = [to(torch.as_tensor(v, dtype=torch.float64).div(100)) for v in life_s_by_tool if len(v)]
        if rows:
            mean = torch.stack([v.mean() for v in rows]).mean()
            self.m0.copy_(mean)
            self.s0.copy_(torch.stack([(v - mean).square().mean() for v in rows]).mean().sqrt().clamp_min(0.2))
        return self

    def raw(self, x, node):
        """[B, D, 4, layers, 3K - 1]."""
        if self.sharing == "four":
            return torch.stack([net(x, node) for net in self.nets], 2)
        net = self.nets[0]
        if self.sharing == "shared":
            return net(x, node)[:, :, None].expand(-1, -1, 4, -1, -1)
        if self.sharing == "shared_state":
            return torch.stack([net(x, node, c) for c in self.codes], 2)
        wide = torch.cat((x[:, None].expand(-1, node.shape[1], -1), net.code.expand(len(x), node.shape[1], 16), node.to(x.dtype)[..., None]), -1)
        h = torch.nn.functional.silu(net.net(wide))
        return torch.stack([head(h).unflatten(-1, net.shape) for head in self.heads], 2)

    def forward(self, x, node):
        """The D x 4 laws of every row, components in the order (node, state)."""
        return spline.Direct(self.raw(x, node).flatten(1, 2).double(), self.m0, self.s0, self.base)


class LognormalExperts(nn.Module):
    """F0/F1 and the "off" side of the factorial: location and spread without any reference to a physical forecast."""

    def __init__(self, states=4):
        super().__init__()
        self.nets = nn.ModuleList(mlp(145, 128, 128, 2, dropout=0.1) for _ in range(states))
        self.codes = nn.Parameter(torch.randn(states, 16) * 0.02)
        for net in self.nets:
            nn.init.zeros_(net[-1].weight)
        self.register_buffer("m0", torch.zeros((), dtype=torch.float64))
        self.register_buffer("s0", torch.ones((), dtype=torch.float64))

    fit_scale = DirectExperts.fit_scale

    def forward(self, x, node):
        from v3.distributions.law import Lognormal

        d = node.shape[1]
        rows = []
        for net, code in zip(self.nets, self.codes):
            wide = torch.cat((x[:, None].expand(-1, d, -1), code.expand(len(x), d, 16), node.to(x.dtype)[..., None]), -1)
            rows.append(net(wide).double())
        out = torch.stack(rows, 2).flatten(1, 2)
        spread = 0.05 + 1.95 * torch.sigmoid(out[..., 1] + math.log((1 - 0.05) / (2 - 1)))  # one at the start
        return Lognormal(self.m0 + self.s0 * out[..., 0], self.s0 * spread)


class FreeMixture(nn.Module):
    """F2: 128 -> 128 -> 12 for four weights, locations and spreads, without any state. count=1: the single lognormal F0."""

    def __init__(self, count=4):
        super().__init__()
        self.net = mlp(128, 128, 3 * count, dropout=0.1)
        self.register_buffer("m0", torch.zeros((), dtype=torch.float64))
        self.register_buffer("s0", torch.ones((), dtype=torch.float64))

    fit_scale = DirectExperts.fit_scale

    def forward(self, x):
        from v3.distributions.law import Lognormal, Mixture

        logit, m, s = self.net(x).double().chunk(3, -1)
        spread = 0.03 + nn.functional.softplus(s)
        return Mixture(torch.log_softmax(logit, -1), Lognormal(self.m0 + self.s0 * m, self.s0 * spread))


class HazardExpert(nn.Module):
    """F5: one hazard in continuous time for every forecast, without any state. It starts at the median life of the fit tools."""

    def __init__(self):
        super().__init__()
        self.net = HazardNet()

    @torch.no_grad()
    def fit_scale(self, life_s_by_tool):
        rows = [torch.as_tensor(v, dtype=torch.float64).median() for v in life_s_by_tool if len(v)]
        if rows:
            rate = float(math.log(2) / torch.stack(rows).mean().clamp_min(100.0) * 100)
            self.net.net[-1].bias.fill_(math.log(math.expm1(max(rate - 1e-4, 1e-6))))
        return self

    def forward(self, x):
        from v3.distributions.law import Mixture

        return Mixture(torch.zeros(len(x), 1, dtype=torch.float64), HazardLaw(self.net, x[:, None]))


STATELESS = ("mdn", "single", "hazard")  # decoders that read the 128 numbers alone
__all__ = ["BLOCKS", "DirectExperts", "FreeMixture", "HazardExpert", "LognormalExperts", "STATELESS", "Trunk", "plain_trunk"]
