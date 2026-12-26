"""Residual adapter that gives every token and summary a distribution over its shared, private and context parts (V3 handbook 4).

It takes the place of the three linear maps of V2.1 behind the same interface, so everything downstream reads the same parts."""
import torch
from torch import nn

from v21.models.factors import Factors
from v3.dynamics.neural_generator import mlp

KINDS = ("deterministic", "private", "stochastic")
CUTS = ((0, 32), (32, 48), (48, 64))


class Refine(nn.Module):
    """One family: a = LN(x), v = x + W2 SiLU(W1 a), then means and spreads from three heads."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.norm, self.inner = nn.LayerNorm(64), mlp(64, 128, 64, dropout=0.1)
        self.heads = nn.ModuleList(mlp(64, 128, 2 * (b - a), dropout=0.1) for a, b in CUTS)
        for net in self.heads:
            nn.init.zeros_(net[-1].weight)

    def law(self, x):
        """x [..., 64] -> mean and sd [..., 64]."""
        v = x + self.inner(self.norm(x))
        mean, sd = [], []
        for (a, b), net in zip(CUTS, self.heads):
            m, s = net(v).chunk(2, -1)
            mean.append(m + v[..., a:b])
            sd.append(0.01 + 0.49 * torch.sigmoid(s))
        return torch.cat(mean, -1), torch.cat(sd, -1)


class StochasticFactors(Factors):
    """Interface of `Factors` (V2.1). `noise`: standard normal numbers per release, or None for the mean, which is what inference
    uses. A release keeps its numbers however often it is read (`draw`)."""

    def __init__(self, kind="stochastic", design="split"):
        super().__init__(design)
        if kind not in KINDS:
            raise ValueError(kind)
        self.adapter = kind
        self.refine = nn.ModuleList(Refine(kind) for _ in range(3))
        for old in ("shared", "private", "context"):
            delattr(self, old)
        self.noise, self.seen, self.valid = None, [], None   # valid: (releases, tokens) that exist, told by the caller

    @property
    def shared(self):
        """The three maps to the shared part, as V2.1's pretraining asks for them: their means."""
        return [lambda z, m=m: self.refine[m].law(z)[0][..., :32] for m in range(3)]

    def free(self, sd):
        """Parts whose spread is used in this arm."""
        if self.adapter == "stochastic":
            return sd
        keep = torch.zeros(64)
        if self.adapter == "private":
            keep[32:48] = 1.0
        return sd * keep

    def parts(self, m, z, noise=None, on=None):
        mean, sd = self.refine[m].law(z)
        if self.training or noise is not None:
            self.seen.append((mean, sd, torch.ones(mean.shape[:-1], dtype=torch.bool) if on is None else on))
        x = mean if noise is None else mean + self.free(sd) * noise
        s, v, c = (x[..., a:b] for a, b in CUTS)
        if self.kind == "no_private":
            v = v * 0
        elif self.kind == "no_context":
            c = c * 0
        return s, v, c

    def forward(self, m, z):
        s, v, c = self.parts(m, z, None if self.noise is None else self.noise["pooled"][..., m, :], None if self.valid is None else self.valid[0])
        return self.norm[m](s), v, c

    def tokens(self, m, z):
        noise = None if self.noise is None else self.noise["tokens"][m]
        s, v, _ = self.parts(m, z, noise, None if self.valid is None else self.valid[1])
        return s, v

    def draw(self, shape, seed):
        """Numbers for a batch of streams [B, L]: they depend on the seed and the place of the release alone."""
        g = torch.Generator().manual_seed(int(seed))
        self.noise = dict(pooled=torch.randn(*shape, 3, 64, generator=g), tokens=[torch.randn(*shape, t, 64, generator=g) for t in (16, 9, 4)])
        return self

    def still(self):
        self.noise = None
        return self


def divergence(mean, sd, on):
    """Mean KL to a standard normal over valid coordinates; on [...] without the last axis."""
    each = 0.5 * (mean.square() + sd.square() - 1 - 2 * sd.log()).mean(-1)
    return (each * on).sum() / on.sum().clamp_min(1)


def total_divergence(seen):
    """The same over everything an adapter has spread since the last look: every release and token that exists counts once, padding and
    missing ones never. None without any."""
    each = [(0.5 * (m.square() + s.square() - 1 - 2 * s.log()).mean(-1), on) for m, s, on in seen]
    count = sum(int(on.sum()) for _, on in each)
    return sum((v * on).sum() for v, on in each) / count if count else None
