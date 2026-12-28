"""Eight physical concepts that exchange messages along admissible edges (V3 handbook 6). One module serves two passes with the
same weights: the fresh pass sees only new measurements, the task pass also sees causal history. The concept names are
hypotheses; nothing may be called load or damage before a held-out probe confirms it."""
import math

import torch
from torch import nn

from v3.dynamics.neural_generator import mlp

CONCEPTS = ("conditions", "load", "transient response", "accumulated damage", "progression rate", "geometry", "mechanism", "reliability")
# incoming sources of every node, counted from 1 as in the handbook; every node also sees itself
INCOMING = ((), (1, 3, 8), (1, 2, 8), (2, 5, 6, 7, 8), (1, 2, 3, 4, 7, 8), (3, 4, 8), (2, 3, 6, 8), (1, 2, 3, 6))
KINDS = ("dynamic", "static", "full", "random", "none")


def edges(kind="dynamic", seed=0):
    """[8, 8] allowed (destination, source). "random": the same number of incoming edges per node at random places."""
    m = torch.eye(8, dtype=torch.bool)
    for i, row in enumerate(INCOMING):
        if kind == "full":
            m[i] = True
        elif kind == "random":
            others = torch.tensor([j for j in range(8) if j != i])
            m[i, others[torch.randperm(7, generator=torch.Generator().manual_seed(100 * seed + i))[: len(row)]]] = True
        else:
            m[i, [j - 1 for j in row]] = True
    return m


class Layer(nn.Module):
    """Four heads of width 16. static=True ignores content: the weights follow the learned bias alone."""

    def __init__(self, static=False):
        super().__init__()
        self.static = static
        self.q, self.k, self.v, self.o = (nn.Linear(64, 64, bias=False) for _ in range(4))
        for m in (self.q, self.k, self.v, self.o):
            nn.init.xavier_uniform_(m.weight)
        self.bias = nn.Parameter(torch.zeros(4, 8, 8))
        self.norm, self.before = nn.LayerNorm(64), nn.LayerNorm(64)
        self.net = mlp(64, 128, 64, dropout=0.1)

    def forward(self, a, on, allowed):
        """a [N, 8, 64], on [N, 8] nodes that hold something, allowed [8, 8]."""
        q, k, v = (f(a).unflatten(-1, (4, 16)).transpose(1, 2) for f in (self.q, self.k, self.v))
        score = self.bias if self.static else q @ k.transpose(-1, -2) / 4 + self.bias
        mask = (allowed & on[:, None, :])[:, None]
        some = mask.any(-1, keepdim=True)
        w = torch.softmax(torch.where(some, score.expand(len(a), -1, -1, -1).masked_fill(~mask, -torch.inf), 0.0), -1) * some
        a = self.norm(a + self.o((w @ v).transpose(1, 2).flatten(-2)))
        return (a + self.net(self.before(a))) * on[..., None], w


class ConceptGraph(nn.Module):
    def __init__(self, kind="dynamic", layers=2, seed=0):
        super().__init__()
        if kind not in KINDS or kind == "none":
            raise ValueError(kind)
        self.kind, self.even = kind, False                                       # even: every eligible source counts the same (`linear.straight`)
        self.value = nn.ModuleList(nn.Linear(64, 64) for _ in range(3))          # family means to summaries V
        self.query = nn.Parameter(torch.zeros(8, 64))
        self.q, self.k, self.v, self.o = (nn.Linear(64, 64, bias=False) for _ in range(4))
        self.controls = nn.Linear(16, 64)
        for m in (*self.value, self.q, self.k, self.v, self.o, self.controls):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.query, std=0.02)
        self.layers = nn.ModuleList(Layer(kind == "static") for _ in range(layers))
        self.out = nn.Linear(64, 32)
        nn.init.xavier_uniform_(self.out.weight), nn.init.zeros_(self.out.bias)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("allowed", edges(kind, seed))

    def summaries(self, family_mean, on):
        """family_mean [..., 3, 64] masked means of the 64-wide tokens -> V [..., 3, 64]."""
        return torch.stack([net(family_mean[..., m, :]) for m, net in enumerate(self.value)], -2) * on[..., None]

    def forward(self, v, on, controls=None, known=None, keep=False):
        """v [N, M, 64] with on [N, M]: summaries of any number of eligible sources. controls [N, 16] recorded settings where
        known [N]. Returns the pooled addition for a 32-wide mixer output (already gated), the nodes, and which are valid."""
        n = len(v)
        some = on.any(-1)
        q = self.q(self.query).unflatten(-1, (4, 16)).transpose(0, 1)
        k, u = (f(v).unflatten(-1, (4, 16)).transpose(1, 2) for f in (self.k, self.v))
        score = q @ k.transpose(-1, -2) / 4 * (0.0 if self.even else 1.0)
        w = torch.softmax(torch.where(some[:, None, None, None], score.masked_fill(~on[:, None, None], -torch.inf), 0.0), -1)
        a = (self.query + self.o((w @ u).transpose(1, 2).flatten(-2))) * some[:, None, None]
        valid = some[:, None].expand(n, 8).clone()
        told = torch.zeros(n, dtype=torch.bool) if known is None else known
        valid[:, 0] = told & some
        first = torch.zeros_like(a[:, :1]) if controls is None else self.controls(controls)[:, None] * valid[:, :1, None]
        a = torch.cat((first, a[:, 1:]), 1)
        weights = []
        for layer in self.layers:
            a, w = layer(a, valid, self.allowed)
            weights.append(w)
        pooled = a.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        add = torch.sigmoid(self.gate) * self.out(pooled) * some[:, None]
        return dict(add=add, nodes=a, valid=valid, weights=weights if keep else None)
