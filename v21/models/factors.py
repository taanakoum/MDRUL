"""Frozen features to 64-wide tokens, then shared, private and context parts (handbook 4.4, 4.5, 5.4)."""
import torch
from torch import nn
from torch.nn import functional as F
from wp04.adapters import CoordinateScale, TokenAdapters

from data.release import ROOT  # noqa: F401  (vendor path is set up on import)

FAMILIES = ("force", "image", "text")
TOKENS = (16, 9, 4)
FORCE_SLOT, CHIP_SLOT = 1, 2  # clauses that repeat the force recording and the chip photo


def start(module):
    """Handbook 10.1: Xavier for hidden layers, zero biases, small embeddings, orthogonal recurrent blocks."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.GRUCell):
            nn.init.xavier_uniform_(m.weight_ih)
            for part in m.weight_hh.chunk(3):
                nn.init.orthogonal_(part)
            nn.init.zeros_(m.bias_ih)
            nn.init.zeros_(m.bias_hh)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.xavier_uniform_(m.in_proj_weight)
            nn.init.zeros_(m.in_proj_bias)
    return module


class Adapters(TokenAdapters):
    """WP04's adapters, run only on the events that carry a source, with one position per report clause."""

    def __init__(self):
        super().__init__()
        self.slot = nn.Embedding(4, 64)
        self.pool = nn.Parameter(torch.zeros(3, 2, 64))
        self.hidden = nn.Parameter(torch.zeros(64))  # stands in for tokens hidden during P1
        start(self)
        nn.init.normal_(self.pool, std=0.02)
        nn.init.normal_(self.hidden, std=0.02)

    def force(self, x, mask, physical, known, reference, axes, hide=None):
        """[N, 3, 4, 256] ... -> [N, 16, 64] and mask. hide [N, 16]: tokens replaced by the learned vector before mixing."""
        pairs = axes[..., [0, 0, 1]] & axes[..., [1, 2, 2]]
        known = known & torch.cat((axes.repeat_interleave(16, -1), pairs, pairs, axes, axes), -1)
        mask = mask & axes[..., None]
        z = self.proj["force"](self.scales["force"](x, mask[..., None])) + self.types.weight[0] + self.force_types.weight[0] \
            + self.axis.weight[:, None] + self.bin.weight
        p = self.scales["physical"](physical, known)
        known = known & self.scales["physical"].known
        by = (*p.shape[:-1], 3, 16)
        k = known[..., :48].reshape(by)
        reference = torch.where(k.any(-1, keepdim=True), reference, 0.0)
        axis = self.axis_feature(torch.cat((p[..., :48].reshape(by), k.to(p.dtype), reference), -1)) \
            + self.axis.weight + self.types.weight[0] + self.force_types.weight[1]
        cross = self.cross_feature(torch.cat((p[..., 48:], known[..., 48:].to(p.dtype)), -1)) + self.types.weight[0] + self.force_types.weight[2]
        tokens = torch.cat((z.flatten(-3, -2), axis, cross.unsqueeze(-2)), -2)
        on = torch.cat((mask.flatten(-2), k.any(-1), known[..., 48:].any(-1, keepdim=True)), -1)
        if hide is not None:
            tokens = torch.where((hide & on)[..., None], self.hidden, tokens)
        out = torch.zeros_like(tokens)
        some = on.any(-1)
        if some.any():
            out[some] = self.mix(tokens[some], src_key_padding_mask=~on[some])
        return out.masked_fill(~on[..., None], 0.0), on

    def image(self, x, mask):
        u = self.proj["image"](self.scales["image"](x, mask[..., None])) + self.types.weight[1] + self.spatial.weight
        return (u + self.refine["image"](u)).masked_fill(~mask[..., None], 0.0), mask

    def text(self, x, mask):
        u = self.proj["text"](self.scales["text"](x, mask[..., None])) + self.types.weight[2] + self.slot.weight
        return (u + self.refine["text"](u)).masked_fill(~mask[..., None], 0.0), mask

    def pooled(self, family, tokens, mask):
        """Two learned queries, averaged: [N, T, 64] -> [N, 64]."""
        score = (tokens @ self.pool[family].T / 8).masked_fill(~mask[..., None], -torch.inf)
        w = torch.nan_to_num(torch.softmax(score, -2))  # a row without tokens gives zeros, not NaN
        return torch.einsum("ntq,ntd->nqd", w, tokens).mean(-2)


class ChipNumbers(nn.Module):
    """Control of handbook 4.4: the chip photo as eight numbers with flags and an age, 17 -> 16 -> 32, in place of its clause."""

    def __init__(self):
        super().__init__()
        self.scale = CoordinateScale(8)
        self.net = start(nn.Sequential(nn.Linear(17, 16), nn.GELU(), nn.Linear(16, 32)))

    def forward(self, values, age, on):
        known = values.isfinite() & self.scale.known & on[..., None]
        x = torch.cat((self.scale(values.nan_to_num(0.0), known), known.to(values.dtype), torch.log1p(age / 100)[..., None].to(values.dtype)), -1)
        return self.net(x) * on[..., None]


class Factors(nn.Module):
    """64 -> shared 32, private 16, context 16, for each family; the same shared map serves tokens and summaries.

    kind: "split", "no_private", "no_context", or "single" (handbook R4). Three linear maps of one input are one 64-wide map;
    what separates them are their losses, so "single" trains all 64 outputs alike and drops the separation penalties."""

    def __init__(self, kind="split"):
        super().__init__()
        self.kind = kind
        self.shared = nn.ModuleList(nn.Linear(64, 32, bias=False) for _ in range(3))
        self.norm = nn.ModuleList(nn.LayerNorm(32) for _ in range(3))
        self.private = nn.ModuleList(nn.Linear(64, 16, bias=False) for _ in range(3))
        self.context = nn.ModuleList(nn.Linear(64, 16, bias=False) for _ in range(3))
        self.rebuild = nn.ModuleList(nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64)) for _ in range(3))
        self.controls = nn.ModuleList(nn.Linear(16, 3) for _ in range(3))  # reads measured settings from the context part
        start(self)

    def forward(self, m, z):
        s, v, c = self.norm[m](self.shared[m](z)), self.private[m](z), self.context[m](z)
        if self.kind == "no_private":
            v = v * 0
        elif self.kind == "no_context":
            c = c * 0
        return s, v, c

    def tokens(self, m, z):
        return self.shared[m](z), self.private[m](z) * (self.kind != "no_private")


class OperatingContext(nn.Module):
    """Measured settings (three values, three known flags) plus a learned residual that starts at zero."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 16))
        self.unknown = nn.Parameter(torch.zeros(16))
        self.residual = nn.Linear(16, 16, bias=False)
        self.norm = nn.LayerNorm(16)
        start(self)
        nn.init.zeros_(self.residual.weight)

    def measured(self, values, known):
        x = self.net(torch.cat((torch.where(known, values, 0.0), known.to(values.dtype)), -1))
        return torch.where(known.any(-1, keepdim=True), x, self.unknown)

    def forward(self, measured, learned):
        return self.norm(measured + self.residual(learned))


def cosine(a, b):
    return F.cosine_similarity(a, b, dim=-1, eps=1e-6)
